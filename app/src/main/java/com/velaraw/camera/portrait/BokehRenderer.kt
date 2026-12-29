package com.velaraw.camera.portrait

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.ColorSpace
import android.graphics.RenderEffect
import android.graphics.RuntimeShader
import android.graphics.Shader
import android.os.Build
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Depth-aware linear-light optical disc bokeh engine:
 *
 * 1. Real-time GPU AGSL RuntimeShader (API 33+) with 32 golden-angle spiral taps, bilateral
 *    foreground-rejection weighting, and approximate linear-light (gamma 2.2) accumulation.
 * 2. Deterministic linear-light Fibonacci disc-bokeh renderer (LUT-accelerated) driven by the
 *    hybrid physical CoC map from [PortraitDepthEngine].
 * 3. Memory-safe single-buffer 64MP (6936×9248 / 9248×6936) tiled compositor with optional clean
 *    neutral black-floor anchor (identical R/G/B scaling — zero tint, zero saturation boost).
 */
object BokehRenderer {

    /**
     * AGSL progressive disc-bokeh shader using 32 golden-angle spiral taps, bilateral depth
     * weighting (preventing foreground colors from bleeding outward), and approximate linear-light
     * gamma 2.2 accumulation so bright sky gaps bloom into creamy optical discs.
     */
    const val PROGRESSIVE_BOKEH_AGSL = """
        uniform shader image;
        uniform shader depthMap;
        uniform float2 resolution;
        uniform float maxRadiusPx;
        uniform float focalDepth;
        uniform float dofDeadZone;
        uniform float apertureGain;
        uniform float specularBoost;

        float3 toLinear(float3 c) {
            return pow(max(c, float3(0.0)), float3(2.2));
        }

        float3 toGamma(float3 c) {
            return pow(max(c, float3(0.0)), float3(1.0 / 2.2));
        }

        float luma(float3 c) {
            return dot(c, float3(0.2126, 0.7152, 0.0722));
        }

        float computeCoc(float d) {
            float delta = abs(d - focalDepth);
            float c = clamp((delta - dofDeadZone) * apertureGain, 0.0, 1.0);
            return c * c * (3.0 - 2.0 * c);
        }

        half4 main(float2 fragCoord) {
            half4 centerCol = image.eval(fragCoord);
            float centerDepth = depthMap.eval(fragCoord).r;
            float centerCoc = computeCoc(centerDepth);
            float radius = centerCoc * maxRadiusPx;
            if (radius < 0.75) {
                return centerCol;
            }

            float3 accum = toLinear(float3(centerCol.rgb));
            float wSum = 1.0;

            const float GOLDEN_ANGLE = 2.39996323;
            for (int i = 1; i <= 32; i++) {
                float fi = float(i);
                float rNorm = sqrt(fi / 32.0);
                float angle = fi * GOLDEN_ANGLE;
                float2 offset = float2(cos(angle), sin(angle)) * (rNorm * radius);
                float2 tapCoord = clamp(fragCoord + offset, float2(0.0), resolution - 1.0);

                half4 tapCol = image.eval(tapCoord);
                float tapDepth = depthMap.eval(tapCoord).r;
                float tapCoc = computeCoc(tapDepth);

                // Bilateral occlusion guard: prevent sharp foreground subject colors from bleeding
                // outward into background blur, and prevent far background haloing over crisp hair.
                float fgReject = (tapCoc < centerCoc * 0.62 && tapDepth > centerDepth + 0.05) ? 0.05 : 1.0;
                float depthDiff = abs(tapCoc - centerCoc);
                float bilateralW = exp(-depthDiff * depthDiff * 3.8) * fgReject;
                float samplePresence = max(tapCoc, 0.08);

                float3 linTap = toLinear(float3(tapCol.rgb));
                float tapL = luma(linTap);
                float specW = 1.0 + specularBoost * (tapL * tapL);
                float w = bilateralW * samplePresence * specW;

                accum += linTap * w;
                wSum += w;
            }

            return half4(clamp(toGamma(accum / max(wSum, 1e-4)), 0.0, 1.0), centerCol.a);
        }
    """

    // Fast precomputed linear-light LUTs (gamma 2.2 decode / encode) for deterministic CPU path.
    private val LINEAR_LUT = FloatArray(256) { v -> (v / 255f).pow(2.2f) }
    private val GAMMA_LUT = IntArray(4097) { i ->
        val lin = i / 4096f
        (lin.pow(1f / 2.2f) * 255f + 0.5f).toInt().coerceIn(0, 255)
    }

    /**
     * Converts virtual aperture stop (`f/1.4`..`f/16`) to normalized blur strength (`0.0`..`1.0`).
     */
    fun apertureToBlurFactor(fStop: Float): Float {
        val clamped = fStop.coerceIn(1.4f, 16f)
        val minInv = 1f / 16f
        val maxInv = 1f / 1.4f
        val inv = 1f / clamped
        return ((inv - minInv) / (maxInv - minInv)).coerceIn(0f, 1f)
    }

    /**
     * Depth-of-field dead zone around `z_focus` in normalized depth units [0..1].
     * Tuned so objects physically adjacent to the subject (e.g., a tree trunk right behind a person)
     * remain tack sharp at realistic portrait apertures.
     */
    fun dofDeadZoneForAperture(fStop: Float): Float {
        val t = ((fStop.coerceIn(1.4f, 16f) - 1.4f) / (16f - 1.4f)).coerceIn(0f, 1f)
        return 0.048f + t * 0.24f
    }

    /**
     * Slope converting excess depth delta beyond [dofDeadZoneForAperture] into physical CoC [0..1].
     */
    fun cocApertureGain(fStop: Float): Float {
        val blur = apertureToBlurFactor(fStop)
        return 0.65f + blur * 1.95f
    }

    /**
     * Computes a clean neutral black-floor estimate (bottom ~0.4% tail, capped strictly <= 14/255)
     * to remove lifted milky haze / veiling glare without crushing real shadows or shifting colors.
     */
    fun estimateNeutralBlackFloor(bitmap: Bitmap): Float {
        val w = bitmap.width
        val h = bitmap.height
        val step = (maxOf(w, h) / 160).coerceAtLeast(1)
        val hist = IntArray(256)
        var total = 0
        val row = IntArray(w)
        var y = 0
        while (y < h) {
            bitmap.getPixels(row, 0, w, 0, y, w, 1)
            var x = 0
            while (x < w) {
                val p = row[x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                // Use min-channel proxy so colored shadows never clip/shift hue.
                val floorC = minOf(r, minOf(g, b))
                hist[floorC]++
                total++
                x += step
            }
            y += step
        }
        if (total < 64) return 0f
        val targetCount = (total * 0.004f).toInt().coerceAtLeast(1)
        var acc = 0
        var blackByte = 0
        for (i in 0..255) {
            acc += hist[i]
            if (acc >= targetCount) {
                blackByte = i
                break
            }
        }
        // Only remove gentle lifted black floor; cap at 14/255 (~5.5%) and leave true deep blacks alone.
        val anchored = (blackByte - 2).coerceIn(0, 14)
        return anchored / 255f
    }

    /**
     * Creates an AGSL-backed Compose/View RenderEffect on API 33+ for interactive refocusing
     * using the saved continuous focus-plane proximity map.
     */
    fun createPreviewRenderEffect(
        depthBitmap: Bitmap,
        width: Int,
        height: Int,
        fStop: Float
    ): RenderEffect? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return null
        val blurFactor = apertureToBlurFactor(fStop)
        val maxRadius = (minOf(width, height) * 0.036f * blurFactor).coerceIn(0f, 42f)
        if (maxRadius < 0.7f) return null

        return runCatching {
            val shader = RuntimeShader(PROGRESSIVE_BOKEH_AGSL)
            val depthShader = android.graphics.BitmapShader(
                depthBitmap,
                Shader.TileMode.CLAMP,
                Shader.TileMode.CLAMP
            )
            shader.setInputShader("depthMap", depthShader)
            shader.setFloatUniform("resolution", width.toFloat(), height.toFloat())
            shader.setFloatUniform("maxRadiusPx", maxRadius)
            shader.setFloatUniform("focalDepth", 0.94f)
            shader.setFloatUniform("dofDeadZone", dofDeadZoneForAperture(fStop))
            shader.setFloatUniform("apertureGain", cocApertureGain(fStop))
            shader.setFloatUniform("specularBoost", 2.8f)
            RenderEffect.createRuntimeShaderEffect(shader, "image")
        }.getOrNull()
    }

    /**
     * Renders a deterministic, neutral-colored optical disc-bokeh bitmap in approximate linear light
     * (gamma 2.2 decode -> bilateral depth-weighted spiral disc accumulation -> gamma encode).
     */
    suspend fun renderProgressiveBokeh(
        source: Bitmap,
        depth: PortraitDepthEngine.DepthResult,
        fStop: Float,
        focalDepth: Float = 0.94f
    ): Bitmap = withContext(Dispatchers.Default) {
        val blurFactor = apertureToBlurFactor(fStop)
        if (blurFactor <= 0.02f) {
            return@withContext source.copy(Bitmap.Config.ARGB_8888, false)
        }

        val w = source.width
        val h = source.height
        val srcPixels = IntArray(w * h)
        source.getPixels(srcPixels, 0, w, 0, 0, w, h)

        val fullDepth = upsampleFloat(depth.depthMap, depth.width, depth.height, w, h)
        val hasHybridCoc = depth.cocMap.size == depth.width * depth.height
        val fullCoc = if (hasHybridCoc) {
            upsampleFloat(depth.cocMap, depth.width, depth.height, w, h)
        } else {
            val deadZone = dofDeadZoneForAperture(fStop)
            val gain = cocApertureGain(fStop)
            FloatArray(w * h) { i ->
                val raw = ((abs(fullDepth[i] - focalDepth) - deadZone) * gain).coerceIn(0f, 1f)
                raw * raw * (3f - 2f * raw)
            }
        }

        // Precompute 32-tap golden-angle optical disc offsets normalized to radius = 1.
        val tapCount = 32
        val goldenAngle = PI * (3.0 - sqrt(5.0))
        val tapX = FloatArray(tapCount) { i ->
            val r = sqrt((i + 0.5) / tapCount).toFloat()
            (cos(i * goldenAngle) * r).toFloat()
        }
        val tapY = FloatArray(tapCount) { i ->
            val r = sqrt((i + 0.5) / tapCount).toFloat()
            (sin(i * goldenAngle) * r).toFloat()
        }

        // Creamy optical disc radius scaled by aperture & resolution (~3.2% short edge at f/1.4).
        val maxRadiusPx = (minOf(w, h) * 0.032f * blurFactor).coerceIn(1f, 52f)
        val outPixels = IntArray(w * h)
        val specBoost = 2.8f

        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val idx = row + x
                val cDepth = fullDepth[idx]
                val cCoc = fullCoc[idx]
                val radius = cCoc * maxRadiusPx

                if (radius < 0.75f) {
                    outPixels[idx] = srcPixels[idx]
                    continue
                }

                val centerP = srcPixels[idx]
                var accR = LINEAR_LUT[(centerP shr 16) and 0xFF] * 0.65f
                var accG = LINEAR_LUT[(centerP shr 8) and 0xFF] * 0.65f
                var accB = LINEAR_LUT[centerP and 0xFF] * 0.65f
                var wSum = 0.65f

                val activeTaps = if (radius > 9f) tapCount else 18

                for (k in 0 until activeTaps) {
                    val sx = (x + tapX[k] * radius).toInt().coerceIn(0, w - 1)
                    val sy = (y + tapY[k] * radius).toInt().coerceIn(0, h - 1)
                    val sIdx = sy * w + sx
                    val tapDepth = fullDepth[sIdx]
                    val tapCoc = fullCoc[sIdx]

                    // Depth-aware bilateral rejection: prevent foreground subject colors from bleeding
                    // outward onto background bokeh, and suppress halos across depth edges.
                    val isSharperForeground = tapCoc < cCoc * 0.62f && tapDepth > cDepth + 0.04f
                    val fgReject = if (isSharperForeground) 0.04f else 1.0f
                    val cocDiff = tapCoc - cCoc
                    val bilateral = kotlin.math.exp(-cocDiff * cocDiff * 3.6f) * fgReject
                    val presence = tapCoc.coerceAtLeast(0.06f)

                    val tp = srcPixels[sIdx]
                    val linR = LINEAR_LUT[(tp shr 16) and 0xFF]
                    val linG = LINEAR_LUT[(tp shr 8) and 0xFF]
                    val linB = LINEAR_LUT[tp and 0xFF]

                    // Subtle specular highlight weighting in linear light -> luminous circular sky/light discs.
                    val lumaLin = 0.2126f * linR + 0.7152f * linG + 0.0722f * linB
                    val specW = 1f + specBoost * lumaLin * lumaLin
                    val wTap = bilateral * presence * specW

                    accR += linR * wTap
                    accG += linG * wTap
                    accB += linB * wTap
                    wSum += wTap
                }

                val invW = 1f / wSum.coerceAtLeast(1e-4f)
                val outR = GAMMA_LUT[(accR * invW * 4096f).toInt().coerceIn(0, 4096)]
                val outG = GAMMA_LUT[(accG * invW * 4096f).toInt().coerceIn(0, 4096)]
                val outB = GAMMA_LUT[(accB * invW * 4096f).toInt().coerceIn(0, 4096)]
                outPixels[idx] = Color.rgb(outR, outG, outB)
            }
        }

        return@withContext Bitmap.createBitmap(outPixels, w, h, Bitmap.Config.ARGB_8888)
    }

    /**
     * Renders a creamy, stipple-free optical disc-bokeh background layer (~1600px long edge)
     * in linear light with bilateral depth rejection. Composited beneath the crisp 64MP
     * super-resolved foreground subject via [composite64MpPortraitTiled].
     */
    suspend fun renderBokehLayerFor64Mp(
        source: Bitmap,
        depth: PortraitDepthEngine.DepthResult,
        fStop: Float,
        focalDepth: Float = 0.94f
    ): Bitmap = withContext(Dispatchers.Default) {
        val maxBokehEdge = 1600
        val longEdge = maxOf(source.width, source.height)
        val scaledSource = if (longEdge > maxBokehEdge) {
            val scale = maxBokehEdge.toFloat() / longEdge.toFloat()
            val bw = (source.width * scale).toInt().coerceAtLeast(128)
            val bh = (source.height * scale).toInt().coerceAtLeast(128)
            Bitmap.createScaledBitmap(source, bw, bh, true)
        } else {
            source
        }
        val bokeh = renderProgressiveBokeh(
            source = scaledSource,
            depth = depth,
            fStop = fStop,
            focalDepth = focalDepth
        )
        if (scaledSource !== source && !scaledSource.isRecycled) {
            scaledSource.recycle()
        }
        bokeh
    }

    /**
     * Memory-safe single-buffer 64MP (6936×9248 / 9248×6936) tile compositor.
     *
     * Allocates exactly ONE mutable sRGB ARGB_8888 output Bitmap (so MediaStoreRepository does NOT
     * clone a second 256MB copy) and processes horizontal strips (256 rows ≈ 7MB scratch):
     * 1. Optionally applies a clean neutral black-floor anchor (identical R/G/B scaling — zero color
     *    baking, zero skin smoothing) and writes crisp 64MP unblurred `_FLAT` JPEG from this buffer.
     * 2. Composites crisp 64MP foreground pixels over the linear-light optical bokeh background using
     *    the hybrid CoC map (locking confident foreground & same-plane objects razor sharp while
     *    preserving stray curly hair strands cleanly).
     */
    suspend fun composite64MpPortraitTiled(
        sharpSource: Bitmap,
        bokehLayer: Bitmap,
        depth: PortraitDepthEngine.DepthResult,
        targetWidth: Int,
        targetHeight: Int,
        fStop: Float,
        focalDepth: Float = 0.94f,
        neutralBlackFloor: Float = 0f,
        onFlat64MpReady: (suspend (Bitmap) -> Unit)? = null
    ): Bitmap = withContext(Dispatchers.Default) {
        val srgb = ColorSpace.get(ColorSpace.Named.SRGB)
        val hasHybridCoc = depth.cocMap.size == depth.width * depth.height
        val deadZone = dofDeadZoneForAperture(fStop)
        val gain = cocApertureGain(fStop)
        val clampedBlack = neutralBlackFloor.coerceIn(0f, 14f / 255f)
        val blackLut = if (clampedBlack > 0.002f) {
            val invSpan = 1f / (1f - clampedBlack)
            IntArray(256) { v ->
                (((v / 255f) - clampedBlack) * invSpan * 255f + 0.5f).toInt().coerceIn(0, 255)
            }
        } else null

        val sharpW = sharpSource.width
        val sharpH = sharpSource.height
        val sharpPx = IntArray(sharpW * sharpH)
        sharpSource.getPixels(sharpPx, 0, sharpW, 0, 0, sharpW, sharpH)

        val bokehW = bokehLayer.width
        val bokehH = bokehLayer.height
        val bokehPx = IntArray(bokehW * bokehH)
        bokehLayer.getPixels(bokehPx, 0, bokehW, 0, 0, bokehW, bokehH)

        // Single 64MP sRGB output allocation (native pixel heap on API 31+ with largeHeap="true").
        val output = Bitmap.createBitmap(targetWidth, targetHeight, Bitmap.Config.ARGB_8888, false, srgb)

        val stripHeight = 256
        val stripBuf = IntArray(targetWidth * stripHeight)

        // Optional Pass 1: Write crisp 64MP unblurred neutral _FLAT straight from the single buffer.
        if (onFlat64MpReady != null) {
            var y0 = 0
            while (y0 < targetHeight) {
                val rows = minOf(stripHeight, targetHeight - y0)
                fillSharpStrip(sharpPx, sharpW, sharpH, targetWidth, targetHeight, y0, rows, stripBuf, blackLut)
                output.setPixels(stripBuf, 0, targetWidth, 0, y0, targetWidth, rows)
                y0 += rows
            }
            onFlat64MpReady(output)
        }

        // Pass 2: Tile-composite sharp 64MP subject over linear-light bilateral optical bokeh background.
        val guideMap = if (hasHybridCoc) depth.cocMap else depth.depthMap
        val dW = depth.width
        val dH = depth.height

        val sharpXScale = (sharpW - 1).toFloat() / (targetWidth - 1).coerceAtLeast(1)
        val sharpYScale = (sharpH - 1).toFloat() / (targetHeight - 1).coerceAtLeast(1)
        val bokehXScale = (bokehW - 1).toFloat() / (targetWidth - 1).coerceAtLeast(1)
        val bokehYScale = (bokehH - 1).toFloat() / (targetHeight - 1).coerceAtLeast(1)
        val dXScale = (dW - 1).toFloat() / (targetWidth - 1).coerceAtLeast(1)
        val dYScale = (dH - 1).toFloat() / (targetHeight - 1).coerceAtLeast(1)

        var y0 = 0
        while (y0 < targetHeight) {
            val rows = minOf(stripHeight, targetHeight - y0)

            for (ly in 0 until rows) {
                val gy = y0 + ly
                val rowOut = ly * targetWidth

                val sy = gy * sharpYScale
                val by = gy * bokehYScale
                val dy = gy * dYScale

                for (gx in 0 until targetWidth) {
                    val sampleVal = sampleFloatBilinear(guideMap, dW, dH, gx * dXScale, dy)
                    val blend = if (hasHybridCoc) {
                        sampleVal.coerceIn(0f, 1f)
                    } else {
                        val raw = ((abs(sampleVal - focalDepth) - deadZone) * gain).coerceIn(0f, 1f)
                        raw * raw * (3f - 2f * raw)
                    }

                    val rawOut = when {
                        blend <= 0.015f -> sampleRgbBilinear(sharpPx, sharpW, sharpH, gx * sharpXScale, sy)
                        blend >= 0.985f -> sampleRgbBilinear(bokehPx, bokehW, bokehH, gx * bokehXScale, by)
                        else -> {
                            val fg = sampleRgbBilinear(sharpPx, sharpW, sharpH, gx * sharpXScale, sy)
                            val bg = sampleRgbBilinear(bokehPx, bokehW, bokehH, gx * bokehXScale, by)
                            val inv = 1f - blend
                            val r = (((fg shr 16) and 0xFF) * inv + ((bg shr 16) and 0xFF) * blend + 0.5f).toInt().coerceIn(0, 255)
                            val g = (((fg shr 8) and 0xFF) * inv + ((bg shr 8) and 0xFF) * blend + 0.5f).toInt().coerceIn(0, 255)
                            val b = ((fg and 0xFF) * inv + (bg and 0xFF) * blend + 0.5f).toInt().coerceIn(0, 255)
                            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                        }
                    }

                    stripBuf[rowOut + gx] = if (blackLut != null) applyNeutralLut(rawOut, blackLut) else rawOut
                }
            }
            output.setPixels(stripBuf, 0, targetWidth, 0, y0, targetWidth, rows)
            y0 += rows
        }

        output
    }

    private fun applyNeutralLut(argb: Int, lut: IntArray): Int {
        val r = lut[(argb shr 16) and 0xFF]
        val g = lut[(argb shr 8) and 0xFF]
        val b = lut[argb and 0xFF]
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun fillSharpStrip(
        src: IntArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int,
        yStart: Int,
        rows: Int,
        stripOut: IntArray,
        blackLut: IntArray?
    ) {
        val xScale = (srcW - 1).toFloat() / (dstW - 1).coerceAtLeast(1)
        val yScale = (srcH - 1).toFloat() / (dstH - 1).coerceAtLeast(1)
        for (ly in 0 until rows) {
            val sy = (yStart + ly) * yScale
            val rowOut = ly * dstW
            for (gx in 0 until dstW) {
                val px = sampleRgbBilinear(src, srcW, srcH, gx * xScale, sy)
                stripOut[rowOut + gx] = if (blackLut != null) applyNeutralLut(px, blackLut) else px
            }
        }
    }

    private fun sampleFloatBilinear(src: FloatArray, w: Int, h: Int, x: Float, y: Float): Float {
        val cx = x.coerceIn(0f, (w - 1).toFloat())
        val cy = y.coerceIn(0f, (h - 1).toFloat())
        val x0 = cx.toInt()
        val y0 = cy.toInt()
        val x1 = (x0 + 1).coerceAtMost(w - 1)
        val y1 = (y0 + 1).coerceAtMost(h - 1)
        val fx = cx - x0
        val fy = cy - y0
        val r0 = y0 * w
        val r1 = y1 * w
        val top = src[r0 + x0] + (src[r0 + x1] - src[r0 + x0]) * fx
        val bot = src[r1 + x0] + (src[r1 + x1] - src[r1 + x0]) * fx
        return top + (bot - top) * fy
    }

    private fun sampleRgbBilinear(src: IntArray, w: Int, h: Int, x: Float, y: Float): Int {
        val cx = x.coerceIn(0f, (w - 1).toFloat())
        val cy = y.coerceIn(0f, (h - 1).toFloat())
        val x0 = cx.toInt()
        val y0 = cy.toInt()
        val x1 = (x0 + 1).coerceAtMost(w - 1)
        val y1 = (y0 + 1).coerceAtMost(h - 1)
        val fx = cx - x0
        val fy = cy - y0
        val c00 = src[y0 * w + x0]
        val c10 = src[y0 * w + x1]
        val c01 = src[y1 * w + x0]
        val c11 = src[y1 * w + x1]
        val w00 = (1f - fx) * (1f - fy)
        val w10 = fx * (1f - fy)
        val w01 = (1f - fx) * fy
        val w11 = fx * fy
        val r = (((c00 shr 16) and 0xFF) * w00 + ((c10 shr 16) and 0xFF) * w10 +
            ((c01 shr 16) and 0xFF) * w01 + ((c11 shr 16) and 0xFF) * w11 + 0.5f).toInt().coerceIn(0, 255)
        val g = (((c00 shr 8) and 0xFF) * w00 + ((c10 shr 8) and 0xFF) * w10 +
            ((c01 shr 8) and 0xFF) * w01 + ((c11 shr 8) and 0xFF) * w11 + 0.5f).toInt().coerceIn(0, 255)
        val b = ((c00 and 0xFF) * w00 + (c10 and 0xFF) * w10 +
            (c01 and 0xFF) * w01 + (c11 and 0xFF) * w11 + 0.5f).toInt().coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun upsampleFloat(
        src: FloatArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ): FloatArray {
        if (srcW == dstW && srcH == dstH) return src
        val out = FloatArray(dstW * dstH)
        val xRatio = (srcW - 1).toFloat() / (dstW - 1).coerceAtLeast(1)
        val yRatio = (srcH - 1).toFloat() / (dstH - 1).coerceAtLeast(1)

        for (y in 0 until dstH) {
            val gy = y * yRatio
            val y0 = gy.toInt()
            val y1 = (y0 + 1).coerceAtMost(srcH - 1)
            val fy = gy - y0
            val dstRow = y * dstW
            val sRow0 = y0 * srcW
            val sRow1 = y1 * srcW

            for (x in 0 until dstW) {
                val gx = x * xRatio
                val x0 = gx.toInt()
                val x1 = (x0 + 1).coerceAtMost(srcW - 1)
                val fx = gx - x0

                val v00 = src[sRow0 + x0]
                val v10 = src[sRow0 + x1]
                val v01 = src[sRow1 + x0]
                val v11 = src[sRow1 + x1]

                val top = v00 + (v10 - v00) * fx
                val bot = v01 + (v11 - v01) * fx
                out[dstRow + x] = top + (bot - top) * fy
            }
        }
        return out
    }
}

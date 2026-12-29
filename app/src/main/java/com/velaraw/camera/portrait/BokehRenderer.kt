package com.velaraw.camera.portrait

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RenderEffect
import android.graphics.RuntimeShader
import android.graphics.Shader
import android.os.Build
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Physically inspired progressive lens bokeh engine:
 *
 * 1. Real-time GPU AGSL RuntimeShader (API 33+) for interactive viewfinder/preview aperture scrubbing
 *    with specular highlight preservation and continuous depth falloff.
 * 2. Deterministic multi-ring Fibonacci optical disc-bokeh renderer for final saved 3x Portrait images
 *    (depth-aware occlusion rejection so background never bleeds onto stray hair or glasses, zero
 *    skin smoothing, zero color shift).
 */
object BokehRenderer {

    /**
     * AGSL progressive disc-bokeh shader using 24 golden-angle disc taps weighted by specular luma
     * and continuous depth-map Circle-of-Confusion.
     */
    const val PROGRESSIVE_BOKEH_AGSL = """
        uniform shader image;
        uniform shader depthMap;
        uniform float2 resolution;
        uniform float maxRadiusPx;
        uniform float focalDepth;
        uniform float specularBoost;

        float luma(float3 c) {
            return dot(c, float3(0.299, 0.587, 0.114));
        }

        half4 main(float2 fragCoord) {
            half4 centerCol = image.eval(fragCoord);
            float centerDepth = depthMap.eval(fragCoord).r;
            float coc = clamp(abs(centerDepth - focalDepth) * 1.45, 0.0, 1.0);
            // Smooth lens falloff curve so focal plane stays razor sharp.
            coc = smoothstep(0.08, 0.92, coc);
            float radius = coc * maxRadiusPx;
            if (radius < 0.75) {
                return centerCol;
            }

            float3 accum = float3(centerCol.rgb);
            float wSum = 1.0;

            const float GOLDEN_ANGLE = 2.39996323;
            for (int i = 1; i <= 24; i++) {
                float fi = float(i);
                float rNorm = sqrt(fi / 24.0);
                float angle = fi * GOLDEN_ANGLE;
                float2 offset = float2(cos(angle), sin(angle)) * (rNorm * radius);
                float2 tapCoord = clamp(fragCoord + offset, float2(0.0), resolution - 1.0);

                half4 tapCol = image.eval(tapCoord);
                float tapDepth = depthMap.eval(tapCoord).r;

                // Occlusion guard: avoid bleeding blurry background over crisp foreground subject.
                float fgGuard = (tapDepth > centerDepth + 0.18) ? 0.18 : 1.0;
                float tapL = luma(float3(tapCol.rgb));
                float specW = 1.0 + specularBoost * pow(max(tapL, 0.0), 4.0);
                float w = fgGuard * specW;

                accum += float3(tapCol.rgb) * w;
                wSum += w;
            }

            return half4(accum / wSum, centerCol.a);
        }
    """

    /**
     * Converts virtual aperture stop (`f/1.4`..`f/16`) to normalized blur strength (`0.0`..`1.0`).
     */
    fun apertureToBlurFactor(fStop: Float): Float {
        val clamped = fStop.coerceIn(1.4f, 16f)
        // Physical CoC scales inversely with f-number (1/N).
        val minInv = 1f / 16f
        val maxInv = 1f / 1.4f
        val inv = 1f / clamped
        return ((inv - minInv) / (maxInv - minInv)).coerceIn(0f, 1f)
    }

    /**
     * Creates an AGSL-backed Compose/View RenderEffect on API 33+ for interactive previewing,
     * falling back cleanly to null on API 31–32.
     */
    fun createPreviewRenderEffect(
        depthBitmap: Bitmap,
        width: Int,
        height: Int,
        fStop: Float
    ): RenderEffect? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return null
        val blurFactor = apertureToBlurFactor(fStop)
        val maxRadius = (minOf(width, height) * 0.032f * blurFactor).coerceIn(0f, 38f)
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
            shader.setFloatUniform("specularBoost", 3.5f)
            RenderEffect.createRuntimeShaderEffect(shader, "image")
        }.getOrNull()
    }

    /**
     * Renders a full-resolution, neutral-colored 3x Portrait bitmap using a depth-aware
     * multi-ring Fibonacci disc-bokeh kernel with specular highlight preservation.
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

        // Precompute bilinear-upsampled continuous depth map matching source resolution.
        val fullDepth = upsampleDepth(depth.depthMap, depth.width, depth.height, w, h)

        // Precompute 28-tap golden-angle optical disc offsets normalized to radius = 1.
        val tapCount = 28
        val goldenAngle = PI * (3.0 - sqrt(5.0))
        val tapX = FloatArray(tapCount) { i ->
            val r = sqrt((i + 0.5) / tapCount).toFloat()
            (cos(i * goldenAngle) * r).toFloat()
        }
        val tapY = FloatArray(tapCount) { i ->
            val r = sqrt((i + 0.5) / tapCount).toFloat()
            (sin(i * goldenAngle) * r).toFloat()
        }

        // Scale max CoC proportionally to resolution (~2.6% of short edge at f/1.4).
        val maxRadiusPx = (minOf(w, h) * 0.026f * blurFactor).coerceIn(1f, 44f)
        val outPixels = IntArray(w * h)

        // Precompute slight specular highlight boost curve (preserves circular bokeh balls cleanly).
        val specLut = FloatArray(256) { v ->
            val n = v / 255f
            1f + 3.8f * n.pow(4.0f)
        }

        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val idx = row + x
                val cDepth = fullDepth[idx]
                val rawCoc = (kotlin.math.abs(cDepth - focalDepth) * 1.38f).coerceIn(0f, 1f)
                // Smoothstep so subject stays crisp across focal band.
                val t = ((rawCoc - 0.10f) / 0.80f).coerceIn(0f, 1f)
                val coc = t * t * (3f - 2f * t)
                val radius = coc * maxRadiusPx

                if (radius < 0.8f) {
                    outPixels[idx] = srcPixels[idx]
                    continue
                }

                val centerP = srcPixels[idx]
                var accR = ((centerP shr 16) and 0xFF).toFloat()
                var accG = ((centerP shr 8) and 0xFF).toFloat()
                var accB = (centerP and 0xFF).toFloat()
                var wSum = 1f

                // Adaptive tap count: crisp mid-blur uses fewer taps for speed, heavy bokeh uses full disc.
                val activeTaps = if (radius > 10f) tapCount else 16

                for (k in 0 until activeTaps) {
                    val sx = (x + tapX[k] * radius).toInt().coerceIn(0, w - 1)
                    val sy = (y + tapY[k] * radius).toInt().coerceIn(0, h - 1)
                    val sIdx = sy * w + sx
                    val tapDepth = fullDepth[sIdx]

                    // Depth-aware occlusion prevention: foreground sharp hair/ears won't halo out.
                    val fgOcclusion = if (tapDepth > cDepth + 0.16f) 0.12f else 1.0f

                    val tp = srcPixels[sIdx]
                    val tr = (tp shr 16) and 0xFF
                    val tg = (tp shr 8) and 0xFF
                    val tb = tp and 0xFF
                    val lumaIdx = ((tr * 77 + tg * 150 + tb * 29) shr 8).coerceIn(0, 255)
                    val wTap = fgOcclusion * specLut[lumaIdx]

                    accR += tr * wTap
                    accG += tg * wTap
                    accB += tb * wTap
                    wSum += wTap
                }

                val invW = 1f / wSum
                val or = (accR * invW).toInt().coerceIn(0, 255)
                val og = (accG * invW).toInt().coerceIn(0, 255)
                val ob = (accB * invW).toInt().coerceIn(0, 255)
                outPixels[idx] = Color.rgb(or, og, ob)
            }
        }

        return@withContext Bitmap.createBitmap(outPixels, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun upsampleDepth(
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

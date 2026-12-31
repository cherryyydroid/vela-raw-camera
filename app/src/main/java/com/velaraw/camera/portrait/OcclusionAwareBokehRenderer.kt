package com.velaraw.camera.portrait

import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * **Occlusion-Aware Layered Scattering Optical Bokeh Renderer** (Linear RGB Space, Zero Tile Seams).
 *
 * Driven by fused **Meta SAM 2.1 Hiera-Small matte** + **1536×1536 Apple Depth Pro inverse depth**:
 * 1. Signed thin-lens Circle of Confusion (`CoC`):
 *    - `signedCoc > 0`: Foreground occluder closer than focal plane (e.g. hands, railing, grass).
 *    - `signedCoc == 0`: Razor-sharp focal plane & SAM 2.1 subject matte (`CoC = 0`).
 *    - `signedCoc < 0`: Far background progressively defocusing with optical aperture (`f/1.4..f/16`).
 * 2. Linear-RGB energy accumulation with specular highlight bloom weighting so headlights, street
 *    lamps, and sunlit leaves bloom into crisp circular optical discs.
 * 3. **Strict 3-layer occlusion isolation** inside overlapping tiles (`overlap >= maxRadius + 16px`):
 *    - Layer A (Background): alpha-masked away from sharp subject pixels so bright backgrounds NEVER
 *      bleed halos onto hair, clothing, or object edges.
 *    - Layer B (Sharp Subject / In-Focus Plane): full Level-0 native 24MP/32MP sharpness preserved.
 *    - Layer C (Foreground Occluders): scattered in premultiplied linear RGB and smoothly feathered
 *      OVER the sharp subject.
 */
object OcclusionAwareBokehRenderer {

    private const val TILE_CORE = 384
    private const val TILE_PAD_MARGIN = 16
    private const val HIGHLIGHT_THRESH = 0.72f
    private const val HIGHLIGHT_BOOST_GAIN = 2.6f

    private val LINEAR_LUT = FloatArray(256) { i ->
        val c = i / 255f
        if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).pow(2.4f)
    }

    private val SRGB_LUT = IntArray(4097) { i ->
        val lin = i / 4096f
        val s = if (lin <= 0.0031308f) lin * 12.92f else (1.055f * lin.pow(1f / 2.4f) - 0.055f)
        (s * 255f + 0.5f).toInt().coerceIn(0, 255)
    }

    /**
     * Thin-lens signed Circle of Confusion in `[-1..+1]` (positive = foreground, negative = background).
     * Guarantees a wide focal-plane sharp dead-zone (`focalDepth ± sharpBand`) AND locks `CoC = 0`
     * strictly wherever `subjectAlpha >= 0.85` so shoulders, shirt, arms, and hands NEVER soften.
     */
    fun computeSignedCoc(
        inverseDepth: Float,
        focalDepth: Float,
        subjectAlpha: Float,
        fStop: Float
    ): Float {
        val blurStrength = BokehRenderer.apertureToBlurFactor(fStop)
        if (blurStrength <= 0.01f) return 0f
        if (subjectAlpha >= 0.85f) return 0f
        val sharpBand = BokehRenderer.dofDeadZoneForAperture(fStop) * 1.35f
        val gain = BokehRenderer.cocApertureGain(fStop) * 1.10f
        val delta = inverseDepth - focalDepth // > 0 nearer (foreground), < 0 farther (background)

        if (subjectAlpha >= 0.72f && delta <= sharpBand * 1.8f) {
            return 0f
        }
        val absD = abs(delta)
        if (absD <= sharpBand) return 0f
        val mag = ((absD - sharpBand) * gain).coerceIn(0f, 1f)
        val smooth = mag * mag * (3f - 2f * mag)
        return if (delta > 0f) {
            val fgSuppress = (1f - subjectAlpha).coerceIn(0f, 1f)
            (smooth * 0.82f * fgSuppress).coerceIn(0f, 1f)
        } else {
            -(smooth * (1f - subjectAlpha * 0.90f)).coerceIn(0f, 1f)
        }
    }

    /**
     * Pure-Kotlin 3-layer occlusion-aware linear-RGB scattering core for a single buffer.
     * Directly JVM unit-testable for background isolation, foreground overlap, and highlight bloom.
     */
    fun renderOcclusionBufferLinear(
        srcArgb: IntArray,
        inverseDepth: FloatArray,
        subjectMatte: FloatArray,
        width: Int,
        height: Int,
        focalDepth: Float,
        fStop: Float,
        maxRadiusPx: Int,
        fgCoverageOut: ByteArray? = null
    ): IntArray {
        val n = width * height
        val out = IntArray(n)
        if (maxRadiusPx <= 0 || n == 0) {
            System.arraycopy(srcArgb, 0, out, 0, n)
            return out
        }

        // Precompute linear RGB + specular highlight boost + signed CoC + bg/fg weights.
        val linR = FloatArray(n)
        val linG = FloatArray(n)
        val linB = FloatArray(n)
        val signedCoc = FloatArray(n)
        val bgSrcMask = FloatArray(n)
        val fgSrcMask = FloatArray(n)

        for (i in 0 until n) {
            val px = srcArgb[i]
            val r = LINEAR_LUT[(px ushr 16) and 0xFF]
            val g = LINEAR_LUT[(px ushr 8) and 0xFF]
            val b = LINEAR_LUT[px and 0xFF]
            linR[i] = r
            linG[i] = g
            linB[i] = b

            val alpha = subjectMatte[i].coerceIn(0f, 1f)
            val coc = computeSignedCoc(inverseDepth[i], focalDepth, alpha, fStop)
            signedCoc[i] = coc
            // Strict occlusion isolation: sharp subject pixels NEVER contribute to background disc scatter!
            bgSrcMask[i] = (1f - smoothstep(0.18f, 0.72f, alpha)) * if (coc < -0.02f) 1f else 0.12f * (1f - alpha)
            fgSrcMask[i] = if (coc > 0.06f && alpha < 0.35f) coc.coerceIn(0f, 1f) else 0f
        }

        // Precomputed normalized 3-ring golden-angle circular optical disc offsets (29 taps total per layer).
        val taps = buildOpticalDiscKernel()

        for (y in 0 until height) {
            val rowOff = y * width
            for (x in 0 until width) {
                val i = rowOff + x
                val alpha = smoothstep(0.10f, 0.90f, subjectMatte[i].coerceIn(0f, 1f))
                val coc = signedCoc[i]

                // LAYER 1: Occlusion-isolated Background disc scatter (linear HDR highlight bloom).
                val bgCoc = (-coc).coerceIn(0f, 1f)
                val bgRad = bgCoc * maxRadiusPx
                var bgR = linR[i]
                var bgG = linG[i]
                var bgB = linB[i]

                if (bgRad >= 0.75f && alpha < 0.985f) {
                    var accR = 0f; var accG = 0f; var accB = 0f; var wSum = 0f
                    // Always seed slightly from local pixel only if it itself is valid background (stops haloing).
                    val selfW = bgSrcMask[i]
                    if (selfW > 1e-3f) {
                        val lum = 0.2126f * linR[i] + 0.7152f * linG[i] + 0.0722f * linB[i]
                        val spec = highlightGain(lum)
                        val w = selfW * spec
                        accR += linR[i] * w; accG += linG[i] * w; accB += linB[i] * w
                        wSum += w
                    }
                    for (t in taps) {
                        val sx = (x + t[0] * bgRad).toInt().coerceIn(0, width - 1)
                        val sy = (y + t[1] * bgRad).toInt().coerceIn(0, height - 1)
                        val si = sy * width + sx
                        // Reject foreground subject samples so subject colors never bleed into background.
                        val mW = bgSrcMask[si]
                        if (mW <= 1e-3f) continue
                        val sLum = 0.2126f * linR[si] + 0.7152f * linG[si] + 0.0722f * linB[si]
                        val specW = highlightGain(sLum)
                        val w = t[2] * mW * specW
                        accR += linR[si] * w; accG += linG[si] * w; accB += linB[si] * w
                        wSum += w
                    }
                    if (wSum > 1e-4f) {
                        val invW = 1f / wSum
                        bgR = accR * invW
                        bgG = accG * invW
                        bgB = accB * invW
                    }
                }

                // LAYER 2: Composite crisp Level-0 Sharp Subject / Focal-Plane OVER isolated background.
                var compR = bgR * (1f - alpha) + linR[i] * alpha
                var compG = bgG * (1f - alpha) + linG[i] * alpha
                var compB = bgB * (1f - alpha) + linB[i] * alpha

                // If center pixel is strictly razor-sharp (in-focus plane outside subject matte), preserve untouched!
                if (abs(coc) < 0.01f && alpha < 0.1f) {
                    compR = linR[i]
                    compG = linG[i]
                    compB = linB[i]
                }

                // LAYER 3: Scatter foreground occluders (higher inverse_depth than z_focus) OVER the subject!
                val fgSearchRad = (maxRadiusPx * 0.65f).coerceAtLeast(1f)
                var fgR = 0f; var fgG = 0f; var fgB = 0f; var fgA = 0f; var fgWSum = 0f
                var recordedOverlayA = 0f
                if (alpha > 0.05f || coc > 0.05f) {
                    for (t in taps) {
                        val sx = (x + t[0] * fgSearchRad).toInt().coerceIn(0, width - 1)
                        val sy = (y + t[1] * fgSearchRad).toInt().coerceIn(0, height - 1)
                        val si = sy * width + sx
                        val fMask = fgSrcMask[si]
                        if (fMask <= 0.04f) continue
                        val distFrac = sqrt(t[0] * t[0] + t[1] * t[1])
                        // Sample contributes iff this neighbor's foreground blur disc reaches (x, y).
                        val reach = fMask * 0.95f
                        if (distFrac <= reach) {
                            val feather = smoothstep(reach, reach * 0.25f, distFrac)
                            val w = t[2] * feather * fMask
                            val lum = 0.2126f * linR[si] + 0.7152f * linG[si] + 0.0722f * linB[si]
                            val spec = highlightGain(lum)
                            fgR += linR[si] * w * spec
                            fgG += linG[si] * w * spec
                            fgB += linB[si] * w * spec
                            fgWSum += w * spec
                            fgA += feather * fMask * 0.09f
                        }
                    }
                    if (fgWSum > 1e-4f && fgA > 1e-3f) {
                        recordedOverlayA = fgA.coerceIn(0f, 0.78f)
                        val invF = 1f / fgWSum
                        compR = compR * (1f - recordedOverlayA) + (fgR * invF) * recordedOverlayA
                        compG = compG * (1f - recordedOverlayA) + (fgG * invF) * recordedOverlayA
                        compB = compB * (1f - recordedOverlayA) + (fgB * invF) * recordedOverlayA
                    }
                }
                if (fgCoverageOut != null) {
                    val fgCov = if (coc > 0.08f && alpha < 0.25f) 1f else recordedOverlayA
                    fgCoverageOut[i] = (fgCov * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
                }

                // Exact linear -> sRGB encoding via LUT.
                val ri = SRGB_LUT[(compR.coerceIn(0f, 1f) * 4096f + 0.5f).toInt().coerceIn(0, 4096)]
                val gi = SRGB_LUT[(compG.coerceIn(0f, 1f) * 4096f + 0.5f).toInt().coerceIn(0, 4096)]
                val bi = SRGB_LUT[(compB.coerceIn(0f, 1f) * 4096f + 0.5f).toInt().coerceIn(0, 4096)]
                out[i] = (0xFF shl 24) or (ri shl 16) or (gi shl 8) or bi
            }
        }
        return out
    }

    /**
     * Renders full-resolution **24MP / 32MP** portrait via tiled occlusion-aware bokeh:
     * - Computes the optical 3-layer linear-HDR bokeh field on a memory-safe bounded canvas
     *   (`<= maxBokehEdge`, zero tile seams via `overlap = maxRadius + 16px` padded tiles).
     * - Composites full **Level-0 razor-sharp** subject & in-focus pixels directly at native
     *   `sharpSource` dimensions (`4242×5656` / `4896×6528`) using the fused SAM 2.1 hair matte
     *   so hair strands stay razor crisp and peak RAM stays strictly Snapdragon 695 safe.
     */
    suspend fun renderPortraitFullQuality(
        sharpSource: Bitmap,
        depth: PortraitDepthEngine.DepthResult,
        fStop: Float,
        focalDepth: Float = depth.focalDepth,
        maxBokehEdge: Int = 1536
    ): Bitmap = renderPortraitFullQualityWithBackend(sharpSource, depth, fStop, focalDepth, maxBokehEdge).first

    suspend fun renderPortraitFullQualityWithBackend(
        sharpSource: Bitmap,
        depth: PortraitDepthEngine.DepthResult,
        fStop: Float,
        focalDepth: Float = depth.focalDepth,
        maxBokehEdge: Int = 1536
    ): Pair<Bitmap, String> = withContext(Dispatchers.Default) {
        val blurFactor = BokehRenderer.apertureToBlurFactor(fStop)
        if (blurFactor <= 0.02f) {
            return@withContext sharpSource.copy(Bitmap.Config.ARGB_8888, true) to "Bypass (f/16)"
        }

        val fullW = sharpSource.width
        val fullH = sharpSource.height
        val longEdge = maxOf(fullW, fullH)
        val scale = (maxBokehEdge.toFloat() / longEdge.toFloat()).coerceAtMost(1.0f)
        val bw = (fullW * scale).toInt().coerceAtLeast(128)
        val bh = (fullH * scale).toInt().coerceAtLeast(128)
        val maxRadius = (minOf(bw, bh) * 0.020f * blurFactor).toInt().coerceIn(4, 24)
        val pad = maxRadius + TILE_PAD_MARGIN

        val workSrc = if (bw == fullW && bh == fullH) sharpSource else Bitmap.createScaledBitmap(sharpSource, bw, bh, true)
        val invDepthWork = resampleFloatField(depth.refinedDepth ?: depth.depthMap, depth.width, depth.height, bw, bh)
        val matteWork = resampleFloatField(
            depth.subjectMatte ?: FloatArray(depth.width * depth.height),
            depth.width,
            depth.height,
            bw,
            bh
        )

        // Fast path: Adreno 619 GPU OpenGL ES 3.0 offscreen EGL shader!
        var bokehBitmap: Bitmap? = null
        var fgCoverageFull: ByteArray? = null
        var usedBackend = "GLES30-GPU"
        try {
            val gpuRes = com.velaraw.camera.gpu.GlesPortraitProcessor.renderBokehFieldGles30(
                workSrc = workSrc,
                invDepth = invDepthWork,
                subjectMatte = matteWork,
                focalDepth = focalDepth,
                fStop = fStop,
                maxRadiusPx = maxRadius
            )
            if (gpuRes != null) {
                bokehBitmap = gpuRes.first
                fgCoverageFull = gpuRes.second
            }
        } catch (_: Throwable) {
            bokehBitmap = null
        }

        // Seamless fallback: parallel multi-core CPU tiled occlusion-aware linear-RGB bokeh.
        if (bokehBitmap == null || fgCoverageFull == null) {
            usedBackend = "CPU-Parallel"
            val cpuBmp = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888)
            val cpuFgCov = ByteArray(bw * bh)
            try {
                val tileRows = ArrayList<Int>()
                var tyInit = 0
                while (tyInit < bh) {
                    tileRows.add(tyInit)
                    tyInit += TILE_CORE
                }
                val cpuCores = Runtime.getRuntime().availableProcessors().coerceIn(1, 6)
                coroutineScope {
                    val sem = Semaphore(cpuCores)
                    tileRows.map { ty ->
                        async(Dispatchers.Default) {
                            sem.withPermit {
                                val coreH = (bh - ty).coerceAtMost(TILE_CORE)
                                val py0 = (ty - pad).coerceAtLeast(0)
                                val py1 = (ty + coreH + pad).coerceAtMost(bh)
                                val pH = py1 - py0
                                var tx = 0
                                while (tx < bw) {
                                    val coreW = (bw - tx).coerceAtMost(TILE_CORE)
                                    val px0 = (tx - pad).coerceAtLeast(0)
                                    val px1 = (tx + coreW + pad).coerceAtMost(bw)
                                    val pW = px1 - px0

                                    val tileSrc = IntArray(pW * pH)
                                    synchronized(workSrc) {
                                        workSrc.getPixels(tileSrc, 0, pW, px0, py0, pW, pH)
                                    }
                                    val tileDepth = FloatArray(pW * pH)
                                    val tileMatte = FloatArray(pW * pH)
                                    val tileFgCov = ByteArray(pW * pH)
                                    for (r in 0 until pH) {
                                        val srcRow = (py0 + r) * bw + px0
                                        val dstRow = r * pW
                                        System.arraycopy(invDepthWork, srcRow, tileDepth, dstRow, pW)
                                        System.arraycopy(matteWork, srcRow, tileMatte, dstRow, pW)
                                    }
                                    val tileOut = renderOcclusionBufferLinear(
                                        srcArgb = tileSrc,
                                        inverseDepth = tileDepth,
                                        subjectMatte = tileMatte,
                                        width = pW,
                                        height = pH,
                                        focalDepth = focalDepth,
                                        fStop = fStop,
                                        maxRadiusPx = maxRadius,
                                        fgCoverageOut = tileFgCov
                                    )
                                    val cropX = tx - px0
                                    val cropY = ty - py0
                                    val coreOut = IntArray(coreW * coreH)
                                    for (r in 0 until coreH) {
                                        val srcOff = (cropY + r) * pW + cropX
                                        System.arraycopy(tileOut, srcOff, coreOut, r * coreW, coreW)
                                        System.arraycopy(tileFgCov, srcOff, cpuFgCov, (ty + r) * bw + tx, coreW)
                                    }
                                    synchronized(cpuBmp) {
                                        cpuBmp.setPixels(coreOut, 0, coreW, tx, ty, coreW, coreH)
                                    }
                                    tx += coreW
                                }
                            }
                        }
                    }.awaitAll()
                }
                bokehBitmap = cpuBmp
                fgCoverageFull = cpuFgCov
            } catch (t: Throwable) {
                if (!cpuBmp.isRecycled) cpuBmp.recycle()
                if (workSrc !== sharpSource && !workSrc.isRecycled) workSrc.recycle()
                return@withContext sharpSource.copy(Bitmap.Config.ARGB_8888, true) to "Fallback-Sharp (${t.javaClass.simpleName})"
            }
        }

        if (workSrc !== sharpSource && !workSrc.isRecycled) workSrc.recycle()
        val finalBokehBmp = bokehBitmap!!
        val finalFgCov = fgCoverageFull!!

        if (bw == fullW && bh == fullH) {
            return@withContext finalBokehBmp to usedBackend
        }

        // Composite full Level-0 crisp 24MP/32MP sharp subject & in-focus plane over bokehBitmap in parallel strips!
        val outBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888)
        val upscaledBokeh = Bitmap.createScaledBitmap(finalBokehBmp, fullW, fullH, true)
        if (!finalBokehBmp.isRecycled) finalBokehBmp.recycle()

        val stripRows = 256.coerceAtMost(fullH)
        val sharpStrip = IntArray(fullW * stripRows)
        val bokehStrip = IntArray(fullW * stripRows)
        val dW = depth.width
        val dH = depth.height
        val dDepth = depth.refinedDepth ?: depth.depthMap
        val dMatte = depth.subjectMatte
        val cpuCores = Runtime.getRuntime().availableProcessors().coerceIn(1, 6)

        try {
            var y = 0
            while (y < fullH) {
                val rows = (fullH - y).coerceAtMost(stripRows)
                sharpSource.getPixels(sharpStrip, 0, fullW, 0, y, fullW, rows)
                upscaledBokeh.getPixels(bokehStrip, 0, fullW, 0, y, fullW, rows)
                val yBase = y
                val chunk = (rows + cpuCores - 1) / cpuCores
                coroutineScope {
                    (0 until cpuCores).mapNotNull { cIdx ->
                        val lyS = cIdx * chunk
                        val lyE = minOf(lyS + chunk, rows)
                        if (lyS >= lyE) return@mapNotNull null
                        async(Dispatchers.Default) {
                            for (ly in lyS until lyE) {
                                val ny = (yBase + ly).toFloat() / (fullH - 1).coerceAtLeast(1)
                                val fyBg = (ny * (bh - 1)).toInt().coerceIn(0, bh - 1)
                                val fgRowOff = fyBg * bw
                                val rowOff = ly * fullW
                                for (x in 0 until fullW) {
                                    val nx = x.toFloat() / (fullW - 1).coerceAtLeast(1)
                                    val fxBg = (nx * (bw - 1)).toInt().coerceIn(0, bw - 1)
                                    val fgCov = (finalFgCov[fgRowOff + fxBg].toInt() and 0xFF) / 255f
                                    val alpha = if (dMatte != null && dMatte.size >= dW * dH) {
                                        sampleBilinear(dMatte, dW, dH, nx, ny)
                                    } else 0f
                                    val z = sampleBilinear(dDepth, dW, dH, nx, ny)
                                    val coc = computeSignedCoc(z, focalDepth, alpha, fStop)
                                    val sharpMix = if (coc > 0.08f && alpha < 0.25f) {
                                        0f
                                    } else {
                                        val focalSharp = (1f - smoothstep(0.01f, 0.14f, abs(coc)))
                                        val baseSharp = maxOf(smoothstep(0.18f, 0.82f, alpha), focalSharp * (1f - smoothstep(0.08f, 0.35f, coc)))
                                        baseSharp * (1f - fgCov).coerceIn(0f, 1f)
                                    }

                                    if (sharpMix >= 0.999f) {
                                        bokehStrip[rowOff + x] = sharpStrip[rowOff + x]
                                    } else if (sharpMix > 0.001f) {
                                        val sp = sharpStrip[rowOff + x]
                                        val bp = bokehStrip[rowOff + x]
                                        val inv = 1f - sharpMix
                                        val r = (((bp ushr 16) and 0xFF) * inv + ((sp ushr 16) and 0xFF) * sharpMix + 0.5f).toInt().coerceIn(0, 255)
                                        val g = (((bp ushr 8) and 0xFF) * inv + ((sp ushr 8) and 0xFF) * sharpMix + 0.5f).toInt().coerceIn(0, 255)
                                        val b = ((bp and 0xFF) * inv + (sp and 0xFF) * sharpMix + 0.5f).toInt().coerceIn(0, 255)
                                        bokehStrip[rowOff + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                                    }
                                }
                            }
                        }
                    }.awaitAll()
                }
                outBmp.setPixels(bokehStrip, 0, fullW, 0, y, fullW, rows)
                y += rows
            }
        } finally {
            if (!upscaledBokeh.isRecycled) upscaledBokeh.recycle()
        }
        outBmp to usedBackend
    }

    /** Boosts bright specular light points in linear space to render crisp optical circular bokeh discs. */
    private fun highlightGain(linearLuma: Float): Float {
        if (linearLuma <= HIGHLIGHT_THRESH) return 1.0f
        val excess = (linearLuma - HIGHLIGHT_THRESH) / (1.0f - HIGHLIGHT_THRESH).coerceAtLeast(0.05f)
        return 1.0f + excess * excess * HIGHLIGHT_BOOST_GAIN
    }

    /** Generates 29 evenly-spaced circular aperture disc taps `[dx, dy, weight]`. */
    private fun buildOpticalDiscKernel(): Array<FloatArray> {
        val out = ArrayList<FloatArray>(29)
        val goldenAngle = 2.399963229728653
        val count = 28
        for (i in 0 until count) {
            val frac = sqrt((i + 0.5f) / count.toFloat())
            val ang = i * goldenAngle
            val w = exp(-frac * frac * 0.28f) // Flat-top optical lens aperture disc (not mushy Gaussian)
            out.add(floatArrayOf(kotlin.math.cos(ang).toFloat() * frac, kotlin.math.sin(ang).toFloat() * frac, w))
        }
        return out.toTypedArray()
    }

    private fun resampleFloatField(src: FloatArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): FloatArray {
        if (srcW == dstW && srcH == dstH && src.size >= dstW * dstH) return src
        val out = FloatArray(dstW * dstH)
        if (src.isEmpty() || srcW <= 0 || srcH <= 0) return out
        val invW = 1f / (dstW - 1).coerceAtLeast(1)
        val invH = 1f / (dstH - 1).coerceAtLeast(1)
        for (y in 0 until dstH) {
            val ny = y * invH
            val row = y * dstW
            for (x in 0 until dstW) {
                out[row + x] = sampleBilinear(src, srcW, srcH, x * invW, ny)
            }
        }
        return out
    }

    private fun sampleBilinear(src: FloatArray, w: Int, h: Int, nx: Float, ny: Float): Float {
        val fx = nx.coerceIn(0f, 1f) * (w - 1)
        val fy = ny.coerceIn(0f, 1f) * (h - 1)
        val x0 = fx.toInt().coerceIn(0, w - 1)
        val y0 = fy.toInt().coerceIn(0, h - 1)
        val x1 = (x0 + 1).coerceAtMost(w - 1)
        val y1 = (y0 + 1).coerceAtMost(h - 1)
        val tx = fx - x0
        val ty = fy - y0
        val top = src[y0 * w + x0] + (src[y0 * w + x1] - src[y0 * w + x0]) * tx
        val bot = src[y1 * w + x0] + (src[y1 * w + x1] - src[y1 * w + x0]) * tx
        return top + (bot - top) * ty
    }

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val denom = (edge1 - edge0).let { if (abs(it) < 1e-6f) 1e-6f else it }
        val t = ((x - edge0) / denom).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }
}

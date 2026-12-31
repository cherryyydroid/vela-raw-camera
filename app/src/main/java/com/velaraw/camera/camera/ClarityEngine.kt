package com.velaraw.camera.camera

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlin.math.abs
import kotlin.math.exp

/**
 * Pure-Kotlin high-clarity reconstruction engine tuned for Snapdragon 695 24MP RAW MFSR:
 *
 * 1. **Linear-Space Optical PSF Deconvolution** (2–3 damped Richardson-Lucy iterations on linear
 *    RGB BEFORE gamma encoding, tuned for smartphone f/1.7 MTF roll-off with strict local
 *    overshoot clamping so micro-edges sharpen cleanly with zero white halos or NaNs).
 * 2. **Luminance-Preserving Chroma Denoise** (BT.709 YCbCr conversion with 5×5 edge-aware
 *    cross-bilateral filtering strictly on Cb/Cr — kills skin & shadow color blotches while
 *    leaving high-frequency luminance micro-texture 100% untouched).
 * 3. **Dual-Scale Edge-Clamped Micro-Contrast** (fine 0.8–1.2px radius for crisp eyes/hair/text +
 *    medium 3–5px radius for subtle dimensional pop, clamped strictly within local [min, max]
 *    and attenuated in deep shadows and near-clipped highlights so 200%+ zoom survives sharing).
 */
object ClarityEngine {

    /**
     * Damped Richardson-Lucy optical PSF deconvolution in linear RGB space (pre-tone-mapping).
     * Operates in-place on strip-sized linear channel arrays [linR], [linG], [linB].
     */
    fun applyLinearPsfDeconvolution(
        linR: FloatArray,
        linG: FloatArray,
        linB: FloatArray,
        w: Int,
        h: Int,
        iterations: Int = 3,
        sigma: Float = 0.72f,
        damping: Float = 0.55f
    ) {
        if (w < 3 || h < 3 || iterations <= 0) return
        val n = w * h
        if (linR.size < n || linG.size < n || linB.size < n) return

        // Precompute normalized 3x3 isotropic Gaussian PSF matching smartphone f/1.7 optical roll-off.
        val s2 = 2f * sigma * sigma
        val kCard = exp(-1f / s2)
        val kDiag = exp(-2f / s2)
        val kSum = 1f + 4f * kCard + 4f * kDiag
        val w0 = 1f / kSum
        val wC = kCard / kSum
        val wD = kDiag / kSum

        val iters = iterations.coerceIn(1, 3)
        val est = FloatArray(n)
        val origSnap = FloatArray(n)
        val blur = FloatArray(n)
        val ratio = FloatArray(n)
        val corr = FloatArray(n)

        fun deconvolveChannel(ch: FloatArray) {
            // Preserve unmodified original neighborhood bounds so clamping never cascades across rows/cols.
            System.arraycopy(ch, 0, origSnap, 0, n)
            System.arraycopy(origSnap, 0, est, 0, n)

            repeat(iters) {
                convolve3x3(est, blur, w, h, w0, wC, wD)
                for (i in 0 until n) {
                    val b = blur[i]
                    val obs = origSnap[i].coerceAtLeast(0f)
                    ratio[i] = if (b > 1e-4f && obs.isFinite() && b.isFinite()) {
                        (obs / b).coerceIn(0.45f, 2.25f)
                    } else {
                        1.0f
                    }
                }
                convolve3x3(ratio, corr, w, h, w0, wC, wD)
                for (i in 0 until n) {
                    val prev = est[i]
                    val c = corr[i]
                    val updated = if (prev.isFinite() && c.isFinite()) {
                        prev * (1f + (c - 1f) * damping)
                    } else {
                        origSnap[i]
                    }
                    est[i] = updated.coerceIn(0f, 1.25f)
                }
            }

            // Soft local overshoot clamp across ALL pixels (including borders/strip seams):
            // allows authentic micro-peaks (+2% headroom) while strictly killing white-halo ringing.
            for (y in 0 until h) {
                val yPrev = (y - 1).coerceAtLeast(0)
                val yNext = (y + 1).coerceAtMost(h - 1)
                val row = y * w
                val rowPrev = yPrev * w
                val rowNext = yNext * w
                for (x in 0 until w) {
                    val xPrev = (x - 1).coerceAtLeast(0)
                    val xNext = (x + 1).coerceAtMost(w - 1)
                    val i = row + x
                    val orig = origSnap[i]
                    val l = origSnap[row + xPrev]; val r = origSnap[row + xNext]
                    val t = origSnap[rowPrev + x]; val b = origSnap[rowNext + x]
                    val lo = (minOf(orig, l, r, t, b) - 0.015f).coerceAtLeast(0f)
                    val hi = (maxOf(orig, l, r, t, b) + 0.020f).coerceAtMost(1.25f)
                    val v = est[i]
                    ch[i] = if (v.isFinite()) v.coerceIn(lo, hi) else orig.coerceIn(0f, 1f)
                }
            }
        }

        deconvolveChannel(linG)
        deconvolveChannel(linR)
        deconvolveChannel(linB)
    }

    /**
     * Converts sRGB `[0..255]` RGB24 strip into BT.709 YCbCr, applies strong 5×5 luminance-guided
     * chroma denoise strictly to Cb/Cr (eliminating blotchy color noise in skin & shadows while
     * preserving 100% of high-frequency luminance micro-texture), then applies restrained dual-scale
     * edge-clamped micro-contrast strictly to Y.
     */
    fun applyChromaDenoiseAndMicroContrastStrip(
        rgb24: ByteArray,
        w: Int,
        h: Int,
        chromaDenoiseEnabled: Boolean = true,
        microContrastEnabled: Boolean = true
    ): Pair<Long, Long> {
        if (w < 5 || h < 5) return 0L to 0L
        val n = w * h
        if (rgb24.size < n * 3) return 0L to 0L

        val yArr = FloatArray(n)
        val cbArr = FloatArray(n)
        val crArr = FloatArray(n)
        val inv255 = 1f / 255f

        for (i in 0 until n) {
            val o = i * 3
            val r = (rgb24[o].toInt() and 0xFF) * inv255
            val g = (rgb24[o + 1].toInt() and 0xFF) * inv255
            val b = (rgb24[o + 2].toInt() and 0xFF) * inv255
            val y = 0.2126f * r + 0.7152f * g + 0.0722f * b
            yArr[i] = y
            cbArr[i] = (b - y) / 1.8556f
            crArr[i] = (r - y) / 1.5748f
        }

        var chromaMs = 0L
        val cbOut: FloatArray
        val crOut: FloatArray
        if (chromaDenoiseEnabled) {
            val t0 = System.nanoTime()
            cbOut = FloatArray(n)
            crOut = FloatArray(n)
            denoiseChromaPreserveLuma(yArr, cbArr, crArr, cbOut, crOut, w, h)
            chromaMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(0L)
        } else {
            cbOut = cbArr
            crOut = crArr
        }

        var contrastMs = 0L
        val yOut = if (microContrastEnabled) {
            val t1 = System.nanoTime()
            applyDualScaleMicroContrastY(yArr, w, h).also {
                contrastMs = ((System.nanoTime() - t1) / 1_000_000L).coerceAtLeast(0L)
            }
        } else {
            yArr
        }

        for (i in 0 until n) {
            val y = yOut[i]
            val cb = cbOut[i]
            val cr = crOut[i]
            val r = (y + 1.5748f * cr).coerceIn(0f, 1f)
            val g = (y - 0.1873f * cb - 0.4681f * cr).coerceIn(0f, 1f)
            val b = (y + 1.8556f * cb).coerceIn(0f, 1f)
            val o = i * 3
            rgb24[o] = (r * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
            rgb24[o + 1] = (g * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
            rgb24[o + 2] = (b * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
        }
        return chromaMs to contrastMs
    }

    /**
     * Strong 5×5 edge-aware cross-bilateral filter applied strictly to Cb/Cr guided by Y.
     * Parallelized across CPU row bands when `h >= 64` (zero per-pixel allocation, leaves Y untouched).
     */
    fun denoiseChromaPreserveLuma(
        y: FloatArray,
        cbIn: FloatArray,
        crIn: FloatArray,
        cbOut: FloatArray,
        crOut: FloatArray,
        w: Int,
        h: Int
    ) {
        val invTwoSigmaLuma2 = 1f / (2f * 0.085f * 0.085f)
        val invTwoSigmaSpace2 = 1f / (2f * 1.95f * 1.95f)
        val spaceW = FloatArray(25)
        for (dy in -2..2) {
            for (dx in -2..2) {
                spaceW[(dy + 2) * 5 + (dx + 2)] = exp(-(dx * dx + dy * dy) * invTwoSigmaSpace2)
            }
        }

        fun processRows(yStart: Int, yEnd: Int) {
            for (py in yStart until yEnd) {
                val row = py * w
                for (px in 0 until w) {
                    val ci = row + px
                    val cy = y[ci]
                    // Boost chroma smoothing gently in shadows (< 0.25 luma) to kill purple/green blotches.
                    val shadowBoost = if (cy < 0.25f) 1.55f else 1.0f
                    val invL2 = invTwoSigmaLuma2 / (shadowBoost * shadowBoost)
                    var sCb = cbIn[ci]
                    var sCr = crIn[ci]
                    var wSum = 1.0f

                    for (dy in -2..2) {
                        val ny = (py + dy).coerceIn(0, h - 1)
                        val nRow = ny * w
                        val sRow = (dy + 2) * 5
                        for (dx in -2..2) {
                            if (dx == 0 && dy == 0) continue
                            val nx = (px + dx).coerceIn(0, w - 1)
                            val ni = nRow + nx
                            val dl = y[ni] - cy
                            val wRange = exp(-(dl * dl) * invL2)
                            val wgt = spaceW[sRow + dx + 2] * wRange
                            sCb += cbIn[ni] * wgt
                            sCr += crIn[ni] * wgt
                            wSum += wgt
                        }
                    }
                    cbOut[ci] = sCb / wSum
                    crOut[ci] = sCr / wSum
                }
            }
        }

        val cores = Runtime.getRuntime().availableProcessors().coerceIn(1, 6)
        if (h < 64 || cores <= 1) {
            processRows(0, h)
        } else {
            val chunk = (h + cores - 1) / cores
            runBlocking(Dispatchers.Default) {
                val jobs = (0 until cores).mapNotNull { c ->
                    val s = c * chunk
                    val e = minOf(s + chunk, h)
                    if (s >= e) null else launch { processRows(s, e) }
                }
                jobs.forEach { it.join() }
            }
        }
    }

    /**
     * Dual-scale edge-clamped micro-contrast strictly on luminance Y:
     * - Fine scale (radius 1, ~0.9–1.2px): crisp eyelashes, hair strands, text, brick/weave.
     * - Medium scale (radius 4, ~3–5px): subtle dimensional depth pop.
     * Strictly clamped inside local 3×3 `[min, max]` so halos and ringing are impossible.
     */
    fun applyDualScaleMicroContrastY(
        yIn: FloatArray,
        w: Int,
        h: Int,
        fineStrength: Float = 0.22f,
        mediumStrength: Float = 0.10f
    ): FloatArray {
        val n = w * h
        val blurFine = FloatArray(n)
        convolve3x3(yIn, blurFine, w, h, 0.25f, 0.125f, 0.0625f)

        val blurMed = boxBlurSeparable(yIn, w, h, radius = 4)
        val out = FloatArray(n)
        System.arraycopy(yIn, 0, out, 0, n)

        for (py in 1 until h - 1) {
            val row = py * w
            for (px in 1 until w - 1) {
                val i = row + px
                val c = yIn[i]
                // Attenuate boost gently in deep shadows and near-clipped highlights.
                val shadowGuard = ((c - 0.04f) / 0.10f).coerceIn(0f, 1f)
                val highGuard = ((0.94f - c) / 0.14f).coerceIn(0f, 1f)
                val guard = shadowGuard * highGuard

                val detailFine = c - blurFine[i]
                val detailMed = c - blurMed[i]
                val candidate = c + (detailFine * fineStrength + detailMed * mediumStrength) * guard

                val lo = minOf(c, yIn[i - 1], yIn[i + 1], yIn[i - w], yIn[i + w])
                val hi = maxOf(c, yIn[i - 1], yIn[i + 1], yIn[i - w], yIn[i + w])
                out[i] = if (candidate.isFinite()) candidate.coerceIn(lo, hi) else c
            }
        }
        return out
    }

    private fun convolve3x3(
        src: FloatArray,
        dst: FloatArray,
        w: Int,
        h: Int,
        w0: Float,
        wC: Float,
        wD: Float
    ) {
        for (y in 0 until h) {
            val ym = (y - 1).coerceAtLeast(0) * w
            val y0 = y * w
            val yp = (y + 1).coerceAtMost(h - 1) * w
            for (x in 0 until w) {
                val xm = (x - 1).coerceAtLeast(0)
                val xp = (x + 1).coerceAtMost(w - 1)
                dst[y0 + x] =
                    src[y0 + x] * w0 +
                        (src[y0 + xm] + src[y0 + xp] + src[ym + x] + src[yp + x]) * wC +
                        (src[ym + xm] + src[ym + xp] + src[yp + xm] + src[yp + xp]) * wD
            }
        }
    }

    private fun boxBlurSeparable(src: FloatArray, w: Int, h: Int, radius: Int): FloatArray {
        val r = radius.coerceIn(1, 6)
        val tmp = FloatArray(w * h)
        val dst = FloatArray(w * h)
        val inv = 1f / (r * 2 + 1)

        // Horizontal pass
        for (y in 0 until h) {
            val row = y * w
            var acc = 0f
            for (k in -r..r) acc += src[row + k.coerceIn(0, w - 1)]
            for (x in 0 until w) {
                tmp[row + x] = acc * inv
                val rem = (x - r).coerceIn(0, w - 1)
                val add = (x + r + 1).coerceIn(0, w - 1)
                acc += src[row + add] - src[row + rem]
            }
        }
        // Vertical pass
        for (x in 0 until w) {
            var acc = 0f
            for (k in -r..r) acc += tmp[k.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) {
                dst[y * w + x] = acc * inv
                val rem = (y - r).coerceIn(0, h - 1)
                val add = (y + r + 1).coerceIn(0, h - 1)
                acc += tmp[add * w + x] - tmp[rem * w + x]
            }
        }
        return dst
    }
}

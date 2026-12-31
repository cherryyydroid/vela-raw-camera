package com.velaraw.camera.portrait

import android.graphics.Bitmap

/**
 * Fast 3-Channel RGB Guided Image Filter (He et al. 2010 + He & Sun 2015 Fast Subsampled variant).
 *
 * Uses the full local 3×3 color covariance matrix of the sharp RGB guide photo (with automatic 2×
 * fast coefficient estimation when working edge >= 640px) so curly/stray hair, glasses frames,
 * and shoulders snap cleanly against identically-bright sky, walls, or foliage with zero halos.
 */
object GuidedFilterRefiner {

    fun refine(
        guideBitmap: Bitmap,
        rawMask: FloatArray,
        width: Int,
        height: Int,
        strength: Float,
        radiusOverride: Int? = null,
        epsOverride: Float? = null
    ): FloatArray {
        val clampedStrength = strength.coerceIn(0f, 1f)
        val n = width * height
        if (clampedStrength <= 0.02f || rawMask.size != n) {
            return rawMask.copyOf()
        }

        // Fast Guided Filter: compute linear model (a_r, a_g, a_b, b) at half resolution on large
        // working buffers (~1280px), then bilinearly upsample coefficients onto the full RGB guide.
        val subsample = if (maxOf(width, height) >= 640) 2 else 1
        val sw = (width / subsample).coerceAtLeast(32)
        val sh = (height / subsample).coerceAtLeast(32)
        val sn = sw * sh

        val fullPixels = IntArray(n)
        guideBitmap.getPixels(fullPixels, 0, width, 0, 0, width, height)

        val fullR = FloatArray(n)
        val fullG = FloatArray(n)
        val fullB = FloatArray(n)
        val inv255 = 1f / 255f
        for (i in 0 until n) {
            val p = fullPixels[i]
            fullR[i] = ((p shr 16) and 0xFF) * inv255
            fullG[i] = ((p shr 8) and 0xFF) * inv255
            fullB[i] = (p and 0xFF) * inv255
        }

        val rSub: FloatArray
        val gSub: FloatArray
        val bSub: FloatArray
        val pSub: FloatArray

        if (subsample == 1) {
            rSub = fullR
            gSub = fullG
            bSub = fullB
            pSub = rawMask
        } else {
            rSub = FloatArray(sn)
            gSub = FloatArray(sn)
            bSub = FloatArray(sn)
            pSub = FloatArray(sn)
            for (sy in 0 until sh) {
                val fy = (sy * height / sh).coerceIn(0, height - 1)
                val srcRow = fy * width
                val dstRow = sy * sw
                for (sx in 0 until sw) {
                    val fx = (sx * width / sw).coerceIn(0, width - 1)
                    val sIdx = srcRow + fx
                    val dIdx = dstRow + sx
                    rSub[dIdx] = fullR[sIdx]
                    gSub[dIdx] = fullG[sIdx]
                    bSub[dIdx] = fullB[sIdx]
                    pSub[dIdx] = rawMask[sIdx]
                }
            }
        }

        // Tuned tighter radius & regularization (or caller override for ~14px flat-surface depth smoothing).
        val radius = if (radiusOverride != null) {
            (radiusOverride / subsample).coerceIn(2, 18)
        } else {
            (minOf(sw, sh) * (0.009f + clampedStrength * 0.008f)).toInt().coerceIn(2, 9)
        }
        val eps = epsOverride ?: (0.00014f + (1f - clampedStrength) * 0.011f)

        val meanR = boxFilter(rSub, sw, sh, radius)
        val meanG = boxFilter(gSub, sw, sh, radius)
        val meanB = boxFilter(bSub, sw, sh, radius)
        val meanP = boxFilter(pSub, sw, sh, radius)

        val meanRp = boxFilter(mul(rSub, pSub), sw, sh, radius)
        val meanGp = boxFilter(mul(gSub, pSub), sw, sh, radius)
        val meanBp = boxFilter(mul(bSub, pSub), sw, sh, radius)

        val meanRR = boxFilter(mul(rSub, rSub), sw, sh, radius)
        val meanRG = boxFilter(mul(rSub, gSub), sw, sh, radius)
        val meanRB = boxFilter(mul(rSub, bSub), sw, sh, radius)
        val meanGG = boxFilter(mul(gSub, gSub), sw, sh, radius)
        val meanGB = boxFilter(mul(gSub, bSub), sw, sh, radius)
        val meanBB = boxFilter(mul(bSub, bSub), sw, sh, radius)

        val aR = FloatArray(sn)
        val aG = FloatArray(sn)
        val aB = FloatArray(sn)
        val coefB = FloatArray(sn)

        // Analytical 3x3 symmetric positive-definite inverse per pixel: (Σ + eps·I)^(-1) · cov(I, p)
        for (i in 0 until sn) {
            val mr = meanR[i]
            val mg = meanG[i]
            val mb = meanB[i]
            val mp = meanP[i]

            val sRR = (meanRR[i] - mr * mr) + eps
            val sRG = meanRG[i] - mr * mg
            val sRB = meanRB[i] - mr * mb
            val sGG = (meanGG[i] - mg * mg) + eps
            val sGB = meanGB[i] - mg * mb
            val sBB = (meanBB[i] - mb * mb) + eps

            val cR = meanRp[i] - mr * mp
            val cG = meanGp[i] - mg * mp
            val cB = meanBp[i] - mb * mp

            // Cofactors of symmetric 3x3 covariance matrix
            val cof00 = sGG * sBB - sGB * sGB
            val cof01 = sRB * sGB - sRG * sBB
            val cof02 = sRG * sGB - sRB * sGG
            val cof11 = sRR * sBB - sRB * sRB
            val cof12 = sRG * sRB - sRR * sGB
            val cof22 = sRR * sGG - sRG * sRG

            val det = sRR * cof00 + sRG * cof01 + sRB * cof02
            if (det > 1e-10f) {
                val invDet = 1f / det
                val ar = (cof00 * cR + cof01 * cG + cof02 * cB) * invDet
                val ag = (cof01 * cR + cof11 * cG + cof12 * cB) * invDet
                val ab = (cof02 * cR + cof12 * cG + cof22 * cB) * invDet
                aR[i] = ar
                aG[i] = ag
                aB[i] = ab
                coefB[i] = mp - ar * mr - ag * mg - ab * mb
            } else {
                aR[i] = 0f
                aG[i] = 0f
                aB[i] = 0f
                coefB[i] = mp
            }
        }

        val meanAR = boxFilter(aR, sw, sh, radius)
        val meanAG = boxFilter(aG, sw, sh, radius)
        val meanAB = boxFilter(aB, sw, sh, radius)
        val meanCoefB = boxFilter(coefB, sw, sh, radius)

        val out = FloatArray(n)
        if (subsample == 1) {
            for (i in 0 until n) {
                val q = (meanAR[i] * fullR[i] + meanAG[i] * fullG[i] + meanAB[i] * fullB[i] + meanCoefB[i])
                    .coerceIn(0f, 1f)
                out[i] = (rawMask[i] * (1f - clampedStrength) + q * clampedStrength).coerceIn(0f, 1f)
            }
        } else {
            val xRatio = (sw - 1).toFloat() / (width - 1).coerceAtLeast(1)
            val yRatio = (sh - 1).toFloat() / (height - 1).coerceAtLeast(1)
            for (y in 0 until height) {
                val gy = y * yRatio
                val y0 = gy.toInt()
                val y1 = (y0 + 1).coerceAtMost(sh - 1)
                val fy = gy - y0
                val rowDst = y * width
                val s0 = y0 * sw
                val s1 = y1 * sw
                for (x in 0 until width) {
                    val gx = x * xRatio
                    val x0 = gx.toInt()
                    val x1 = (x0 + 1).coerceAtMost(sw - 1)
                    val fx = gx - x0
                    val i00 = s0 + x0
                    val i10 = s0 + x1
                    val i01 = s1 + x0
                    val i11 = s1 + x1

                    val ar = bilerp(meanAR, i00, i10, i01, i11, fx, fy)
                    val ag = bilerp(meanAG, i00, i10, i01, i11, fx, fy)
                    val ab = bilerp(meanAB, i00, i10, i01, i11, fx, fy)
                    val bb = bilerp(meanCoefB, i00, i10, i01, i11, fx, fy)

                    val idx = rowDst + x
                    val q = (ar * fullR[idx] + ag * fullG[idx] + ab * fullB[idx] + bb).coerceIn(0f, 1f)
                    out[idx] = (rawMask[idx] * (1f - clampedStrength) + q * clampedStrength).coerceIn(0f, 1f)
                }
            }
        }
        return out
    }

    private fun mul(a: FloatArray, b: FloatArray): FloatArray {
        val out = FloatArray(a.size)
        for (i in a.indices) out[i] = a[i] * b[i]
        return out
    }

    private fun bilerp(src: FloatArray, i00: Int, i10: Int, i01: Int, i11: Int, fx: Float, fy: Float): Float {
        val top = src[i00] + (src[i10] - src[i00]) * fx
        val bot = src[i01] + (src[i11] - src[i01]) * fx
        return top + (bot - top) * fy
    }

    /**
     * Separable O(N) sliding-window mean filter.
     */
    private fun boxFilter(src: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val temp = FloatArray(w * h)
        val dst = FloatArray(w * h)

        // Horizontal pass
        for (y in 0 until h) {
            val row = y * w
            var sum = 0f
            var count = 0
            for (x in 0..minOf(r, w - 1)) {
                sum += src[row + x]
                count++
            }
            temp[row] = sum / count
            for (x in 1 until w) {
                val addIdx = x + r
                if (addIdx < w) {
                    sum += src[row + addIdx]
                    count++
                }
                val remIdx = x - r - 1
                if (remIdx >= 0) {
                    sum -= src[row + remIdx]
                    count--
                }
                temp[row + x] = sum / count.coerceAtLeast(1)
            }
        }

        // Vertical pass
        for (x in 0 until w) {
            var sum = 0f
            var count = 0
            for (y in 0..minOf(r, h - 1)) {
                sum += temp[y * w + x]
                count++
            }
            dst[x] = sum / count
            for (y in 1 until h) {
                val addIdx = y + r
                if (addIdx < h) {
                    sum += temp[addIdx * w + x]
                    count++
                }
                val remIdx = y - r - 1
                if (remIdx >= 0) {
                    sum -= temp[remIdx * w + x]
                    count--
                }
                dst[y * w + x] = sum / count.coerceAtLeast(1)
            }
        }

        return dst
    }
}

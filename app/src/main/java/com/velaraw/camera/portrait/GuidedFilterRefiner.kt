package com.velaraw.camera.portrait

import android.graphics.Bitmap

/**
 * Fast He et al. (2010) Guided Image Filter for edge-aware alpha matting refinement.
 *
 * Uses the sharp input photo's luminance as the guidance image so soft ML Kit / depth masks
 * snap accurately onto stray hair strands, glasses frames, ears, and fine garment contours.
 */
object GuidedFilterRefiner {

    fun refine(
        guideBitmap: Bitmap,
        rawMask: FloatArray,
        width: Int,
        height: Int,
        strength: Float
    ): FloatArray {
        val clampedStrength = strength.coerceIn(0f, 1f)
        if (clampedStrength <= 0.02f || rawMask.size != width * height) {
            return rawMask.copyOf()
        }

        val pixels = IntArray(width * height)
        guideBitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        val n = width * height
        val guide = FloatArray(n) { i ->
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            (0.299f * r + 0.587f * g + 0.114f * b) / 255f
        }

        // Radius & regularization tuned for hair/glasses crispness at working portrait resolution.
        val radius = (minOf(width, height) * (0.012f + clampedStrength * 0.010f)).toInt().coerceIn(3, 14)
        val eps = 0.0005f + (1f - clampedStrength) * 0.025f

        val meanI = boxFilter(guide, width, height, radius)
        val meanP = boxFilter(rawMask, width, height, radius)

        val ip = FloatArray(n) { guide[it] * rawMask[it] }
        val ii = FloatArray(n) { guide[it] * guide[it] }

        val corrIp = boxFilter(ip, width, height, radius)
        val corrIi = boxFilter(ii, width, height, radius)

        val a = FloatArray(n)
        val b = FloatArray(n)
        for (i in 0 until n) {
            val varI = (corrIi[i] - meanI[i] * meanI[i]).coerceAtLeast(0f)
            val covIp = corrIp[i] - meanI[i] * meanP[i]
            val ai = covIp / (varI + eps)
            a[i] = ai
            b[i] = meanP[i] - ai * meanI[i]
        }

        val meanA = boxFilter(a, width, height, radius)
        val meanB = boxFilter(b, width, height, radius)

        val out = FloatArray(n)
        for (i in 0 until n) {
            val refined = (meanA[i] * guide[i] + meanB[i]).coerceIn(0f, 1f)
            // Blend smoothly between raw confidence and guided-filter matte by user strength.
            out[i] = (rawMask[i] * (1f - clampedStrength) + refined * clampedStrength).coerceIn(0f, 1f)
        }
        return out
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

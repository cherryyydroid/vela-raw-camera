package com.velaraw.camera.camera

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.pow

/**
 * Neutral, Lightroom-color-grade-ready companion image tone calibrator.
 *
 * Strictly applied ONLY to companion JPEG/Portrait renders — NEVER modifies untouched linear .dng RAW.
 *
 * Goals:
 * - Clean neutral black-floor anchor (removes milky veiling haze, max 12/255, zero shadow crushing).
 * - Gentle adaptive shadow toe recovery ONLY when shadows are dim (keeps skin/fabric open & clean).
 * - Soft highlight knee roll-off preserving sunlit white shirts/dappled sky texture.
 * - Subtle edge-only luminance micro-contrast (high-SNR deadzone so flat skin & sky stay silky clean,
 *   zero ringing, zero warm/orange shift, zero oversaturation).
 */
object NeutralToneProcessor {

    data class ToneProfile(
        val blackFloor: Float,
        val shadowLift: Float,
        val highlightCompress: Float
    )

    fun analyzeAndCalibrate(bitmap: Bitmap, applyMicroContrast: Boolean = true) {
        val profile = estimateNeutralProfile(bitmap)
        val lut = buildNeutralToneLut(profile)
        applyLutAndOptionalDetail(bitmap, lut, applyMicroContrast)
    }

    fun estimateNeutralProfile(bitmap: Bitmap): ToneProfile {
        val w = bitmap.width
        val h = bitmap.height
        val step = (maxOf(w, h) / 160).coerceAtLeast(1)
        val minHist = IntArray(256)
        val lumaHist = IntArray(256)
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
                minHist[minOf(r, minOf(g, b))]++
                val luma = (r * 77 + g * 150 + b * 29) shr 8
                lumaHist[luma]++
                total++
                x += step
            }
            y += step
        }
        if (total < 64) return ToneProfile(0f, 0f, 0f)

        val p004 = percentileFromHist(minHist, total, 0.004f)
        val p10 = percentileFromHist(lumaHist, total, 0.10f) / 255f
        val p50 = percentileFromHist(lumaHist, total, 0.50f) / 255f
        val p98 = percentileFromHist(lumaHist, total, 0.98f) / 255f

        // Anchor lifted milky blacks softly without crushing true blacks or shifting hue.
        val blackFloor = ((p004 - 2).coerceIn(0, 12)) / 255f

        // Adaptive gentle shadow toe lift only when scene shadows sit unusually dark with normal midtones.
        val shadowLift = when {
            p10 < 0.07f && p50 < 0.42f -> ((0.42f - p50) * 0.20f).coerceIn(0f, 0.075f)
            p10 < 0.05f -> 0.04f
            else -> 0f
        }

        // Gentle highlight shoulder compression only when highlights press near clipping.
        val highlightCompress = if (p98 > 0.92f) {
            ((p98 - 0.92f) / 0.08f * 0.14f).coerceIn(0f, 0.14f)
        } else 0f

        return ToneProfile(blackFloor, shadowLift, highlightCompress)
    }

    private fun buildNeutralToneLut(profile: ToneProfile): IntArray {
        val invSpan = 1f / (1f - profile.blackFloor).coerceAtLeast(0.5f)
        return IntArray(256) { v ->
            // 1. Clean neutral black floor
            var x = ((v / 255f) - profile.blackFloor) * invSpan
            x = x.coerceIn(0f, 1f)

            // 2. Gentle shadow toe lift (smoothly tapers to zero in midtones & highlights)
            if (profile.shadowLift > 0.001f) {
                val toeWeight = (1f - x).pow(2.4f)
                x = (x + profile.shadowLift * toeWeight * x.pow(0.55f)).coerceIn(0f, 1f)
            }

            // 3. Subtle highlight knee roll-off preserving sunlit fabric/sky texture
            if (profile.highlightCompress > 0.001f && x > 0.72f) {
                val ht = ((x - 0.72f) / 0.28f).coerceIn(0f, 1f)
                x = (x - profile.highlightCompress * ht * ht * (1f - ht * 0.35f)).coerceIn(0f, 1f)
            }

            (x * 255f + 0.5f).toInt().coerceIn(0, 255)
        }
    }

    /**
     * Applies identical neutral tone LUT across R, G, B (preserving hue/saturation faithfully)
     * plus optional subtle edge-only luminance micro-contrast (zero skin smoothing, zero halos).
     */
    private fun applyLutAndOptionalDetail(bitmap: Bitmap, lut: IntArray, applyMicroContrast: Boolean) {
        if (!bitmap.isMutable) return
        val w = bitmap.width
        val h = bitmap.height
        val rowCur = IntArray(w)
        val rowPrev = if (applyMicroContrast) IntArray(w) else IntArray(0)
        val rowNext = if (applyMicroContrast) IntArray(w) else IntArray(0)

        if (!applyMicroContrast || w < 4 || h < 4) {
            for (y in 0 until h) {
                bitmap.getPixels(rowCur, 0, w, 0, y, w, 1)
                for (x in 0 until w) {
                    val c = rowCur[x]
                    val r = lut[(c shr 16) and 0xFF]
                    val g = lut[(c shr 8) and 0xFF]
                    val b = lut[c and 0xFF]
                    rowCur[x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                bitmap.setPixels(rowCur, 0, w, 0, y, w, 1)
            }
            return
        }

        // Streaming 3-row sliding window (uses ~30KB scratch instead of allocating full-image arrays!).
        val outRow = IntArray(w)
        bitmap.getPixels(rowPrev, 0, w, 0, 0, w, 1)
        bitmap.getPixels(rowCur, 0, w, 0, 0, w, 1)
        bitmap.getPixels(rowNext, 0, w, 0, minOf(1, h - 1), w, 1)

        // Subtle high-frequency edge micro-contrast: deadzone suppresses sensor noise & flat skin.
        val amount = 0.24f
        val noiseCoring = 6f
        val clampBoost = 14f

        for (y in 0 until h) {
            for (x in 0 until w) {
                val c = rowCur[x]
                val rBase = lut[(c shr 16) and 0xFF]
                val gBase = lut[(c shr 8) and 0xFF]
                val bBase = lut[c and 0xFF]

                if (x in 1 until w - 1 && y in 1 until h - 1) {
                    val lC = (rBase * 77 + gBase * 150 + bBase * 29) shr 8
                    val lL = lumaLut(rowCur[x - 1], lut)
                    val lR = lumaLut(rowCur[x + 1], lut)
                    val lU = lumaLut(rowPrev[x], lut)
                    val lD = lumaLut(rowNext[x], lut)
                    val lap = lC - ((lL + lR + lU + lD) * 0.25f)
                    val absLap = abs(lap)
                    if (absLap > noiseCoring) {
                        val edgeGate = ((absLap - noiseCoring) / 14f).coerceIn(0f, 1f)
                        val delta = (lap * amount * edgeGate).coerceIn(-clampBoost, clampBoost)
                        val dInt = delta.toInt()
                        val r = (rBase + dInt).coerceIn(0, 255)
                        val g = (gBase + dInt).coerceIn(0, 255)
                        val b = (bBase + dInt).coerceIn(0, 255)
                        outRow[x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    } else {
                        outRow[x] = (0xFF shl 24) or (rBase shl 16) or (gBase shl 8) or bBase
                    }
                } else {
                    outRow[x] = (0xFF shl 24) or (rBase shl 16) or (gBase shl 8) or bBase
                }
            }
            bitmap.setPixels(outRow, 0, w, 0, y, w, 1)

            // Advance 3-row window with zero allocations
            val tmp = rowPrev
            rowCur.copyInto(tmp)
            rowNext.copyInto(rowCur)
            if (y + 2 < h) {
                bitmap.getPixels(rowNext, 0, w, 0, y + 2, w, 1)
            }
        }
    }

    private fun lumaLut(argb: Int, lut: IntArray): Float {
        val r = lut[(argb shr 16) and 0xFF]
        val g = lut[(argb shr 8) and 0xFF]
        val b = lut[argb and 0xFF]
        return ((r * 77 + g * 150 + b * 29) shr 8).toFloat()
    }

    private fun percentileFromHist(hist: IntArray, total: Int, fraction: Float): Int {
        val target = (total * fraction).toInt().coerceIn(1, total)
        var acc = 0
        for (i in 0..255) {
            acc += hist[i]
            if (acc >= target) return i
        }
        return 255
    }
}

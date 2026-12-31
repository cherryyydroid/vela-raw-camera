package com.velaraw.camera.camera

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class ClarityEngineTest {

    @Test
    fun psfDeconvolution_sharpensSoftStepWithoutNaNOrOvershootHalos() {
        val w = 16
        val h = 16
        val n = w * h
        // Create a slightly soft vertical edge step in linear space [0.15 .. 0.65]
        val linR = FloatArray(n)
        val linG = FloatArray(n)
        val linB = FloatArray(n)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val v = when {
                    x < 7 -> 0.15f
                    x == 7 -> 0.30f
                    x == 8 -> 0.50f
                    else -> 0.65f
                }
                val i = y * w + x
                linR[i] = v
                linG[i] = v
                linB[i] = v
            }
        }
        val origEdgeContrast = linG[8 * w + 8] - linG[8 * w + 7]

        ClarityEngine.applyLinearPsfDeconvolution(linR, linG, linB, w, h, iterations = 3)

        var maxVal = 0f
        var minVal = 10f
        for (i in 0 until n) {
            assertTrue("R NaN/Inf at $i", linR[i].isFinite())
            assertTrue("G NaN/Inf at $i", linG[i].isFinite())
            assertTrue("B NaN/Inf at $i", linB[i].isFinite())
            assertTrue("R out of [0..1.25]: ${linR[i]}", linR[i] in 0f..1.25f)
            if (linG[i] > maxVal) maxVal = linG[i]
            if (linG[i] < minVal) minVal = linG[i]
        }
        // Overshoot strictly bounded within +0.021 above step plateau and -0.016 below step floor
        assertTrue("Overshoot halo detected: max=$maxVal", maxVal <= 0.671f)
        assertTrue("Undershoot ringing detected: min=$minVal", minVal >= 0.134f)
        val newEdgeContrast = linG[8 * w + 8] - linG[8 * w + 7]
        assertTrue("Expected edge contrast >= original ($newEdgeContrast vs $origEdgeContrast)", newEdgeContrast >= origEdgeContrast)
    }

    @Test
    fun psfDeconvolution_handlesExtremeValuesSafely() {
        val w = 8
        val h = 8
        val n = w * h
        val linR = FloatArray(n) { i -> if (i % 5 == 0) 0f else if (i % 7 == 0) 1.0f else 0.00001f }
        val linG = linR.copyOf()
        val linB = linR.copyOf()

        ClarityEngine.applyLinearPsfDeconvolution(linR, linG, linB, w, h, iterations = 3)

        for (i in 0 until n) {
            assertTrue(linR[i].isFinite() && linR[i] in 0f..1.25f)
            assertTrue(linG[i].isFinite() && linG[i] in 0f..1.25f)
            assertTrue(linB[i].isFinite() && linB[i] in 0f..1.25f)
        }
    }

    @Test
    fun chromaDenoise_reducesColorBlotchesWhilePreservingLumaTexture() {
        val w = 24
        val h = 24
        val rgb = ByteArray(w * h * 3)
        // Neutral mid-grey luma with fine checkerboard texture (Y unchanged) + alternating red/blue chroma noise
        for (y in 0 until h) {
            for (x in 0 until w) {
                val baseY = if (((x + y) and 1) == 0) 136 else 120
                val sign = if (((x * 3 + y) and 1) == 0) 1 else -1
                val r = (baseY + sign * 24).coerceIn(0, 255)
                val g = baseY.coerceIn(0, 255)
                val b = (baseY - sign * 24).coerceIn(0, 255)
                val o = (y * w + x) * 3
                rgb[o] = r.toByte()
                rgb[o + 1] = g.toByte()
                rgb[o + 2] = b.toByte()
            }
        }

        fun measureChromaSpreadAndLumaDelta(): Pair<Float, Float> {
            var chromaAbs = 0f
            var lumaDiff = 0f
            var cnt = 0
            for (y in 4 until h - 4) {
                for (x in 4 until w - 4) {
                    val o = (y * w + x) * 3
                    val r = rgb[o].toInt() and 0xFF
                    val g = rgb[o + 1].toInt() and 0xFF
                    val b = rgb[o + 2].toInt() and 0xFF
                    chromaAbs += abs(r - b)
                    val oNext = (y * w + x + 1) * 3
                    val y0 = 0.2126f * r + 0.7152f * g + 0.0722f * b
                    val y1 = 0.2126f * (rgb[oNext].toInt() and 0xFF) +
                        0.7152f * (rgb[oNext + 1].toInt() and 0xFF) +
                        0.0722f * (rgb[oNext + 2].toInt() and 0xFF)
                    lumaDiff += abs(y0 - y1)
                    cnt++
                }
            }
            return (chromaAbs / cnt) to (lumaDiff / cnt)
        }

        val (beforeChroma, beforeLuma) = measureChromaSpreadAndLumaDelta()
        ClarityEngine.applyChromaDenoiseAndMicroContrastStrip(
            rgb24 = rgb,
            w = w,
            h = h,
            chromaDenoiseEnabled = true,
            microContrastEnabled = false
        )
        val (afterChroma, afterLuma) = measureChromaSpreadAndLumaDelta()

        assertTrue("Expected chroma noise to drop sharply ($afterChroma vs $beforeChroma)", afterChroma < beforeChroma * 0.65f)
        // Luminance micro-texture must remain nearly identical (zero waxy smoothing!)
        assertEquals(beforeLuma, afterLuma, 3.0f)
    }

    @Test
    fun dualScaleMicroContrast_staysBoundedInsideZeroOne() {
        val w = 20
        val h = 20
        val rgb = ByteArray(w * h * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val v = if ((x / 3) % 2 == 0) 60 else 190
                val o = (y * w + x) * 3
                rgb[o] = v.toByte()
                rgb[o + 1] = v.toByte()
                rgb[o + 2] = v.toByte()
            }
        }

        ClarityEngine.applyChromaDenoiseAndMicroContrastStrip(
            rgb24 = rgb,
            w = w,
            h = h,
            chromaDenoiseEnabled = false,
            microContrastEnabled = true
        )

        var maxByte = 0
        var minByte = 255
        for (b in rgb) {
            val v = b.toInt() and 0xFF
            if (v > maxByte) maxByte = v
            if (v < minByte) minByte = v
        }
        // Strictly clamped inside local [min, max] — zero white halos or crushed blacks
        assertTrue("Expected max <= 192, got $maxByte", maxByte <= 192)
        assertTrue("Expected min >= 58, got $minByte", minByte >= 58)
    }
}

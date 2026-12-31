package com.velaraw.camera.color

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class LumoColorEngineTest {

    @Test
    fun zoneWbAccumulator_detectsMixedLightingAndBoundsResidualGains() {
        val acc = LumoColorEngine.ZoneWbAccumulator()
        val sumR = DoubleArray(LumoColorEngine.ZONE_COUNT)
        val sumG = DoubleArray(LumoColorEngine.ZONE_COUNT)
        val sumB = DoubleArray(LumoColorEngine.ZONE_COUNT)
        val counts = LongArray(LumoColorEngine.ZONE_COUNT)

        for (zy in 0 until LumoColorEngine.GRID_ROWS) {
            for (zx in 0 until LumoColorEngine.GRID_COLS) {
                val i = zy * LumoColorEngine.GRID_COLS + zx
                counts[i] = 500L
                if (zy < 4) {
                    // Warm tungsten-like top half
                    sumR[i] = 0.65 * counts[i]
                    sumG[i] = 0.48 * counts[i]
                    sumB[i] = 0.25 * counts[i]
                } else {
                    // Cool daylight-like bottom half
                    sumR[i] = 0.34 * counts[i]
                    sumG[i] = 0.48 * counts[i]
                    sumB[i] = 0.68 * counts[i]
                }
            }
        }
        acc.mergeChunk(sumR, sumG, sumB, counts)
        val grid = acc.finalizeGrid(globalWbR = 1.0f, globalWbG = 1.0f, globalWbB = 1.0f)

        assertEquals(48, grid.rResidualGain.size)
        assertEquals(48, grid.bResidualGain.size)
        assertTrue("Expected mixed lighting detected for tungsten + daylight split", grid.isMixedLighting)
        assertTrue("Expected min CCT < max CCT (${grid.minCctK}..${grid.maxCctK})", grid.maxCctK - grid.minCctK >= 550)
        for (i in 0 until LumoColorEngine.ZONE_COUNT) {
            assertTrue(grid.rResidualGain[i].isFinite() && grid.rResidualGain[i] in 0.84f..1.18f)
            assertTrue(grid.bResidualGain[i].isFinite() && grid.bResidualGain[i] in 0.84f..1.18f)
            assertTrue(grid.cctKelvin[i].isFinite() && grid.cctKelvin[i] in 2400f..9500f)
        }

        // Rotate 90° and verify dimensions swap cleanly (6x8 -> 8x6 = 48 zones)
        val rotated = LumoColorEngine.rotateGridToUpright(
            srcR = grid.rResidualGain,
            srcB = grid.bResidualGain,
            srcCct = grid.cctKelvin,
            srcConf = grid.confidence,
            cols = grid.cols,
            rows = grid.rows,
            rotationDegrees = 90
        )
        assertEquals(8, rotated.cols)
        assertEquals(6, rotated.rows)
        val (rx, bx) = LumoColorEngine.sampleWbResidualBilinear(rotated, 0.5f, 0.5f)
        assertTrue(rx in 0.84f..1.18f && bx in 0.84f..1.18f)
    }

    @Test
    fun gradePixelDualCurve_preservesWarmTanSkinWithoutBleaching() {
        // Representative warm/tan skin tone in sRGB [0..1]
        val r = 0.72f
        val g = 0.51f
        val b = 0.38f
        val origLum = 0.2126f * r + 0.7152f * g + 0.0722f * b

        val gradedEven = LumoColorEngine.gradePixelDualCurve(r, g, b, subjectAlpha = 1.0f, isBacklitScene = false)
        val evenLum = 0.2126f * gradedEven[0] + 0.7152f * gradedEven[1] + 0.0722f * gradedEven[2]

        for (c in gradedEven) {
            assertTrue("Expected finite channel in [0..1], got $c", c.isFinite() && c in 0f..1f)
        }
        // Zero bleaching: warm tan skin luminance must remain very close to input in even lighting
        assertTrue("Skin bleached/shifted too much ($evenLum vs $origLum)", abs(evenLum - origLum) < 0.04f)
        // Warmth ordering preserved (R > G > B)
        assertTrue(gradedEven[0] > gradedEven[1] && gradedEven[1] > gradedEven[2])

        // Backlit mode applies restrained shadow/midtone lift without clipping or whitening
        val gradedBacklit = LumoColorEngine.gradePixelDualCurve(r, g, b, subjectAlpha = 1.0f, isBacklitScene = true)
        val backlitLum = 0.2126f * gradedBacklit[0] + 0.7152f * gradedBacklit[1] + 0.0722f * gradedBacklit[2]
        assertTrue(backlitLum >= evenLum && backlitLum <= origLum + 0.08f)
    }

    @Test
    fun gradePixelDualCurve_deepensNeonFoliageAndAnchorsBlackFloorOnBackground() {
        // Neon yellow-green foliage in background (subjectAlpha = 0)
        val outLeaf = LumoColorEngine.gradePixelDualCurve(0.46f, 0.72f, 0.22f, subjectAlpha = 0.0f)
        val origLeafLum = 0.2126f * 0.46f + 0.7152f * 0.72f + 0.0722f * 0.22f
        val newLeafLum = 0.2126f * outLeaf[0] + 0.7152f * outLeaf[1] + 0.0722f * outLeaf[2]
        assertTrue("Expected foliage deepened organically ($newLeafLum vs $origLeafLum)", newLeafLum < origLeafLum)
        assertTrue("Expected finite bounded leaf channels", outLeaf.all { it.isFinite() && it in 0f..1f })

        // Anchored black floor removes milky lifted near-black haze in background
        val outShadow = LumoColorEngine.gradePixelDualCurve(0.01f, 0.01f, 0.01f, subjectAlpha = 0.0f)
        assertEquals(0f, outShadow[0], 0.002f)
        assertEquals(0f, outShadow[1], 0.002f)
        assertEquals(0f, outShadow[2], 0.002f)

        // Neutral identity WB grid reports uniform illuminant
        val neutral = LumoColorEngine.neutralWbGrid()
        assertFalse(neutral.isMixedLighting)
        assertTrue(neutral.formatTelemetry().contains("48-zone"))
    }
}

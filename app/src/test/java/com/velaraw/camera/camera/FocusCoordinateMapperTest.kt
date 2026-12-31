package com.velaraw.camera.camera

import android.view.Surface
import com.velaraw.camera.portrait.Sam2SmallSegmenter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusCoordinateMapperTest {

    @Test
    fun mapDisplayTapToCapturedUpright_handlesAllFourOrientations() {
        val u = 0.25f
        val v = 0.70f

        val r0 = FocusCoordinateMapper.mapDisplayTapToCapturedUpright(u, v, Surface.ROTATION_0)
        assertEquals(0.25f, r0.first, 1e-4f)
        assertEquals(0.70f, r0.second, 1e-4f)

        val r90 = FocusCoordinateMapper.mapDisplayTapToCapturedUpright(u, v, Surface.ROTATION_90)
        assertEquals(0.70f, r90.first, 1e-4f)
        assertEquals(0.75f, r90.second, 1e-4f)

        val r180 = FocusCoordinateMapper.mapDisplayTapToCapturedUpright(u, v, Surface.ROTATION_180)
        assertEquals(0.75f, r180.first, 1e-4f)
        assertEquals(0.30f, r180.second, 1e-4f)

        val r270 = FocusCoordinateMapper.mapDisplayTapToCapturedUpright(u, v, Surface.ROTATION_270)
        assertEquals(0.30f, r270.first, 1e-4f)
        assertEquals(0.25f, r270.second, 1e-4f)
    }

    @Test
    fun previewTapToSam2Stretched1024_mapsAcross2xAnd3xCropsAndOrientations() {
        // Center tap stays strictly centered (512, 512) across all crops and orientations
        for (rot in listOf(Surface.ROTATION_0, Surface.ROTATION_90, Surface.ROTATION_180, Surface.ROTATION_270)) {
            val (cx, cy) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
                tapNormX = 0.50f,
                tapNormY = 0.50f,
                previewZoom = 2.0f,
                targetCropMultiplier = 3.0f,
                surfaceRotation = rot
            )
            val (sx, sy) = Sam2SmallSegmenter.mapNormToStretched1024(cx, cy)
            assertEquals(512f, sx, 1.5f)
            assertEquals(512f, sy, 1.5f)
        }

        // Off-center tap at 2x preview zoomed into 3x ROI expands distance from center by 1.5x before rotation
        val (x3, y3) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
            tapNormX = 0.60f,
            tapNormY = 0.40f,
            previewZoom = 2.0f,
            targetCropMultiplier = 3.0f,
            surfaceRotation = Surface.ROTATION_0
        )
        assertEquals(0.65f, x3, 1e-3f)
        assertEquals(0.35f, y3, 1e-3f)
        val (sx3, sy3) = Sam2SmallSegmenter.mapNormToStretched1024(x3, y3)
        assertEquals(0.65f * 1024f, sx3, 1.5f)
        assertEquals(0.35f * 1024f, sy3, 1.5f)

        // Same tap rotated 90 degrees
        val (xr, yr) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
            tapNormX = 0.60f,
            tapNormY = 0.40f,
            previewZoom = 2.0f,
            targetCropMultiplier = 3.0f,
            surfaceRotation = Surface.ROTATION_90
        )
        assertEquals(0.35f, xr, 1e-3f)
        assertEquals(0.35f, yr, 1e-3f)

        // Extreme corner stays cleanly clamped inside valid [0.01..0.99] -> [10.24..1013.76]
        val (clx, cly) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
            tapNormX = 0.99f,
            tapNormY = 0.01f,
            previewZoom = 1.0f,
            targetCropMultiplier = 3.0f,
            surfaceRotation = Surface.ROTATION_270
        )
        val (csx, csy) = Sam2SmallSegmenter.mapNormToStretched1024(clx, cly)
        assertTrue(csx in 10f..1014f && csy in 10f..1014f)
    }

    @Test
    fun sam2PromptHelpers_pickFarDepthNegativePointsAndAutoForegroundPeak() {
        val w = 64
        val h = 64
        val depth = FloatArray(w * h) { 0.15f }
        for (y in 22..40) {
            for (x in 24..40) {
                depth[y * w + x] = 0.88f
            }
        }
        val autoPrompt = Sam2SmallSegmenter.selectAutoPromptPoint(faceBounds = null, depth = depth, w = w, h = h)
        assertTrue(
            "Auto prompt should land on foreground blob: $autoPrompt",
            autoPrompt.first in 0.35f..0.66f && autoPrompt.second in 0.33f..0.66f
        )

        val negs = Sam2SmallSegmenter.sampleNegativeBackgroundPoints(depth, w, h, positiveNorm = autoPrompt, maxPoints = 3)
        assertEquals("Expected 3 background negative prompts", 3, negs.size)
        for ((nx, ny) in negs) {
            assertTrue(nx in 0f..1f && ny in 0f..1f)
            val ix = (nx * (w - 1)).toInt()
            val iy = (ny * (h - 1)).toInt()
            assertTrue("Negative prompt must lie in far background", depth[iy * w + ix] < 0.30f)
        }
    }

    @Test
    fun sam2UnstretchAlignCornersFalse_preservesLinearFieldAcrossPortraitAndLandscapeAspects() {
        val srcW = 256
        val srcH = 256
        val ramp = FloatArray(srcW * srcH) { idx ->
            val x = idx % srcW
            val y = idx / srcW
            ((x + 0.5f) / srcW * 0.6f + (y + 0.5f) / srcH * 0.4f).coerceIn(0f, 1f)
        }

        // Portrait 3:4
        val portW = 96
        val portH = 128
        val portOut = Sam2SmallSegmenter.unstretchMaskAlignCornersFalse(ramp, srcW, srcH, portW, portH)
        assertEquals(portW * portH, portOut.size)
        assertEquals(0.5f, portOut[(portH / 2) * portW + (portW / 2)], 0.01f)
        assertTrue(portOut[0] < 0.03f)
        assertTrue(portOut.last() > 0.97f)

        // Landscape 4:3
        val landW = 128
        val landH = 96
        val landOut = Sam2SmallSegmenter.unstretchMaskAlignCornersFalse(ramp, srcW, srcH, landW, landH)
        assertEquals(landW * landH, landOut.size)
        assertEquals(0.5f, landOut[(landH / 2) * landW + (landW / 2)], 0.01f)
        assertTrue(landOut[0] < 0.03f)
        assertTrue(landOut.last() > 0.97f)
    }

    @Test
    fun sam2SelectBestMaskCandidate_prefersHighIouAndCrispStability() {
        val plane = 64 * 64
        val masks = FloatArray(3 * plane)
        // Candidate 0: low IoU, flat uncertain logit
        // Candidate 1: high IoU, crisp confident foreground (+4 / -4)
        for (p in 0 until plane) {
            masks[0 * plane + p] = 0.2f // between -1 and +1 => low stability
            val x = p % 64
            masks[1 * plane + p] = if (x in 16..48) 4.0f else -4.0f // stability ~ 1.0
            masks[2 * plane + p] = 0.5f // moderate uncertain logit
        }
        val ious = floatArrayOf(0.55f, 0.91f, 0.89f)
        val (bestIdx, stab) = Sam2SmallSegmenter.selectBestMaskCandidate(masks, ious, 3, plane)
        assertEquals(1, bestIdx)
        assertTrue("Expected crisp stability score > 0.9, got $stab", stab > 0.9f)
    }
}

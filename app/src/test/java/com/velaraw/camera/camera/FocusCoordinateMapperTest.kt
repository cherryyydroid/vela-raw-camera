package com.velaraw.camera.camera

import android.view.Surface
import com.velaraw.camera.portrait.EdgeSamSegmenter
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
    fun previewTapToEdgeSamUpright_mapsAcross2xAnd3xCropsAndOrientations() {
        // Center tap stays strictly centered across all crops and orientations
        for (rot in listOf(Surface.ROTATION_0, Surface.ROTATION_90, Surface.ROTATION_180, Surface.ROTATION_270)) {
            val (cx, cy) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
                tapNormX = 0.50f,
                tapNormY = 0.50f,
                previewZoom = 2.0f,
                targetCropMultiplier = 3.0f,
                surfaceRotation = rot
            )
            assertEquals(0.50f, cx, 1e-3f)
            assertEquals(0.50f, cy, 1e-3f)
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

        // Extreme corner stays cleanly clamped inside valid bounds
        val (clx, cly) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
            tapNormX = 0.99f,
            tapNormY = 0.01f,
            previewZoom = 1.0f,
            targetCropMultiplier = 3.0f,
            surfaceRotation = Surface.ROTATION_270
        )
        assertTrue(clx in 0.02f..0.98f && cly in 0.02f..0.98f)
    }

    @Test
    fun edgeSamPromptHelpers_pickFarDepthNegativePointsAndAutoForegroundPeak() {
        val w = 64
        val h = 64
        val depth = FloatArray(w * h) { 0.15f }
        // Place foreground subject blob around (0.50, 0.48)
        for (y in 22..40) {
            for (x in 24..40) {
                depth[y * w + x] = 0.88f
            }
        }
        val autoPrompt = EdgeSamSegmenter.selectAutoPromptPoint(faceBounds = null, depth = depth, w = w, h = h)
        assertTrue("Auto prompt should land on foreground blob: $autoPrompt", autoPrompt.first in 0.35f..0.66f && autoPrompt.second in 0.33f..0.66f)

        val negs = EdgeSamSegmenter.sampleNegativeBackgroundPoints(depth, w, h, positiveNorm = autoPrompt, maxPoints = 3)
        assertEquals("Expected 3 background negative prompts", 3, negs.size)
        for ((nx, ny) in negs) {
            assertTrue(nx in 0f..1f && ny in 0f..1f)
            val ix = (nx * (w - 1)).toInt()
            val iy = (ny * (h - 1)).toInt()
            assertTrue("Negative prompt must lie in far background", depth[iy * w + ix] < 0.30f)
        }
    }
}

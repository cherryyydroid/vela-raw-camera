package com.velaraw.camera.camera

import android.view.Surface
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
    fun previewTapToPortraitRoi_mapsAcross2xAnd3xCropsAndOrientations() {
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

        val (x3, y3) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
            tapNormX = 0.60f,
            tapNormY = 0.40f,
            previewZoom = 2.0f,
            targetCropMultiplier = 3.0f,
            surfaceRotation = Surface.ROTATION_0
        )
        assertEquals(0.65f, x3, 1e-3f)
        assertEquals(0.35f, y3, 1e-3f)

        val (xr, yr) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
            tapNormX = 0.60f,
            tapNormY = 0.40f,
            previewZoom = 2.0f,
            targetCropMultiplier = 3.0f,
            surfaceRotation = Surface.ROTATION_90
        )
        assertEquals(0.35f, xr, 1e-3f)
        assertEquals(0.35f, yr, 1e-3f)

        val (clx, cly) = FocusCoordinateMapper.previewTapToEdgeSamUpright(
            tapNormX = 0.99f,
            tapNormY = 0.01f,
            previewZoom = 1.0f,
            targetCropMultiplier = 3.0f,
            surfaceRotation = Surface.ROTATION_270
        )
        assertTrue(clx in 0.01f..0.99f && cly in 0.01f..0.99f)
    }
}

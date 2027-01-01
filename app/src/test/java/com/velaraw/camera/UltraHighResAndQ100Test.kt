package com.velaraw.camera

import com.velaraw.camera.camera.UltraHighResCameraProbe
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.MediaStoreRepository
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class UltraHighResAndQ100Test {

    @Test
    fun daylight64MpTrigger_switchesOnlyAtLowIsoWhenPathAvailable() {
        assertTrue(UltraHighResCameraProbe.shouldUse64MpDaylight(has64MpPath = true, lastPreviewIso = 100))
        assertTrue(UltraHighResCameraProbe.shouldUse64MpDaylight(has64MpPath = true, lastPreviewIso = 250))
        assertFalse(UltraHighResCameraProbe.shouldUse64MpDaylight(has64MpPath = true, lastPreviewIso = 251))
        assertFalse(UltraHighResCameraProbe.shouldUse64MpDaylight(has64MpPath = true, lastPreviewIso = 800))
        assertFalse(UltraHighResCameraProbe.shouldUse64MpDaylight(has64MpPath = true, lastPreviewIso = 0))
        assertFalse(UltraHighResCameraProbe.shouldUse64MpDaylight(has64MpPath = false, lastPreviewIso = 100))
    }

    @Test
    fun computeCropRegion_64MpLandscapeAndPortrait_matchZeroOomTargetsAndBounds() {
        // Landscape sensor frame 9248×6936
        val wideL = UltraHighResCameraProbe.computeCropRegion(9248, 6936, FocalPreset.WIDE_1X, is64MpSource = true)
        assertEquals(0, wideL.left)
        assertEquals(0, wideL.top)
        assertEquals(9248, wideL.right)
        assertEquals(6936, wideL.bottom)
        assertEquals(2, wideL.sampleSize)
        assertEquals(4624, wideL.width / wideL.sampleSize)
        assertEquals(3468, wideL.height / wideL.sampleSize)

        val crop2xL = UltraHighResCameraProbe.computeCropRegion(9248, 6936, FocalPreset.STANDARD_2X, is64MpSource = true)
        assertEquals(4624, crop2xL.width)
        assertEquals(3468, crop2xL.height)
        assertEquals(1, crop2xL.sampleSize)
        assertEquals((9248 - crop2xL.width) / 2, crop2xL.left)
        assertEquals((6936 - crop2xL.height) / 2, crop2xL.top)
        assertTrue(crop2xL.left >= 0 && crop2xL.top >= 0 && crop2xL.right <= 9248 && crop2xL.bottom <= 6936)

        val crop3xL = UltraHighResCameraProbe.computeCropRegion(9248, 6936, FocalPreset.PORTRAIT_3X, is64MpSource = true)
        assertEquals(3082, crop3xL.width)
        assertEquals(2312, crop3xL.height)
        assertEquals(1, crop3xL.sampleSize)
        assertTrue(crop3xL.left >= 0 && crop3xL.top >= 0 && crop3xL.right <= 9248 && crop3xL.bottom <= 6936)

        // Rotated portrait frame 6936×9248 (symmetrical bounds)
        val crop2xP = UltraHighResCameraProbe.computeCropRegion(6936, 9248, FocalPreset.STANDARD_2X, is64MpSource = true)
        assertEquals(3468, crop2xP.width)
        assertEquals(4624, crop2xP.height)
        assertTrue(crop2xP.left >= 0 && crop2xP.top >= 0 && crop2xP.right <= 6936 && crop2xP.bottom <= 9248)

        val crop3xP = UltraHighResCameraProbe.computeCropRegion(6936, 9248, FocalPreset.PORTRAIT_3X, is64MpSource = true)
        assertEquals(2312, crop3xP.width)
        assertEquals(3082, crop3xP.height)
        assertTrue(crop3xP.left >= 0 && crop3xP.top >= 0 && crop3xP.right <= 6936 && crop3xP.bottom <= 9248)
    }

    @Test
    fun computeCropRegion_16MpSource_usesSampleSize1AndClampedBounds() {
        val wide16 = UltraHighResCameraProbe.computeCropRegion(4624, 3468, FocalPreset.WIDE_1X, is64MpSource = false)
        assertEquals(1, wide16.sampleSize)
        assertEquals(4624, wide16.width)
        assertEquals(3468, wide16.height)

        val crop3x16 = UltraHighResCameraProbe.computeCropRegion(4624, 3468, FocalPreset.PORTRAIT_3X, is64MpSource = false)
        assertEquals(1, crop3x16.sampleSize)
        assertTrue(crop3x16.left >= 0 && crop3x16.top >= 0 && crop3x16.right <= 4624 && crop3x16.bottom <= 3468)
    }

    @Test
    fun portraitJpegQuality_isForcedTo100() {
        assertEquals(100, MediaStoreRepository.PORTRAIT_JPEG_QUALITY)
    }
}

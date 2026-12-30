package com.velaraw.camera.camera

import android.hardware.camera2.CameraCharacteristics
import android.media.ExifInterface
import android.view.Surface
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraOrientationTest {

    @Test
    fun backCameraSensor90_computesCanonicalRotationsAcrossAllSurfaces() {
        val rot0 = CameraOrientation.compute(90, CameraCharacteristics.LENS_FACING_BACK, Surface.ROTATION_0)
        assertEquals(90, rot0.rotationDegrees)
        assertEquals(ExifInterface.ORIENTATION_ROTATE_90, rot0.exifOrientation)
        assertTrue(rot0.isSwappedDimensions)

        val rot90 = CameraOrientation.compute(90, CameraCharacteristics.LENS_FACING_BACK, Surface.ROTATION_90)
        assertEquals(0, rot90.rotationDegrees)
        assertEquals(ExifInterface.ORIENTATION_NORMAL, rot90.exifOrientation)
        assertFalse(rot90.isSwappedDimensions)

        val rot180 = CameraOrientation.compute(90, CameraCharacteristics.LENS_FACING_BACK, Surface.ROTATION_180)
        assertEquals(270, rot180.rotationDegrees)
        assertEquals(ExifInterface.ORIENTATION_ROTATE_270, rot180.exifOrientation)
        assertTrue(rot180.isSwappedDimensions)

        val rot270 = CameraOrientation.compute(90, CameraCharacteristics.LENS_FACING_BACK, Surface.ROTATION_270)
        assertEquals(180, rot270.rotationDegrees)
        assertEquals(ExifInterface.ORIENTATION_ROTATE_180, rot270.exifOrientation)
        assertFalse(rot270.isSwappedDimensions)
    }

    @Test
    fun frontCameraSensor270_computesCanonicalRotationsAcrossAllSurfaces() {
        val rot0 = CameraOrientation.compute(270, CameraCharacteristics.LENS_FACING_FRONT, Surface.ROTATION_0)
        assertEquals(270, rot0.rotationDegrees)

        val rot90 = CameraOrientation.compute(270, CameraCharacteristics.LENS_FACING_FRONT, Surface.ROTATION_90)
        assertEquals(0, rot90.rotationDegrees)

        val rot180 = CameraOrientation.compute(270, CameraCharacteristics.LENS_FACING_FRONT, Surface.ROTATION_180)
        assertEquals(90, rot180.rotationDegrees)

        val rot270 = CameraOrientation.compute(270, CameraCharacteristics.LENS_FACING_FRONT, Surface.ROTATION_270)
        assertEquals(180, rot270.rotationDegrees)
    }

    @Test
    fun deviceDegreesToSurfaceRotation_mapsCwAndCcwCorrectly() {
        assertEquals(Surface.ROTATION_0, CameraOrientation.deviceDegreesToSurfaceRotation(0))
        assertEquals(Surface.ROTATION_0, CameraOrientation.deviceDegreesToSurfaceRotation(350))
        assertEquals(Surface.ROTATION_270, CameraOrientation.deviceDegreesToSurfaceRotation(90))
        assertEquals(Surface.ROTATION_180, CameraOrientation.deviceDegreesToSurfaceRotation(180))
        assertEquals(Surface.ROTATION_90, CameraOrientation.deviceDegreesToSurfaceRotation(270))
    }

    @Test
    fun resolveFallbackJpegRotation_avoidsDoubleRotation() {
        // Already rotated upright JPEG (ORIENTATION_NORMAL) must stay at 0 even if expected spec is 90.
        assertEquals(0, CameraOrientation.resolveFallbackJpegRotation(ExifInterface.ORIENTATION_NORMAL, 90, 3468, 4624))
        // Explicit EXIF tag wins.
        assertEquals(90, CameraOrientation.resolveFallbackJpegRotation(ExifInterface.ORIENTATION_ROTATE_90, 0, 4624, 3468))
        assertEquals(270, CameraOrientation.resolveFallbackJpegRotation(ExifInterface.ORIENTATION_ROTATE_270, 90, 4624, 3468))
        // Undefined EXIF on landscape buffer falls back to expected spec rotation.
        assertEquals(90, CameraOrientation.resolveFallbackJpegRotation(ExifInterface.ORIENTATION_UNDEFINED, 90, 4624, 3468))
        // Undefined EXIF on already portrait buffer stays at 0.
        assertEquals(0, CameraOrientation.resolveFallbackJpegRotation(ExifInterface.ORIENTATION_UNDEFINED, 90, 3468, 4624))
    }

    @Test
    fun viewfinderNormToSensorNorm_mapsPortraitCoordsToSensor90() {
        val (sx, sy) = CameraOrientation.viewfinderNormToSensorNorm(0.50f, 0.58f, 90)
        assertEquals(0.58f, sx, 1e-4f)
        assertEquals(0.50f, sy, 1e-4f)

        val (lx, ly) = CameraOrientation.viewfinderNormToSensorNorm(0.25f, 0.80f, 90)
        assertEquals(0.80f, lx, 1e-4f)
        assertEquals(0.75f, ly, 1e-4f)
    }
}

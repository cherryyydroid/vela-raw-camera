package com.velaraw.camera.camera

import android.hardware.camera2.CameraCharacteristics
import android.media.ExifInterface
import android.view.Surface

/**
 * Single source of truth for ALL Vela Raw camera orientation calculations.
 *
 * Uses official Android Camera2 & Surface rotation conventions:
 * - `surfaceRotation`: `Surface.ROTATION_0`, `ROTATION_90`, `ROTATION_180`, `ROTATION_270`
 * - Back camera:  `(sensorOrientation - surfaceDegrees + 360) % 360`
 * - Front camera: `(sensorOrientation + surfaceDegrees) % 360`
 *
 * Capture, RAW Bayer demosaicing, depth inference, segmentation, bokeh rendering, and EXIF/DNG
 * metadata all consume [OrientationSpec] from this helper so zero redundant per-stage rotations occur.
 */
object CameraOrientation {

    data class OrientationSpec(
        val sensorOrientation: Int,
        val lensFacing: Int,
        val surfaceRotation: Int,
        val surfaceDegrees: Int,
        val rotationDegrees: Int,
        val exifOrientation: Int,
        val isSwappedDimensions: Boolean,
        val label: String
    )

    fun compute(
        sensorOrientation: Int,
        lensFacing: Int,
        surfaceRotation: Int
    ): OrientationSpec {
        val normSensor = ((sensorOrientation % 360) + 360) % 360
        val surfaceDeg = surfaceRotationToDegrees(surfaceRotation)
        val rotationDeg = if (lensFacing == CameraCharacteristics.LENS_FACING_FRONT) {
            (normSensor + surfaceDeg) % 360
        } else {
            (normSensor - surfaceDeg + 360) % 360
        }
        return OrientationSpec(
            sensorOrientation = normSensor,
            lensFacing = lensFacing,
            surfaceRotation = surfaceRotation,
            surfaceDegrees = surfaceDeg,
            rotationDegrees = rotationDeg,
            exifOrientation = toExifOrientation(rotationDeg),
            isSwappedDimensions = rotationDeg == 90 || rotationDeg == 270,
            label = surfaceRotationLabel(surfaceRotation)
        )
    }

    /**
     * Converts Android `OrientationEventListener` CW physical device degrees (`0/90/180/270`)
     * into standard `Surface.ROTATION_*` constants (note: CW 90° device tilt = `Surface.ROTATION_270`,
     * CCW 90° natural landscape tilt = `Surface.ROTATION_90`).
     */
    fun deviceDegreesToSurfaceRotation(deviceOrientationDegrees: Int): Int {
        val norm = ((deviceOrientationDegrees % 360) + 360) % 360
        return when {
            norm in 45..134 -> Surface.ROTATION_270
            norm in 135..224 -> Surface.ROTATION_180
            norm in 225..314 -> Surface.ROTATION_90
            else -> Surface.ROTATION_0
        }
    }

    fun surfaceRotationToDegrees(surfaceRotation: Int): Int = when (surfaceRotation) {
        Surface.ROTATION_90 -> 90
        Surface.ROTATION_180 -> 180
        Surface.ROTATION_270 -> 270
        else -> 0
    }

    fun surfaceRotationLabel(surfaceRotation: Int): String = when (surfaceRotation) {
        Surface.ROTATION_90 -> "Landscape Left (ROT_90)"
        Surface.ROTATION_180 -> "Reverse Portrait (ROT_180)"
        Surface.ROTATION_270 -> "Landscape Right (ROT_270)"
        else -> "Portrait (ROT_0)"
    }

    fun toExifOrientation(degrees: Int): Int = when (((degrees % 360) + 360) % 360) {
        90 -> ExifInterface.ORIENTATION_ROTATE_90
        180 -> ExifInterface.ORIENTATION_ROTATE_180
        270 -> ExifInterface.ORIENTATION_ROTATE_270
        else -> ExifInterface.ORIENTATION_NORMAL
    }

    /**
     * Resolves any remaining rotation needed to turn JPEG bytes upright without double-rotating.
     * Raw sensor buffers ALWAYS rotate once using [OrientationSpec.rotationDegrees].
     */
    fun resolveFallbackJpegRotation(
        exifOrientation: Int,
        expectedSpecRotationDegrees: Int,
        rawWidth: Int,
        rawHeight: Int
    ): Int {
        val normExpected = ((expectedSpecRotationDegrees % 360) + 360) % 360
        return when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90,
            ExifInterface.ORIENTATION_TRANSPOSE -> 90
            ExifInterface.ORIENTATION_ROTATE_180 -> 180
            ExifInterface.ORIENTATION_ROTATE_270,
            ExifInterface.ORIENTATION_TRANSVERSE -> 270
            ExifInterface.ORIENTATION_UNDEFINED -> {
                if (rawWidth > rawHeight && (normExpected == 90 || normExpected == 270)) {
                    normExpected
                } else {
                    0
                }
            }
            else -> 0
        }
    }

    /**
     * Maps normalized portrait viewfinder coordinates `[0..1]` into unrotated raw sensor
     * normalized coordinates `[0..1]` using exact sensor orientation.
     */
    fun viewfinderNormToSensorNorm(
        normX: Float,
        normY: Float,
        sensorOrientation: Int
    ): Pair<Float, Float> {
        val ux = normX.coerceIn(0.05f, 0.95f)
        val uy = normY.coerceIn(0.05f, 0.95f)
        return when (((sensorOrientation % 360) + 360) % 360) {
            90 -> uy to (1f - ux)
            270 -> (1f - uy) to ux
            180 -> (1f - ux) to (1f - uy)
            else -> ux to uy
        }
    }
}

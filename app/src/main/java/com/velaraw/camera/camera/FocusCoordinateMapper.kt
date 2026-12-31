package com.velaraw.camera.camera

import android.graphics.Rect

/**
 * Maps normalized preview tap coordinates `(normX, normY)` accurately across:
 * - Preview aspect ratio vs sensor aspect ratio
 * - Sensor orientation (0 / 90 / 180 / 270)
 * - Active Camera2 zoom ratio / crop region
 * - Captured 3x Portrait 3:4 / 4:3 ROI coordinate space
 */
object FocusCoordinateMapper {

    /**
     * Converts portrait viewfinder normalized tap coordinates [0..1] into a Camera2
     * sensor-array rectangle centered inside the active zoomed crop region.
     */
    fun previewTapToSensorRect(
        normX: Float,
        normY: Float,
        activeArray: Rect,
        sensorOrientation: Int,
        zoomRatio: Float = 1.0f,
        rectFraction: Float = 0.14f
    ): Rect {
        val safeZoom = zoomRatio.coerceAtLeast(1.0f)
        val zoomedW = (activeArray.width() / safeZoom).toInt().coerceAtLeast(64)
        val zoomedH = (activeArray.height() / safeZoom).toInt().coerceAtLeast(64)
        val zoomedLeft = activeArray.left + (activeArray.width() - zoomedW) / 2
        val zoomedTop = activeArray.top + (activeArray.height() - zoomedH) / 2

        val (sensorNormX, sensorNormY) = CameraOrientation.viewfinderNormToSensorNorm(
            normX = normX,
            normY = normY,
            sensorOrientation = sensorOrientation
        )

        val boxSize = (minOf(zoomedW, zoomedH) * rectFraction).toInt().coerceAtLeast(64)
        val cx = (zoomedLeft + sensorNormX * zoomedW).toInt()
        val cy = (zoomedTop + sensorNormY * zoomedH).toInt()
        val left = (cx - boxSize / 2).coerceIn(activeArray.left, activeArray.right - boxSize)
        val top = (cy - boxSize / 2).coerceIn(activeArray.top, activeArray.bottom - boxSize)
        return Rect(left, top, left + boxSize, top + boxSize)
    }

    /**
     * Converts viewfinder tap coordinates `(normX, normY)` from preview zoom space into the
     * oriented 3x Portrait ROI coordinate space [0..1] × [0..1].
     *
     * When preview zoom matches capture crop multiplier (e.g. both 3x), coordinates map 1:1.
     * When they differ (e.g. user tapped while at 2x then switched to 3x), adjusts accurately
     * relative to the image center.
     */
    fun previewTapToPortraitRoi(
        tapNormX: Float,
        tapNormY: Float,
        previewZoom: Float,
        targetCropMultiplier: Float
    ): Pair<Float, Float> {
        val ratio = (targetCropMultiplier / previewZoom.coerceAtLeast(1.0f)).coerceAtLeast(0.5f)
        val rx = (0.5f + (tapNormX - 0.5f) * ratio).coerceIn(0.04f, 0.96f)
        val ry = (0.5f + (tapNormY - 0.5f) * ratio).coerceIn(0.04f, 0.96f)
        return rx to ry
    }

    /**
     * Rotates portrait-locked viewfinder tap coordinates `[0..1] × [0..1]` into the captured
     * upright image coordinate system across all 4 physical orientations (`Surface.ROTATION_*`).
     */
    fun mapDisplayTapToCapturedUpright(
        tapNormX: Float,
        tapNormY: Float,
        surfaceRotation: Int
    ): Pair<Float, Float> {
        val u = tapNormX.coerceIn(0.02f, 0.98f)
        val v = tapNormY.coerceIn(0.02f, 0.98f)
        return when (surfaceRotation) {
            android.view.Surface.ROTATION_90 -> v to (1f - u)
            android.view.Surface.ROTATION_180 -> (1f - u) to (1f - v)
            android.view.Surface.ROTATION_270 -> (1f - v) to u
            else -> u to v
        }
    }

    /**
     * Full tap-coordinate pipeline for EdgeSAM prompts: applies active 2x/3x ROI zoom ratio
     * around center and rotates from portrait UI space into captured upright image coordinates.
     */
    fun previewTapToEdgeSamUpright(
        tapNormX: Float,
        tapNormY: Float,
        previewZoom: Float,
        targetCropMultiplier: Float,
        surfaceRotation: Int
    ): Pair<Float, Float> {
        val (rx, ry) = previewTapToPortraitRoi(tapNormX, tapNormY, previewZoom, targetCropMultiplier)
        return mapDisplayTapToCapturedUpright(rx, ry, surfaceRotation)
    }
}

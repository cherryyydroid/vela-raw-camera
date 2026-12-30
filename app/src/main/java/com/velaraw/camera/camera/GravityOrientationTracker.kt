package com.velaraw.camera.camera

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Automatic gravity-based physical device orientation tracker.
 *
 * - Prefers `Sensor.TYPE_GRAVITY`; falls back cleanly to `Sensor.TYPE_ACCELEROMETER` with an
 *   exponential low-pass filter (`alpha = 0.82`).
 * - Detects all four natural camera orientations (0°, 90°, 180°, 270° clockwise, matching Android
 *   OrientationEventListener convention) with hysteresis dead-band to prevent flicker.
 * - Retains last stable orientation when held nearly flat (`sqrt(gx² + gy²) < 3.2 m/s²`) or when
 *   sensor readings are ambiguous/unavailable.
 * - Captures are locked atomically at shutter time so moving the phone during processing never
 *   rotates an already-captured photograph.
 */
class GravityOrientationTracker(context: Context) : SensorEventListener {

    data class LockedCaptureOrientation(
        val deviceOrientationDegrees: Int,
        val captureRotationDegrees: Int,
        val usedFallbackFlatHold: Boolean,
        val sensorSourceLabel: String,
        val surfaceRotation: Int = android.view.Surface.ROTATION_0,
        val orientationSpec: CameraOrientation.OrientationSpec = CameraOrientation.compute(
            sensorOrientation = 90,
            lensFacing = android.hardware.camera2.CameraCharacteristics.LENS_FACING_BACK,
            surfaceRotation = android.view.Surface.ROTATION_0
        )
    )

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gravitySensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GRAVITY)
    private val accelSensor: Sensor? = if (gravitySensor == null) {
        sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    } else null

    private val lock = Any()
    private var filteredGx = 0f
    private var filteredGy = 9.81f
    private var filteredGz = 0f
    private var hasReceivedSample = false
    private var stableOrientationDeg = 0
    private var lastWasFlat = false
    private var isListening = false

    private val sourceLabel: String = when {
        gravitySensor != null -> "TYPE_GRAVITY"
        accelSensor != null -> "TYPE_ACCELEROMETER (LPF)"
        else -> "UNAVAILABLE (default 0°)"
    }

    fun start() {
        val sensor = gravitySensor ?: accelSensor ?: return
        synchronized(lock) {
            if (isListening) return
            isListening = sensorManager.registerListener(this, sensor, SensorManager.SENSOR_DELAY_UI)
        }
    }

    fun stop() {
        synchronized(lock) {
            if (!isListening) return
            sensorManager.unregisterListener(this)
            isListening = false
        }
    }

    /**
     * Atomically locks the latest stable gravity orientation as a standard `Surface.ROTATION_*`
     * constant and delegates final rotation math to [CameraOrientation] (single source of truth).
     */
    fun lockForCapture(
        sensorOrientation: Int,
        lensFacing: Int = android.hardware.camera2.CameraCharacteristics.LENS_FACING_BACK
    ): LockedCaptureOrientation = synchronized(lock) {
        val devDeg = stableOrientationDeg
        val surfaceRot = CameraOrientation.deviceDegreesToSurfaceRotation(devDeg)
        val spec = CameraOrientation.compute(sensorOrientation, lensFacing, surfaceRot)
        LockedCaptureOrientation(
            deviceOrientationDegrees = devDeg,
            captureRotationDegrees = spec.rotationDegrees,
            usedFallbackFlatHold = lastWasFlat || !hasReceivedSample,
            sensorSourceLabel = sourceLabel,
            surfaceRotation = surfaceRot,
            orientationSpec = spec
        )
    }

    override fun onSensorChanged(event: SensorEvent) {
        val rawX = event.values.getOrNull(0) ?: return
        val rawY = event.values.getOrNull(1) ?: return
        val rawZ = event.values.getOrNull(2) ?: return
        if (!rawX.isFinite() || !rawY.isFinite() || !rawZ.isFinite()) return

        synchronized(lock) {
            if (!hasReceivedSample) {
                filteredGx = rawX
                filteredGy = rawY
                filteredGz = rawZ
                hasReceivedSample = true
            } else {
                val alpha = if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) 0.82f else 0.60f
                filteredGx = alpha * filteredGx + (1f - alpha) * rawX
                filteredGy = alpha * filteredGy + (1f - alpha) * rawY
                filteredGz = alpha * filteredGz + (1f - alpha) * rawZ
            }

            val planarMag = sqrt(filteredGx * filteredGx + filteredGy * filteredGy)
            if (planarMag < FLAT_THRESHOLD_MS2) {
                lastWasFlat = true
                return
            }
            lastWasFlat = false

            var angleDeg = Math.toDegrees(atan2(-filteredGx.toDouble(), filteredGy.toDouble())).toFloat()
            if (angleDeg < 0f) angleDeg += 360f

            val deltaFromCurrent = shortestAngularDistance(angleDeg, stableOrientationDeg.toFloat())
            if (deltaFromCurrent >= HYSTERESIS_SWITCH_DEG) {
                stableOrientationDeg = when {
                    angleDeg < 45f || angleDeg >= 315f -> 0
                    angleDeg < 135f -> 90
                    angleDeg < 225f -> 180
                    else -> 270
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun shortestAngularDistance(a: Float, b: Float): Float {
        val diff = abs(a - b) % 360f
        return if (diff > 180f) 360f - diff else diff
    }

    companion object {
        private const val FLAT_THRESHOLD_MS2 = 3.2f
        private const val HYSTERESIS_SWITCH_DEG = 63f

        fun orientationName(deviceOrientationDegrees: Int): String {
            val surfaceRot = CameraOrientation.deviceDegreesToSurfaceRotation(deviceOrientationDegrees)
            return CameraOrientation.surfaceRotationLabel(surfaceRot)
        }
    }
}

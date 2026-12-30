package com.velaraw.camera.camera

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.os.Build
import android.util.Range
import android.util.Size
import com.velaraw.camera.data.SensorDiagnostics

/**
 * Inspects back-facing Camera2 hardware characteristics, including API 31+ ultra-high-resolution
 * 64MP sensor streams (OV64B Quad-Bayer class on Snapdragon 695).
 */
data class CameraProfile(
    val cameraId: String,
    val characteristics: CameraCharacteristics,
    val sensorOrientation: Int,
    val lensFacing: Int,
    val activeArrayDefault: Rect,
    val activeArrayMaxRes: Rect?,
    val rawSizeDefault: Size?,
    val rawSizeMaxRes: Size?,
    val jpegSizeDefault: Size?,
    val jpegSizeMaxRes: Size?,
    val previewSize: Size,
    val diagnostics: SensorDiagnostics,
    val portraitJpegSize4x3: Size? = null,
    val portraitNative64MpSize: Size? = null,
    val portraitPhysicalCameraId: String? = null,
    val portraitUsesMaxResMap: Boolean = false
)

object CameraCapabilities {

    fun discoverPrimaryBackCamera(context: Context): CameraProfile? {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val backIds = manager.cameraIdList.filter { id ->
            val chars = manager.getCameraCharacteristics(id)
            chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }
        if (backIds.isEmpty()) return null

        // Prefer primary logical sensor with RAW capability and largest pixel count.
        val chosenId = backIds.maxByOrNull { id ->
            val chars = manager.getCameraCharacteristics(id)
            val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
            val hasRaw = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)
            val hasUltra = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR)
            val arr = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            val area = if (arr != null) arr.width().toLong() * arr.height().toLong() else 0L
            (if (hasRaw) 10_000_000_000L else 0L) +
                (if (hasUltra) 5_000_000_000L else 0L) +
                area
        } ?: backIds.first()

        val chars = manager.getCameraCharacteristics(chosenId)
        val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)

        val supportsRaw = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)
        val supportsUltraHighRes = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR)
        val supportsManualSensor = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)
        val supportsManualPostProcessing =
            caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING)

        val defaultMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val maxResMap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
        } else {
            null
        }

        val rawSizeDefault = defaultMap?.getOutputSizes(ImageFormat.RAW_SENSOR)
            ?.maxByOrNull { it.width.toLong() * it.height.toLong() }
        val rawSizeMaxRes = maxResMap?.getOutputSizes(ImageFormat.RAW_SENSOR)
            ?.maxByOrNull { it.width.toLong() * it.height.toLong() }

        val jpegSizeDefault = defaultMap?.getOutputSizes(ImageFormat.JPEG)
            ?.maxByOrNull { it.width.toLong() * it.height.toLong() }
        val jpegSizeMaxRes = maxResMap?.getOutputSizes(ImageFormat.JPEG)
            ?.maxByOrNull { it.width.toLong() * it.height.toLong() }

        val previewSize = choosePreviewSize(
            defaultMap?.getOutputSizes(android.graphics.SurfaceTexture::class.java)
        )

        val activeArrayDefault = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            ?: Rect(0, 0, rawSizeDefault?.width ?: jpegSizeDefault?.width ?: 4624, rawSizeDefault?.height ?: jpegSizeDefault?.height ?: 3468)

        val activeArrayMaxRes = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE_MAXIMUM_RESOLUTION)
        } else {
            null
        }

        val isoRangeObj: Range<Int>? = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val isoRange = if (isoRangeObj != null) isoRangeObj.lower..isoRangeObj.upper else 100..3200

        val expRangeObj: Range<Long>? = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val minExpNs = expRangeObj?.lower ?: 250_000L
        val maxExpNs = (expRangeObj?.upper ?: 1_000_000_000L).coerceAtLeast(minExpNs)

        val evRangeObj: Range<Int>? = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)
        val evStepRational = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)
        val evStepFloat = evStepRational?.toFloat()?.takeIf { it > 0f } ?: (1f / 3f)
        val evRangeSteps = if (evRangeObj != null) evRangeObj.lower..evRangeObj.upper else -9..9

        val minFocusDistance = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        val zoomRange = chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
        val maxZoomRatio = zoomRange?.upper
            ?: chars.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM)
            ?: 4f

        val apertures = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)
        val physicalAperture = apertures?.firstOrNull() ?: 1.7f
        val focalLengths = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
        val focalLengthMm = focalLengths?.firstOrNull() ?: 4.7f

        val availableToneModes = chars.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES) ?: IntArray(0)
        val supportsManualToneCurve = availableToneModes.contains(CameraMetadata.TONEMAP_MODE_CONTRAST_CURVE)

        val availableEdgeModes = chars.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES) ?: IntArray(0)
        val supportsEdgeOff = availableEdgeModes.contains(CameraMetadata.EDGE_MODE_OFF)

        val supportsFlash = chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        val sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val lensFacing = chars.get(CameraCharacteristics.LENS_FACING) ?: CameraCharacteristics.LENS_FACING_BACK

        val hwLevel = when (chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)) {
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3 (Full RAW+)"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL (Manual + RAW)"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
            else -> "EXTERNAL"
        }

        val pixelArraySize = chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val activeArraySize = Size(activeArrayDefault.width(), activeArrayDefault.height())
        val maxYuvSize = defaultMap?.getOutputSizes(ImageFormat.YUV_420_888)
            ?.maxByOrNull { it.width.toLong() * it.height.toLong() }
        val focalList = focalLengths?.toList() ?: emptyList()

        // Prefer full native RAW_SENSOR (16.0MP 4624x3468) over capped 8MP YUV/JPEG streams.
        val portraitProbe = probePortrait4x3Stream(manager, chosenId, chars, backIds)
        val hasNative64 = portraitProbe.native64MpSize != null
        val portraitClassLabel = when {
            supportsRaw && rawSizeMaxRes != null && isNative64MpClass(rawSizeMaxRes) ->
                "${formatMegapixels(rawSizeMaxRes)} RAW_SENSOR"
            supportsRaw && rawSizeDefault != null ->
                "${formatMegapixels(rawSizeDefault)} RAW_SENSOR"
            hasNative64 -> "Native 64MP (${formatMegapixels(portraitProbe.native64MpSize)})"
            portraitProbe.bestDefault4x3 != null ->
                "Fallback JPEG ${formatMegapixels(portraitProbe.bestDefault4x3)}"
            else -> "Default Stream Fallback"
        }

        val diagnostics = SensorDiagnostics(
            cameraId = chosenId,
            hardwareLevelLabel = hwLevel,
            supportsRaw = supportsRaw && rawSizeDefault != null,
            supportsUltraHighRes = supportsUltraHighRes && (rawSizeMaxRes != null || jpegSizeMaxRes != null),
            supportsManualSensor = supportsManualSensor,
            supportsManualPostProcessing = supportsManualPostProcessing,
            supportsManualToneCurve = supportsManualToneCurve,
            supportsEdgeOff = supportsEdgeOff,
            supportsFlash = supportsFlash,
            defaultRawSize = rawSizeDefault,
            maxResRawSize = rawSizeMaxRes,
            defaultJpegSize = jpegSizeDefault,
            maxResJpegSize = jpegSizeMaxRes,
            isoRange = isoRange,
            minExposureNs = minExpNs,
            maxExposureNs = maxExpNs,
            minFocusDistance = minFocusDistance,
            maxZoomRatio = maxZoomRatio,
            evStepFloat = evStepFloat,
            evRangeSteps = evRangeSteps,
            physicalAperture = physicalAperture,
            focalLengthMm = focalLengthMm,
            pixelArraySize = pixelArraySize,
            activeArraySize = activeArraySize,
            maxYuvSize = maxYuvSize,
            allBackCameraIds = backIds,
            physicalCameraIds = chars.physicalCameraIds.toList(),
            availableFocalLengthsMm = focalList,
            native64MpPortraitAccessible = hasNative64,
            portraitStreamClassLabel = portraitClassLabel
        )

        return CameraProfile(
            cameraId = chosenId,
            characteristics = chars,
            sensorOrientation = sensorOrientation,
            lensFacing = lensFacing,
            activeArrayDefault = activeArrayDefault,
            activeArrayMaxRes = activeArrayMaxRes,
            rawSizeDefault = rawSizeDefault,
            rawSizeMaxRes = rawSizeMaxRes,
            jpegSizeDefault = jpegSizeDefault,
            jpegSizeMaxRes = jpegSizeMaxRes,
            previewSize = previewSize,
            diagnostics = diagnostics,
            portraitJpegSize4x3 = portraitProbe.bestDefault4x3,
            portraitNative64MpSize = portraitProbe.native64MpSize,
            portraitPhysicalCameraId = portraitProbe.physicalCameraId,
            portraitUsesMaxResMap = portraitProbe.usesMaxResMap
        )
    }

    private data class PortraitStreamProbe(
        val bestDefault4x3: Size?,
        val native64MpSize: Size?,
        val physicalCameraId: String?,
        val usesMaxResMap: Boolean
    )

    private fun probePortrait4x3Stream(
        manager: CameraManager,
        primaryId: String,
        primaryChars: CameraCharacteristics,
        backIds: List<String>
    ): PortraitStreamProbe {
        val primaryDefaultMap = primaryChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val primaryMaxResMap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            primaryChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
        } else null

        val primaryDefault4x3 = selectLargest4x3(primaryDefaultMap?.getOutputSizes(ImageFormat.JPEG))
        val primaryMaxRes4x3 = selectLargest4x3(primaryMaxResMap?.getOutputSizes(ImageFormat.JPEG))

        // Prefer primary logical sensor's own 4:3 native 64MP stream first (default map, then max-res map).
        if (isNative64MpClass(primaryDefault4x3)) {
            return PortraitStreamProbe(
                bestDefault4x3 = primaryDefault4x3,
                native64MpSize = primaryDefault4x3,
                physicalCameraId = null,
                usesMaxResMap = false
            )
        }
        if (isNative64MpClass(primaryMaxRes4x3)) {
            return PortraitStreamProbe(
                bestDefault4x3 = primaryDefault4x3,
                native64MpSize = primaryMaxRes4x3,
                physicalCameraId = null,
                usesMaxResMap = true
            )
        }

        // Next inspect all physical camera IDs exposed under the primary logical camera.
        val physicalIds = primaryChars.physicalCameraIds
        for (physId in physicalIds) {
            val pChars = runCatching { manager.getCameraCharacteristics(physId) }.getOrNull() ?: continue
            val pDef = pChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val pMax = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                pChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
            } else null
            val pDef64 = selectLargest4x3(pDef?.getOutputSizes(ImageFormat.JPEG))
            if (isNative64MpClass(pDef64)) {
                return PortraitStreamProbe(
                    bestDefault4x3 = primaryDefault4x3 ?: pDef64,
                    native64MpSize = pDef64,
                    physicalCameraId = physId,
                    usesMaxResMap = false
                )
            }
            val pMax64 = selectLargest4x3(pMax?.getOutputSizes(ImageFormat.JPEG))
            if (isNative64MpClass(pMax64)) {
                return PortraitStreamProbe(
                    bestDefault4x3 = primaryDefault4x3 ?: pMax64,
                    native64MpSize = pMax64,
                    physicalCameraId = physId,
                    usesMaxResMap = true
                )
            }
        }

        // Finally probe remaining back-facing logical camera IDs for any exposed 64MP 4:3 stream
        // (recorded for diagnostic fallback; only attach physical sub-ID when part of primaryChars.physicalCameraIds).
        for (id in backIds) {
            if (id == primaryId) continue
            val oChars = runCatching { manager.getCameraCharacteristics(id) }.getOrNull() ?: continue
            val oDef = oChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val oMax = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                oChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
            } else null
            val oDef64 = selectLargest4x3(oDef?.getOutputSizes(ImageFormat.JPEG))
            if (isNative64MpClass(oDef64) && oChars.physicalCameraIds.isEmpty() && primaryDefault4x3 == null) {
                return PortraitStreamProbe(
                    bestDefault4x3 = oDef64,
                    native64MpSize = oDef64,
                    physicalCameraId = null,
                    usesMaxResMap = false
                )
            }
            val oMax64 = selectLargest4x3(oMax?.getOutputSizes(ImageFormat.JPEG))
            if (isNative64MpClass(oMax64) && physicalIds.contains(id)) {
                return PortraitStreamProbe(
                    bestDefault4x3 = primaryDefault4x3,
                    native64MpSize = oMax64,
                    physicalCameraId = id,
                    usesMaxResMap = true
                )
            }
        }

        return PortraitStreamProbe(
            bestDefault4x3 = primaryDefault4x3,
            native64MpSize = null,
            physicalCameraId = null,
            usesMaxResMap = false
        )
    }

    fun isFourByThree(size: Size?): Boolean {
        if (size == null || size.width <= 0 || size.height <= 0) return false
        val longSide = maxOf(size.width, size.height).toFloat()
        val shortSide = minOf(size.width, size.height).toFloat()
        val ratio = longSide / shortSide
        return kotlin.math.abs(ratio - (4f / 3f)) <= 0.04f
    }

    fun isNative64MpClass(size: Size?): Boolean {
        if (size == null || !isFourByThree(size)) return false
        val area = size.width.toLong() * size.height.toLong()
        return area >= 48_000_000L
    }

    private fun selectLargest4x3(sizes: Array<Size>?): Size? {
        if (sizes.isNullOrEmpty()) return null
        return sizes.filter { isFourByThree(it) }
            .maxByOrNull { it.width.toLong() * it.height.toLong() }
    }

    private fun choosePreviewSize(sizes: Array<Size>?): Size {
        if (sizes.isNullOrEmpty()) return Size(1440, 1080)
        // Prefer 4:3 full-sensor readout around 1440x1080 or 1600x1200 for sharp focus peaking and fast UI compositing.
        val fourThree = sizes.filter {
            val r = it.width.toFloat() / it.height.toFloat()
            kotlin.math.abs(r - (4f / 3f)) < 0.05f && it.width in 1024..1920
        }.sortedByDescending { it.width }
        return fourThree.firstOrNull()
            ?: sizes.filter { it.width <= 1920 && it.height <= 1440 }
                .maxByOrNull { it.width.toLong() * it.height.toLong() }
            ?: Size(1280, 960)
    }

    fun formatMegapixels(size: Size?): String {
        if (size == null) return "N/A"
        val mp = (size.width.toLong() * size.height.toLong()) / 1_000_000.0
        return String.format("%.1fMP (%dx%d)", mp, size.width, size.height)
    }
}

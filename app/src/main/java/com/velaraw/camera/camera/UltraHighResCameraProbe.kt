package com.velaraw.camera.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build
import android.util.Size
import androidx.exifinterface.media.ExifInterface
import com.velaraw.camera.data.FocalPreset
import java.io.ByteArrayInputStream
import kotlin.math.roundToInt

/**
 * Compact probe for unlocking native 64MP (`>= 32 MP` JPEG) capture on OxygenOS 14 / Snapdragon 695
 * plus zero-OOM `BitmapRegionDecoder` ROI cropping for both 64MP and 16MP frames.
 */
object UltraHighResCameraProbe {

    const val MIN_HIGH_RES_PIXELS = 32_000_000L
    const val DAYLIGHT_MAX_ISO = 250

    enum class Path {
        PATH_A_MAX_RES_MAP,
        PATH_B_STANDARD_HIGH_RES,
        PATH_C_PROBED_REAR_ID,
        FALLBACK_16MP
    }

    data class ProbeResult(
        val path: Path,
        val cameraId: String,
        val jpegSize: Size?,
        val usesMaxResMap: Boolean
    ) {
        val has64Mp: Boolean get() = path != Path.FALLBACK_16MP && jpegSize != null
        val label: String
            get() = when (path) {
                Path.PATH_A_MAX_RES_MAP -> "Path A · Max-Res ${formatMp(jpegSize)}"
                Path.PATH_B_STANDARD_HIGH_RES -> "Path B · Std/Hi-Res ${formatMp(jpegSize)}"
                Path.PATH_C_PROBED_REAR_ID -> "Path C · Rear ID $cameraId ${formatMp(jpegSize)}"
                Path.FALLBACK_16MP -> "16MP Fallback"
            }
    }

    data class CropRegion(
        val left: Int,
        val top: Int,
        val right: Int,
        val bottom: Int,
        val sampleSize: Int
    ) {
        val width: Int get() = (right - left).coerceAtLeast(1)
        val height: Int get() = (bottom - top).coerceAtLeast(1)
    }

    fun shouldUse64MpDaylight(has64MpPath: Boolean, lastPreviewIso: Int): Boolean {
        return has64MpPath && lastPreviewIso in 1..DAYLIGHT_MAX_ISO
    }

    fun probe(context: Context, primaryCameraId: String): ProbeResult {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager

        // Path A: API 31+ ULTRA_HIGH_RESOLUTION_SENSOR + SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val chars = manager.getCameraCharacteristics(primaryCameraId)
                val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                if (caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR)) {
                    val maxMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
                    val best = maxMap?.getOutputSizes(ImageFormat.JPEG)
                        ?.filter { it.area() >= MIN_HIGH_RES_PIXELS }
                        ?.maxByOrNull { it.area() }
                    if (best != null) {
                        return ProbeResult(Path.PATH_A_MAX_RES_MAP, primaryCameraId, best, usesMaxResMap = true)
                    }
                }
            }
        }

        // Path B: Standard & High-Resolution output maps on primary camera
        runCatching {
            val chars = manager.getCameraCharacteristics(primaryCameraId)
            val stdMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val candidates = buildList {
                stdMap?.getOutputSizes(ImageFormat.JPEG)?.let { addAll(it) }
                stdMap?.getHighResolutionOutputSizes(ImageFormat.JPEG)?.let { addAll(it) }
            }
            val best = candidates.filter { it.area() >= MIN_HIGH_RES_PIXELS }.maxByOrNull { it.area() }
            if (best != null) {
                return ProbeResult(Path.PATH_B_STANDARD_HIGH_RES, primaryCameraId, best, usesMaxResMap = false)
            }
        }

        // Path C: Safely probe rear camera IDs "0".."6" for >= 32 MP JPEG
        for (i in 0..6) {
            val id = i.toString()
            if (id == primaryCameraId) continue
            val hit = runCatching {
                val chars = manager.getCameraCharacteristics(id)
                if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) {
                    return@runCatching null
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                    if (caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR)) {
                        val maxMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
                        val ultraBest = maxMap?.getOutputSizes(ImageFormat.JPEG)
                            ?.filter { it.area() >= MIN_HIGH_RES_PIXELS }
                            ?.maxByOrNull { it.area() }
                        if (ultraBest != null) {
                            return@runCatching ProbeResult(Path.PATH_C_PROBED_REAR_ID, id, ultraBest, usesMaxResMap = true)
                        }
                    }
                }
                val stdMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                val stdBest = buildList {
                    stdMap?.getOutputSizes(ImageFormat.JPEG)?.let { addAll(it) }
                    stdMap?.getHighResolutionOutputSizes(ImageFormat.JPEG)?.let { addAll(it) }
                }.filter { it.area() >= MIN_HIGH_RES_PIXELS }.maxByOrNull { it.area() }
                stdBest?.let { ProbeResult(Path.PATH_C_PROBED_REAR_ID, id, it, usesMaxResMap = false) }
            }.getOrNull()
            if (hit != null) return hit
        }

        return ProbeResult(Path.FALLBACK_16MP, primaryCameraId, null, usesMaxResMap = false)
    }

    /**
     * Pure-Kotlin zero-OOM crop geometry for 64MP JPEG (`9248×6936` or rotated):
     * - `1x`: full frame, `inSampleSize = 2` -> `3468×4624` (`16 MP` supersampled)
     * - `2x`: center 50% ROI, `inSampleSize = 1` -> `3468×4624` (`16 MP` native, zero upscaling)
     * - `3x`: center 33.3% ROI, `inSampleSize = 1` -> `2312×3082` (`7.1 MP` native, zero upscaling)
     */
    fun computeCropRegion(
        rawW: Int,
        rawH: Int,
        preset: FocalPreset,
        is64MpSource: Boolean
    ): CropRegion {
        val w = rawW.coerceAtLeast(1)
        val h = rawH.coerceAtLeast(1)
        return when (preset) {
            FocalPreset.WIDE_1X -> CropRegion(
                left = 0,
                top = 0,
                right = w,
                bottom = h,
                sampleSize = if (is64MpSource) 2 else 1
            )
            FocalPreset.STANDARD_2X -> {
                val cw = (w * 0.5f).toInt().coerceIn(1, w) and 1.inv().let { if (w >= 2) it else 0.inv() }
                val ch = (h * 0.5f).toInt().coerceIn(1, h) and 1.inv().let { if (h >= 2) it else 0.inv() }
                val safeW = cw.coerceAtLeast(1)
                val safeH = ch.coerceAtLeast(1)
                val left = ((w - safeW) / 2).coerceIn(0, w - safeW)
                val top = ((h - safeH) / 2).coerceIn(0, h - safeH)
                CropRegion(left, top, left + safeW, top + safeH, sampleSize = 1)
            }
            FocalPreset.PORTRAIT_3X -> {
                val rawCw = (w / 3f).toInt().coerceIn(1, w)
                val rawCh = (h / 3f).toInt().coerceIn(1, h)
                val safeW = (if (rawCw >= 2) rawCw and 1.inv() else rawCw).coerceAtLeast(1)
                val safeH = (if (rawCh >= 2) rawCh and 1.inv() else rawCh).coerceAtLeast(1)
                val left = ((w - safeW) / 2).coerceIn(0, w - safeW)
                val top = ((h - safeH) / 2).coerceIn(0, h - safeH)
                CropRegion(left, top, left + safeW, top + safeH, sampleSize = 1)
            }
        }
    }

    /**
     * Decodes ONLY the cropped ROI from 64MP or 16MP JPEG bytes via `BitmapRegionDecoder`
     * (NEVER allocates a full `9248×6936` `ARGB_8888` bitmap in heap), then rotates upright.
     */
    fun decodeAndCropZeroOom(
        jpegBytes: ByteArray,
        preset: FocalPreset,
        expectedRotationDegrees: Int,
        is64MpSource: Boolean
    ): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size, bounds)
        val rawW = bounds.outWidth
        val rawH = bounds.outHeight
        if (rawW <= 0 || rawH <= 0) return null

        val treatAs64 = is64MpSource || (rawW.toLong() * rawH.toLong() >= MIN_HIGH_RES_PIXELS)
        val region = computeCropRegion(rawW, rawH, preset, is64MpSource = treatAs64)

        val exifOrientation = runCatching {
            ExifInterface(ByteArrayInputStream(jpegBytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_UNDEFINED
            )
        }.getOrDefault(ExifInterface.ORIENTATION_UNDEFINED)
        val rotationDeg = CameraOrientation.resolveFallbackJpegRotation(
            exifOrientation = exifOrientation,
            expectedSpecRotationDegrees = expectedRotationDegrees,
            rawWidth = rawW,
            rawHeight = rawH
        )

        val decoded = if (region.left == 0 && region.top == 0 && region.right == rawW && region.bottom == rawH) {
            val opts = BitmapFactory.Options().apply {
                inSampleSize = region.sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size, opts)
        } else {
            val opts = BitmapFactory.Options().apply {
                inSampleSize = region.sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            runCatching {
                val decoder = BitmapRegionDecoder.newInstance(ByteArrayInputStream(jpegBytes))
                    ?: return@runCatching null
                try {
                    decoder.decodeRegion(Rect(region.left, region.top, region.right, region.bottom), opts)
                } finally {
                    decoder.recycle()
                }
            }.getOrNull()
        }

        if (decoded == null) {
            // Safe bounded fallback
            return RawCaptureProcessor.decodeJpegUpright(
                bytes = jpegBytes,
                expectedRotationDegrees = expectedRotationDegrees,
                maxLongEdge = if (treatAs64) 4624 else null
            )
        }
        return RawCaptureProcessor.rotateBitmap(decoded, rotationDeg)
    }

    private fun Size.area(): Long = width.toLong() * height.toLong()

    private fun formatMp(size: Size?): String = if (size == null) "--" else
        String.format(java.util.Locale.US, "%.0fMP (%dx%d)", (size.width.toLong() * size.height.toLong()) / 1_000_000.0, size.width, size.height)
}

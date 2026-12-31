package com.velaraw.camera.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ExifInterface
import android.util.Size
import com.velaraw.camera.data.FocalPreset
import java.io.OutputStream
import java.nio.ByteBuffer
import kotlin.math.roundToInt

/**
 * Handles linear Bayer DNG creation via android.hardware.camera2.DngCreator and
 * neutral sRGB companion image rotation + focal cropping (1x, 2x, 3x).
 */
object RawCaptureProcessor {

    fun writeDngFromImage(
        characteristics: CameraCharacteristics,
        captureResult: TotalCaptureResult,
        rawImage: Image,
        orientationDegrees: Int,
        outputStream: OutputStream
    ) {
        val planeBuf = rawImage.planes.getOrNull(0)?.buffer
            ?: throw IllegalStateException("RAW_SENSOR Image has no plane 0 buffer")
        planeBuf.rewind()
        try {
            DngCreator(characteristics, captureResult).use { creator ->
                creator.setOrientation(toExifOrientation(orientationDegrees))
                creator.setDescription("Vela Raw — Cinema-Flat Linear DNG")
                creator.writeImage(outputStream, rawImage)
                outputStream.flush()
            }
        } catch (_: IllegalArgumentException) {
            // Device HAL omitted DngCreator-required tags (e.g., CalibrationIlluminant1 0xc65a):
            // write a spec-compliant untouched 16-bit linear DNG 1.4 TIFF instead.
            planeBuf.rewind()
            DngFallbackWriter.writeFromRawImage(
                characteristics = characteristics,
                captureResult = captureResult,
                rawImage = rawImage,
                orientationDegrees = orientationDegrees,
                outputStream = outputStream
            )
        }
    }

    fun writeDngFromMergedBuffer(
        characteristics: CameraCharacteristics,
        captureResult: TotalCaptureResult,
        mergedBuffer: ByteBuffer,
        size: Size,
        orientationDegrees: Int,
        outputStream: OutputStream
    ) {
        mergedBuffer.rewind()
        try {
            DngCreator(characteristics, captureResult).use { creator ->
                creator.setOrientation(toExifOrientation(orientationDegrees))
                creator.setDescription("Vela Raw — 4-Frame CFA-Safe Linear DNG")
                creator.writeByteBuffer(outputStream, size, mergedBuffer, 0L)
                outputStream.flush()
            }
        } catch (_: IllegalArgumentException) {
            mergedBuffer.rewind()
            DngFallbackWriter.writeFromByteBuffer(
                characteristics = characteristics,
                captureResult = captureResult,
                rawBuffer = mergedBuffer,
                width = size.width,
                height = size.height,
                rowStrideBytes = size.width * 2,
                pixelStrideBytes = 2,
                orientationDegrees = orientationDegrees,
                outputStream = outputStream
            )
        }
    }

    fun decodeJpegToNeutralBitmap(
        bytes: ByteArray,
        rotationDegrees: Int,
        maxLongEdge: Int? = null
    ): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        var sample = 1
        if (maxLongEdge != null) {
            val maxDim = maxOf(bounds.outWidth, bounds.outHeight)
            while (maxDim / sample > maxLongEdge * 2) {
                sample *= 2
            }
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val rawBmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts) ?: return null
        return rotateBitmap(rawBmp, rotationDegrees)
    }

    fun decodeJpegUpright(
        bytes: ByteArray,
        expectedRotationDegrees: Int,
        maxLongEdge: Int? = null
    ): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        val rawW = bounds.outWidth.coerceAtLeast(1)
        val rawH = bounds.outHeight.coerceAtLeast(1)
        var sample = 1
        if (maxLongEdge != null) {
            val maxDim = maxOf(rawW, rawH)
            while (maxDim / sample > maxLongEdge * 2) {
                sample *= 2
            }
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val rawBmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts) ?: return null

        val exifOrientation = runCatching {
            androidx.exifinterface.media.ExifInterface(java.io.ByteArrayInputStream(bytes))
                .getAttributeInt(
                    androidx.exifinterface.media.ExifInterface.TAG_ORIENTATION,
                    androidx.exifinterface.media.ExifInterface.ORIENTATION_UNDEFINED
                )
        }.getOrDefault(androidx.exifinterface.media.ExifInterface.ORIENTATION_UNDEFINED)

        val matrix = Matrix()
        var needsTransform = true
        when (exifOrientation) {
            androidx.exifinterface.media.ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            androidx.exifinterface.media.ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            androidx.exifinterface.media.ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            androidx.exifinterface.media.ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
            else -> {
                val deg = CameraOrientation.resolveFallbackJpegRotation(
                    exifOrientation = exifOrientation,
                    expectedSpecRotationDegrees = expectedRotationDegrees,
                    rawWidth = rawW,
                    rawHeight = rawH
                )
                if (deg != 0) matrix.postRotate(deg.toFloat()) else needsTransform = false
            }
        }

        if (!needsTransform) return rawBmp
        val transformed = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true)
        if (transformed !== rawBmp) {
            rawBmp.recycle()
        }
        return transformed
    }

    fun rotateBitmap(bitmap: Bitmap, degrees: Int): Bitmap {
        val normalized = ((degrees % 360) + 360) % 360
        if (normalized == 0) return bitmap
        val matrix = Matrix().apply { postRotate(normalized.toFloat()) }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) {
            bitmap.recycle()
        }
        return rotated
    }

    /**
     * Applies exact center-crop framing for 1x (26mm), 2x (52mm), or 3x (78mm) when the HAL
     * did not already bake the crop region into the delivered stream.
     */
    fun centerCropForFocal(bitmap: Bitmap, preset: FocalPreset, alreadyAppliedZoom: Float): Bitmap {
        val neededRatio = (preset.multiplier / alreadyAppliedZoom.coerceAtLeast(1f)).coerceAtLeast(1f)
        if (neededRatio <= 1.03f) return bitmap

        val cropW = (bitmap.width / neededRatio).roundToInt().coerceIn(64, bitmap.width)
        val cropH = (bitmap.height / neededRatio).roundToInt().coerceIn(64, bitmap.height)
        val left = ((bitmap.width - cropW) / 2).coerceAtLeast(0)
        val top = ((bitmap.height - cropH) / 2).coerceAtLeast(0)

        return Bitmap.createBitmap(bitmap, left, top, cropW, cropH)
    }

    /**
     * Native flagship portrait output tiers matching Qualcomm Spectra ISP crop quality:
     * - `1x` (26mm): 16 MP (`3468×4624` portrait / `4624×3468` landscape)
     * - `2x` (50mm): 12 MP (`3000×4000` portrait / `4000×3000` landscape)
     * - `3x` (78mm):  8 MP (`2448×3264` portrait / `3264×2448` landscape)
     */
    fun portraitTierOutputSize(preset: FocalPreset, isPortraitOrientation: Boolean): Pair<Int, Int> {
        val (shortEdge, longEdge) = when (preset) {
            FocalPreset.WIDE_1X -> 3468 to 4624
            FocalPreset.STANDARD_2X -> 3000 to 4000
            FocalPreset.PORTRAIT_3X -> 2448 to 3264
        }
        return if (isPortraitOrientation) shortEdge to longEdge else longEdge to shortEdge
    }

    fun scaleToPortraitTier(bitmap: Bitmap, preset: FocalPreset): Bitmap {
        val isPortrait = bitmap.height >= bitmap.width
        val (targetW, targetH) = portraitTierOutputSize(preset, isPortrait)
        if (bitmap.width == targetW && bitmap.height == targetH) return bitmap
        val scaled = Bitmap.createScaledBitmap(bitmap, targetW, targetH, true)
        if (scaled !== bitmap && !bitmap.isRecycled) {
            bitmap.recycle()
        }
        return scaled
    }

    fun toExifOrientation(degrees: Int): Int = CameraOrientation.toExifOrientation(degrees)
}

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
        DngCreator(characteristics, captureResult).use { creator ->
            creator.setOrientation(toExifOrientation(orientationDegrees))
            creator.setDescription("Vela Raw — Cinema-Flat Linear DNG")
            creator.writeImage(outputStream, rawImage)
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
        DngCreator(characteristics, captureResult).use { creator ->
            creator.setOrientation(toExifOrientation(orientationDegrees))
            creator.setDescription("Vela Raw — 4-Frame CFA-Safe Linear DNG")
            creator.writeByteBuffer(outputStream, size, mergedBuffer, 0L)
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
     * did not already bake the crop region into the delivered stream (common on max-res 64MP reads).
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

    fun toExifOrientation(degrees: Int): Int {
        return when (((degrees % 360) + 360) % 360) {
            90 -> ExifInterface.ORIENTATION_ROTATE_90
            180 -> ExifInterface.ORIENTATION_ROTATE_180
            270 -> ExifInterface.ORIENTATION_ROTATE_270
            else -> ExifInterface.ORIENTATION_NORMAL
        }
    }
}

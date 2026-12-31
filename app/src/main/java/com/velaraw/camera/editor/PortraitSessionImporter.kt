package com.velaraw.camera.editor

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import com.velaraw.camera.data.DepthQualityMode
import com.velaraw.camera.portrait.PortraitDepthEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.UUID

/**
 * Imports any photo from the Android Gallery into a non-destructive Vela Portrait Editor session
 * by running the exact same ~1s parallel ML Kit + DA-V2 Small INT8 + Guided Filter pipeline.
 */
object PortraitSessionImporter {

    private const val MAX_IMPORT_LONG_EDGE = 4624

    suspend fun importFromUri(
        context: Context,
        uri: Uri,
        depthEngine: PortraitDepthEngine,
        defaultAperture: Float,
        edgeRefinementStrength: Float,
        depthQualityMode: DepthQualityMode,
        lutIntensity: Float,
        maxSessionsCap: Int
    ): String? = withContext(Dispatchers.Default) {
        val upright = decodeUprightBounded(context, uri, MAX_IMPORT_LONG_EDGE) ?: return@withContext null
        try {
            val depthRes = depthEngine.computeDepthMap(
                source = upright,
                edgeRefinementStrength = edgeRefinementStrength,
                maxWorkEdge = 1024,
                fStop = defaultAperture,
                tapFocusNorm = null,
                rotationDegrees = 0,
                depthInputLongEdge = 336,
                depthQualityMode = depthQualityMode
            )
            val invDepth = depthRes.refinedDepth ?: depthRes.depthMap
            val matte = depthRes.subjectMatte ?: FloatArray(depthRes.width * depthRes.height)
            val sessionId = "imp_${UUID.randomUUID().toString().take(12)}"
            val state = PortraitSessionStore.PortraitEditState(
                sessionId = sessionId,
                createdAtMs = System.currentTimeMillis(),
                lensLabel = "Gallery Import",
                width = upright.width,
                height = upright.height,
                focusX = depthRes.positivePromptNorm?.first ?: 0.5f,
                focusY = depthRes.positivePromptNorm?.second ?: 0.45f,
                selectedSubjectId = depthRes.selectedSubjectId,
                focalDepth = depthRes.focalDepth,
                fStop = defaultAperture,
                lutIntensity = lutIntensity.coerceIn(0f, 1f),
                hasBrushEdits = false,
                latestLumoUri = uri.toString(),
                iso = 100,
                exposureTimeNs = 16_666_667L,
                focalEquivMm = 50
            )
            PortraitSessionStore.saveNewSession(
                context = context,
                state = state,
                sharpSource = upright,
                depthNorm = invDepth,
                subjectMatte = matte,
                subjectIds = depthRes.subjectIds,
                dmW = depthRes.width,
                dmH = depthRes.height,
                maxSessionsCap = maxSessionsCap
            )
            sessionId
        } finally {
            if (!upright.isRecycled) upright.recycle()
        }
    }

    private fun decodeUprightBounded(context: Context, uri: Uri, maxLongEdge: Int): Bitmap? = runCatching {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, bounds)
        }
        val maxDim = maxOf(bounds.outWidth, bounds.outHeight)
        if (maxDim <= 0) return null

        var sample = 1
        while (maxDim / (sample * 2) >= maxLongEdge) sample *= 2

        val exifDeg = runCatching {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                val exif = ExifInterface(stream)
                when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270
                    else -> 0
                }
            } ?: 0
        }.getOrDefault(0)

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null

        val rotated = if (exifDeg != 0) {
            val mat = Matrix().apply { postRotate(exifDeg.toFloat()) }
            val r = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, mat, true)
            if (r !== raw) raw.recycle()
            r
        } else raw

        val curMax = maxOf(rotated.width, rotated.height)
        if (curMax > maxLongEdge) {
            val scale = maxLongEdge.toFloat() / curMax.toFloat()
            val tw = (rotated.width * scale).toInt().coerceAtLeast(64)
            val th = (rotated.height * scale).toInt().coerceAtLeast(64)
            val scaled = Bitmap.createScaledBitmap(rotated, tw, th, true)
            if (scaled !== rotated) rotated.recycle()
            scaled
        } else rotated
    }.getOrNull()
}

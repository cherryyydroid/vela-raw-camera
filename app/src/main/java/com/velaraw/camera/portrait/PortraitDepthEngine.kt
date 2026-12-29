package com.velaraw.camera.portrait

import android.graphics.Bitmap
import android.media.FaceDetector
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Produces a continuous float depth map ([0f..1f] where 1f = in-focus subject plane,
 * 0f = far background) using:
 * 1. ML Kit Subject Segmentation continuous foreground confidence mask (NOT binary cutout)
 * 2. Progressive optical depth-gradient synthesis (ground-plane & radial falloff)
 * 3. Guided-filter alpha-matting edge refinement for stray hair, ears, and glasses
 * 4. Pure-Kotlin fallback estimator (face + focus gradient + radial depth) when Play Services
 *    model download is pending/offline so 3x Portrait always delivers clean results.
 */
class PortraitDepthEngine {

    data class DepthResult(
        val depthMap: FloatArray,
        val width: Int,
        val height: Int,
        val usedMlKit: Boolean
    ) {
        fun toGrayscaleBitmap(): Bitmap {
            val pixels = IntArray(width * height) { i ->
                val v = (depthMap[i].coerceIn(0f, 1f) * 255f).toInt()
                (0xFF shl 24) or (v shl 16) or (v shl 8) or v
            }
            return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        }
    }

    private val segmenter by lazy {
        val options = SubjectSegmenterOptions.Builder()
            .enableForegroundConfidenceMask()
            .build()
        SubjectSegmentation.getClient(options)
    }

    suspend fun computeDepthMap(
        source: Bitmap,
        edgeRefinementStrength: Float,
        maxWorkEdge: Int = 640
    ): DepthResult = withContext(Dispatchers.Default) {
        val safeEdge = maxWorkEdge.coerceIn(320, 1440)
        val scale = (safeEdge.toFloat() / maxOf(source.width, source.height)).coerceAtMost(1f)
        val w = (source.width * scale).toInt().coerceAtLeast(64)
        val h = (source.height * scale).toInt().coerceAtLeast(64)
        val workBitmap = if (scale < 0.99f) {
            Bitmap.createScaledBitmap(source, w, h, true)
        } else {
            source
        }

        var usedMlKit = false
        val coarseConfidence: FloatArray = runCatching {
            val input = InputImage.fromBitmap(workBitmap, 0)
            val result = segmenter.process(input).await()
            val maskBuf = result.foregroundConfidenceMask
            if (maskBuf != null) {
                maskBuf.rewind()
                val arr = FloatArray(w * h)
                val limit = minOf(arr.size, maskBuf.remaining())
                for (i in 0 until limit) {
                    arr[i] = maskBuf.get().coerceIn(0f, 1f)
                }
                // Check mask has real foreground variance; otherwise augment with optical fallback.
                val mean = arr.average().toFloat()
                if (mean in 0.02f..0.97f) {
                    usedMlKit = true
                    arr
                } else {
                    estimateFallbackDepth(workBitmap, w, h)
                }
            } else {
                estimateFallbackDepth(workBitmap, w, h)
            }
        }.getOrElse {
            estimateFallbackDepth(workBitmap, w, h)
        }

        // Convert binary-ish confidence into a smooth, progressive optical depth field.
        val continuousField = synthesizeProgressiveDepth(coarseConfidence, w, h, usedMlKit)

        // Edge-aware alpha matting via He et al. Guided Image Filter.
        val refined = GuidedFilterRefiner.refine(
            guideBitmap = workBitmap,
            rawMask = continuousField,
            width = w,
            height = h,
            strength = edgeRefinementStrength
        )

        if (workBitmap !== source) {
            workBitmap.recycle()
        }

        DepthResult(
            depthMap = refined,
            width = w,
            height = h,
            usedMlKit = usedMlKit
        )
    }

    /**
     * Softly modulates background depth with vertical ground-plane continuity so floor/shoulders
     * transition smoothly rather than looking like a flat cardboard cutout.
     */
    private fun synthesizeProgressiveDepth(
        confidence: FloatArray,
        w: Int,
        h: Int,
        fromMlKit: Boolean
    ): FloatArray {
        val out = FloatArray(w * h)
        for (y in 0 until h) {
            val ny = y.toFloat() / (h - 1).coerceAtLeast(1)
            // Background upper regions appear optically farther than lower foreground plane.
            val verticalNearness = (ny * ny) * 0.24f
            val row = y * w
            for (x in 0 until w) {
                val c = confidence[row + x]
                val depth = if (fromMlKit) {
                    when {
                        c >= 0.85f -> 0.88f + (c - 0.85f) * 0.8f
                        c >= 0.15f -> 0.20f + ((c - 0.15f) / 0.70f) * 0.68f
                        else -> (verticalNearness * 0.75f + c * 1.1f).coerceIn(0f, 0.22f)
                    }
                } else {
                    (c * 0.88f + verticalNearness * 0.35f).coerceIn(0f, 1f)
                }
                out[row + x] = depth.coerceIn(0f, 1f)
            }
        }
        return out
    }

    /**
     * Offline / fallback continuous depth estimator combining:
     * - Built-in Android FaceDetector anchor (if a face is present)
     * - Local sharpness/focus gradient cues
     * - Soft portrait radial torso falloff
     */
    private fun estimateFallbackDepth(bitmap: Bitmap, w: Int, h: Int): FloatArray {
        val rgb565 = bitmap.copy(Bitmap.Config.RGB_565, false)
        var cx = w * 0.5f
        var cy = h * 0.42f
        var rx = w * 0.30f
        var ry = h * 0.40f

        if (rgb565 != null) {
            val faces = arrayOfNulls<FaceDetector.Face>(2)
            val detector = FaceDetector(rgb565.width, rgb565.height, 2)
            val found = runCatching { detector.findFaces(rgb565, faces) }.getOrDefault(0)
            if (found > 0) {
                val face = faces[0]
                if (face != null) {
                    val mid = android.graphics.PointF()
                    face.getMidPoint(mid)
                    val eyeDist = face.eyesDistance().coerceAtLeast(w * 0.06f)
                    cx = mid.x
                    cy = mid.y + eyeDist * 0.9f
                    rx = eyeDist * 2.2f
                    ry = eyeDist * 3.4f
                }
            }
            rgb565.recycle()
        }

        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val luma = FloatArray(w * h) { i ->
            val p = pixels[i]
            (((p shr 16) and 0xFF) * 0.299f + ((p shr 8) and 0xFF) * 0.587f + (p and 0xFF) * 0.114f) / 255f
        }

        val out = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dx = (x - cx) / rx
                val dy = (y - cy) / ry
                val gaussian = exp(-0.5f * (dx * dx + dy * dy))

                val grad = if (x in 1 until w - 1 && y in 1 until h - 1) {
                    val gx = abs(luma[y * w + x + 1] - luma[y * w + x - 1])
                    val gy = abs(luma[(y + 1) * w + x] - luma[(y - 1) * w + x])
                    sqrt(gx * gx + gy * gy).coerceIn(0f, 0.4f)
                } else {
                    0f
                }

                out[y * w + x] = (gaussian * 0.85f + grad * 0.35f).coerceIn(0f, 1f)
            }
        }
        return out
    }

    fun close() {
        runCatching { segmenter.close() }
    }
}

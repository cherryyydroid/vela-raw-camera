package com.velaraw.camera.portrait

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.PointF
import android.media.FaceDetector
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import kotlin.math.abs

/**
 * Hybrid focal-plane depth allocation engine combining:
 * 1. Offline quantized Depth Anything V2 Small (ONNX Runtime) for continuous relative depth D(x, y) in [0..1]
 *    normalized to 2nd–98th percentile and smoothed with a Fast RGB Guided Filter (radius ~14px)
 *    BEFORE computing Circle-of-Confusion so flat surfaces (signboards, walls) hold one consistent depth.
 * 2. ML Kit Subject Segmentation refined with 3-channel RGB Fast Guided Filter for crisp hair/shoulder matte.
 * 3. Strictly NO edge/Laplacian sharpness fallback: if the neural model is unavailable, falls back
 *    cleanly to ML Kit Subject Segmentation + guided alpha matting ONLY (zero fake patches).
 */
class PortraitDepthEngine(context: Context? = null) {

    data class DepthResult(
        val depthMap: FloatArray,
        val width: Int,
        val height: Int,
        val usedMlKit: Boolean,
        val cocMap: FloatArray = FloatArray(0),
        val focalDepth: Float = 0.94f,
        val usedMonocularModel: Boolean = false,
        val subjectMatte: FloatArray? = null,
        val engineTelemetry: String = "Fallback (ML Kit)"
    ) {
        /**
         * Exports a smooth continuous 8-bit grayscale focus-plane proximity map where
         * 255 = on focal plane / sharp subject and 0 = farthest out-of-focus background,
         * enabling live AGSL refocusing with true progressive distance falloff.
         */
        fun toGrayscaleBitmap(): Bitmap {
            val useMap = if (cocMap.size == width * height) cocMap else null
            val pixels = IntArray(width * height) { i ->
                val proximity = if (useMap != null) {
                    (1f - useMap[i]).coerceIn(0f, 1f)
                } else {
                    depthMap[i].coerceIn(0f, 1f)
                }
                val v = (proximity * 255f).toInt().coerceIn(0, 255)
                (0xFF shl 24) or (v shl 16) or (v shl 8) or v
            }
            return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        }
    }

    private val monocularEstimator: MonocularDepthEstimator? =
        context?.let { MonocularDepthEstimator(it.applicationContext) }

    val modelStatus: StateFlow<MonocularDepthEstimator.EngineStatus>?
        get() = monocularEstimator?.status

    private val segmenter by lazy {
        val options = SubjectSegmenterOptions.Builder()
            .enableForegroundConfidenceMask()
            .build()
        SubjectSegmentation.getClient(options)
    }

    suspend fun warmupDepthModel(): MonocularDepthEstimator.EngineStatus? {
        return monocularEstimator?.warmupAndReportStatus()
    }

    suspend fun computeDepthMap(
        source: Bitmap,
        edgeRefinementStrength: Float,
        maxWorkEdge: Int = 1280,
        fStop: Float = 2.0f,
        tapFocusNorm: Pair<Float, Float>? = null,
        rotationDegrees: Int = 0
    ): DepthResult = withContext(Dispatchers.Default) {
        // 1. Guarantee TRUE upright display orientation BEFORE both neural depth and ML Kit segmentation.
        val normalizedRot = ((rotationDegrees % 360) + 360) % 360
        val uprightSource = if (normalizedRot != 0) {
            val matrix = Matrix().apply { postRotate(normalizedRot.toFloat()) }
            Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
        } else {
            source
        }

        val safeEdge = maxWorkEdge.coerceIn(320, 1440)
        val scale = (safeEdge.toFloat() / maxOf(uprightSource.width, uprightSource.height)).coerceAtMost(1f)
        val w = (uprightSource.width * scale).toInt().coerceAtLeast(64)
        val h = (uprightSource.height * scale).toInt().coerceAtLeast(64)
        val workBitmap = if (scale < 0.99f) {
            Bitmap.createScaledBitmap(uprightSource, w, h, true)
        } else {
            uprightSource
        }

        try {
            // (a) Offline neural monocular depth D(x, y) in [0..1] (2nd–98th percentile normalized).
            val monoDepth = monocularEstimator?.estimateDepth(workBitmap, w, h)
            val usedMono = monoDepth != null

            // (b) ML Kit human/subject confidence mask refined with 3-channel RGB Fast Guided Filter.
            var usedMlKit = false
            val rawSegMask: FloatArray? = runCatching {
                val input = InputImage.fromBitmap(workBitmap, 0)
                val result = segmenter.process(input).await()
                val maskBuf = result.foregroundConfidenceMask ?: return@runCatching null
                maskBuf.rewind()
                val arr = FloatArray(w * h)
                val limit = minOf(arr.size, maskBuf.remaining())
                var sum = 0f
                for (i in 0 until limit) {
                    val v = maskBuf.get().coerceIn(0f, 1f)
                    arr[i] = v
                    sum += v
                }
                val mean = sum / arr.size.coerceAtLeast(1)
                if (mean in 0.025f..0.94f) {
                    usedMlKit = true
                    arr
                } else {
                    null
                }
            }.getOrNull()

            val refinedMatte: FloatArray? = if (usedMlKit && rawSegMask != null) {
                GuidedFilterRefiner.refine(
                    guideBitmap = workBitmap,
                    rawMask = rawSegMask,
                    width = w,
                    height = h,
                    strength = edgeRefinementStrength
                )
            } else {
                null
            }

            val n = w * h
            val fusedCoc = FloatArray(n)
            val normalizedDepthOut = FloatArray(n)
            var zFocus = 0.72f

            if (usedMono && monoDepth != null) {
                // Apply Fast Guided Filter (upright RGB guide, radius ~14px on working buffer)
                // directly to the raw depth map BEFORE computing CoC so flat surfaces (signboards,
                // walls) hold one smooth, consistent depth value with zero patchy sharp holes.
                val smoothDepth = GuidedFilterRefiner.refine(
                    guideBitmap = workBitmap,
                    rawMask = monoDepth.values,
                    width = w,
                    height = h,
                    strength = 1.0f,
                    radiusOverride = 14,
                    epsOverride = 0.008f
                )

                zFocus = resolveFocalDepth(
                    guideBitmap = workBitmap,
                    depth = smoothDepth,
                    matte = refinedMatte,
                    w = w,
                    h = h,
                    tapFocusNorm = tapFocusNorm
                )

                val dofDeadZone = BokehRenderer.dofDeadZoneForAperture(fStop)
                val apertureGain = BokehRenderer.cocApertureGain(fStop)

                for (i in 0 until n) {
                    val d = smoothDepth[i]
                    val signedDelta = d - zFocus // positive = closer than focus plane (foreground)
                    val delta = abs(signedDelta)
                    val rawCoc = ((delta - dofDeadZone) * apertureGain).coerceIn(0f, 1f)
                    var monoCoc = rawCoc * rawCoc * (3f - 2f * rawCoc)

                    // Keep foreground blur (closer than focus plane) gentle and smooth with no
                    // abrupt horizontal band along the bottom ground edge.
                    if (signedDelta > 0f) {
                        monoCoc = (monoCoc * 0.45f).coerceAtMost(0.42f)
                    }

                    val coc = if (refinedMatte != null) {
                        val m = refinedMatte[i]
                        when {
                            m >= 0.90f -> 0f
                            m <= 0.08f -> monoCoc
                            else -> {
                                val subjectLock = ((m - 0.08f) / 0.82f).coerceIn(0f, 1f)
                                val smoothLock = subjectLock * subjectLock * (3f - 2f * subjectLock)
                                monoCoc * (1f - smoothLock)
                            }
                        }
                    } else {
                        monoCoc
                    }

                    fusedCoc[i] = coc.coerceIn(0f, 1f)
                    val distFromPlane = abs(d - zFocus).coerceIn(0f, 1f)
                    normalizedDepthOut[i] = if (refinedMatte != null && refinedMatte[i] >= 0.88f) {
                        0.96f
                    } else {
                        (1f - distFromPlane * 1.15f).coerceIn(0f, 0.96f)
                    }
                }
            } else if (refinedMatte != null) {
                // Clean ML Kit Subject Segmentation + guided alpha matting ONLY fallback (NO edge/Laplacian
                // heuristic and NO fake vertical background bands).
                for (i in 0 until n) {
                    val m = refinedMatte[i].coerceIn(0f, 1f)
                    val bgCoc = (1f - m).coerceIn(0f, 1f)
                    fusedCoc[i] = bgCoc * bgCoc * (3f - 2f * bgCoc)
                    normalizedDepthOut[i] = m
                }
                zFocus = 0.94f
            } else {
                // No neural depth AND no ML Kit subject: leave frame completely sharp (zero fake blur holes).
                fusedCoc.fill(0f)
                normalizedDepthOut.fill(0.96f)
                zFocus = 0.96f
            }

            val telemetryLabel = monocularEstimator?.status?.value?.formatTelemetry()
                ?: if (usedMlKit) "Fallback (ML Kit)" else "Fallback (ML Kit) · No neural model"

            DepthResult(
                depthMap = normalizedDepthOut,
                width = w,
                height = h,
                usedMlKit = usedMlKit,
                cocMap = fusedCoc,
                focalDepth = zFocus,
                usedMonocularModel = usedMono,
                subjectMatte = refinedMatte,
                engineTelemetry = telemetryLabel
            )
        } finally {
            if (workBitmap !== uprightSource && !workBitmap.isRecycled) {
                workBitmap.recycle()
            }
            if (uprightSource !== source && !uprightSource.isRecycled) {
                uprightSource.recycle()
            }
        }
    }

    private fun resolveFocalDepth(
        guideBitmap: Bitmap,
        depth: FloatArray,
        matte: FloatArray?,
        w: Int,
        h: Int,
        tapFocusNorm: Pair<Float, Float>?
    ): Float {
        // Priority 1: User tap-to-focus coordinates.
        if (tapFocusNorm != null) {
            val tx = (tapFocusNorm.first.coerceIn(0.05f, 0.95f) * (w - 1)).toInt()
            val ty = (tapFocusNorm.second.coerceIn(0.05f, 0.95f) * (h - 1)).toInt()
            val r = (minOf(w, h) * 0.045f).toInt().coerceIn(6, 48)
            val samples = collectPatchSamples(depth, w, h, tx - r, ty - r, tx + r, ty + r)
            if (samples.isNotEmpty()) return medianOf(samples)
        }

        // Priority 2: Median depth across detected face box.
        val faceBounds = findPrimaryFaceBounds(guideBitmap, w, h)
        if (faceBounds != null) {
            val (x0, y0, x1, y1) = faceBounds
            val samples = collectPatchSamples(depth, w, h, x0, y0, x1, y1)
            if (samples.isNotEmpty()) return medianOf(samples)
        }

        // Priority 3: Median depth across upper-center confident human/subject matte pixels.
        if (matte != null) {
            val list = ArrayList<Float>(1024)
            val step = (minOf(w, h) / 64).coerceAtLeast(1)
            var y = (h * 0.12f).toInt()
            val yEnd = (h * 0.78f).toInt()
            while (y < yEnd) {
                val row = y * w
                var x = (w * 0.15f).toInt()
                val xEnd = (w * 0.85f).toInt()
                while (x < xEnd) {
                    if (matte[row + x] >= 0.85f) {
                        list.add(depth[row + x])
                    }
                    x += step
                }
                y += step
            }
            if (list.size >= 24) {
                return medianOf(list.toFloatArray())
            }
        }

        // Priority 4: Center ROI median (non-human subjects).
        val samples = collectPatchSamples(
            depth, w, h,
            (w * 0.36f).toInt(), (h * 0.30f).toInt(),
            (w * 0.64f).toInt(), (h * 0.60f).toInt()
        )
        return if (samples.isNotEmpty()) medianOf(samples) else 0.72f
    }

    private fun findPrimaryFaceBounds(bitmap: Bitmap, w: Int, h: Int): IntArray? {
        val scale = (320f / maxOf(w, h)).coerceAtMost(1f)
        val fw = (w * scale).toInt().coerceAtLeast(32)
        val fh = (h * scale).toInt().coerceAtLeast(32)
        val small = if (scale < 0.99f) Bitmap.createScaledBitmap(bitmap, fw, fh, true) else bitmap
        val rgb565 = small.copy(Bitmap.Config.RGB_565, false)
        if (small !== bitmap && !small.isRecycled) small.recycle()
        if (rgb565 == null) return null

        return try {
            val faces = arrayOfNulls<FaceDetector.Face>(2)
            val detector = FaceDetector(rgb565.width, rgb565.height, 2)
            val count = runCatching { detector.findFaces(rgb565, faces) }.getOrDefault(0)
            if (count <= 0) return null
            val face = faces[0] ?: return null
            val mid = PointF()
            face.getMidPoint(mid)
            val eyeDist = face.eyesDistance().coerceAtLeast(fw * 0.05f)
            val inv = 1f / scale
            val cx = mid.x * inv
            val cy = mid.y * inv
            val halfW = eyeDist * 1.15f * inv
            val halfH = eyeDist * 1.35f * inv
            intArrayOf(
                (cx - halfW).toInt().coerceIn(0, w - 1),
                (cy - halfH).toInt().coerceIn(0, h - 1),
                (cx + halfW).toInt().coerceIn(0, w - 1),
                (cy + halfH).toInt().coerceIn(0, h - 1)
            )
        } finally {
            rgb565.recycle()
        }
    }

    private fun collectPatchSamples(
        src: FloatArray,
        w: Int,
        h: Int,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int
    ): FloatArray {
        val sx0 = x0.coerceIn(0, w - 1)
        val sy0 = y0.coerceIn(0, h - 1)
        val sx1 = x1.coerceIn(sx0, w - 1)
        val sy1 = y1.coerceIn(sy0, h - 1)
        val pw = (sx1 - sx0 + 1)
        val ph = (sy1 - sy0 + 1)
        val step = (maxOf(pw, ph) / 28).coerceAtLeast(1)
        val out = ArrayList<Float>(1024)
        var y = sy0
        while (y <= sy1) {
            val row = y * w
            var x = sx0
            while (x <= sx1) {
                out.add(src[row + x])
                x += step
            }
            y += step
        }
        return out.toFloatArray()
    }

    private fun medianOf(arr: FloatArray): Float {
        if (arr.isEmpty()) return 0.72f
        arr.sort()
        return arr[arr.size / 2]
    }

    fun close() {
        runCatching { segmenter.close() }
        monocularEstimator?.close()
    }
}

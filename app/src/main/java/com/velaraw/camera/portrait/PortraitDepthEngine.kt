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
 * 3. Bounded LRU inference cache keyed by `jobId` so Fast Preview -> Final Render and Diagnostic Lab
 *    reuse neural depth & matte with ZERO duplicate inference.
 * 4. Strictly NO edge/Laplacian sharpness fallback: if neural model is unavailable, falls back cleanly
 *    to ML Kit Subject Segmentation + guided alpha matting ONLY (zero fake patches).
 */
class PortraitDepthEngine(context: Context? = null) {

    data class DepthResult(
        val depthMap: FloatArray,
        val width: Int,
        val height: Int,
        val usedMlKit: Boolean,
        val cocMap: FloatArray = FloatArray(0),
        val focalDepth: Float = 0.72f,
        val usedMonocularModel: Boolean = false,
        val subjectMatte: FloatArray? = null,
        val engineTelemetry: String = "Fallback (ML Kit)",
        val rawDepth: FloatArray? = null,
        val refinedDepth: FloatArray? = null,
        val rawSubjectConf: FloatArray? = null,
        val depthConfidence: FloatArray? = null,
        val recommendedAperture: Float = 2.4f,
        val depthInferenceMs: Long = 0L,
        val segmentationMs: Long = 0L,
        val guidedFilterMs: Long = 0L,
        val cocMs: Long = 0L,
        val backendLabel: String = "CPU",
        val usedEdgeSam: Boolean = false,
        val edgeSamMs: Long = 0L,
        val edgeSamTelemetry: String = "Fallback (ML Kit)",
        val positivePromptNorm: Pair<Float, Float>? = null,
        val negativePromptsNorm: List<Pair<Float, Float>> = emptyList()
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

    private data class CachedInference(
        val width: Int,
        val height: Int,
        val rawDepth: FloatArray?,
        val smoothDepth: FloatArray?,
        val depthConfidence: FloatArray?,
        val rawSubjectMask: FloatArray?,
        val refinedMatte: FloatArray?,
        val usedMlKit: Boolean,
        val usedMono: Boolean,
        val depthInferenceMs: Long,
        val segmentationMs: Long,
        val guidedFilterMs: Long,
        val engineTelemetry: String,
        val backendLabel: String,
        val faceBounds: IntArray?,
        val usedEdgeSam: Boolean = false,
        val edgeSamMs: Long = 0L,
        val edgeSamTelemetry: String = "Fallback (ML Kit)",
        val positivePromptNorm: Pair<Float, Float>? = null,
        val negativePromptsNorm: List<Pair<Float, Float>> = emptyList()
    )

    private val cacheLock = Any()
    private val inferenceCache = object : LinkedHashMap<String, CachedInference>(4, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedInference>?): Boolean {
            return size > 2
        }
    }

    private val monocularEstimator: MonocularDepthEstimator? =
        context?.let { MonocularDepthEstimator(it.applicationContext) }

    private val edgeSamSegmenter: EdgeSamSegmenter? =
        context?.let { EdgeSamSegmenter(it.applicationContext) }

    val modelStatus: StateFlow<MonocularDepthEstimator.EngineStatus>?
        get() = monocularEstimator?.status

    val edgeSamStatus: StateFlow<EdgeSamSegmenter.EngineStatus>?
        get() = edgeSamSegmenter?.status

    private val segmenter by lazy {
        val options = SubjectSegmenterOptions.Builder()
            .enableForegroundConfidenceMask()
            .build()
        SubjectSegmentation.getClient(options)
    }

    suspend fun warmupDepthModel(): MonocularDepthEstimator.EngineStatus? {
        edgeSamSegmenter?.warmupAndReportStatus()
        return monocularEstimator?.warmupAndReportStatus()
    }

    fun clearCacheEntry(cacheKey: String) {
        synchronized(cacheLock) {
            inferenceCache.remove(cacheKey)
        }
    }

    suspend fun computeDepthMap(
        source: Bitmap,
        edgeRefinementStrength: Float,
        maxWorkEdge: Int = 1024,
        fStop: Float = 2.4f,
        tapFocusNorm: Pair<Float, Float>? = null,
        rotationDegrees: Int = 0,
        cacheKey: String? = null,
        focusDepthOverride: Float? = null,
        depthInputLongEdge: Int = 350
    ): DepthResult = withContext(Dispatchers.Default) {
        // Fast path: reuse cached neural depth & matte if preview already computed them for this job!
        if (cacheKey != null) {
            val cached = synchronized(cacheLock) { inferenceCache[cacheKey] }
            if (cached != null) {
                return@withContext assembleDepthResultFromInference(
                    cached = cached,
                    fStop = fStop,
                    tapFocusNorm = tapFocusNorm,
                    focusDepthOverride = focusDepthOverride
                )
            }
        }

        // 1. Guarantee TRUE upright display orientation BEFORE both neural depth and ML Kit segmentation.
        val normalizedRot = ((rotationDegrees % 360) + 360) % 360
        val uprightSource = if (normalizedRot != 0) {
            val matrix = Matrix().apply { postRotate(normalizedRot.toFloat()) }
            Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
        } else {
            source
        }

        val safeEdge = maxWorkEdge.coerceIn(320, 1280)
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
            val monoDepth = monocularEstimator?.estimateDepth(
                uprightSource = workBitmap,
                targetW = w,
                targetH = h,
                longEdgeInput = depthInputLongEdge
            )
            val usedMono = monoDepth != null
            val depthInfMs = monoDepth?.inferenceMs ?: 0L
            val backendLabel = monoDepth?.backendLabel ?: (monocularEstimator?.currentBackendLabel ?: "CPU")

            // (b) Smooth monocular depth first so EdgeSAM can pick accurate negative background prompts.
            val tGuidedDepth0 = System.nanoTime()
            val smoothDepth: FloatArray? = if (monoDepth != null) {
                GuidedFilterRefiner.refine(
                    guideBitmap = workBitmap,
                    rawMask = monoDepth.values,
                    width = w,
                    height = h,
                    strength = 1.0f,
                    radiusOverride = 14,
                    epsOverride = 0.008f
                )
            } else null
            val guidedDepthMs = ((System.nanoTime() - tGuidedDepth0) / 1_000_000L).coerceAtLeast(0L)

            val faceBounds = findPrimaryFaceBounds(workBitmap, w, h)
            val promptNorm = tapFocusNorm?.let { (tx, ty) ->
                tx.coerceIn(0.04f, 0.96f) to ty.coerceIn(0.04f, 0.96f)
            } ?: EdgeSamSegmenter.selectAutoPromptPoint(faceBounds, smoothDepth, w, h)

            // (c) Primary: Universal Tap-to-Focus EdgeSAM 3x ONNX; Fallback: ML Kit Subject Segmentation.
            val tSeg0 = System.nanoTime()
            var usedEdgeSam = false
            var edgeSamMs = 0L
            var negPrompts: List<Pair<Float, Float>> = emptyList()
            var usedMlKit = false
            var rawSegMask: FloatArray? = null

            val edgeOut = edgeSamSegmenter?.segmentWithPrompt(
                uprightBitmap = workBitmap,
                positivePromptNorm = promptNorm,
                depthMap = smoothDepth,
                depthW = w,
                depthH = h,
                targetW = w,
                targetH = h
            )
            if (edgeOut != null) {
                val mask = edgeOut.probabilityMask
                var sum = 0f
                for (v in mask) sum += v
                val mean = sum / mask.size.coerceAtLeast(1)
                if (mean in 0.015f..0.95f) {
                    usedEdgeSam = true
                    edgeSamMs = edgeOut.inferenceMs
                    negPrompts = edgeOut.negativePromptsNorm
                    rawSegMask = mask
                }
            }

            if (!usedEdgeSam) {
                rawSegMask = runCatching {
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
            }
            val segMs = ((System.nanoTime() - tSeg0) / 1_000_000L).coerceAtLeast(0L)

            // (d) RGB Fast Guided Filter refinement for hair-strand / mirror-stalk / leaf / object edges.
            val tGuidedMatte0 = System.nanoTime()
            val refinedMatte: FloatArray? = if (rawSegMask != null && (usedEdgeSam || usedMlKit)) {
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

            val depthConf: FloatArray? = if (smoothDepth != null && monoDepth != null) {
                estimateDepthConfidence(monoDepth.values, smoothDepth, refinedMatte, w, h)
            } else null
            val guidedMs = guidedDepthMs + ((System.nanoTime() - tGuidedMatte0) / 1_000_000L).coerceAtLeast(0L)

            val telemetryLabel = monocularEstimator?.status?.value?.formatTelemetry()
                ?: if (usedMlKit) "Fallback (ML Kit)" else "Fallback (ML Kit) · No neural model"
            val edgeTelemetry = if (usedEdgeSam) {
                edgeSamSegmenter?.status?.value?.formatTelemetry() ?: "EdgeSAM 3x (ONNX)"
            } else {
                val base = edgeSamSegmenter?.status?.value?.detail ?: "Unavailable"
                "Fallback (ML Kit) · $base"
            }

            val cached = CachedInference(
                width = w,
                height = h,
                rawDepth = monoDepth?.values,
                smoothDepth = smoothDepth,
                depthConfidence = depthConf,
                rawSubjectMask = rawSegMask,
                refinedMatte = refinedMatte,
                usedMlKit = usedMlKit,
                usedMono = usedMono,
                depthInferenceMs = depthInfMs,
                segmentationMs = segMs,
                guidedFilterMs = guidedMs,
                engineTelemetry = telemetryLabel,
                backendLabel = backendLabel,
                faceBounds = faceBounds,
                usedEdgeSam = usedEdgeSam,
                edgeSamMs = edgeSamMs,
                edgeSamTelemetry = edgeTelemetry,
                positivePromptNorm = promptNorm,
                negativePromptsNorm = negPrompts
            )

            if (cacheKey != null) {
                synchronized(cacheLock) {
                    inferenceCache[cacheKey] = cached
                }
            }

            assembleDepthResultFromInference(
                cached = cached,
                fStop = fStop,
                tapFocusNorm = tapFocusNorm,
                focusDepthOverride = focusDepthOverride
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

    private fun assembleDepthResultFromInference(
        cached: CachedInference,
        fStop: Float,
        tapFocusNorm: Pair<Float, Float>?,
        focusDepthOverride: Float?
    ): DepthResult {
        val tCoc0 = System.nanoTime()
        val w = cached.width
        val h = cached.height
        val n = w * h
        val smoothDepth = cached.smoothDepth
        val refinedMatte = cached.refinedMatte
        val fusedCoc = FloatArray(n)
        val normalizedDepthOut = FloatArray(n)
        var zFocus = 0.72f

        val recommendedAperture = recommendApertureForFraming(cached.faceBounds, refinedMatte, w, h)

        if (cached.usedMono && smoothDepth != null) {
            zFocus = focusDepthOverride?.coerceIn(0.05f, 0.98f) ?: resolveFocalDepth(
                faceBounds = cached.faceBounds,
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

                // Keep foreground blur (closer than focus plane) gentle and smooth with no bottom seam.
                if (signedDelta > 0f) {
                    monoCoc = (monoCoc * 0.45f).coerceAtMost(0.42f)
                }

                // Protect sharp hair/glasses/body boundaries with continuous matte without flattening
                // true geometric depth across the body inside normalizedDepthOut.
                val coc = if (refinedMatte != null && focusDepthOverride == null) {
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
                // Preserve natural continuous relative depth (nose -> shoulder -> wall -> trees).
                normalizedDepthOut[i] = d.coerceIn(0f, 1f)
            }
        } else if (refinedMatte != null) {
            // Clean ML Kit Subject Segmentation + guided alpha matting ONLY fallback (NO fake patches).
            for (i in 0 until n) {
                val m = refinedMatte[i].coerceIn(0f, 1f)
                val bgCoc = (1f - m).coerceIn(0f, 1f)
                fusedCoc[i] = bgCoc * bgCoc * (3f - 2f * bgCoc)
                normalizedDepthOut[i] = m
            }
            zFocus = 0.94f
        } else {
            fusedCoc.fill(0f)
            normalizedDepthOut.fill(0.96f)
            zFocus = 0.96f
        }

        val cocMs = ((System.nanoTime() - tCoc0) / 1_000_000L).coerceAtLeast(0L)
        return DepthResult(
            depthMap = normalizedDepthOut,
            width = w,
            height = h,
            usedMlKit = cached.usedMlKit,
            cocMap = fusedCoc,
            focalDepth = zFocus,
            usedMonocularModel = cached.usedMono,
            subjectMatte = refinedMatte,
            engineTelemetry = cached.engineTelemetry,
            rawDepth = cached.rawDepth,
            refinedDepth = smoothDepth,
            rawSubjectConf = cached.rawSubjectMask,
            depthConfidence = cached.depthConfidence,
            recommendedAperture = recommendedAperture,
            depthInferenceMs = cached.depthInferenceMs,
            segmentationMs = cached.segmentationMs,
            guidedFilterMs = cached.guidedFilterMs,
            cocMs = cocMs,
            backendLabel = cached.backendLabel,
            usedEdgeSam = cached.usedEdgeSam,
            edgeSamMs = cached.edgeSamMs,
            edgeSamTelemetry = cached.edgeSamTelemetry,
            positivePromptNorm = cached.positivePromptNorm,
            negativePromptsNorm = cached.negativePromptsNorm
        )
    }

    /**
     * Estimates per-pixel relative depth confidence [0..1] from raw-vs-guided residual agreement
     * and subject boundary consistency (high inside smooth surfaces & confident subjects, lower
     * along thin uncertain depth discontinuities).
     */
    private fun estimateDepthConfidence(
        raw: FloatArray,
        smooth: FloatArray,
        matte: FloatArray?,
        w: Int,
        h: Int
    ): FloatArray {
        val n = w * h
        val conf = FloatArray(n)
        for (i in 0 until n) {
            val residual = abs(raw[i] - smooth[i])
            val agreement = (1f - residual * 4.0f).coerceIn(0.15f, 1.0f)
            val m = matte?.get(i)
            val edgeBoost = when {
                m == null -> agreement
                m >= 0.90f || m <= 0.10f -> (agreement * 0.7f + 0.3f).coerceAtMost(1f)
                else -> (agreement * 0.65f).coerceIn(0.15f, 0.85f)
            }
            conf[i] = edgeBoost
        }
        return conf
    }

    /**
     * Suggests honest perceptual aperture defaults based on subject framing:
     * - Chest-up portrait: f/2.6
     * - Half-body portrait: f/2.4
     * - Full-body / distant subject: f/1.8
     */
    private fun recommendApertureForFraming(
        faceBounds: IntArray?,
        matte: FloatArray?,
        w: Int,
        h: Int
    ): Float {
        if (faceBounds != null) {
            val faceHFrac = (faceBounds[3] - faceBounds[1]).toFloat() / h.coerceAtLeast(1)
            return when {
                faceHFrac >= 0.24f -> 2.6f
                faceHFrac >= 0.14f -> 2.4f
                else -> 1.8f
            }
        }
        if (matte != null) {
            var count = 0
            val step = (minOf(w, h) / 48).coerceAtLeast(1)
            var total = 0
            var y = 0
            while (y < h) {
                val row = y * w
                var x = 0
                while (x < w) {
                    if (matte[row + x] >= 0.5f) count++
                    total++
                    x += step
                }
                y += step
            }
            val frac = if (total > 0) count.toFloat() / total else 0f
            return if (frac >= 0.32f) 2.4f else 1.8f
        }
        return 2.4f
    }

    private fun resolveFocalDepth(
        faceBounds: IntArray?,
        depth: FloatArray,
        matte: FloatArray?,
        w: Int,
        h: Int,
        tapFocusNorm: Pair<Float, Float>?
    ): Float {
        // Priority 1: User tap-to-focus coordinates (mapped to portrait ROI).
        if (tapFocusNorm != null) {
            val tx = (tapFocusNorm.first.coerceIn(0.05f, 0.95f) * (w - 1)).toInt()
            val ty = (tapFocusNorm.second.coerceIn(0.05f, 0.95f) * (h - 1)).toInt()
            val r = (minOf(w, h) * 0.045f).toInt().coerceIn(6, 48)
            val samples = collectPatchSamples(depth, w, h, tx - r, ty - r, tx + r, ty + r)
            if (samples.isNotEmpty()) return medianOf(samples)
        }

        // Priority 2: Median depth across detected face box.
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
        synchronized(cacheLock) { inferenceCache.clear() }
        runCatching { segmenter.close() }
        edgeSamSegmenter?.close()
        monocularEstimator?.close()
    }
}

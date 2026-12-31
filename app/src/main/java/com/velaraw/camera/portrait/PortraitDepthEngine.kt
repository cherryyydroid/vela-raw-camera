package com.velaraw.camera.portrait

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.PointF
import android.media.FaceDetector
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import com.velaraw.camera.data.DepthQualityMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.abs

/**
 * Maximum-quality sequential depth & segmentation orchestrator:
 * 1. **Apple Depth Pro Split Mobile (`1536×1536 q4f16`)** (default) with automatic fallback to
 *    Fast Depth (`Depth Anything V2 Small Q8`) on low storage or runtime error.
 * 2. **Meta SAM 2.1 Hiera-Small (FP32 split)** universal tap-to-focus segmenter with ML Kit fallback.
 * 3. Strictly max 1 active ONNX `OrtSession` at any instant via [com.velaraw.camera.ml.OnnxModelStore].
 * 4. RGB Fast Guided Filter fused with Apple Depth Pro depth edges for strand-level hair precision.
 */
class PortraitDepthEngine(private val context: Context? = null) {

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
        val usedEdgeSam: Boolean = false, // kept for checkpoint compat; true when SAM 2.1 Small succeeded
        val edgeSamMs: Long = 0L,
        val edgeSamTelemetry: String = "Fallback (ML Kit)",
        val positivePromptNorm: Pair<Float, Float>? = null,
        val negativePromptsNorm: List<Pair<Float, Float>> = emptyList(),
        val usedDepthPro: Boolean = false,
        val depthProImageMs: Long = 0L,
        val depthProPatchMs: Long = 0L,
        val depthProDecoderMs: Long = 0L,
        val depthProBatchK: Int = 0,
        val sam2EncoderMs: Long = 0L,
        val sam2DecoderMs: Long = 0L,
        val peakMemoryReport: String = ""
    ) {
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
        val usedSam2: Boolean = false,
        val sam2TotalMs: Long = 0L,
        val sam2Telemetry: String = "Fallback (ML Kit)",
        val positivePromptNorm: Pair<Float, Float>? = null,
        val negativePromptsNorm: List<Pair<Float, Float>> = emptyList(),
        val usedDepthPro: Boolean = false,
        val depthProImageMs: Long = 0L,
        val depthProPatchMs: Long = 0L,
        val depthProDecoderMs: Long = 0L,
        val depthProBatchK: Int = 0,
        val sam2EncoderMs: Long = 0L,
        val sam2DecoderMs: Long = 0L,
        val peakMemoryReport: String = ""
    )

    private val cacheLock = Any()
    private val inferenceCache = object : LinkedHashMap<String, CachedInference>(4, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedInference>?): Boolean {
            return size > 2
        }
    }

    private val depthProEstimator: DepthProSplitEstimator? =
        context?.let { DepthProSplitEstimator(it.applicationContext) }

    private val monocularEstimator: MonocularDepthEstimator? =
        context?.let { MonocularDepthEstimator(it.applicationContext) }

    private val sam2Segmenter: Sam2SmallSegmenter? =
        context?.let { Sam2SmallSegmenter(it.applicationContext) }

    val modelStatus: StateFlow<MonocularDepthEstimator.EngineStatus>?
        get() = monocularEstimator?.status

    val depthProStatus: StateFlow<DepthProSplitEstimator.EngineStatus>?
        get() = depthProEstimator?.status

    val edgeSamStatus: StateFlow<Sam2SmallSegmenter.EngineStatus>?
        get() = sam2Segmenter?.status

    private val segmenter by lazy {
        val options = SubjectSegmenterOptions.Builder()
            .enableForegroundConfidenceMask()
            .build()
        SubjectSegmentation.getClient(options)
    }

    suspend fun warmupDepthModel(): MonocularDepthEstimator.EngineStatus? {
        depthProEstimator?.warmupAndReportStatus()
        sam2Segmenter?.warmupAndReportStatus()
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
        depthInputLongEdge: Int = 350,
        depthQualityMode: DepthQualityMode = DepthQualityMode.DEPTH_PRO_ULTRA,
        workDir: File? = null
    ): DepthResult = withContext(Dispatchers.Default) {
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

        val scratchDir = workDir ?: File(context?.cacheDir ?: File("."), "vela_tmp_${System.nanoTime()}").also { it.mkdirs() }
        val memNotes = ArrayList<String>(2)

        try {
            // (a) Primary depth: Apple Depth Pro Split Mobile (1536px q4f16); fallback: Fast DA-V2.
            var rawDepthVals: FloatArray? = null
            var usedDepthPro = false
            var usedMono = false
            var depthInfMs = 0L
            var dpImgMs = 0L
            var dpPatchMs = 0L
            var dpDecMs = 0L
            var dpBatchK = 0
            var backendLabel = "CPU"
            var depthTelemetry = "Fallback (ML Kit)"

            if (depthQualityMode == DepthQualityMode.DEPTH_PRO_ULTRA && depthProEstimator != null) {
                val dpOut = depthProEstimator.estimateDepth(
                    uprightSource = workBitmap,
                    targetW = w,
                    targetH = h,
                    workDir = scratchDir
                )
                if (dpOut != null) {
                    rawDepthVals = dpOut.values
                    usedDepthPro = true
                    usedMono = true
                    depthInfMs = dpOut.timings.totalMs
                    dpImgMs = dpOut.timings.imageEncoderMs
                    dpPatchMs = dpOut.timings.patchEncoderMs
                    dpDecMs = dpOut.timings.decoderMs
                    dpBatchK = dpOut.timings.patchBatchSizeUsed
                    backendLabel = dpOut.backendLabel
                    depthTelemetry = depthProEstimator.status.value.formatTelemetry()
                    if (dpOut.timings.peakMemoryReport.isNotBlank()) memNotes.add(dpOut.timings.peakMemoryReport)
                }
            }

            if (rawDepthVals == null) {
                val monoDepth = monocularEstimator?.estimateDepth(
                    uprightSource = workBitmap,
                    targetW = w,
                    targetH = h,
                    longEdgeInput = depthInputLongEdge
                )
                if (monoDepth != null) {
                    rawDepthVals = monoDepth.values
                    usedMono = true
                    depthInfMs = monoDepth.inferenceMs
                    backendLabel = monoDepth.backendLabel
                    val prefix = if (depthQualityMode == DepthQualityMode.DEPTH_PRO_ULTRA) "Fallback -> " else ""
                    depthTelemetry = "$prefix${monocularEstimator?.status?.value?.formatTelemetry() ?: "Fast DA-V2"}"
                } else {
                    depthTelemetry = depthProEstimator?.status?.value?.formatTelemetry()
                        ?: monocularEstimator?.status?.value?.formatTelemetry()
                        ?: "Fallback (ML Kit)"
                }
            }

            // (b) Smooth depth via RGB Guided Filter (gentle radius for 1536px Depth Pro to preserve crisp hair edges).
            val tGuidedDepth0 = System.nanoTime()
            val smoothDepth: FloatArray? = if (rawDepthVals != null) {
                GuidedFilterRefiner.refine(
                    guideBitmap = workBitmap,
                    rawMask = rawDepthVals,
                    width = w,
                    height = h,
                    strength = if (usedDepthPro) 0.55f else 1.0f,
                    radiusOverride = if (usedDepthPro) 6 else 14,
                    epsOverride = if (usedDepthPro) 0.004f else 0.008f
                )
            } else null
            val guidedDepthMs = ((System.nanoTime() - tGuidedDepth0) / 1_000_000L).coerceAtLeast(0L)

            val faceBounds = findPrimaryFaceBounds(workBitmap, w, h)
            val promptNorm = tapFocusNorm?.let { (tx, ty) ->
                tx.coerceIn(0.04f, 0.96f) to ty.coerceIn(0.04f, 0.96f)
            } ?: Sam2SmallSegmenter.selectAutoPromptPoint(faceBounds, smoothDepth, w, h)
            val negPrompts = if (smoothDepth != null) {
                Sam2SmallSegmenter.sampleNegativeBackgroundPoints(smoothDepth, w, h, promptNorm, maxPoints = 3)
            } else emptyList()

            // (c) Primary: Meta SAM 2.1 Hiera-Small (sequential 2-phase); Fallback: ML Kit Subject Segmentation.
            val tSeg0 = System.nanoTime()
            var usedSam2 = false
            var sam2EncMs = 0L
            var sam2DecMs = 0L
            var sam2TotalMs = 0L
            var usedMlKit = false
            var rawSegMask: FloatArray? = null

            val samOut = sam2Segmenter?.segmentWithPrompt(
                uprightSource = workBitmap,
                positiveNorm = promptNorm,
                negativeNorms = negPrompts,
                targetW = w,
                targetH = h,
                workDir = scratchDir
            )
            if (samOut != null) {
                val mask = samOut.probabilityMask
                var sum = 0f
                for (v in mask) sum += v
                val mean = sum / mask.size.coerceAtLeast(1)
                if (mean in 0.012f..0.96f) {
                    usedSam2 = true
                    sam2EncMs = samOut.encoderMs
                    sam2DecMs = samOut.decoderMs
                    sam2TotalMs = samOut.totalMs
                    rawSegMask = mask
                    if (samOut.peakMemoryReport.isNotBlank()) memNotes.add(samOut.peakMemoryReport)
                }
            }

            if (!usedSam2) {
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
                    } else null
                }.getOrNull()
            }
            val segMs = ((System.nanoTime() - tSeg0) / 1_000_000L).coerceAtLeast(0L)

            // (d) RGB Fast Guided Filter + Apple Depth Pro depth-edge fusion for strand-level hair/mirror precision.
            val tGuidedMatte0 = System.nanoTime()
            val rgbGuidedMatte: FloatArray? = if (rawSegMask != null && (usedSam2 || usedMlKit)) {
                GuidedFilterRefiner.refine(
                    guideBitmap = workBitmap,
                    rawMask = rawSegMask,
                    width = w,
                    height = h,
                    strength = edgeRefinementStrength
                )
            } else null

            val refinedMatte: FloatArray? = if (rgbGuidedMatte != null && smoothDepth != null && usedDepthPro) {
                val zCenter = resolveFocalDepth(faceBounds, smoothDepth, rgbGuidedMatte, w, h, tapFocusNorm)
                fuseMatteWithDepthProEdges(rgbGuidedMatte, smoothDepth, zCenter)
            } else {
                rgbGuidedMatte
            }

            val depthConf: FloatArray? = if (smoothDepth != null && rawDepthVals != null) {
                estimateDepthConfidence(rawDepthVals, smoothDepth, refinedMatte, w, h)
            } else null
            val guidedMs = guidedDepthMs + ((System.nanoTime() - tGuidedMatte0) / 1_000_000L).coerceAtLeast(0L)

            val segTelemetry = if (usedSam2) {
                sam2Segmenter?.status?.value?.formatTelemetry() ?: "SAM 2.1 Hiera-Small"
            } else {
                val base = sam2Segmenter?.status?.value?.detail ?: "Unavailable"
                "Fallback (ML Kit) · $base"
            }

            val cached = CachedInference(
                width = w,
                height = h,
                rawDepth = rawDepthVals,
                smoothDepth = smoothDepth,
                depthConfidence = depthConf,
                rawSubjectMask = rawSegMask,
                refinedMatte = refinedMatte,
                usedMlKit = usedMlKit,
                usedMono = usedMono,
                depthInferenceMs = depthInfMs,
                segmentationMs = segMs,
                guidedFilterMs = guidedMs,
                engineTelemetry = depthTelemetry,
                backendLabel = backendLabel,
                faceBounds = faceBounds,
                usedSam2 = usedSam2,
                sam2TotalMs = sam2TotalMs,
                sam2Telemetry = segTelemetry,
                positivePromptNorm = promptNorm,
                negativePromptsNorm = negPrompts,
                usedDepthPro = usedDepthPro,
                depthProImageMs = dpImgMs,
                depthProPatchMs = dpPatchMs,
                depthProDecoderMs = dpDecMs,
                depthProBatchK = dpBatchK,
                sam2EncoderMs = sam2EncMs,
                sam2DecoderMs = sam2DecMs,
                peakMemoryReport = memNotes.joinToString(" | ")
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
            if (workDir == null) scratchDir.deleteRecursively()
            if (workBitmap !== uprightSource && !workBitmap.isRecycled) workBitmap.recycle()
            if (uprightSource !== source && !uprightSource.isRecycled) uprightSource.recycle()
        }
    }

    /**
     * Refines uncertain SAM 2.1 matte boundary pixels (`0.12..0.88`) using Apple Depth Pro's sharp
     * `1536×1536` depth discontinuities so stray hair strands and thin gaps stay crisp without halos.
     */
    private fun fuseMatteWithDepthProEdges(
        matte: FloatArray,
        depthPro: FloatArray,
        zFocus: Float
    ): FloatArray {
        val out = FloatArray(matte.size)
        for (i in matte.indices) {
            val m = matte[i].coerceIn(0f, 1f)
            if (m <= 0.10f || m >= 0.90f) {
                out[i] = m
            } else {
                val delta = depthPro[i] - zFocus
                // Far background behind focal plane suppresses leaking matte; near-plane boosts strand retention.
                val depthAgree = ((delta + 0.14f) / 0.20f).coerceIn(0f, 1f)
                out[i] = (m * 0.78f + (m * depthAgree) * 0.22f).coerceIn(0f, 1f)
            }
        }
        return out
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

            for (i in 0 until n) {
                val d = smoothDepth[i]
                val m = refinedMatte?.get(i) ?: 0f
                val signedCoc = OcclusionAwareBokehRenderer.computeSignedCoc(
                    inverseDepth = d,
                    focalDepth = zFocus,
                    subjectAlpha = if (focusDepthOverride == null) m else 0f,
                    fStop = fStop
                )
                fusedCoc[i] = abs(signedCoc).coerceIn(0f, 1f)
                normalizedDepthOut[i] = d.coerceIn(0f, 1f)
            }
        } else if (refinedMatte != null) {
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
            usedEdgeSam = cached.usedSam2,
            edgeSamMs = cached.sam2TotalMs,
            edgeSamTelemetry = cached.sam2Telemetry,
            positivePromptNorm = cached.positivePromptNorm,
            negativePromptsNorm = cached.negativePromptsNorm,
            usedDepthPro = cached.usedDepthPro,
            depthProImageMs = cached.depthProImageMs,
            depthProPatchMs = cached.depthProPatchMs,
            depthProDecoderMs = cached.depthProDecoderMs,
            depthProBatchK = cached.depthProBatchK,
            sam2EncoderMs = cached.sam2EncoderMs,
            sam2DecoderMs = cached.sam2DecoderMs,
            peakMemoryReport = cached.peakMemoryReport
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
        monocularEstimator?.close()
    }
}

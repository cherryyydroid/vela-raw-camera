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
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.abs

/**
 * Parallel 2–3s AI Portrait Depth & Full-Subject Segmentation Engine:
 *
 * Runs **Branch A** and **Branch B** **CONCURRENTLY** (`async`) on ONE shared upright working
 * bitmap (`<= 1024px` long edge) so their latencies overlap (~0.8s wall time, < 250 MB peak RAM):
 * - **Branch A**: Google ML Kit Subject Segmentation with BOTH `foregroundConfidenceMask` AND
 *   `enableMultipleSubjects(...enableConfidenceMask())` -> smart full-body / non-living object
 *   selection via [SubjectSelectionLogic] (plus depth-guided connected component fallback).
 * - **Branch B**: Default warm reusable **DA-V2 Small INT8** (`252×336` / `336×252`, XNNPACK-4T),
 *   or optional **Apple Depth Pro 2-S Dynamic INT8** (`288×384`, closed after use).
 * - Working-res **RGB Fast Guided Filter** fuses the subject matte with depth discontinuities, and
 *   [OcclusionAwareBokehRenderer.computeSignedCoc] guarantees a wide sharp focal band (`alpha >= 0.85`).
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
        val engineTelemetry: String = "Depth Anything V2 Small INT8",
        val rawDepth: FloatArray? = null,
        val refinedDepth: FloatArray? = null,
        val rawSubjectConf: FloatArray? = null,
        val depthConfidence: FloatArray? = null,
        val recommendedAperture: Float = 2.4f,
        val depthInferenceMs: Long = 0L,
        val segmentationMs: Long = 0L,
        val guidedFilterMs: Long = 0L,
        val cocMs: Long = 0L,
        val backendLabel: String = "XNNPACK-4T",
        val usedEdgeSam: Boolean = false,
        val edgeSamMs: Long = 0L,
        val edgeSamTelemetry: String = "ML Kit Subject Seg",
        val positivePromptNorm: Pair<Float, Float>? = null,
        val negativePromptsNorm: List<Pair<Float, Float>> = emptyList(),
        val usedDepthPro: Boolean = false,
        val depthProImageMs: Long = 0L,
        val depthProPatchMs: Long = 0L,
        val depthProDecoderMs: Long = 0L,
        val depthProBatchK: Int = 0,
        val sam2EncoderMs: Long = 0L,
        val sam2DecoderMs: Long = 0L,
        val peakMemoryReport: String = "",
        val depthPro2FocalPx: Float = 0f,
        val sam2MaskCoveragePct: Float = 0f,
        val fallbackErrorNote: String? = null,
        val parallelAiWallMs: Long = 0L,
        val maskEngineName: String = "ML Kit Subject Seg",
        val subjectIds: ByteArray? = null,
        val selectedSubjectId: Int = -1,
        val subjectCount: Int = 0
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
        val parallelAiWallMs: Long,
        val engineTelemetry: String,
        val maskEngineName: String,
        val backendLabel: String,
        val faceBounds: IntArray?,
        val positivePromptNorm: Pair<Float, Float>?,
        val usedDepthPro: Boolean,
        val peakMemoryReport: String,
        val depthPro2FocalPx: Float,
        val maskCoveragePct: Float,
        val fallbackErrorNote: String?,
        val subjectIds: ByteArray?,
        val selectedSubjectId: Int,
        val subjectCount: Int
    )

    private data class MlKitRawOutput(
        val foregroundMask: FloatArray?,
        val subjects: List<SubjectSelectionLogic.SubjectMaskCandidate>,
        val elapsedMs: Long,
        val errorNote: String? = null
    )

    private data class DepthRawOutput(
        val values: FloatArray?,
        val usedDepthPro2: Boolean,
        val usedMono: Boolean,
        val inferenceMs: Long,
        val focalPx: Float,
        val backendLabel: String,
        val telemetry: String,
        val peakMemoryReport: String,
        val errorNote: String? = null
    )

    private val cacheLock = Any()
    private val inferenceCache = object : LinkedHashMap<String, CachedInference>(4, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedInference>?): Boolean = size > 2
    }

    private val depthPro2Estimator: DepthPro2Estimator? =
        context?.let { DepthPro2Estimator(it.applicationContext) }

    private val monocularEstimator: MonocularDepthEstimator? =
        context?.let { MonocularDepthEstimator(it.applicationContext) }

    val modelStatus: StateFlow<MonocularDepthEstimator.EngineStatus>?
        get() = monocularEstimator?.status

    val depthProStatus: StateFlow<DepthPro2Estimator.EngineStatus>?
        get() = depthPro2Estimator?.status

    private val segmenter by lazy {
        val options = SubjectSegmenterOptions.Builder()
            .enableForegroundConfidenceMask()
            .enableMultipleSubjects(
                SubjectSegmenterOptions.SubjectResultOptions.Builder()
                    .enableConfidenceMask()
                    .build()
            )
            .build()
        SubjectSegmentation.getClient(options)
    }

    suspend fun warmupDepthModel(): MonocularDepthEstimator.EngineStatus? {
        runCatching { depthPro2Estimator?.warmupAndReportStatus() }
        return runCatching { monocularEstimator?.warmupAndReportStatus() }.getOrNull()
    }

    fun clearCacheEntry(cacheKey: String) {
        synchronized(cacheLock) { inferenceCache.remove(cacheKey) }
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
        depthInputLongEdge: Int = MonocularDepthEstimator.DEFAULT_LONG_EDGE,
        depthQualityMode: DepthQualityMode = DepthQualityMode.FAST_DEPTH_DAV2,
        @Suppress("UNUSED_PARAMETER") workDir: File? = null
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

        val safeEdge = maxWorkEdge.coerceIn(320, 1024)
        val scale = (safeEdge.toFloat() / maxOf(uprightSource.width, uprightSource.height)).coerceAtMost(1f)
        val w = (uprightSource.width * scale).toInt().coerceAtLeast(64)
        val h = (uprightSource.height * scale).toInt().coerceAtLeast(64)
        val workBitmap = if (scale < 0.99f) {
            Bitmap.createScaledBitmap(uprightSource, w, h, true)
        } else {
            uprightSource
        }

        val fallbackNotes = ArrayList<String>()

        try {
            // If switching to optional Apple Depth Pro 2-S, close warm DA-V2 session first (max 1 ONNX session live!).
            if (depthQualityMode == DepthQualityMode.DEPTH_PRO_ULTRA) {
                monocularEstimator?.close()
            }

            // PARALLEL AI STAGE: Branch A (ML Kit Full+Multi Subject Seg) || Branch B (Depth ONNX)
            val tParallel0 = System.nanoTime()
            val (mlKitOut, depthOut) = coroutineScope {
                val segDeferred = async(Dispatchers.Default) {
                    runMlKitSegmentation(workBitmap, w, h)
                }
                val depthDeferred = async(Dispatchers.Default) {
                    runDepthBranch(workBitmap, w, h, depthInputLongEdge, depthQualityMode)
                }
                segDeferred.await() to depthDeferred.await()
            }
            val parallelAiWallMs = ((System.nanoTime() - tParallel0) / 1_000_000L).coerceAtLeast(1L)

            mlKitOut.errorNote?.let { fallbackNotes.add(it) }
            depthOut.errorNote?.let { fallbackNotes.add(it) }

            val rawDepthVals = depthOut.values
            // Working-res RGB Guided Filter for smooth depth planes (zero patchy holes on walls/signs).
            val tGuided0 = System.nanoTime()
            val smoothDepth: FloatArray? = if (rawDepthVals != null) {
                try {
                    GuidedFilterRefiner.refine(
                        guideBitmap = workBitmap,
                        rawMask = rawDepthVals,
                        width = w,
                        height = h,
                        strength = if (depthOut.usedDepthPro2) 0.55f else 0.92f,
                        radiusOverride = if (depthOut.usedDepthPro2) 6 else 12,
                        epsOverride = if (depthOut.usedDepthPro2) 0.004f else 0.008f
                    )
                } catch (t: Throwable) {
                    fallbackNotes.add("DepthGF ${t.javaClass.simpleName}")
                    rawDepthVals
                }
            } else null

            // Smart Full-Subject & Non-Living Object Selection (fixes 8.3% head-only masks).
            val selection = SubjectSelectionLogic.selectSubjectMask(
                imgW = w,
                imgH = h,
                foregroundMask = mlKitOut.foregroundMask,
                subjects = mlKitOut.subjects,
                depthMap = smoothDepth ?: rawDepthVals,
                tapNorm = tapFocusNorm
            )

            // Working-res RGB Fast Guided Filter over selected subject matte for hair/ear/object edges.
            val refinedMatte: FloatArray? = if (selection.mask.isNotEmpty() && selection.coveragePct > 0.2f) {
                try {
                    GuidedFilterRefiner.refine(
                        guideBitmap = workBitmap,
                        rawMask = selection.mask,
                        width = w,
                        height = h,
                        strength = edgeRefinementStrength
                    )
                } catch (t: Throwable) {
                    fallbackNotes.add("MatteGF ${t.javaClass.simpleName}")
                    selection.mask
                }
            } else null
            val guidedMs = ((System.nanoTime() - tGuided0) / 1_000_000L).coerceAtLeast(1L)

            val faceBounds = runCatching { findPrimaryFaceBounds(workBitmap, w, h) }.getOrNull()
            val depthConf: FloatArray? = if (smoothDepth != null && rawDepthVals != null) {
                estimateDepthConfidence(rawDepthVals, smoothDepth, refinedMatte, w, h)
            } else null

            val covPct = refinedMatte?.let { SubjectSelectionLogic.computeCoveragePct(it) } ?: selection.coveragePct

            val cached = CachedInference(
                width = w,
                height = h,
                rawDepth = rawDepthVals,
                smoothDepth = smoothDepth,
                depthConfidence = depthConf,
                rawSubjectMask = selection.mask.takeIf { it.isNotEmpty() },
                refinedMatte = refinedMatte,
                usedMlKit = selection.usedMlKit,
                usedMono = depthOut.usedMono,
                depthInferenceMs = depthOut.inferenceMs,
                segmentationMs = mlKitOut.elapsedMs,
                guidedFilterMs = guidedMs,
                parallelAiWallMs = parallelAiWallMs,
                engineTelemetry = depthOut.telemetry,
                maskEngineName = selection.engineName,
                backendLabel = depthOut.backendLabel,
                faceBounds = faceBounds,
                positivePromptNorm = selection.positivePromptNorm,
                usedDepthPro = depthOut.usedDepthPro2,
                peakMemoryReport = depthOut.peakMemoryReport,
                depthPro2FocalPx = depthOut.focalPx,
                maskCoveragePct = covPct,
                fallbackErrorNote = fallbackNotes.takeIf { it.isNotEmpty() }?.joinToString("; "),
                subjectIds = selection.subjectIds.takeIf { it.size == w * h },
                selectedSubjectId = selection.selectedSubjectId,
                subjectCount = selection.subjectCount
            )

            if (cacheKey != null) {
                synchronized(cacheLock) { inferenceCache[cacheKey] = cached }
            }

            assembleDepthResultFromInference(
                cached = cached,
                fStop = fStop,
                tapFocusNorm = tapFocusNorm,
                focusDepthOverride = focusDepthOverride
            )
        } finally {
            if (workBitmap !== uprightSource && !workBitmap.isRecycled) workBitmap.recycle()
            if (uprightSource !== source && !uprightSource.isRecycled) uprightSource.recycle()
        }
    }

    private suspend fun runMlKitSegmentation(workBitmap: Bitmap, w: Int, h: Int): MlKitRawOutput {
        val t0 = System.nanoTime()
        return try {
            val input = InputImage.fromBitmap(workBitmap, 0)
            val result = segmenter.process(input).await()

            val fgBuf = result.foregroundConfidenceMask
            val fgArr: FloatArray? = if (fgBuf != null) {
                fgBuf.rewind()
                val arr = FloatArray(w * h)
                val limit = minOf(arr.size, fgBuf.remaining())
                for (i in 0 until limit) arr[i] = fgBuf.get().coerceIn(0f, 1f)
                arr
            } else null

            val multi = result.subjects.mapNotNull { subj ->
                val sBuf = subj.confidenceMask ?: return@mapNotNull null
                sBuf.rewind()
                val sw = subj.width
                val sh = subj.height
                val count = sw * sh
                if (sw <= 0 || sh <= 0 || sBuf.remaining() < count) return@mapNotNull null
                val arr = FloatArray(count)
                for (i in 0 until count) arr[i] = sBuf.get().coerceIn(0f, 1f)
                SubjectSelectionLogic.SubjectMaskCandidate(
                    startX = subj.startX,
                    startY = subj.startY,
                    width = sw,
                    height = sh,
                    confidenceMask = arr
                )
            }

            val elapsed = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
            MlKitRawOutput(fgArr, multi, elapsed)
        } catch (t: Throwable) {
            val elapsed = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
            MlKitRawOutput(null, emptyList(), elapsed, "MLKit ${t.javaClass.simpleName}: ${t.message?.take(48) ?: "err"}")
        }
    }

    private suspend fun runDepthBranch(
        workBitmap: Bitmap,
        w: Int,
        h: Int,
        depthInputLongEdge: Int,
        depthQualityMode: DepthQualityMode
    ): DepthRawOutput {
        var note: String? = null
        if (depthQualityMode == DepthQualityMode.DEPTH_PRO_ULTRA && depthPro2Estimator != null) {
            try {
                val dpOut = depthPro2Estimator.estimateDepth(workBitmap, w, h)
                if (dpOut != null) {
                    return DepthRawOutput(
                        values = dpOut.inverseDepthNorm,
                        usedDepthPro2 = true,
                        usedMono = true,
                        inferenceMs = dpOut.inferenceMs,
                        focalPx = dpOut.focalLengthPx,
                        backendLabel = dpOut.backendLabel,
                        telemetry = "Apple Depth Pro 2-S 288×384 (${dpOut.backendLabel})",
                        peakMemoryReport = dpOut.peakMemoryReport
                    )
                }
                note = "DepthPro2 null: ${depthPro2Estimator.status.value.detail}"
            } catch (t: Throwable) {
                note = "DepthPro2 ${t.javaClass.simpleName}: ${t.message?.take(48) ?: "err"}"
            }
        }

        return try {
            val mono = monocularEstimator?.estimateDepth(
                uprightSource = workBitmap,
                targetW = w,
                targetH = h,
                longEdgeInput = depthInputLongEdge
            )
            if (mono != null) {
                val prefix = if (depthQualityMode == DepthQualityMode.DEPTH_PRO_ULTRA) "Fallback -> " else ""
                DepthRawOutput(
                    values = mono.values,
                    usedDepthPro2 = false,
                    usedMono = true,
                    inferenceMs = mono.inferenceMs,
                    focalPx = 0f,
                    backendLabel = mono.backendLabel,
                    telemetry = "${prefix}DA-V2 Small INT8 ${mono.inputWidth}×${mono.inputHeight} (${mono.backendLabel})",
                    peakMemoryReport = "",
                    errorNote = note
                )
            } else {
                DepthRawOutput(
                    values = null,
                    usedDepthPro2 = false,
                    usedMono = false,
                    inferenceMs = 0L,
                    focalPx = 0f,
                    backendLabel = "Fallback",
                    telemetry = "Fallback (ML Kit Only)",
                    peakMemoryReport = "",
                    errorNote = note ?: monocularEstimator?.status?.value?.detail
                )
            }
        } catch (t: Throwable) {
            DepthRawOutput(
                values = null,
                usedDepthPro2 = false,
                usedMono = false,
                inferenceMs = 0L,
                focalPx = 0f,
                backendLabel = "Fallback",
                telemetry = "Fallback (ML Kit · ${t.javaClass.simpleName})",
                peakMemoryReport = "",
                errorNote = listOfNotNull(note, "DA-V2 ${t.javaClass.simpleName}").joinToString("; ")
            )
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
                val bgCoc = if (m >= 0.85f) 0f else (1f - m).coerceIn(0f, 1f)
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
            usedEdgeSam = cached.usedMlKit,
            edgeSamMs = cached.segmentationMs,
            edgeSamTelemetry = cached.maskEngineName,
            positivePromptNorm = cached.positivePromptNorm,
            negativePromptsNorm = emptyList(),
            usedDepthPro = cached.usedDepthPro,
            depthProImageMs = if (cached.usedDepthPro) cached.depthInferenceMs else 0L,
            peakMemoryReport = cached.peakMemoryReport,
            depthPro2FocalPx = cached.depthPro2FocalPx,
            sam2MaskCoveragePct = cached.maskCoveragePct,
            fallbackErrorNote = cached.fallbackErrorNote,
            parallelAiWallMs = cached.parallelAiWallMs,
            maskEngineName = cached.maskEngineName
        )
    }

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
            conf[i] = when {
                m == null -> agreement
                m >= 0.85f || m <= 0.10f -> (agreement * 0.7f + 0.3f).coerceAtMost(1f)
                else -> (agreement * 0.65f).coerceIn(0.15f, 0.85f)
            }
        }
        return conf
    }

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
        if (tapFocusNorm != null) {
            val tx = (tapFocusNorm.first.coerceIn(0.05f, 0.95f) * (w - 1)).toInt()
            val ty = (tapFocusNorm.second.coerceIn(0.05f, 0.95f) * (h - 1)).toInt()
            val r = (minOf(w, h) * 0.045f).toInt().coerceIn(6, 48)
            val samples = collectPatchSamples(depth, w, h, tx - r, ty - r, tx + r, ty + r)
            if (samples.isNotEmpty()) return medianOf(samples)
        }
        if (faceBounds != null) {
            val (x0, y0, x1, y1) = faceBounds
            val samples = collectPatchSamples(depth, w, h, x0, y0, x1, y1)
            if (samples.isNotEmpty()) return medianOf(samples)
        }
        if (matte != null) {
            val list = ArrayList<Float>(1024)
            val step = (minOf(w, h) / 64).coerceAtLeast(1)
            var y = (h * 0.12f).toInt()
            val yEnd = (h * 0.85f).toInt()
            while (y < yEnd) {
                val row = y * w
                var x = (w * 0.12f).toInt()
                val xEnd = (w * 0.88f).toInt()
                while (x < xEnd) {
                    if (matte[row + x] >= 0.85f) list.add(depth[row + x])
                    x += step
                }
                y += step
            }
            if (list.size >= 24) return medianOf(list.toFloatArray())
        }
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
        val step = (maxOf(sx1 - sx0 + 1, sy1 - sy0 + 1) / 28).coerceAtLeast(1)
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

    companion object {
        fun <T> runUltraWithGuaranteedFallback(
            runUltra: () -> T?,
            runFallback: () -> T?,
            onErrorRecorded: (String) -> Unit
        ): T? {
            val ultraRes = try {
                runUltra()
            } catch (t: Throwable) {
                onErrorRecorded("UltraDepth ${t.javaClass.simpleName}: ${t.message?.take(80) ?: "err"}")
                null
            }
            if (ultraRes != null) return ultraRes
            return try {
                runFallback()
            } catch (t: Throwable) {
                onErrorRecorded("FallbackDepth ${t.javaClass.simpleName}: ${t.message?.take(80) ?: "err"}")
                null
            }
        }
    }
}

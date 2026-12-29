package com.velaraw.camera.pipeline

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import com.velaraw.camera.camera.GravityOrientationTracker
import com.velaraw.camera.data.CaptureJobState
import com.velaraw.camera.data.CapturedPhoto
import com.velaraw.camera.data.CompanionFormat
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.MediaStoreRepository
import com.velaraw.camera.data.RenderStageTimings
import com.velaraw.camera.data.ResolutionClass
import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.portrait.BokehRenderer
import com.velaraw.camera.portrait.PortraitDepthEngine
import com.velaraw.camera.portrait.PortraitSuperResEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * Application-scoped, crash/recreation-resilient background portrait pipeline.
 *
 * State machine per capture:
 *   CAPTURED -> RAW_SAVED -> PROCESSING -> PREVIEW_READY -> FINAL_SAVING -> COMPLETED
 *                                    \--> FAILED -> RETRYING
 *
 * Guarantees:
 * - Shutter stays responsive: caller saves untouched linear `.dng` immediately, hands off JPEG burst
 *   bytes here, and returns immediately while processing runs on a serialized worker (`maxConcurrent = 1`).
 * - Generates a fast ~2–4s portrait preview first (`_PREVIEW.jpg`) and exposes it to the gallery.
 * - Reuses cached Depth Anything V2 + ML Kit inference for the final quality render (zero duplicate inference).
 * - Replaces the temporary preview entry cleanly after verifying the final file is non-empty & decodable.
 * - Adapts working resolution under thermal throttling or low RAM to prevent OOM on Snapdragon 695.
 */
class PortraitJobManager(
    private val context: Context,
    private val mediaRepo: MediaStoreRepository,
    val depthEngine: PortraitDepthEngine
) {
    data class PortraitJobRecord(
        val jobId: String,
        val baseName: String,
        val state: CaptureJobState,
        val createdMs: Long,
        val dngUri: Uri? = null,
        val previewUri: Uri? = null,
        val unblurredUri: Uri? = null,
        val depthUri: Uri? = null,
        val width: Int = 0,
        val height: Int = 0,
        val iso: Int = 100,
        val exposureTimeNs: Long = 16_666_667L,
        val aperture: Float = 2.4f,
        val focalPreset: FocalPreset = FocalPreset.PORTRAIT_3X,
        val alreadyAppliedZoom: Float = 1.0f,
        val captureRotationDegrees: Int = 90,
        val deviceOrientationDegrees: Int = 0,
        val orientationSourceLabel: String = "TYPE_GRAVITY",
        val orientationFlatFallback: Boolean = false,
        val tapFocusNormX: Float? = null,
        val tapFocusNormY: Float? = null,
        val edgeRefinementStrength: Float = 0.78f,
        val saveDepthMap: Boolean = false,
        val companionFormat: CompanionFormat = CompanionFormat.JPEG_100,
        val captureWallMs: Long = 0L,
        val rawSaveMs: Long = 0L,
        val resolutionClass: ResolutionClass? = null,
        val sourceResolutionLabel: String? = null,
        val failureReason: String? = null,
        val attemptCount: Int = 0,
        val timings: RenderStageTimings? = null
    ) {
        fun toCapturedPhoto(fallbackUri: Uri? = null): CapturedPhoto? {
            val targetUri = previewUri ?: dngUri ?: fallbackUri ?: return null
            return CapturedPhoto(
                id = createdMs,
                displayName = baseName,
                previewUri = targetUri,
                dngUri = dngUri,
                unblurredUri = unblurredUri,
                depthUri = depthUri,
                mimeType = if (previewUri != null) {
                    if (state == CaptureJobState.PREVIEW_READY) "image/jpeg" else companionFormat.mimeType
                } else {
                    "image/x-adobe-dng"
                },
                width = width,
                height = height,
                dateTakenMs = createdMs,
                iso = iso,
                exposureTimeNs = exposureTimeNs,
                apertureLabel = String.format(java.util.Locale.US, "f/%.1f", aperture),
                focalEquivMm = focalPreset.equivMm,
                isPortrait = true,
                isMaxRes = width.toLong() * height.toLong() >= 40_000_000L,
                jobId = jobId,
                jobState = state,
                resolutionClass = resolutionClass,
                sourceResolutionLabel = sourceResolutionLabel,
                failureReason = failureReason,
                stageTimings = timings
            )
        }
    }

    private val managerScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val renderGate = Semaphore(permits = 1)
    private val jobsLock = Any()
    private val activeJobHandles = HashMap<String, Job>()

    private val ledgerFile = File(context.noBackupFilesDir, "vela_jobs.json")
    private val spoolRootDir = File(context.noBackupFilesDir, "pending_jobs")

    private val _jobs = MutableStateFlow<List<PortraitJobRecord>>(emptyList())
    val jobs: StateFlow<List<PortraitJobRecord>> = _jobs.asStateFlow()

    private val _latestCompletedOrActive = MutableStateFlow<CapturedPhoto?>(null)
    val latestPortraitPhoto: StateFlow<CapturedPhoto?> = _latestCompletedOrActive.asStateFlow()

    private val _statusToast = MutableStateFlow<String?>(null)
    val statusToast: StateFlow<String?> = _statusToast.asStateFlow()

    @Volatile private var recoveryStarted = false

    fun clearStatusToast() {
        _statusToast.value = null
    }

    fun getCurrentThermalLabel(): String {
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return "Nominal"
        return when (pm.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE, PowerManager.THERMAL_STATUS_LIGHT -> "Nominal"
            PowerManager.THERMAL_STATUS_MODERATE -> "Moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "Severe"
            PowerManager.THERMAL_STATUS_CRITICAL,
            PowerManager.THERMAL_STATUS_EMERGENCY,
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "Critical"
            else -> "Nominal"
        }
    }

    fun ensureRecovered() {
        if (recoveryStarted) return
        recoveryStarted = true
        managerScope.launch {
            mediaRepo.cleanupStalePendingEntries()
            val loaded = readLedgerFromDisk()
            if (loaded.isNotEmpty()) {
                _jobs.value = loaded
                for (rec in loaded) {
                    if (rec.state != CaptureJobState.COMPLETED && rec.state != CaptureJobState.FAILED) {
                        val spoolDir = File(spoolRootDir, rec.jobId)
                        if (spoolDir.exists() && spoolDir.listFiles()?.isNotEmpty() == true && rec.attemptCount < 2) {
                            enqueueWorker(rec.jobId)
                        } else {
                            updateRecord(rec.jobId) {
                                it.copy(
                                    state = CaptureJobState.FAILED,
                                    failureReason = "Interrupted before finish — tap Retry if RAW is safe"
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * Persists the burst JPEG frames safely to `noBackupFilesDir`, records job state `RAW_SAVED`,
     * and dispatches serialized background processing returning immediately to keep the shutter fast.
     */
    suspend fun enqueuePortraitJob(
        baseName: String,
        jpegFrames: List<ByteArray>,
        dngUri: Uri?,
        iso: Int,
        exposureTimeNs: Long,
        aperture: Float,
        focalPreset: FocalPreset,
        alreadyAppliedZoom: Float,
        captureRotationDegrees: Int,
        deviceOrientationDegrees: Int,
        orientationSourceLabel: String,
        orientationFlatFallback: Boolean,
        tapFocusNorm: Pair<Float, Float>?,
        edgeRefinementStrength: Float,
        saveDepthMap: Boolean,
        companionFormat: CompanionFormat,
        captureWallMs: Long,
        rawSaveMs: Long
    ): PortraitJobRecord = withContext(Dispatchers.IO) {
        val activeCount = _jobs.value.count {
            it.state == CaptureJobState.RAW_SAVED ||
                it.state == CaptureJobState.PROCESSING ||
                it.state == CaptureJobState.PREVIEW_READY ||
                it.state == CaptureJobState.FINAL_SAVING ||
                it.state == CaptureJobState.RETRYING
        }
        val jobId = UUID.randomUUID().toString()
        val spoolDir = File(spoolRootDir, jobId)
        spoolDir.mkdirs()
        jpegFrames.take(4).forEachIndexed { idx, bytes ->
            File(spoolDir, "frame_$idx.jpg").writeBytes(bytes)
        }

        val record = PortraitJobRecord(
            jobId = jobId,
            baseName = baseName,
            state = if (activeCount >= MAX_QUEUED_JOBS) CaptureJobState.FAILED else CaptureJobState.RAW_SAVED,
            createdMs = System.currentTimeMillis(),
            dngUri = dngUri,
            iso = iso,
            exposureTimeNs = exposureTimeNs,
            aperture = aperture,
            focalPreset = focalPreset,
            alreadyAppliedZoom = alreadyAppliedZoom,
            captureRotationDegrees = captureRotationDegrees,
            deviceOrientationDegrees = deviceOrientationDegrees,
            orientationSourceLabel = orientationSourceLabel,
            orientationFlatFallback = orientationFlatFallback,
            tapFocusNormX = tapFocusNorm?.first,
            tapFocusNormY = tapFocusNorm?.second,
            edgeRefinementStrength = edgeRefinementStrength,
            saveDepthMap = saveDepthMap,
            companionFormat = companionFormat,
            captureWallMs = captureWallMs,
            rawSaveMs = rawSaveMs,
            failureReason = if (activeCount >= MAX_QUEUED_JOBS) "Queue full — wait for current render and tap Retry" else null
        )

        synchronized(jobsLock) {
            val next = (listOf(record) + _jobs.value).take(24)
            _jobs.value = next
            writeLedgerToDisk(next)
        }
        record.toCapturedPhoto()?.let { _latestCompletedOrActive.value = it }

        if (activeCount < MAX_QUEUED_JOBS) {
            enqueueWorker(jobId)
        }
        record
    }

    fun retryJob(jobId: String) {
        val current = _jobs.value.firstOrNull { it.jobId == jobId } ?: return
        val spoolDir = File(spoolRootDir, jobId)
        if (!spoolDir.exists() || spoolDir.listFiles().isNullOrEmpty()) {
            _statusToast.value = "Source frames cleaned up — original DNG remains in DCIM/VelaRaw"
            return
        }
        updateRecord(jobId) {
            it.copy(
                state = CaptureJobState.RETRYING,
                failureReason = null
            )
        }
        enqueueWorker(jobId)
    }

    fun cancelJob(jobId: String) {
        val handle = synchronized(jobsLock) { activeJobHandles.remove(jobId) }
        handle?.cancel()
        depthEngine.clearCacheEntry(jobId)
        updateRecord(jobId) {
            it.copy(
                state = CaptureJobState.FAILED,
                failureReason = "Cancelled by user (DNG safe)"
            )
        }
    }

    private fun enqueueWorker(jobId: String) {
        val job = managerScope.launch {
            renderGate.withPermit {
                processSingleJob(jobId)
            }
        }
        synchronized(jobsLock) {
            activeJobHandles[jobId] = job
        }
    }

    private suspend fun processSingleJob(jobId: String) {
        val startWallNs = System.nanoTime()
        val rec = _jobs.value.firstOrNull { it.jobId == jobId } ?: return
        val spoolDir = File(spoolRootDir, jobId)
        var tempPreviewUri: Uri? = rec.previewUri

        try {
            updateRecord(jobId) {
                it.copy(
                    state = CaptureJobState.PROCESSING,
                    attemptCount = it.attemptCount + 1,
                    failureReason = null
                )
            }

            val frames = withContext(Dispatchers.IO) {
                spoolDir.listFiles()
                    ?.filter { it.name.startsWith("frame_") && it.name.endsWith(".jpg") }
                    ?.sortedBy { it.name }
                    ?.map { it.readBytes() }
                    ?: emptyList()
            }
            if (frames.isEmpty()) {
                throw IllegalStateException("Buffered source frames missing")
            }

            val budget = resolvePerformanceBudget()
            val tapFocus = if (rec.tapFocusNormX != null && rec.tapFocusNormY != null) {
                rec.tapFocusNormX to rec.tapFocusNormY
            } else null

            // =========================================================================
            // PHASE 1: FAST PREVIEW (target ~2–4s) — single-frame ROI + cached depth
            // =========================================================================
            val previewPair = PortraitSuperResEngine.extractFastPreviewBitmap(
                jpegBytes = frames.first(),
                expectedCaptureRotationDegrees = rec.captureRotationDegrees,
                focalPreset = rec.focalPreset,
                alreadyAppliedZoom = rec.alreadyAppliedZoom,
                maxLongEdge = 960
            ) ?: throw IllegalStateException("Unable to decode preview ROI")

            val previewSource = previewPair.first
            var previewBokeh: Bitmap? = null
            var depthResult: PortraitDepthEngine.DepthResult? = null
            try {
                // Compute neural Depth Anything V2 + ML Kit matte ONCE and cache under jobId!
                depthResult = depthEngine.computeDepthMap(
                    source = previewSource,
                    edgeRefinementStrength = rec.edgeRefinementStrength,
                    maxWorkEdge = budget.maxWorkEdge,
                    fStop = rec.aperture,
                    tapFocusNorm = tapFocus,
                    rotationDegrees = 0, // previewSource is ALREADY upright from gravity/EXIF transform
                    cacheKey = jobId,
                    depthInputLongEdge = budget.depthInputLongEdge
                )

                previewBokeh = BokehRenderer.renderFastPreviewBokeh(
                    source = previewSource,
                    depth = depthResult,
                    fStop = rec.aperture,
                    focalDepth = depthResult.focalDepth
                )

                val prevSave = mediaRepo.saveFastPreviewJpeg(
                    baseName = rec.baseName,
                    bitmap = previewBokeh,
                    iso = rec.iso,
                    exposureTimeNs = rec.exposureTimeNs,
                    aperture = rec.aperture,
                    focalEquivMm = rec.focalPreset.equivMm
                )
                val previewReadyMs = ((System.nanoTime() - startWallNs) / 1_000_000L).coerceAtLeast(1L)
                if (prevSave.uri != null) {
                    tempPreviewUri = prevSave.uri
                    val pw = previewBokeh.width
                    val ph = previewBokeh.height
                    val dr = depthResult
                    updateRecord(jobId) {
                        it.copy(
                            state = CaptureJobState.PREVIEW_READY,
                            previewUri = prevSave.uri,
                            width = pw,
                            height = ph,
                            timings = RenderStageTimings(
                                captureMs = rec.captureWallMs,
                                rawSaveMs = rec.rawSaveMs,
                                depthInferenceMs = dr.depthInferenceMs,
                                segmentationMs = dr.segmentationMs,
                                guidedFilterMs = dr.guidedFilterMs,
                                cocMs = dr.cocMs,
                                previewReadyMs = previewReadyMs,
                                thermalStatusLabel = budget.thermalLabel,
                                depthBackendLabel = dr.backendLabel
                            )
                        )
                    }
                    _statusToast.value = "Portrait preview ready (${String.format(java.util.Locale.US, "%.1f", previewReadyMs / 1000f)}s) · Rendering final..."
                }
            } finally {
                if (previewBokeh != null && !previewBokeh.isRecycled) previewBokeh.recycle()
                if (!previewSource.isRecycled) previewSource.recycle()
            }

            // =========================================================================
            // PHASE 2: FINAL QUALITY RENDER (reuses cached neural depth & matte!)
            // =========================================================================
            updateRecord(jobId) { it.copy(state = CaptureJobState.FINAL_SAVING) }

            val srResult = PortraitSuperResEngine.buildSuperResRoi(
                jpegFrames = frames,
                expectedCaptureRotationDegrees = rec.captureRotationDegrees,
                focalPreset = rec.focalPreset,
                alreadyAppliedZoom = rec.alreadyAppliedZoom,
                maxIntermediateLongEdge = budget.maxIntermediateEdge
            )
            val srBitmap = srResult.srRoiBitmap
            var finalBokeh: Bitmap? = null
            try {
                // Reuses cached depth & matte under jobId (ZERO duplicate ONNX/ML Kit inference!).
                val finalDepth = depthEngine.computeDepthMap(
                    source = srBitmap,
                    edgeRefinementStrength = rec.edgeRefinementStrength,
                    maxWorkEdge = budget.maxWorkEdge,
                    fStop = rec.aperture,
                    tapFocusNorm = tapFocus,
                    rotationDegrees = 0,
                    cacheKey = jobId,
                    depthInputLongEdge = budget.depthInputLongEdge
                )

                var savedDepthUri: Uri? = null
                if (rec.saveDepthMap) {
                    val depthBmp = finalDepth.toGrayscaleBitmap()
                    savedDepthUri = mediaRepo.saveDepthMapPng(rec.baseName, depthBmp)
                    depthBmp.recycle()
                }

                // Save upright calibrated unblurred companion (_FLAT) for Before/After + live AGSL refocus.
                val flatSave = mediaRepo.saveNeutralBitmapWithResult(
                    baseName = "${rec.baseName}_FLAT",
                    bitmap = srBitmap,
                    format = rec.companionFormat,
                    iso = rec.iso,
                    exposureTimeNs = rec.exposureTimeNs,
                    aperture = 1.7f,
                    focalEquivMm = rec.focalPreset.equivMm,
                    orientationDegrees = 0
                )

                val tBokeh0 = System.nanoTime()
                finalBokeh = BokehRenderer.renderPortraitFullQuality(
                    sharpSource = srBitmap,
                    depth = finalDepth,
                    fStop = rec.aperture,
                    focalDepth = finalDepth.focalDepth,
                    maxBokehEdge = budget.maxBokehEdge
                )
                val bokehMs = ((System.nanoTime() - tBokeh0) / 1_000_000L).coerceAtLeast(1L)

                val tEnc0 = System.nanoTime()
                val finalSave = mediaRepo.saveNeutralBitmapWithResult(
                    baseName = rec.baseName,
                    bitmap = finalBokeh,
                    format = rec.companionFormat,
                    iso = rec.iso,
                    exposureTimeNs = rec.exposureTimeNs,
                    aperture = rec.aperture,
                    focalEquivMm = rec.focalPreset.equivMm,
                    orientationDegrees = 0
                )
                val encMs = ((System.nanoTime() - tEnc0) / 1_000_000L).coerceAtLeast(1L)

                val finalUri = finalSave.uri ?: throw IllegalStateException(
                    finalSave.error ?: "Failed to verify final portrait file"
                )

                // Replace temporary preview URI cleanly (zero duplicate gallery entries).
                if (tempPreviewUri != null && tempPreviewUri != finalUri) {
                    mediaRepo.deleteUri(tempPreviewUri)
                }

                val totalFinalMs = ((System.nanoTime() - startWallNs) / 1_000_000L).coerceAtLeast(1L)
                val prevReadyMs = _jobs.value.firstOrNull { it.jobId == jobId }?.timings?.previewReadyMs ?: totalFinalMs
                val timings = RenderStageTimings(
                    captureMs = rec.captureWallMs,
                    rawSaveMs = rec.rawSaveMs,
                    srMergeMs = srResult.srMergeMs,
                    depthInferenceMs = finalDepth.depthInferenceMs,
                    segmentationMs = finalDepth.segmentationMs,
                    guidedFilterMs = finalDepth.guidedFilterMs,
                    cocMs = finalDepth.cocMs,
                    previewReadyMs = prevReadyMs,
                    bokehRenderMs = bokehMs,
                    encodeAndSaveMs = encMs,
                    totalFinalMs = totalFinalMs,
                    thermalStatusLabel = budget.thermalLabel,
                    depthBackendLabel = finalDepth.backendLabel
                )

                val orientSummary = "${GravityOrientationTracker.orientationName(rec.deviceOrientationDegrees)} · " +
                    "camRot=${rec.captureRotationDegrees}° (${rec.orientationSourceLabel}" +
                    if (rec.orientationFlatFallback) ", flat-hold)" else ")"

                // Populate developer-only Portrait Diagnostic Lab (9 views + legacy A/B compare).
                PortraitDiagnosticLab.recordSnapshot(
                    jobId = jobId,
                    displayName = rec.baseName,
                    sharpSource = srBitmap,
                    finalBokeh = finalBokeh,
                    depth = finalDepth,
                    resolutionClass = srResult.resolutionClass,
                    sourceResolutionLabel = srResult.sourceResolutionLabel,
                    framesMerged = srResult.framesMerged,
                    fallbackReason = srResult.fallbackReason,
                    appliedAperture = rec.aperture,
                    orientationSummary = orientSummary,
                    timings = timings
                )

                val fw = finalBokeh.width
                val fh = finalBokeh.height
                updateRecord(jobId) {
                    it.copy(
                        state = CaptureJobState.COMPLETED,
                        previewUri = finalUri,
                        unblurredUri = flatSave.uri,
                        depthUri = savedDepthUri,
                        width = fw,
                        height = fh,
                        resolutionClass = srResult.resolutionClass,
                        sourceResolutionLabel = srResult.sourceResolutionLabel,
                        failureReason = null,
                        timings = timings
                    )
                }

                // Clean up temporary burst frames & inference cache once final file is verified!
                withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }
                depthEngine.clearCacheEntry(jobId)

                val resTag = srResult.resolutionClass.badge
                val sec = String.format(java.util.Locale.US, "%.1fs", totalFinalMs / 1000f)
                _statusToast.value = "Portrait saved · $resTag ($sec)"
            } finally {
                if (finalBokeh != null && !finalBokeh.isRecycled) finalBokeh.recycle()
                if (!srBitmap.isRecycled) srBitmap.recycle()
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val msg = t.message ?: t.javaClass.simpleName
            updateRecord(jobId) {
                it.copy(
                    state = CaptureJobState.FAILED,
                    failureReason = msg
                )
            }
            _statusToast.value = "Portrait failed: $msg (DNG safe)"
        } finally {
            synchronized(jobsLock) { activeJobHandles.remove(jobId) }
        }
    }

    private data class PerfBudget(
        val maxWorkEdge: Int,
        val depthInputLongEdge: Int,
        val maxIntermediateEdge: Int,
        val maxBokehEdge: Int,
        val thermalLabel: String
    )

    private fun resolvePerformanceBudget(): PerfBudget {
        val thermalLabel = getCurrentThermalLabel()
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val isWarm = pm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q &&
            pm.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE

        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val availMb = memInfo.availMem / (1024L * 1024L)
        val lowRam = memInfo.lowMemory || availMb in 1..650

        return if (isWarm || lowRam) {
            PerfBudget(
                maxWorkEdge = 864,
                depthInputLongEdge = 280,
                maxIntermediateEdge = 2304,
                maxBokehEdge = 1280,
                thermalLabel = if (isWarm) "$thermalLabel (throttled)" else "Low RAM"
            )
        } else {
            PerfBudget(
                maxWorkEdge = 1024,
                depthInputLongEdge = 350,
                maxIntermediateEdge = 3082,
                maxBokehEdge = 1600,
                thermalLabel = thermalLabel
            )
        }
    }

    private fun updateRecord(jobId: String, transform: (PortraitJobRecord) -> PortraitJobRecord) {
        var updatedRec: PortraitJobRecord? = null
        synchronized(jobsLock) {
            val next = _jobs.value.map { rec ->
                if (rec.jobId == jobId) {
                    val mod = transform(rec)
                    updatedRec = mod
                    mod
                } else rec
            }
            _jobs.value = next
            writeLedgerToDisk(next)
        }
        updatedRec?.toCapturedPhoto()?.let { photo ->
            val currentLatest = _latestCompletedOrActive.value
            if (currentLatest == null || currentLatest.jobId == jobId || photo.dateTakenMs >= currentLatest.dateTakenMs) {
                _latestCompletedOrActive.value = photo
            }
        }
    }

    private fun writeLedgerToDisk(list: List<PortraitJobRecord>) {
        runCatching {
            val arr = JSONArray()
            for (r in list) {
                val obj = JSONObject().apply {
                    put("jobId", r.jobId)
                    put("baseName", r.baseName)
                    put("state", r.state.name)
                    put("createdMs", r.createdMs)
                    r.dngUri?.let { put("dngUri", it.toString()) }
                    r.previewUri?.let { put("previewUri", it.toString()) }
                    r.unblurredUri?.let { put("unblurredUri", it.toString()) }
                    r.depthUri?.let { put("depthUri", it.toString()) }
                    put("width", r.width)
                    put("height", r.height)
                    put("iso", r.iso)
                    put("exposureTimeNs", r.exposureTimeNs)
                    put("aperture", r.aperture.toDouble())
                    put("focalPreset", r.focalPreset.name)
                    put("alreadyAppliedZoom", r.alreadyAppliedZoom.toDouble())
                    put("captureRotationDegrees", r.captureRotationDegrees)
                    put("deviceOrientationDegrees", r.deviceOrientationDegrees)
                    put("orientationSourceLabel", r.orientationSourceLabel)
                    put("orientationFlatFallback", r.orientationFlatFallback)
                    r.tapFocusNormX?.let { put("tapFocusNormX", it.toDouble()) }
                    r.tapFocusNormY?.let { put("tapFocusNormY", it.toDouble()) }
                    put("edgeRefinementStrength", r.edgeRefinementStrength.toDouble())
                    put("saveDepthMap", r.saveDepthMap)
                    put("companionFormat", r.companionFormat.name)
                    put("captureWallMs", r.captureWallMs)
                    put("rawSaveMs", r.rawSaveMs)
                    r.resolutionClass?.let { put("resolutionClass", it.name) }
                    r.sourceResolutionLabel?.let { put("sourceResolutionLabel", it) }
                    r.failureReason?.let { put("failureReason", it) }
                    put("attemptCount", r.attemptCount)
                }
                arr.put(obj)
            }
            val tmp = File(context.noBackupFilesDir, "vela_jobs.json.tmp")
            tmp.writeText(arr.toString())
            if (!tmp.renameTo(ledgerFile)) {
                tmp.copyTo(ledgerFile, overwrite = true)
                tmp.delete()
            }
        }
    }

    private fun readLedgerFromDisk(): List<PortraitJobRecord> = runCatching {
        if (!ledgerFile.exists()) return emptyList()
        val arr = JSONArray(ledgerFile.readText())
        val out = ArrayList<PortraitJobRecord>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val state = runCatching { CaptureJobState.valueOf(o.getString("state")) }
                .getOrDefault(CaptureJobState.FAILED)
            val focal = runCatching { FocalPreset.valueOf(o.optString("focalPreset", FocalPreset.PORTRAIT_3X.name)) }
                .getOrDefault(FocalPreset.PORTRAIT_3X)
            val fmt = runCatching { CompanionFormat.valueOf(o.optString("companionFormat", CompanionFormat.JPEG_100.name)) }
                .getOrDefault(CompanionFormat.JPEG_100)
            val resClass = if (o.has("resolutionClass")) {
                runCatching { ResolutionClass.valueOf(o.getString("resolutionClass")) }.getOrNull()
            } else null

            out.add(
                PortraitJobRecord(
                    jobId = o.getString("jobId"),
                    baseName = o.getString("baseName"),
                    state = state,
                    createdMs = o.optLong("createdMs", System.currentTimeMillis()),
                    dngUri = o.optString("dngUri").takeIf { it.isNotBlank() }?.let(Uri::parse),
                    previewUri = o.optString("previewUri").takeIf { it.isNotBlank() }?.let(Uri::parse),
                    unblurredUri = o.optString("unblurredUri").takeIf { it.isNotBlank() }?.let(Uri::parse),
                    depthUri = o.optString("depthUri").takeIf { it.isNotBlank() }?.let(Uri::parse),
                    width = o.optInt("width", 0),
                    height = o.optInt("height", 0),
                    iso = o.optInt("iso", 100),
                    exposureTimeNs = o.optLong("exposureTimeNs", 16_666_667L),
                    aperture = o.optDouble("aperture", 2.4).toFloat(),
                    focalPreset = focal,
                    alreadyAppliedZoom = o.optDouble("alreadyAppliedZoom", 1.0).toFloat(),
                    captureRotationDegrees = o.optInt("captureRotationDegrees", 90),
                    deviceOrientationDegrees = o.optInt("deviceOrientationDegrees", 0),
                    orientationSourceLabel = o.optString("orientationSourceLabel", "TYPE_GRAVITY"),
                    orientationFlatFallback = o.optBoolean("orientationFlatFallback", false),
                    tapFocusNormX = if (o.has("tapFocusNormX")) o.optDouble("tapFocusNormX").toFloat() else null,
                    tapFocusNormY = if (o.has("tapFocusNormY")) o.optDouble("tapFocusNormY").toFloat() else null,
                    edgeRefinementStrength = o.optDouble("edgeRefinementStrength", 0.78).toFloat(),
                    saveDepthMap = o.optBoolean("saveDepthMap", false),
                    companionFormat = fmt,
                    captureWallMs = o.optLong("captureWallMs", 0L),
                    rawSaveMs = o.optLong("rawSaveMs", 0L),
                    resolutionClass = resClass,
                    sourceResolutionLabel = o.optString("sourceResolutionLabel").takeIf { it.isNotBlank() },
                    failureReason = o.optString("failureReason").takeIf { it.isNotBlank() },
                    attemptCount = o.optInt("attemptCount", 0)
                )
            )
        }
        out
    }.getOrDefault(emptyList())

    companion object {
        private const val MAX_QUEUED_JOBS = 6
    }
}

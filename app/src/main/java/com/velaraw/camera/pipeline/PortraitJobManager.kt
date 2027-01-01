package com.velaraw.camera.pipeline

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import com.velaraw.camera.camera.BayerSuperResEngine
import com.velaraw.camera.camera.CameraOrientation
import com.velaraw.camera.camera.RawCaptureProcessor
import com.velaraw.camera.camera.UltraHighResCameraProbe
import com.velaraw.camera.color.CubeLutEngine
import com.velaraw.camera.color.LumoColorEngine
import com.velaraw.camera.data.CaptureJobState
import com.velaraw.camera.data.CapturedPhoto
import com.velaraw.camera.data.CompanionFormat
import com.velaraw.camera.data.DepthQualityMode
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.FormatMode
import com.velaraw.camera.data.MediaStoreRepository
import com.velaraw.camera.data.OutputResolution
import com.velaraw.camera.data.RenderStageTimings
import com.velaraw.camera.data.ResolutionClass
import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.editor.EditorTapAndDepthLogic
import com.velaraw.camera.editor.PortraitSessionStore
import com.velaraw.camera.gpu.GlesPortraitProcessor
import com.velaraw.camera.portrait.BokehRenderer
import com.velaraw.camera.portrait.OcclusionAwareBokehRenderer
import com.velaraw.camera.portrait.PortraitDepthEngine
import com.velaraw.camera.portrait.PortraitSuperResEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.UUID

/**
 * Application-scoped persistent capture & portrait job coordinator.
 * - Default fast path (**Spectra Hardware ISP Portrait**): executes immediately on [fastScope]
 *   with zero WorkManager scheduling overhead for **2–3s** wall-clock delivery to Gallery.
 * - **Pro RAW Burst (Slow)** path: backed by Android 14 foreground WorkManager + disk checkpoints.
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
        val isPortrait: Boolean = true,
        val useRawMfsr: Boolean = false,
        val useSpectraIsp: Boolean = false,
        val shutterElapsedMs: Long = 0L,
        val outputResolution: OutputResolution = OutputResolution.SUPER_RES_24MP,
        val depthQualityMode: DepthQualityMode = DepthQualityMode.FAST_DEPTH_DAV2,
        val formatMode: FormatMode = FormatMode.RAW_PLUS_LUMO,
        val saveFlatDng: Boolean = false,
        val isBacklitScene: Boolean = false,
        val subjectLutPath: String? = null,
        val subjectLutName: String = CubeLutEngine.DEFAULT_SUBJECT_LABEL,
        val backgroundLutPath: String? = null,
        val backgroundLutName: String = CubeLutEngine.DEFAULT_BACKGROUND_LABEL,
        val lutIntensity: Float = 1.0f,
        val dngUri: Uri? = null,
        val dngSaved: Boolean = false,
        val dngSaveError: String? = null,
        val previewUri: Uri? = null,
        val rawPortraitUri: Uri? = null,
        val lumoUri: Uri? = null,
        val unblurredUri: Uri? = null,
        val depthUri: Uri? = null,
        val width: Int = 0,
        val height: Int = 0,
        val iso: Int = 100,
        val exposureTimeNs: Long = 16_666_667L,
        val aperture: Float = 2.4f,
        val focalPreset: FocalPreset = FocalPreset.STANDARD_2X,
        val alreadyAppliedZoom: Float = 1.0f,
        val captureRotationDegrees: Int = 90,
        val deviceOrientationDegrees: Int = 0,
        val surfaceRotation: Int = android.view.Surface.ROTATION_0,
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
        val framesMerged: Int = 0,
        val framesRejected: Int = 0,
        val hdrShortFramesMerged: Int = 0,
        val psfDeconvMs: Long = 0L,
        val chromaDenoiseMs: Long = 0L,
        val microContrastMs: Long = 0L,
        val edgeSamMs: Long = 0L,
        val lumoGradeMs: Long = 0L,
        val wbTelemetry: String? = null,
        val rawOutputInfo: String? = null,
        val lumoOutputInfo: String? = null,
        val failureReason: String? = null,
        val attemptCount: Int = 0,
        val timings: RenderStageTimings? = null,
        val editSessionId: String? = null,
        val portraitSessionLimit: Int = 60,
        val isNative64MpPortrait: Boolean = false,
        val ultraResPathLabel: String = "16MP Fallback",
        val activePackageId: String = ""
    ) {
        fun toCapturedPhoto(fallbackUri: Uri? = null): CapturedPhoto? {
            val targetUri = lumoUri ?: rawPortraitUri ?: previewUri ?: dngUri ?: fallbackUri ?: return null
            return CapturedPhoto(
                id = createdMs,
                displayName = baseName,
                previewUri = targetUri,
                dngUri = dngUri,
                rawPortraitUri = rawPortraitUri,
                lumoUri = lumoUri,
                unblurredUri = unblurredUri ?: rawPortraitUri,
                depthUri = depthUri,
                mimeType = if (lumoUri != null || rawPortraitUri != null || previewUri != null) {
                    if (state == CaptureJobState.PREVIEW_READY) "image/jpeg" else companionFormat.mimeType
                } else {
                    "image/x-adobe-dng"
                },
                width = width,
                height = height,
                dateTakenMs = createdMs,
                iso = iso,
                exposureTimeNs = exposureTimeNs,
                apertureLabel = if (isPortrait) String.format(Locale.US, "f/%.1f", aperture) else "f/1.7",
                focalEquivMm = focalPreset.equivMm,
                isPortrait = isPortrait,
                isMaxRes = width.toLong() * height.toLong() >= 23_000_000L,
                jobId = jobId,
                jobState = state,
                resolutionClass = resolutionClass,
                sourceResolutionLabel = sourceResolutionLabel,
                failureReason = failureReason,
                stageTimings = timings,
                editSessionId = editSessionId
            )
        }
    }

    private val workManager by lazy { WorkManager.getInstance(context) }
    private val fastScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val renderGate = Semaphore(permits = 1)
    private val jobsLock = Any()
    private val lutCacheLock = Any()
    private var cachedBuiltInSubjLut: CubeLutEngine.CubeLut3D? = null
    private var cachedBuiltInBgLut: CubeLutEngine.CubeLut3D? = null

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

    fun allocateSpoolDir(jobId: String = UUID.randomUUID().toString()): Pair<String, File> {
        val dir = File(spoolRootDir, jobId).apply { mkdirs() }
        return jobId to dir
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
        kotlinx.coroutines.CoroutineScope(kotlinx.coroutines.SupervisorJob() + Dispatchers.IO).launch {
            mediaRepo.cleanupStalePendingEntries()
            val loaded = readLedgerFromDisk()
            if (loaded.isNotEmpty()) {
                _jobs.value = loaded
                for (rec in loaded) {
                    if (rec.state != CaptureJobState.COMPLETED && rec.state != CaptureJobState.FAILED) {
                        val spoolDir = File(spoolRootDir, rec.jobId)
                        val hasCheckpoint = PortraitCheckpointStore.mergedRgbFile(context, rec.jobId).exists()
                        if ((hasCheckpoint || (spoolDir.exists() && !spoolDir.listFiles().isNullOrEmpty())) && rec.attemptCount < 2) {
                            scheduleWorker(rec.jobId)
                        } else {
                            updateRecord(rec.jobId) {
                                it.copy(
                                    state = CaptureJobState.FAILED,
                                    failureReason = "Interrupted before finish ${dngStatusSuffix(rec)}"
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * Enqueues a 16MP `RAW_SENSOR` Bayer MFSR capture job (Photo or Portrait) onto Android 14
     * foreground WorkManager after saving [rawMetadata] into the job spool directory.
     */
    suspend fun enqueueRawMfsrJob(
        jobId: String,
        baseName: String,
        spoolDir: File,
        rawMetadata: BayerSuperResEngine.RawMetadata,
        isPortrait: Boolean,
        outputResolution: OutputResolution,
        depthQualityMode: DepthQualityMode = DepthQualityMode.DEPTH_PRO_ULTRA,
        formatMode: FormatMode = FormatMode.RAW_PLUS_LUMO,
        saveFlatDng: Boolean = false,
        isBacklitScene: Boolean,
        subjectLutPath: String? = null,
        subjectLutName: String = CubeLutEngine.DEFAULT_SUBJECT_LABEL,
        backgroundLutPath: String? = null,
        backgroundLutName: String = CubeLutEngine.DEFAULT_BACKGROUND_LABEL,
        lutIntensity: Float = 1.0f,
        dngUri: Uri?,
        dngSaved: Boolean = dngUri != null,
        dngSaveError: String? = null,
        iso: Int,
        exposureTimeNs: Long,
        aperture: Float,
        focalPreset: FocalPreset,
        captureRotationDegrees: Int,
        deviceOrientationDegrees: Int,
        surfaceRotation: Int,
        orientationSourceLabel: String,
        orientationFlatFallback: Boolean,
        tapFocusNorm: Pair<Float, Float>?,
        edgeRefinementStrength: Float,
        saveDepthMap: Boolean,
        companionFormat: CompanionFormat,
        captureWallMs: Long,
        rawSaveMs: Long,
        shutterElapsedMs: Long = 0L
    ): PortraitJobRecord = withContext(Dispatchers.IO) {
        writeRawMetadataJson(File(spoolDir, "raw_meta.json"), rawMetadata)

        val record = PortraitJobRecord(
            jobId = jobId,
            baseName = baseName,
            state = CaptureJobState.RAW_SAVED,
            createdMs = System.currentTimeMillis(),
            isPortrait = isPortrait,
            useRawMfsr = true,
            useSpectraIsp = false,
            shutterElapsedMs = shutterElapsedMs,
            outputResolution = outputResolution,
            depthQualityMode = depthQualityMode,
            formatMode = formatMode,
            saveFlatDng = saveFlatDng,
            isBacklitScene = isBacklitScene,
            subjectLutPath = subjectLutPath,
            subjectLutName = subjectLutName,
            backgroundLutPath = backgroundLutPath,
            backgroundLutName = backgroundLutName,
            lutIntensity = lutIntensity.coerceIn(0f, 1f),
            dngUri = dngUri.takeIf { dngSaved },
            dngSaved = dngSaved && dngUri != null,
            dngSaveError = dngSaveError,
            iso = iso,
            exposureTimeNs = exposureTimeNs,
            aperture = aperture,
            focalPreset = focalPreset,
            alreadyAppliedZoom = 1.0f,
            captureRotationDegrees = captureRotationDegrees,
            deviceOrientationDegrees = deviceOrientationDegrees,
            surfaceRotation = surfaceRotation,
            orientationSourceLabel = orientationSourceLabel,
            orientationFlatFallback = orientationFlatFallback,
            tapFocusNormX = tapFocusNorm?.first,
            tapFocusNormY = tapFocusNorm?.second,
            edgeRefinementStrength = edgeRefinementStrength,
            saveDepthMap = saveDepthMap,
            companionFormat = companionFormat,
            captureWallMs = captureWallMs,
            rawSaveMs = rawSaveMs,
            sourceResolutionLabel = String.format(
                Locale.US,
                "%.1fMP RAW_SENSOR (%dx%d)",
                (rawMetadata.width.toLong() * rawMetadata.height.toLong()) / 1_000_000.0,
                rawMetadata.width,
                rawMetadata.height
            )
        )
        registerAndDispatch(record)
    }

    /**
     * Fast default Portrait path (2–3s total wall time):
     * Spools the single Spectra Hardware ISP JPEG to disk for crash safety, then runs immediately
     * on [fastScope] with zero WorkManager scheduling jitter.
     */
    suspend fun enqueueSpectraPortraitJob(
        baseName: String,
        jpegBytes: ByteArray,
        depthQualityMode: DepthQualityMode,
        formatMode: FormatMode,
        saveFlatDng: Boolean,
        subjectLutPath: String?,
        subjectLutName: String,
        backgroundLutPath: String?,
        backgroundLutName: String,
        lutIntensity: Float,
        iso: Int,
        exposureTimeNs: Long,
        aperture: Float,
        focalPreset: FocalPreset,
        alreadyAppliedZoom: Float,
        captureRotationDegrees: Int,
        deviceOrientationDegrees: Int,
        surfaceRotation: Int,
        orientationSourceLabel: String,
        orientationFlatFallback: Boolean,
        tapFocusNorm: Pair<Float, Float>?,
        edgeRefinementStrength: Float,
        saveDepthMap: Boolean,
        companionFormat: CompanionFormat,
        captureWallMs: Long,
        shutterElapsedMs: Long,
        jpegSourceSizeLabel: String,
        portraitSessionLimit: Int = 60,
        isNative64MpPortrait: Boolean = false,
        ultraResPathLabel: String = "16MP Fallback",
        activePackageId: String = ""
    ): PortraitJobRecord = withContext(Dispatchers.IO) {
        val (jobId, spoolDir) = allocateSpoolDir()
        File(spoolDir, "frame_0.jpg").writeBytes(jpegBytes)
        val record = PortraitJobRecord(
            jobId = jobId,
            baseName = baseName,
            state = CaptureJobState.CAPTURED,
            createdMs = System.currentTimeMillis(),
            isPortrait = true,
            useRawMfsr = false,
            useSpectraIsp = true,
            shutterElapsedMs = shutterElapsedMs,
            depthQualityMode = depthQualityMode,
            formatMode = formatMode,
            saveFlatDng = saveFlatDng,
            subjectLutPath = subjectLutPath,
            subjectLutName = subjectLutName,
            backgroundLutPath = backgroundLutPath,
            backgroundLutName = backgroundLutName,
            lutIntensity = lutIntensity.coerceIn(0f, 1f),
            iso = iso,
            exposureTimeNs = exposureTimeNs,
            aperture = aperture,
            focalPreset = focalPreset,
            alreadyAppliedZoom = alreadyAppliedZoom,
            captureRotationDegrees = captureRotationDegrees,
            deviceOrientationDegrees = deviceOrientationDegrees,
            surfaceRotation = surfaceRotation,
            orientationSourceLabel = orientationSourceLabel,
            orientationFlatFallback = orientationFlatFallback,
            tapFocusNormX = tapFocusNorm?.first,
            tapFocusNormY = tapFocusNorm?.second,
            edgeRefinementStrength = edgeRefinementStrength,
            saveDepthMap = saveDepthMap,
            companionFormat = companionFormat,
            captureWallMs = captureWallMs,
            sourceResolutionLabel = jpegSourceSizeLabel,
            portraitSessionLimit = portraitSessionLimit,
            isNative64MpPortrait = isNative64MpPortrait,
            ultraResPathLabel = ultraResPathLabel,
            activePackageId = activePackageId.ifBlank { context.packageName }
        )
        synchronized(jobsLock) {
            val next = (listOf(record) + _jobs.value).take(24)
            _jobs.value = next
            writeLedgerToDisk(next)
        }
        fastScope.launch {
            renderGate.withPermit {
                runCatching { executeSpectraPortraitJob(record) }
            }
        }
        record
    }

    /**
     * Fallback enqueue strictly for devices whose HAL cannot expose `RAW_SENSOR`.
     */
    suspend fun enqueuePortraitJob(
        baseName: String,
        jpegFrames: List<ByteArray>,
        dngUri: Uri?,
        dngSaved: Boolean = dngUri != null,
        dngSaveError: String? = null,
        saveFlatDng: Boolean = false,
        formatMode: FormatMode = FormatMode.RAW_PLUS_LUMO,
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
        val (jobId, spoolDir) = allocateSpoolDir()
        jpegFrames.take(4).forEachIndexed { idx, bytes ->
            File(spoolDir, "frame_$idx.jpg").writeBytes(bytes)
        }
        val record = PortraitJobRecord(
            jobId = jobId,
            baseName = baseName,
            state = CaptureJobState.RAW_SAVED,
            createdMs = System.currentTimeMillis(),
            isPortrait = true,
            useRawMfsr = false,
            formatMode = formatMode,
            saveFlatDng = saveFlatDng,
            dngUri = dngUri.takeIf { dngSaved },
            dngSaved = dngSaved && dngUri != null,
            dngSaveError = dngSaveError,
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
            rawSaveMs = rawSaveMs
        )
        registerAndDispatch(record)
    }

    private fun registerAndDispatch(record: PortraitJobRecord): PortraitJobRecord {
        synchronized(jobsLock) {
            val next = (listOf(record) + _jobs.value).take(24)
            _jobs.value = next
            writeLedgerToDisk(next)
        }
        record.toCapturedPhoto()?.let { _latestCompletedOrActive.value = it }
        scheduleWorker(record.jobId)
        return record
    }

    fun retryJob(jobId: String) {
        val rec = _jobs.value.firstOrNull { it.jobId == jobId }
        val spoolDir = File(spoolRootDir, jobId)
        val hasCheckpoint = PortraitCheckpointStore.mergedRgbFile(context, jobId).exists()
        if (!hasCheckpoint && (!spoolDir.exists() || spoolDir.listFiles().isNullOrEmpty())) {
            val suffix = rec?.let { dngStatusSuffix(it) } ?: "(Flat DNG off)"
            _statusToast.value = "Source frames cleaned up $suffix"
            return
        }
        updateRecord(jobId) {
            it.copy(
                state = CaptureJobState.RETRYING,
                failureReason = null
            )
        }
        scheduleWorker(jobId)
    }

    fun cancelJob(jobId: String) {
        val rec = _jobs.value.firstOrNull { it.jobId == jobId }
        runCatching { workManager.cancelUniqueWork("vela_portrait_$jobId") }
        PortraitCheckpointStore.clearJob(context, jobId)
        depthEngine.clearCacheEntry(jobId)
        val suffix = rec?.let { dngStatusSuffix(it) } ?: "(Flat DNG off)"
        updateRecord(jobId) {
            it.copy(
                state = CaptureJobState.FAILED,
                failureReason = "Cancelled by user $suffix"
            )
        }
    }

    private fun dngStatusSuffix(rec: PortraitJobRecord): String = when {
        rec.dngSaved && rec.dngUri != null -> "(DNG safe)"
        !rec.saveFlatDng -> "(Flat DNG off)"
        !rec.dngSaveError.isNullOrBlank() -> "(DNG FAILED: ${rec.dngSaveError})"
        else -> "(DNG not saved)"
    }

    private fun scheduleWorker(jobId: String) {
        val req = OneTimeWorkRequestBuilder<PortraitProcessingWorker>()
            .setInputData(
                Data.Builder()
                    .putString(PortraitProcessingWorker.KEY_JOB_ID, jobId)
                    .build()
            )
            .addTag("vela_processing")
            .build()
        workManager.enqueueUniqueWork(
            "vela_portrait_$jobId",
            ExistingWorkPolicy.KEEP,
            req
        )
    }

    /**
     * Executed by [PortraitProcessingWorker] under Android 14 foreground `dataSync` quota.
     * Serializes heavy MFSR / depth / bokeh passes and resumes from disk checkpoints if restarted.
     */
    suspend fun executeJobWithCheckpoints(
        jobId: String,
        onProgress: suspend (String) -> Unit
    ) {
        renderGate.withPermit {
            val rec = _jobs.value.firstOrNull { it.jobId == jobId }
                ?: readLedgerFromDisk().firstOrNull { it.jobId == jobId }
                ?: return@withPermit
            when {
                rec.useSpectraIsp -> executeSpectraPortraitJob(rec)
                rec.useRawMfsr -> executeRawMfsrJob(rec, onProgress)
                else -> executeLegacyJpegFallbackJob(rec, onProgress)
            }
        }
    }

    /**
     * **2–3 Second Flagship Spectra ISP Portrait Pipeline**:
     * 1. Single upright JPEG decode + native tier scaling (`1x->16MP`, `2x->12MP`, `3x->8MP`).
     * 2. Parallel AI (`ML Kit full/multi subject` || `DA-V2 Small INT8` / optional `Depth Pro 2-S 288×384`).
     * 3. Fused half-res 36-tap Vogel optical bokeh + full-res **MRT Dual `.cube` 3D LUT** GLES 3.0 pass.
     * 4. Concurrent `async(Dispatchers.IO)` 95% sRGB JPEG MediaStore saves + TRUE end-to-end wall clock.
     */
    private suspend fun executeSpectraPortraitJob(rec: PortraitJobRecord) {
        val jobId = rec.jobId
        val spoolDir = File(spoolRootDir, jobId)
        val diagErrors = ArrayList<String>()
        val thermalLabel = getCurrentThermalLabel()
        val pkgId = rec.activePackageId.ifBlank { context.packageName }
        val pathTag = rec.ultraResPathLabel.ifBlank { "16MP Fallback" }
        val baseSrcLabel = rec.sourceResolutionLabel?.takeIf { it.isNotBlank() } ?: "Spectra ISP 16MP"
        val captureModeLabel = "$pathTag · pkg=$pkgId"
        val lensLabel = "${rec.focalPreset.label} (${rec.focalPreset.equivMm}mm)"

        try {
            updateRecord(jobId) {
                it.copy(state = CaptureJobState.PROCESSING, attemptCount = it.attemptCount + 1, failureReason = null)
            }
            PortraitDiagnosticLab.persistCheckpoint(
                context,
                PortraitDiagnosticLab.PersistedTelemetry(
                    jobId = jobId,
                    displayName = rec.baseName,
                    stage = "CAPTURE_START",
                    timestampMs = System.currentTimeMillis(),
                    captureModeLabel = captureModeLabel,
                    lensLabel = lensLabel,
                    sourceResolutionLabel = "$baseSrcLabel · $captureModeLabel",
                    subjectLutName = rec.subjectLutName,
                    backgroundLutName = rec.backgroundLutName,
                    appliedAperture = rec.aperture,
                    thermalStatusLabel = thermalLabel
                )
            )

            // 1. Zero-OOM BitmapRegionDecoder crop (64MP 1x->16MP supersampled, 2x->16MP native, 3x->7.1MP native; 16MP uncropped software ROI)
            val jpegFile = File(spoolDir, "frame_0.jpg")
            if (!jpegFile.exists()) throw IllegalStateException("Spectra ISP JPEG spool missing")
            val jpegBytes = withContext(Dispatchers.IO) { jpegFile.readBytes() }
            val crispPortrait = UltraHighResCameraProbe.decodeAndCropZeroOom(
                jpegBytes = jpegBytes,
                preset = rec.focalPreset,
                expectedRotationDegrees = rec.captureRotationDegrees,
                is64MpSource = rec.isNative64MpPortrait
            ) ?: throw IllegalStateException("Failed to decode Spectra ISP JPEG")
            val fw = crispPortrait.width
            val fh = crispPortrait.height

            var rawOutBmp: Bitmap? = null
            var lumoOutBmp: Bitmap? = null
            var handedOffBaseForSession = false
            try {
                // 2. Parallel AI Engine (Branch A ML Kit full/multi || Branch B warm DA-V2 INT8 / Depth Pro 2-S 288x384)
                val tapFocus = if (rec.tapFocusNormX != null && rec.tapFocusNormY != null) {
                    rec.tapFocusNormX to rec.tapFocusNormY
                } else null

                val depthResult = try {
                    depthEngine.computeDepthMap(
                        source = crispPortrait,
                        edgeRefinementStrength = rec.edgeRefinementStrength,
                        maxWorkEdge = 1024,
                        fStop = rec.aperture,
                        tapFocusNorm = tapFocus,
                        rotationDegrees = 0, // Already upright via CameraOrientation
                        depthInputLongEdge = 336,
                        depthQualityMode = rec.depthQualityMode
                    )
                } catch (t: Throwable) {
                    val note = "ParallelAI ${t.javaClass.simpleName}: ${t.message?.take(64) ?: "err"}"
                    diagErrors.add(note)
                    PortraitDepthEngine.DepthResult(
                        depthMap = FloatArray(64 * 64) { 0.85f },
                        width = 64,
                        height = 64,
                        usedMlKit = false,
                        cocMap = FloatArray(64 * 64),
                        focalDepth = 0.85f,
                        engineTelemetry = "Emergency Fallback ($note)",
                        fallbackErrorNote = note,
                        maskEngineName = "Fallback"
                    )
                }
                depthResult.fallbackErrorNote?.let { diagErrors.add(it) }

                var savedDepthUri: Uri? = null
                if (rec.saveDepthMap) {
                    savedDepthUri = runCatching {
                        val depthBmp = depthResult.toGrayscaleBitmap()
                        try {
                            mediaRepo.saveDepthMapPng(rec.baseName, depthBmp)
                        } finally {
                            depthBmp.recycle()
                        }
                    }.getOrNull()
                }

                // 3. Single-pass Half-Res Vogel Optical Bokeh + Full-Res MRT Dual .cube 3D LUT pass
                val wantLumo = rec.formatMode != FormatMode.RAW_NEUTRAL
                val wantRaw = rec.formatMode != FormatMode.LUMO_ONLY
                val tGpu0 = System.nanoTime()
                val (subjLut, resolvedSubjLabel) = if (wantLumo) {
                    loadCubeLutWithFallback(rec.subjectLutPath, CubeLutEngine.DEFAULT_SUBJECT_ASSET, rec.subjectLutName)
                } else null to rec.subjectLutName
                val (bgLut, resolvedBgLabel) = if (wantLumo) {
                    loadCubeLutWithFallback(rec.backgroundLutPath, CubeLutEngine.DEFAULT_BACKGROUND_ASSET, rec.backgroundLutName)
                } else null to rec.backgroundLutName

                val neutralWb = LumoColorEngine.neutralWbGrid()
                val invDepthField = depthResult.refinedDepth ?: depthResult.depthMap
                val matteField = depthResult.subjectMatte ?: FloatArray(depthResult.width * depthResult.height)

                var gpuBackend = "CPU-Parallel"
                var halfBokehMs = 0L
                var compLutMs = 0L

                val mrtRes = try {
                    GlesPortraitProcessor.renderFusedPortraitMrtGles30(
                        sharpSource = crispPortrait,
                        invDepth = invDepthField,
                        subjectMatte = matteField,
                        dmW = depthResult.width,
                        dmH = depthResult.height,
                        focalDepth = depthResult.focalDepth,
                        fStop = rec.aperture,
                        wbGrid = neutralWb,
                        applyWbCorrection = false,
                        subjectLut = subjLut,
                        backgroundLut = bgLut,
                        lutIntensity = rec.lutIntensity,
                        wantLumo = wantLumo
                    )
                } catch (t: Throwable) {
                    diagErrors.add("GLES-MRT ${t.javaClass.simpleName}")
                    null
                }

                if (mrtRes != null) {
                    rawOutBmp = mrtRes.rawBitmap
                    lumoOutBmp = mrtRes.lumoBitmap
                    gpuBackend = mrtRes.backendLabel
                    halfBokehMs = mrtRes.bokehHalfMs
                    compLutMs = mrtRes.compositeLutMs
                } else {
                    // Seamless CPU fallback (guaranteed non-dropping save!)
                    val (cpuRaw, cpuBackend) = try {
                        OcclusionAwareBokehRenderer.renderPortraitFullQualityWithBackend(
                            sharpSource = crispPortrait,
                            depth = depthResult,
                            fStop = rec.aperture,
                            focalDepth = depthResult.focalDepth,
                            maxBokehEdge = 1280
                        )
                    } catch (t: Throwable) {
                        diagErrors.add("BokehFallback ${t.javaClass.simpleName}")
                        crispPortrait.copy(Bitmap.Config.ARGB_8888, true) to "Fallback-Sharp"
                    }
                    rawOutBmp = cpuRaw
                    gpuBackend = cpuBackend
                    if (wantLumo && subjLut != null && bgLut != null) {
                        val copyForLumo = cpuRaw.copy(Bitmap.Config.ARGB_8888, true)
                        try {
                            applyDualCubeLutsParallelInPlace(
                                target = copyForLumo,
                                wbGrid = neutralWb,
                                subjectMatte = depthResult.subjectMatte,
                                matteW = depthResult.width,
                                matteH = depthResult.height,
                                subjectLut = subjLut,
                                backgroundLut = bgLut,
                                lutIntensity = rec.lutIntensity
                            )
                        } catch (t: Throwable) {
                            diagErrors.add("LUT-CPU ${t.javaClass.simpleName}")
                        }
                        lumoOutBmp = copyForLumo
                    }
                }
                val fusedGpuMs = ((System.nanoTime() - tGpu0) / 1_000_000L).coerceAtLeast(1L)
                val finalRawBmp = rawOutBmp ?: crispPortrait
                val rawVsLumoDelta = if (lumoOutBmp != null) measureMeanRgbDelta(finalRawBmp, lumoOutBmp!!) else 0f

                // 4. Concurrent async(Dispatchers.IO) 95% sRGB JPEG MediaStore exports!
                val rawBaseName = MediaStoreRepository.rawPortraitBaseName(rec.baseName)
                val lumoBaseName = MediaStoreRepository.lumoPortraitBaseName(rec.baseName)
                val tEnc0 = System.nanoTime()
                var rawPortraitUri: Uri? = null
                var lumoPortraitUri: Uri? = null
                var rawOutputInfo: String? = null
                var lumoOutputInfo: String? = null

                coroutineScope {
                    val rawJob = if (wantRaw) {
                        async(Dispatchers.IO) {
                            mediaRepo.saveNeutralBitmapWithResult(
                                baseName = rawBaseName,
                                bitmap = finalRawBmp,
                                format = rec.companionFormat,
                                iso = rec.iso,
                                exposureTimeNs = rec.exposureTimeNs,
                                aperture = rec.aperture,
                                focalEquivMm = rec.focalPreset.equivMm,
                                orientationDegrees = 0,
                                jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                            )
                        }
                    } else null

                    val lumoTarget = lumoOutBmp
                    val lumoJob = if (wantLumo && lumoTarget != null) {
                        async(Dispatchers.IO) {
                            mediaRepo.saveNeutralBitmapWithResult(
                                baseName = lumoBaseName,
                                bitmap = lumoTarget,
                                format = rec.companionFormat,
                                iso = rec.iso,
                                exposureTimeNs = rec.exposureTimeNs,
                                aperture = rec.aperture,
                                focalEquivMm = rec.focalPreset.equivMm,
                                orientationDegrees = 0,
                                jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                            )
                        }
                    } else null

                    rawJob?.await()?.let { s ->
                        rawPortraitUri = s.uri ?: throw IllegalStateException(s.error ?: "RAW Portrait save failed")
                        rawOutputInfo = "DCIM/VelaRaw/$rawBaseName.${rec.companionFormat.extension} (${fw}×${fh}, ${s.fileSizeBytes / 1024L} KB)"
                    }
                    lumoJob?.await()?.let { s ->
                        lumoPortraitUri = s.uri ?: throw IllegalStateException(s.error ?: "LUMO Portrait save failed")
                        lumoOutputInfo = "DCIM/VelaRaw/$lumoBaseName.${rec.companionFormat.extension} (${fw}×${fh}, ${s.fileSizeBytes / 1024L} KB)"
                    }
                }
                val encMs = ((System.nanoTime() - tEnc0) / 1_000_000L).coerceAtLeast(1L)

                val primaryUri = lumoPortraitUri ?: rawPortraitUri
                    ?: throw IllegalStateException("No final portrait output written")

                // TRUE end-to-end wall clock from shutter press -> final MediaStore IS_PENDING = 0 commit!
                val commitElapsed = SystemClock.elapsedRealtime()
                val sequentialMinMs = rec.captureWallMs + depthResult.parallelAiWallMs + fusedGpuMs + encMs
                val totalFinalMs = PortraitDiagnosticLab.computeTrueTotalWallMs(
                    shutterElapsedMs = rec.shutterElapsedMs,
                    commitElapsedMs = commitElapsed,
                    minPhaseSumMs = sequentialMinMs
                )

                val timings = RenderStageTimings(
                    captureMs = rec.captureWallMs,
                    depthInferenceMs = depthResult.depthInferenceMs,
                    segmentationMs = depthResult.segmentationMs,
                    guidedFilterMs = depthResult.guidedFilterMs,
                    cocMs = depthResult.cocMs,
                    previewReadyMs = totalFinalMs,
                    bokehRenderMs = if (halfBokehMs > 0L) halfBokehMs else fusedGpuMs,
                    lumoGradeMs = compLutMs,
                    encodeAndSaveMs = encMs,
                    totalFinalMs = totalFinalMs,
                    thermalStatusLabel = thermalLabel,
                    depthBackendLabel = depthResult.backendLabel,
                    framesMerged = 1,
                    subjectLutName = resolvedSubjLabel,
                    backgroundLutName = resolvedBgLabel,
                    depthPro2FocalPx = depthResult.depthPro2FocalPx,
                    bokehBackendLabel = gpuBackend,
                    lutBackendLabel = if (wantLumo) gpuBackend else "Bypass",
                    rawVsLumoMeanDelta = rawVsLumoDelta,
                    sam2MaskCoveragePct = depthResult.sam2MaskCoveragePct,
                    captureModeLabel = captureModeLabel,
                    lensLabel = lensLabel,
                    maskEngineName = depthResult.maskEngineName,
                    parallelAiWallMs = depthResult.parallelAiWallMs,
                    fusedGpuMs = fusedGpuMs
                )

                val orientSummary = "${CameraOrientation.surfaceRotationLabel(rec.surfaceRotation)} · " +
                    "camRot=${rec.captureRotationDegrees}° (${rec.orientationSourceLabel}" +
                    if (rec.orientationFlatFallback) ", flat-hold)" else ")"
                val tierMp = String.format(java.util.Locale.US, "%.1f", (fw.toLong() * fh.toLong()) / 1_000_000.0)
                val diagSourceLabel = "$baseSrcLabel · $pathTag · pkg=$pkgId · $lensLabel → ${fw}×${fh} (${tierMp}MP)"
                val fallbackNote = diagErrors.takeIf { it.isNotEmpty() }?.joinToString("; ")

                PortraitDiagnosticLab.persistCheckpoint(
                    context,
                    PortraitDiagnosticLab.PersistedTelemetry(
                        jobId = jobId,
                        displayName = rec.baseName,
                        stage = "COMPLETED",
                        timestampMs = System.currentTimeMillis(),
                        captureModeLabel = captureModeLabel,
                        lensLabel = lensLabel,
                        sourceResolutionLabel = diagSourceLabel,
                        outputResolutionLabel = "${fw}×${fh}",
                        framesMerged = 1,
                        depthEngineName = depthResult.engineTelemetry,
                        depthInferenceMs = depthResult.depthInferenceMs,
                        depthPro2FocalPx = depthResult.depthPro2FocalPx,
                        sam2EngineName = depthResult.maskEngineName,
                        sam2Ms = depthResult.segmentationMs,
                        sam2MaskCoveragePct = depthResult.sam2MaskCoveragePct,
                        parallelAiWallMs = depthResult.parallelAiWallMs,
                        bokehBackend = gpuBackend,
                        bokehMs = if (halfBokehMs > 0L) halfBokehMs else fusedGpuMs,
                        lutBackend = if (wantLumo) gpuBackend else "Bypass",
                        lutMs = compLutMs,
                        fusedGpuMs = fusedGpuMs,
                        saveMs = encMs,
                        rawVsLumoMeanRgbDelta = rawVsLumoDelta,
                        subjectLutName = resolvedSubjLabel,
                        backgroundLutName = resolvedBgLabel,
                        rawOutputInfo = rawOutputInfo ?: "",
                        lumoOutputInfo = lumoOutputInfo ?: "",
                        totalRenderMs = totalFinalMs,
                        thermalStatusLabel = thermalLabel,
                        wbGridTelemetry = "Spectra Hardware ISP AWB",
                        orientationSummary = orientSummary,
                        focalDepth = depthResult.focalDepth,
                        appliedAperture = rec.aperture,
                        peakMemoryReport = depthResult.peakMemoryReport,
                        errorsAndFallbacks = fallbackNote ?: ""
                    )
                )

                PortraitDiagnosticLab.recordSnapshot(
                    context = context,
                    jobId = jobId,
                    displayName = rec.baseName,
                    sharpSource = crispPortrait,
                    finalBokeh = lumoOutBmp ?: finalRawBmp,
                    depth = depthResult,
                    resolutionClass = ResolutionClass.SPECTRA_ISP_NATIVE,
                    sourceResolutionLabel = diagSourceLabel,
                    framesMerged = 1,
                    fallbackReason = fallbackNote,
                    appliedAperture = rec.aperture,
                    orientationSummary = orientSummary,
                    timings = timings,
                    wbGridTelemetry = "Spectra Hardware ISP AWB",
                    rawOutputInfo = rawOutputInfo,
                    lumoOutputInfo = lumoOutputInfo,
                    subjectLutName = resolvedSubjLabel,
                    backgroundLutName = resolvedBgLabel
                )

                updateRecord(jobId) {
                    it.copy(
                        state = CaptureJobState.COMPLETED,
                        previewUri = primaryUri,
                        rawPortraitUri = rawPortraitUri,
                        lumoUri = lumoPortraitUri,
                        unblurredUri = rawPortraitUri,
                        depthUri = savedDepthUri,
                        width = fw,
                        height = fh,
                        resolutionClass = ResolutionClass.SPECTRA_ISP_NATIVE,
                        sourceResolutionLabel = diagSourceLabel,
                        framesMerged = 1,
                        edgeSamMs = depthResult.segmentationMs,
                        lumoGradeMs = compLutMs,
                        rawOutputInfo = rawOutputInfo,
                        lumoOutputInfo = lumoOutputInfo,
                        failureReason = null,
                        timings = timings,
                        editSessionId = jobId
                    )
                }

                withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }
                PortraitCheckpointStore.clearJob(context, jobId)
                depthEngine.clearCacheEntry(jobId)
                val savedLabel = when {
                    rawPortraitUri != null && lumoPortraitUri != null -> "RAW + LUMO ${tierMp}MP"
                    lumoPortraitUri != null -> "LUMO ${tierMp}MP"
                    else -> "RAW ${tierMp}MP"
                }
                _statusToast.value = "$savedLabel saved · ${String.format(Locale.US, "%.1fs", totalFinalMs / 1000f)} ($gpuBackend)"

                // Lightweight, isolated async post-save hook (NEVER affects capture/Gallery saving!)
                handedOffBaseForSession = true
                val sessionState = PortraitSessionStore.PortraitEditState(
                    sessionId = jobId,
                    createdAtMs = rec.createdMs,
                    sourceMode = EditorTapAndDepthLogic.SourceMode.SESSION.serialized,
                    lensLabel = lensLabel,
                    width = fw,
                    height = fh,
                    focusX = depthResult.positivePromptNorm?.first ?: 0.5f,
                    focusY = depthResult.positivePromptNorm?.second ?: 0.45f,
                    selectedSubjectId = depthResult.selectedSubjectId,
                    focalDepth = depthResult.focalDepth,
                    sharpBand = EditorTapAndDepthLogic.defaultSharpBandFor(rec.aperture),
                    falloffGamma = EditorTapAndDepthLogic.DEFAULT_FALLOFF_GAMMA,
                    apertureFStop = rec.aperture,
                    blurIntensity = EditorTapAndDepthLogic.DEFAULT_BLUR_INTENSITY,
                    lutIntensity = rec.lutIntensity,
                    hasBrushEdits = false,
                    latestRawUri = rawPortraitUri?.toString(),
                    latestLumoUri = lumoPortraitUri?.toString(),
                    iso = rec.iso,
                    exposureTimeNs = rec.exposureTimeNs,
                    focalEquivMm = rec.focalPreset.equivMm
                )
                val sessionInvDepth = invDepthField.copyOf()
                val sessionMatte = matteField.copyOf()
                val sessionIds = depthResult.subjectIds?.copyOf()
                val dmW = depthResult.width
                val dmH = depthResult.height
                val sessionCap = rec.portraitSessionLimit
                fastScope.launch(Dispatchers.IO) {
                    try {
                        PortraitSessionStore.saveNewSession(
                            context = context,
                            state = sessionState,
                            sharpSource = crispPortrait,
                            depthNorm = sessionInvDepth,
                            subjectMatte = sessionMatte,
                            subjectIds = sessionIds,
                            dmW = dmW,
                            dmH = dmH,
                            maxSessionsCap = sessionCap
                        )
                    } catch (t: Throwable) {
                        android.util.Log.w("VelaRawSession", "Optional sidecar save skipped: ${t.message}")
                    } finally {
                        if (!crispPortrait.isRecycled) crispPortrait.recycle()
                    }
                }
            } finally {
                if (lumoOutBmp != null && lumoOutBmp !== rawOutBmp && !lumoOutBmp.isRecycled) lumoOutBmp.recycle()
                if (rawOutBmp != null && rawOutBmp !== crispPortrait && !rawOutBmp.isRecycled) rawOutBmp.recycle()
                if (!handedOffBaseForSession && !crispPortrait.isRecycled) crispPortrait.recycle()
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val msg = t.message ?: t.javaClass.simpleName
            val stackHead = t.stackTrace.firstOrNull()?.toString() ?: ""
            PortraitDiagnosticLab.persistCheckpoint(
                context,
                PortraitDiagnosticLab.PersistedTelemetry(
                    jobId = jobId,
                    displayName = rec.baseName,
                    stage = "FAILED",
                    timestampMs = System.currentTimeMillis(),
                    captureModeLabel = captureModeLabel,
                    lensLabel = lensLabel,
                    thermalStatusLabel = thermalLabel,
                    errorsAndFallbacks = "$msg @ $stackHead"
                )
            )
            updateRecord(jobId) { it.copy(state = CaptureJobState.FAILED, failureReason = msg) }
            _statusToast.value = "Portrait failed: $msg"
        }
    }

    private suspend fun executeRawMfsrJob(
        rec: PortraitJobRecord,
        onProgress: suspend (String) -> Unit
    ) {
        val jobId = rec.jobId
        val startWallNs = System.nanoTime()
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
            val budget = resolvePerformanceBudget()
            val mergedFile = PortraitCheckpointStore.mergedRgbFile(context, jobId)
            val metaFromSpool = readRawMetadataJson(File(spoolDir, "raw_meta.json"))
            var postRawBoost = metaFromSpool?.postRawSensitivityBoost ?: 100
            val diagErrors = ArrayList<String>()

            if (rec.isPortrait) {
                PortraitDiagnosticLab.persistCheckpoint(
                    context,
                    PortraitDiagnosticLab.PersistedTelemetry(
                        jobId = jobId,
                        displayName = rec.baseName,
                        stage = "CAPTURE_START",
                        timestampMs = System.currentTimeMillis(),
                        sourceResolutionLabel = rec.sourceResolutionLabel ?: "",
                        postRawSensitivityBoost = postRawBoost,
                        subjectLutName = rec.subjectLutName,
                        backgroundLutName = rec.backgroundLutName,
                        appliedAperture = rec.aperture
                    )
                )
            }

            // -----------------------------------------------------------------------
            // CHECKPOINT 1: Sabre-style Deep HDR+ Bayer MFSR (16MP RAW -> 16MP / 24MP / 32MP)
            // Skipped immediately if checkpoint already exists after a worker restart!
            // -----------------------------------------------------------------------
            var header = if (mergedFile.exists()) BayerSuperResEngine.readCheckpointHeader(mergedFile) else null
            var wbGrid: LumoColorEngine.SpatialWbGrid? = PortraitCheckpointStore.loadWbGrid(context, jobId)
            var hdrShortMerged = rec.hdrShortFramesMerged
            var psfDeconvMs = rec.psfDeconvMs
            var chromaDenoiseMs = rec.chromaDenoiseMs
            var microContrastMs = rec.microContrastMs

            if (header == null) {
                onProgress(
                    if (rec.isPortrait && rec.focalPreset.multiplier > 1.02f) {
                        "Merging ${rec.focalPreset.label} 6× HDR+ RAW → ${rec.outputResolution.shortLabel}..."
                    } else {
                        "Merging ${rec.outputResolution.shortLabel} HDR+ Bayer super-resolution..."
                    }
                )
                val meta = metaFromSpool
                    ?: throw IllegalStateException("Missing RAW metadata for MFSR")
                val rawFiles = withContext(Dispatchers.IO) {
                    spoolDir.listFiles()
                        ?.filter { it.name.startsWith("raw_") && it.name.endsWith(".bin") }
                        ?.sortedBy { it.name.removePrefix("raw_").removeSuffix(".bin").toIntOrNull() ?: 0 }
                        ?: emptyList()
                }
                if (rawFiles.isEmpty()) {
                    throw IllegalStateException("Spooled RAW_SENSOR burst missing")
                }
                val outcome = BayerSuperResEngine.processBurstToCheckpoint(
                    rawFrameFiles = rawFiles,
                    meta = meta,
                    outputResolution = rec.outputResolution,
                    rotationDegrees = rec.captureRotationDegrees,
                    checkpointFile = mergedFile,
                    isBacklitScene = rec.isBacklitScene,
                    roiCropMultiplier = if (rec.isPortrait) rec.focalPreset.multiplier else 1.0f
                )
                header = outcome.header
                wbGrid = outcome.wbGrid
                hdrShortMerged = outcome.hdrShortFramesMerged
                psfDeconvMs = outcome.psfDeconvMs
                chromaDenoiseMs = outcome.chromaDenoiseMs
                microContrastMs = outcome.microContrastMs
                postRawBoost = outcome.postRawSensitivityBoost
                PortraitCheckpointStore.saveWbGrid(context, jobId, outcome.wbGrid)
            }
            val resolvedWbGrid = wbGrid ?: LumoColorEngine.neutralWbGrid()
            val wbTelemetryStr = resolvedWbGrid.formatTelemetry()

            val roiInfo = if (rec.isPortrait && rec.focalPreset.multiplier > 1.02f) {
                val roi = BayerSuperResEngine.computeBayerAlignedRoi(
                    header.sourceWidth,
                    header.sourceHeight,
                    rec.focalPreset.multiplier
                )
                " (${rec.focalPreset.label} ROI ${roi.width}×${roi.height} → ${header.width}×${header.height})"
            } else ""
            val srcLabel = String.format(
                Locale.US,
                "%.1fMP RAW_SENSOR %dx%d%s",
                (header.sourceWidth.toLong() * header.sourceHeight.toLong()) / 1_000_000.0,
                header.sourceWidth,
                header.sourceHeight,
                roiInfo
            )

            // Non-portrait Photo mode: save high-bitrate neutral (and optional LUMO) photo directly!
            if (!rec.isPortrait) {
                onProgress("Saving ${rec.outputResolution.shortLabel} photo...")
                val cropRect = BayerSuperResEngine.computeFocalCropRect(header.width, header.height, rec.focalPreset)
                val finalBmp = BayerSuperResEngine.decodeCropFromCheckpoint(mergedFile, header, cropRect)
                try {
                    val tEnc0 = System.nanoTime()
                    var rawPhotoUri: Uri? = null
                    var lumoPhotoUri: Uri? = null
                    var lumoMs = 0L

                    if (rec.formatMode != FormatMode.LUMO_ONLY) {
                        val savedRaw = mediaRepo.saveNeutralBitmapWithResult(
                            baseName = rec.baseName,
                            bitmap = finalBmp,
                            format = rec.companionFormat,
                            iso = rec.iso,
                            exposureTimeNs = rec.exposureTimeNs,
                            aperture = 1.7f,
                            focalEquivMm = rec.focalPreset.equivMm,
                            orientationDegrees = 0,
                            jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                        )
                        rawPhotoUri = savedRaw.uri ?: throw IllegalStateException(savedRaw.error ?: "Photo save failed")
                    }

                    if (rec.formatMode != FormatMode.RAW_NEUTRAL) {
                        val tLumo0 = System.nanoTime()
                        applyLumoGradingInPlace(finalBmp, resolvedWbGrid, null, 0, 0, rec.isBacklitScene)
                        lumoMs = ((System.nanoTime() - tLumo0) / 1_000_000L).coerceAtLeast(1L)
                        val savedLumo = mediaRepo.saveNeutralBitmapWithResult(
                            baseName = MediaStoreRepository.lumoPortraitBaseName(rec.baseName),
                            bitmap = finalBmp,
                            format = rec.companionFormat,
                            iso = rec.iso,
                            exposureTimeNs = rec.exposureTimeNs,
                            aperture = 1.7f,
                            focalEquivMm = rec.focalPreset.equivMm,
                            orientationDegrees = 0,
                            jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                        )
                        lumoPhotoUri = savedLumo.uri ?: throw IllegalStateException(savedLumo.error ?: "LUMO photo save failed")
                    }

                    val encMs = ((System.nanoTime() - tEnc0) / 1_000_000L).coerceAtLeast(1L)
                    val primaryUri = lumoPhotoUri ?: rawPhotoUri
                        ?: throw IllegalStateException("No photo output generated")
                    val totalMs = ((System.nanoTime() - startWallNs) / 1_000_000L).coerceAtLeast(1L)
                    val fw = finalBmp.width
                    val fh = finalBmp.height
                    updateRecord(jobId) {
                        it.copy(
                            state = CaptureJobState.COMPLETED,
                            previewUri = primaryUri,
                            rawPortraitUri = rawPhotoUri,
                            lumoUri = lumoPhotoUri,
                            width = fw,
                            height = fh,
                            resolutionClass = header.resolutionClass,
                            sourceResolutionLabel = srcLabel,
                            framesMerged = header.framesMerged,
                            framesRejected = header.framesRejected,
                            hdrShortFramesMerged = hdrShortMerged,
                            psfDeconvMs = psfDeconvMs,
                            chromaDenoiseMs = chromaDenoiseMs,
                            microContrastMs = microContrastMs,
                            lumoGradeMs = lumoMs,
                            wbTelemetry = wbTelemetryStr,
                            timings = RenderStageTimings(
                                captureMs = rec.captureWallMs,
                                rawSaveMs = rec.rawSaveMs,
                                srMergeMs = header.srMergeMs,
                                encodeAndSaveMs = encMs,
                                totalFinalMs = totalMs,
                                thermalStatusLabel = budget.thermalLabel,
                                framesMerged = header.framesMerged,
                                framesRejected = header.framesRejected,
                                hdrShortFramesMerged = hdrShortMerged,
                                psfDeconvMs = psfDeconvMs,
                                chromaDenoiseMs = chromaDenoiseMs,
                                microContrastMs = microContrastMs,
                                lumoGradeMs = lumoMs
                            )
                        )
                    }
                    _statusToast.value = "${rec.outputResolution.shortLabel} saved (${header.framesMerged} merged)"
                } finally {
                    if (!finalBmp.isRecycled) finalBmp.recycle()
                }
                withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }
                PortraitCheckpointStore.clearJob(context, jobId)
                return
            }

            // -----------------------------------------------------------------------
            // PORTRAIT MODE: ROI crop already occurred BEFORE Bayer MFSR, so the
            // checkpoint IS the full-resolution 16MP / 24MP / 32MP portrait canvas!
            // -----------------------------------------------------------------------
            val cropRect = android.graphics.Rect(0, 0, header.width, header.height)
            val tapFocus = if (rec.tapFocusNormX != null && rec.tapFocusNormY != null) {
                rec.tapFocusNormX to rec.tapFocusNormY
            } else null

            // Persist BURST_MERGED checkpoint immediately so Diagnostic Lab never loses state.
            PortraitDiagnosticLab.persistCheckpoint(
                context,
                PortraitDiagnosticLab.PersistedTelemetry(
                    jobId = jobId,
                    displayName = rec.baseName,
                    stage = "BURST_MERGED",
                    timestampMs = System.currentTimeMillis(),
                    sourceResolutionLabel = srcLabel,
                    outputResolutionLabel = "${header.width}×${header.height}",
                    framesMerged = header.framesMerged,
                    framesRejected = header.framesRejected,
                    hdrShortFramesMerged = hdrShortMerged,
                    postRawSensitivityBoost = postRawBoost,
                    burstMergeMs = header.srMergeMs,
                    wbGridTelemetry = wbTelemetryStr,
                    subjectLutName = rec.subjectLutName,
                    backgroundLutName = rec.backgroundLutName,
                    appliedAperture = rec.aperture
                )
            )

            // CHECKPOINT 2 & 3: Apple Depth Pro 2-S INT8 + Meta SAM 2.1 Hiera-Small (sequential, Throwable-guarded)
            var depthResult = PortraitCheckpointStore.loadDepthAndMatte(context, jobId)
            val fastPreviewSrc = BayerSuperResEngine.decodeCropFromCheckpoint(mergedFile, header, cropRect, maxLongEdge = 960)
            var previewBokeh: Bitmap? = null
            try {
                if (depthResult == null) {
                    val engineMsg = if (rec.depthQualityMode == DepthQualityMode.DEPTH_PRO_ULTRA) {
                        "Running Apple Depth Pro 2-S INT8 + SAM 2.1..."
                    } else {
                        "Running Fast Depth + SAM 2.1..."
                    }
                    onProgress(engineMsg)
                    depthResult = try {
                        depthEngine.computeDepthMap(
                            source = fastPreviewSrc,
                            edgeRefinementStrength = rec.edgeRefinementStrength,
                            maxWorkEdge = budget.maxWorkEdge,
                            fStop = rec.aperture,
                            tapFocusNorm = tapFocus,
                            rotationDegrees = 0, // Checkpoint already upright via single CameraOrientation pass!
                            cacheKey = jobId,
                            depthInputLongEdge = budget.depthInputLongEdge,
                            depthQualityMode = rec.depthQualityMode,
                            workDir = PortraitCheckpointStore.jobDir(context, jobId)
                        )
                    } catch (t: Throwable) {
                        val note = "DepthOrchestrator ${t.javaClass.simpleName}: ${t.message?.take(64) ?: "err"}"
                        diagErrors.add(note)
                        PortraitDepthEngine.DepthResult(
                            depthMap = FloatArray(64 * 64) { 0.85f },
                            width = 64,
                            height = 64,
                            usedMlKit = false,
                            cocMap = FloatArray(64 * 64),
                            focalDepth = 0.85f,
                            engineTelemetry = "Emergency Fallback ($note)",
                            fallbackErrorNote = note
                        )
                    }
                    depthResult.fallbackErrorNote?.let { diagErrors.add(it) }
                    PortraitCheckpointStore.saveDepthAndMatte(context, jobId, depthResult)
                }

                PortraitDiagnosticLab.persistCheckpoint(
                    context,
                    PortraitDiagnosticLab.PersistedTelemetry(
                        jobId = jobId,
                        displayName = rec.baseName,
                        stage = "DEPTH_SAM2_DONE",
                        timestampMs = System.currentTimeMillis(),
                        sourceResolutionLabel = srcLabel,
                        outputResolutionLabel = "${header.width}×${header.height}",
                        framesMerged = header.framesMerged,
                        framesRejected = header.framesRejected,
                        hdrShortFramesMerged = hdrShortMerged,
                        postRawSensitivityBoost = postRawBoost,
                        burstMergeMs = header.srMergeMs,
                        depthEngineName = depthResult.engineTelemetry,
                        depthInferenceMs = depthResult.depthInferenceMs,
                        depthPro2FocalPx = depthResult.depthPro2FocalPx,
                        sam2EngineName = depthResult.edgeSamTelemetry,
                        sam2Ms = depthResult.edgeSamMs,
                        sam2MaskCoveragePct = depthResult.sam2MaskCoveragePct,
                        focalDepth = depthResult.focalDepth,
                        appliedAperture = rec.aperture,
                        peakMemoryReport = depthResult.peakMemoryReport,
                        wbGridTelemetry = wbTelemetryStr,
                        subjectLutName = rec.subjectLutName,
                        backgroundLutName = rec.backgroundLutName,
                        errorsAndFallbacks = diagErrors.joinToString("; ")
                    )
                )

                previewBokeh = runCatching {
                    BokehRenderer.renderFastPreviewBokeh(
                        source = fastPreviewSrc,
                        depth = depthResult,
                        fStop = rec.aperture,
                        focalDepth = depthResult.focalDepth
                    )
                }.getOrNull()
                val prevSave = previewBokeh?.let {
                    mediaRepo.saveFastPreviewJpeg(
                        baseName = rec.baseName,
                        bitmap = it,
                        iso = rec.iso,
                        exposureTimeNs = rec.exposureTimeNs,
                        aperture = rec.aperture,
                        focalEquivMm = rec.focalPreset.equivMm
                    )
                }
                val previewReadyMs = ((System.nanoTime() - startWallNs) / 1_000_000L).coerceAtLeast(1L)
                val previewUriSaved = prevSave?.uri
                val previewBmpSafe = previewBokeh
                if (previewUriSaved != null && previewBmpSafe != null) {
                    tempPreviewUri = previewUriSaved
                    val pw = previewBmpSafe.width
                    val ph = previewBmpSafe.height
                    val dr = depthResult
                    updateRecord(jobId) {
                        it.copy(
                            state = CaptureJobState.PREVIEW_READY,
                            previewUri = prevSave.uri,
                            width = pw,
                            height = ph,
                            resolutionClass = header.resolutionClass,
                            sourceResolutionLabel = srcLabel,
                            framesMerged = header.framesMerged,
                            framesRejected = header.framesRejected,
                            hdrShortFramesMerged = hdrShortMerged,
                            psfDeconvMs = psfDeconvMs,
                            chromaDenoiseMs = chromaDenoiseMs,
                            microContrastMs = microContrastMs,
                            edgeSamMs = dr.edgeSamMs,
                            wbTelemetry = wbTelemetryStr,
                            timings = RenderStageTimings(
                                captureMs = rec.captureWallMs,
                                rawSaveMs = rec.rawSaveMs,
                                srMergeMs = header.srMergeMs,
                                depthInferenceMs = dr.depthInferenceMs,
                                segmentationMs = dr.segmentationMs,
                                guidedFilterMs = dr.guidedFilterMs,
                                cocMs = dr.cocMs,
                                previewReadyMs = previewReadyMs,
                                thermalStatusLabel = budget.thermalLabel,
                                depthBackendLabel = dr.backendLabel,
                                framesMerged = header.framesMerged,
                                framesRejected = header.framesRejected,
                                hdrShortFramesMerged = hdrShortMerged,
                                psfDeconvMs = psfDeconvMs,
                                chromaDenoiseMs = chromaDenoiseMs,
                                microContrastMs = microContrastMs,
                                edgeSamMs = dr.edgeSamMs,
                                sam2EncoderMs = dr.sam2EncoderMs,
                                sam2DecoderMs = dr.sam2DecoderMs,
                                peakMemoryReport = dr.peakMemoryReport,
                                subjectLutName = rec.subjectLutName,
                                backgroundLutName = rec.backgroundLutName,
                                depthPro2FocalPx = dr.depthPro2FocalPx,
                                postRawSensitivityBoost = postRawBoost,
                                sam2MaskCoveragePct = dr.sam2MaskCoveragePct
                            )
                        )
                    }
                    _statusToast.value = "Preview ready (${String.format(Locale.US, "%.1f", previewReadyMs / 1000f)}s) · Saving dual 24MP..."
                }
            } finally {
                if (previewBokeh != null && !previewBokeh.isRecycled) previewBokeh.recycle()
                if (!fastPreviewSrc.isRecycled) fastPreviewSrc.recycle()
            }

            // Final Adreno 619 GLES 3.0 tiled occlusion bokeh + Dual .cube 3D LUTs + CONCURRENT 95% JPEG saves!
            onProgress("Rendering GPU bokeh & Dual .cube LUTs...")
            updateRecord(jobId) { it.copy(state = CaptureJobState.FINAL_SAVING) }

            val crispPortrait = BayerSuperResEngine.decodeCropFromCheckpoint(mergedFile, header, cropRect)
            var rawBokehBmp: Bitmap? = null
            var lumoBokehBmp: Bitmap? = null
            try {
                var savedDepthUri: Uri? = null
                if (rec.saveDepthMap) {
                    savedDepthUri = runCatching {
                        val depthBmp = depthResult.toGrayscaleBitmap()
                        try {
                            mediaRepo.saveDepthMapPng(rec.baseName, depthBmp)
                        } finally {
                            depthBmp.recycle()
                        }
                    }.getOrNull()
                }

                // Step A: Occlusion-aware bokeh (GLES 3.0 Adreno 619 -> parallel CPU -> safe sharp fallback)
                val tBokeh0 = System.nanoTime()
                val (bokehOut, bokehBackend) = try {
                    OcclusionAwareBokehRenderer.renderPortraitFullQualityWithBackend(
                        sharpSource = crispPortrait,
                        depth = depthResult,
                        fStop = rec.aperture,
                        focalDepth = depthResult.focalDepth,
                        maxBokehEdge = budget.maxBokehEdge.coerceAtMost(1536)
                    )
                } catch (t: Throwable) {
                    diagErrors.add("Bokeh ${t.javaClass.simpleName}: ${t.message?.take(48) ?: "err"}")
                    crispPortrait.copy(Bitmap.Config.ARGB_8888, true) to "Fallback-Sharp"
                }
                rawBokehBmp = bokehOut
                val bokehMs = ((System.nanoTime() - tBokeh0) / 1_000_000L).coerceAtLeast(1L)

                val fw = bokehOut.width
                val fh = bokehOut.height
                val rawBaseName = MediaStoreRepository.rawPortraitBaseName(rec.baseName)
                val lumoBaseName = MediaStoreRepository.lumoPortraitBaseName(rec.baseName)

                // Step B: Dual .cube 3D LUT grading onto a SEPARATE bitmap so RAW & LUMO encode CONCURRENTLY!
                var lumoGradeMs = 0L
                var lutBackend = "Bypass"
                var resolvedSubjLutLabel = rec.subjectLutName
                var resolvedBgLutLabel = rec.backgroundLutName
                var rawVsLumoDelta = 0f

                if (rec.formatMode != FormatMode.RAW_NEUTRAL) {
                    val tLumo0 = System.nanoTime()
                    val (subjLut, sLabel) = loadCubeLutWithFallback(rec.subjectLutPath, CubeLutEngine.DEFAULT_SUBJECT_ASSET, rec.subjectLutName)
                    val (bgLut, bLabel) = loadCubeLutWithFallback(rec.backgroundLutPath, CubeLutEngine.DEFAULT_BACKGROUND_ASSET, rec.backgroundLutName)
                    resolvedSubjLutLabel = sLabel
                    resolvedBgLutLabel = bLabel

                    // Try Adreno 619 GPU GL_TEXTURE_3D first (non-destructive, returns separate graded Bitmap!).
                    lumoBokehBmp = try {
                        GlesPortraitProcessor.applyDualCubeLutsGles30(
                            srcBitmap = bokehOut,
                            wbGrid = resolvedWbGrid,
                            subjectMatte = depthResult.subjectMatte,
                            matteW = depthResult.width,
                            matteH = depthResult.height,
                            subjectLut = subjLut,
                            backgroundLut = bgLut,
                            lutIntensity = rec.lutIntensity
                        )
                    } catch (t: Throwable) {
                        diagErrors.add("LUT-GLES ${t.javaClass.simpleName}")
                        null
                    }

                    if (lumoBokehBmp != null) {
                        lutBackend = "GLES30-3DLUT"
                    } else {
                        // Parallel multi-core CPU fallback (strictly on sRGB gamma-encoded [0..1] pixels!).
                        lutBackend = "CPU-Parallel"
                        val cpuCopy = bokehOut.copy(Bitmap.Config.ARGB_8888, true)
                        try {
                            applyDualCubeLutsParallelInPlace(
                                target = cpuCopy,
                                wbGrid = resolvedWbGrid,
                                subjectMatte = depthResult.subjectMatte,
                                matteW = depthResult.width,
                                matteH = depthResult.height,
                                subjectLut = subjLut,
                                backgroundLut = bgLut,
                                lutIntensity = rec.lutIntensity
                            )
                            lumoBokehBmp = cpuCopy
                        } catch (t: Throwable) {
                            diagErrors.add("LUT-CPU ${t.javaClass.simpleName}")
                            lumoBokehBmp = cpuCopy
                        }
                    }
                    lumoGradeMs = ((System.nanoTime() - tLumo0) / 1_000_000L).coerceAtLeast(1L)
                    rawVsLumoDelta = measureMeanRgbDelta(bokehOut, lumoBokehBmp!!)
                }

                // Step C: Concurrent async(Dispatchers.IO) 95% JPEG compression & verified MediaStore save!
                val tEnc0 = System.nanoTime()
                var rawPortraitUri: Uri? = null
                var rawOutputInfo: String? = null
                var lumoPortraitUri: Uri? = null
                var lumoOutputInfo: String? = null
                coroutineScope {
                    val rawJob = if (rec.formatMode != FormatMode.LUMO_ONLY) {
                        async(Dispatchers.IO) {
                            mediaRepo.saveNeutralBitmapWithResult(
                                baseName = rawBaseName,
                                bitmap = bokehOut,
                                format = rec.companionFormat,
                                iso = rec.iso,
                                exposureTimeNs = rec.exposureTimeNs,
                                aperture = rec.aperture,
                                focalEquivMm = rec.focalPreset.equivMm,
                                orientationDegrees = 0,
                                jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                            )
                        }
                    } else null

                    val lumoBmpToSave = lumoBokehBmp
                    val lumoJob = if (rec.formatMode != FormatMode.RAW_NEUTRAL && lumoBmpToSave != null) {
                        async(Dispatchers.IO) {
                            mediaRepo.saveNeutralBitmapWithResult(
                                baseName = lumoBaseName,
                                bitmap = lumoBmpToSave,
                                format = rec.companionFormat,
                                iso = rec.iso,
                                exposureTimeNs = rec.exposureTimeNs,
                                aperture = rec.aperture,
                                focalEquivMm = rec.focalPreset.equivMm,
                                orientationDegrees = 0,
                                jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                            )
                        }
                    } else null

                    rawJob?.await()?.let { rawSave ->
                        rawPortraitUri = rawSave.uri ?: throw IllegalStateException(
                            rawSave.error ?: "Failed to verify RAW Portrait JPEG"
                        )
                        rawOutputInfo = "DCIM/VelaRaw/$rawBaseName.${rec.companionFormat.extension} (${fw}×${fh}, ${rawSave.fileSizeBytes / 1024L} KB)"
                    }
                    lumoJob?.await()?.let { lumoSave ->
                        lumoPortraitUri = lumoSave.uri ?: throw IllegalStateException(
                            lumoSave.error ?: "Failed to verify LUMO Portrait JPEG"
                        )
                        lumoOutputInfo = "DCIM/VelaRaw/$lumoBaseName.${rec.companionFormat.extension} (${fw}×${fh}, ${lumoSave.fileSizeBytes / 1024L} KB)"
                    }
                }
                val encMs = ((System.nanoTime() - tEnc0) / 1_000_000L).coerceAtLeast(1L)

                val primaryUri = lumoPortraitUri ?: rawPortraitUri
                    ?: throw IllegalStateException("No final portrait file produced")
                if (tempPreviewUri != null && tempPreviewUri != primaryUri && tempPreviewUri != rawPortraitUri) {
                    mediaRepo.deleteUri(tempPreviewUri)
                }

                val commitElapsed = SystemClock.elapsedRealtime()
                val rawSeqMinMs = rec.captureWallMs + rec.rawSaveMs + header.srMergeMs + depthResult.parallelAiWallMs + bokehMs + lumoGradeMs + encMs
                val totalFinalMs = PortraitDiagnosticLab.computeTrueTotalWallMs(
                    shutterElapsedMs = rec.shutterElapsedMs,
                    commitElapsedMs = commitElapsed,
                    minPhaseSumMs = rawSeqMinMs
                )
                val prevReadyMs = _jobs.value.firstOrNull { it.jobId == jobId }?.timings?.previewReadyMs ?: totalFinalMs
                val lensLabel = "${rec.focalPreset.label} (${rec.focalPreset.equivMm}mm)"
                val timings = RenderStageTimings(
                    captureMs = rec.captureWallMs,
                    rawSaveMs = rec.rawSaveMs,
                    srMergeMs = header.srMergeMs,
                    depthInferenceMs = depthResult.depthInferenceMs,
                    segmentationMs = depthResult.segmentationMs,
                    guidedFilterMs = depthResult.guidedFilterMs,
                    cocMs = depthResult.cocMs,
                    previewReadyMs = prevReadyMs,
                    bokehRenderMs = bokehMs,
                    encodeAndSaveMs = encMs,
                    totalFinalMs = totalFinalMs,
                    thermalStatusLabel = budget.thermalLabel,
                    depthBackendLabel = depthResult.backendLabel,
                    framesMerged = header.framesMerged,
                    framesRejected = header.framesRejected,
                    hdrShortFramesMerged = hdrShortMerged,
                    psfDeconvMs = psfDeconvMs,
                    chromaDenoiseMs = chromaDenoiseMs,
                    microContrastMs = microContrastMs,
                    edgeSamMs = depthResult.edgeSamMs,
                    lumoGradeMs = lumoGradeMs,
                    sam2EncoderMs = depthResult.sam2EncoderMs,
                    sam2DecoderMs = depthResult.sam2DecoderMs,
                    peakMemoryReport = depthResult.peakMemoryReport,
                    subjectLutName = resolvedSubjLutLabel,
                    backgroundLutName = resolvedBgLutLabel,
                    depthPro2FocalPx = depthResult.depthPro2FocalPx,
                    bokehBackendLabel = bokehBackend,
                    lutBackendLabel = lutBackend,
                    rawVsLumoMeanDelta = rawVsLumoDelta,
                    postRawSensitivityBoost = postRawBoost,
                    sam2MaskCoveragePct = depthResult.sam2MaskCoveragePct,
                    captureModeLabel = "Pro RAW Burst",
                    lensLabel = lensLabel,
                    maskEngineName = depthResult.maskEngineName,
                    parallelAiWallMs = depthResult.parallelAiWallMs,
                    fusedGpuMs = bokehMs + lumoGradeMs
                )

                val orientSummary = "${CameraOrientation.surfaceRotationLabel(rec.surfaceRotation)} · " +
                    "camRot=${rec.captureRotationDegrees}° (${rec.orientationSourceLabel}" +
                    if (rec.orientationFlatFallback) ", flat-hold)" else ")"

                val diagSourceLabel = "$srcLabel · ${header.framesMerged}+$hdrShortMerged HDR / ${header.framesRejected} rej"
                val allNotes = (diagErrors + listOfNotNull(
                    if (header.framesRejected > 0) "${header.framesRejected} frame(s) rejected for motion" else null
                )).joinToString("; ").takeIf { it.isNotBlank() }

                // Durable disk persistence FIRST (so DiagnosticLabScreen ALWAYS shows latest completed portrait!).
                PortraitDiagnosticLab.persistCheckpoint(
                    context,
                    PortraitDiagnosticLab.PersistedTelemetry(
                        jobId = jobId,
                        displayName = rec.baseName,
                        stage = "COMPLETED",
                        timestampMs = System.currentTimeMillis(),
                        captureModeLabel = "Pro RAW Burst",
                        lensLabel = lensLabel,
                        sourceResolutionLabel = diagSourceLabel,
                        outputResolutionLabel = "${fw}×${fh}",
                        framesMerged = header.framesMerged,
                        framesRejected = header.framesRejected,
                        hdrShortFramesMerged = hdrShortMerged,
                        postRawSensitivityBoost = postRawBoost,
                        burstMergeMs = header.srMergeMs,
                        depthEngineName = depthResult.engineTelemetry,
                        depthInferenceMs = depthResult.depthInferenceMs,
                        depthPro2FocalPx = depthResult.depthPro2FocalPx,
                        sam2EngineName = depthResult.maskEngineName,
                        sam2Ms = depthResult.segmentationMs,
                        sam2MaskCoveragePct = depthResult.sam2MaskCoveragePct,
                        parallelAiWallMs = depthResult.parallelAiWallMs,
                        bokehBackend = bokehBackend,
                        bokehMs = bokehMs,
                        lutBackend = lutBackend,
                        lutMs = lumoGradeMs,
                        fusedGpuMs = bokehMs + lumoGradeMs,
                        saveMs = encMs,
                        rawVsLumoMeanRgbDelta = rawVsLumoDelta,
                        subjectLutName = resolvedSubjLutLabel,
                        backgroundLutName = resolvedBgLutLabel,
                        rawOutputInfo = rawOutputInfo ?: "",
                        lumoOutputInfo = lumoOutputInfo ?: "",
                        totalRenderMs = totalFinalMs,
                        thermalStatusLabel = budget.thermalLabel,
                        wbGridTelemetry = wbTelemetryStr,
                        orientationSummary = orientSummary,
                        focalDepth = depthResult.focalDepth,
                        appliedAperture = rec.aperture,
                        peakMemoryReport = depthResult.peakMemoryReport,
                        errorsAndFallbacks = allNotes ?: ""
                    )
                )

                PortraitDiagnosticLab.recordSnapshot(
                    context = context,
                    jobId = jobId,
                    displayName = rec.baseName,
                    sharpSource = crispPortrait,
                    finalBokeh = lumoBokehBmp ?: bokehOut,
                    depth = depthResult,
                    resolutionClass = header.resolutionClass,
                    sourceResolutionLabel = diagSourceLabel,
                    framesMerged = header.framesMerged,
                    fallbackReason = allNotes,
                    appliedAperture = rec.aperture,
                    orientationSummary = orientSummary,
                    timings = timings,
                    wbGridTelemetry = wbTelemetryStr,
                    rawOutputInfo = rawOutputInfo,
                    lumoOutputInfo = lumoOutputInfo,
                    subjectLutName = resolvedSubjLutLabel,
                    backgroundLutName = resolvedBgLutLabel
                )

                updateRecord(jobId) {
                    it.copy(
                        state = CaptureJobState.COMPLETED,
                        previewUri = primaryUri,
                        rawPortraitUri = rawPortraitUri,
                        lumoUri = lumoPortraitUri,
                        unblurredUri = rawPortraitUri,
                        depthUri = savedDepthUri,
                        width = fw,
                        height = fh,
                        resolutionClass = header.resolutionClass,
                        sourceResolutionLabel = diagSourceLabel,
                        framesMerged = header.framesMerged,
                        framesRejected = header.framesRejected,
                        hdrShortFramesMerged = hdrShortMerged,
                        psfDeconvMs = psfDeconvMs,
                        chromaDenoiseMs = chromaDenoiseMs,
                        microContrastMs = microContrastMs,
                        edgeSamMs = depthResult.edgeSamMs,
                        lumoGradeMs = lumoGradeMs,
                        wbTelemetry = wbTelemetryStr,
                        rawOutputInfo = rawOutputInfo,
                        lumoOutputInfo = lumoOutputInfo,
                        failureReason = null,
                        timings = timings
                    )
                }

                withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }
                PortraitCheckpointStore.clearJob(context, jobId)
                depthEngine.clearCacheEntry(jobId)
                val savedLabel = when {
                    rawPortraitUri != null && lumoPortraitUri != null -> "RAW + LUMO 24MP"
                    lumoPortraitUri != null -> "LUMO Portrait"
                    else -> "RAW Portrait"
                }
                _statusToast.value = "$savedLabel saved · ${String.format(Locale.US, "%.1fs", totalFinalMs / 1000f)} ($bokehBackend/$lutBackend)"
            } finally {
                if (lumoBokehBmp != null && lumoBokehBmp !== rawBokehBmp && !lumoBokehBmp.isRecycled) lumoBokehBmp.recycle()
                if (rawBokehBmp != null && !rawBokehBmp.isRecycled) rawBokehBmp.recycle()
                if (!crispPortrait.isRecycled) crispPortrait.recycle()
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val msg = t.message ?: t.javaClass.simpleName
            val stackHead = t.stackTrace.firstOrNull()?.toString() ?: ""
            PortraitDiagnosticLab.persistCheckpoint(
                context,
                PortraitDiagnosticLab.PersistedTelemetry(
                    jobId = jobId,
                    displayName = rec.baseName,
                    stage = "FAILED",
                    timestampMs = System.currentTimeMillis(),
                    sourceResolutionLabel = rec.sourceResolutionLabel ?: "",
                    errorsAndFallbacks = "$msg @ $stackHead"
                )
            )
            val dngNote = dngStatusSuffix(rec)
            updateRecord(jobId) {
                it.copy(state = CaptureJobState.FAILED, failureReason = "$msg $dngNote")
            }
            _statusToast.value = "Render failed: $msg $dngNote"
            throw t
        }
    }

    private fun measureMeanRgbDelta(a: Bitmap, b: Bitmap): Float {
        if (a.width <= 0 || a.height <= 0 || b.width != a.width || b.height != a.height) return 0f
        val cols = 48
        val rows = 48
        var sum = 0.0
        var count = 0
        for (ry in 0 until rows) {
            val y = ((ry + 0.5f) * a.height / rows).toInt().coerceIn(0, a.height - 1)
            for (rx in 0 until cols) {
                val x = ((rx + 0.5f) * a.width / cols).toInt().coerceIn(0, a.width - 1)
                val pa = a.getPixel(x, y)
                val pb = b.getPixel(x, y)
                val dr = kotlin.math.abs(((pa ushr 16) and 0xFF) - ((pb ushr 16) and 0xFF)) / 255.0
                val dg = kotlin.math.abs(((pa ushr 8) and 0xFF) - ((pb ushr 8) and 0xFF)) / 255.0
                val db = kotlin.math.abs((pa and 0xFF) - (pb and 0xFF)) / 255.0
                sum += (dr + dg + db) / 3.0
                count++
            }
        }
        return if (count > 0) (sum / count).toFloat() else 0f
    }

    fun loadDualLutsCached(
        subjectLutPath: String?,
        backgroundLutPath: String?
    ): Pair<CubeLutEngine.CubeLut3D, CubeLutEngine.CubeLut3D> {
        val subj = loadCubeLutWithFallback(subjectLutPath, CubeLutEngine.DEFAULT_SUBJECT_ASSET, CubeLutEngine.DEFAULT_SUBJECT_LABEL).first
        val bg = loadCubeLutWithFallback(backgroundLutPath, CubeLutEngine.DEFAULT_BACKGROUND_ASSET, CubeLutEngine.DEFAULT_BACKGROUND_LABEL).first
        return subj to bg
    }

    private fun loadCubeLutWithFallback(
        customFilePath: String?,
        defaultAsset: String,
        preferredLabel: String
    ): Pair<CubeLutEngine.CubeLut3D, String> {
        if (!customFilePath.isNullOrBlank()) {
            val f = File(customFilePath)
            if (f.exists() && f.length() > 32L) {
                runCatching {
                    f.inputStream().use { CubeLutEngine.parseCube(it, preferredLabel) }
                }.onSuccess { return it to preferredLabel }
            }
        }
        val isSubj = defaultAsset == CubeLutEngine.DEFAULT_SUBJECT_ASSET
        val fallbackLabel = if (isSubj) CubeLutEngine.DEFAULT_SUBJECT_LABEL else CubeLutEngine.DEFAULT_BACKGROUND_LABEL
        synchronized(lutCacheLock) {
            val hit = if (isSubj) cachedBuiltInSubjLut else cachedBuiltInBgLut
            if (hit != null) return hit to fallbackLabel
        }
        return runCatching {
            context.assets.open(defaultAsset).use { CubeLutEngine.parseCube(it, defaultAsset) }
        }.map { lut ->
            synchronized(lutCacheLock) {
                if (isSubj) cachedBuiltInSubjLut = lut else cachedBuiltInBgLut = lut
            }
            lut to fallbackLabel
        }.getOrElse {
            CubeLutEngine.createIdentityLut(17, "Identity Fallback") to "Identity Fallback"
        }
    }

    /**
     * Parallel multi-core CPU fallback applying Stage A 48-zone residual WB + Dual `.cube` 3D LUTs
     * strictly on sRGB gamma-encoded `[0..1]` pixels (ZERO formula Stage B/C double-grading).
     */
    private suspend fun applyDualCubeLutsParallelInPlace(
        target: Bitmap,
        wbGrid: LumoColorEngine.SpatialWbGrid,
        subjectMatte: FloatArray?,
        matteW: Int,
        matteH: Int,
        subjectLut: CubeLutEngine.CubeLut3D,
        backgroundLut: CubeLutEngine.CubeLut3D,
        lutIntensity: Float
    ) = withContext(Dispatchers.Default) {
        val w = target.width
        val h = target.height
        val stripRows = 256.coerceAtMost(h)
        val strip = IntArray(w * stripRows)
        val cpuCores = Runtime.getRuntime().availableProcessors().coerceIn(1, 6)
        var y = 0
        while (y < h) {
            val rows = (h - y).coerceAtMost(stripRows)
            val yBase = y
            target.getPixels(strip, 0, w, 0, yBase, w, rows)
            val chunk = (rows + cpuCores - 1) / cpuCores
            coroutineScope {
                (0 until cpuCores).mapNotNull { cIdx ->
                    val lyS = cIdx * chunk
                    val lyE = minOf(lyS + chunk, rows)
                    if (lyS >= lyE) return@mapNotNull null
                    async(Dispatchers.Default) {
                        val subRows = lyE - lyS
                        val subStrip = IntArray(subRows * w)
                        System.arraycopy(strip, lyS * w, subStrip, 0, subRows * w)
                        CubeLutEngine.applyDualLutsArgbStripInPlace(
                            argbStrip = subStrip,
                            width = w,
                            startY = yBase + lyS,
                            rows = subRows,
                            totalHeight = h,
                            wbGrid = wbGrid,
                            subjectMatte = subjectMatte,
                            matteW = matteW,
                            matteH = matteH,
                            subjectLut = subjectLut,
                            backgroundLut = backgroundLut,
                            lutIntensity = lutIntensity
                        )
                        System.arraycopy(subStrip, 0, strip, lyS * w, subRows * w)
                    }
                }.awaitAll()
            }
            target.setPixels(strip, 0, w, 0, yBase, w, rows)
            y += rows
        }
    }

    private suspend fun applyLumoGradingInPlace(
        target: Bitmap,
        wbGrid: LumoColorEngine.SpatialWbGrid,
        subjectMatte: FloatArray?,
        matteW: Int,
        matteH: Int,
        isBacklitScene: Boolean
    ) {
        val (bgLut, _) = loadCubeLutWithFallback(null, CubeLutEngine.DEFAULT_BACKGROUND_ASSET, CubeLutEngine.DEFAULT_BACKGROUND_LABEL)
        applyDualCubeLutsParallelInPlace(
            target = target,
            wbGrid = wbGrid,
            subjectMatte = subjectMatte,
            matteW = matteW,
            matteH = matteH,
            subjectLut = bgLut,
            backgroundLut = bgLut,
            lutIntensity = 1.0f
        )
    }

    private suspend fun executeLegacyJpegFallbackJob(
        rec: PortraitJobRecord,
        onProgress: suspend (String) -> Unit
    ) {
        val jobId = rec.jobId
        val startWallNs = System.nanoTime()
        val spoolDir = File(spoolRootDir, jobId)
        var tempPreviewUri: Uri? = rec.previewUri

        try {
            updateRecord(jobId) {
                it.copy(state = CaptureJobState.PROCESSING, attemptCount = it.attemptCount + 1, failureReason = null)
            }
            onProgress("Processing portrait (JPEG fallback)...")
            val frames = withContext(Dispatchers.IO) {
                spoolDir.listFiles()
                    ?.filter { it.name.startsWith("frame_") && it.name.endsWith(".jpg") }
                    ?.sortedBy { it.name }
                    ?.map { it.readBytes() }
                    ?: emptyList()
            }
            if (frames.isEmpty()) throw IllegalStateException("Buffered JPEG fallback frames missing")

            val budget = resolvePerformanceBudget()
            val tapFocus = if (rec.tapFocusNormX != null && rec.tapFocusNormY != null) {
                rec.tapFocusNormX to rec.tapFocusNormY
            } else null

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
                var depthResult = PortraitCheckpointStore.loadDepthAndMatte(context, jobId)
                if (depthResult == null) {
                    depthResult = depthEngine.computeDepthMap(
                        source = srBitmap,
                        edgeRefinementStrength = rec.edgeRefinementStrength,
                        maxWorkEdge = budget.maxWorkEdge,
                        fStop = rec.aperture,
                        tapFocusNorm = tapFocus,
                        rotationDegrees = 0,
                        cacheKey = jobId,
                        depthInputLongEdge = budget.depthInputLongEdge
                    )
                    PortraitCheckpointStore.saveDepthAndMatte(context, jobId, depthResult)
                }

                var savedDepthUri: Uri? = null
                if (rec.saveDepthMap) {
                    val depthBmp = depthResult.toGrayscaleBitmap()
                    savedDepthUri = mediaRepo.saveDepthMapPng(rec.baseName, depthBmp)
                    depthBmp.recycle()
                }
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
                finalBokeh = BokehRenderer.renderPortraitFullQuality(
                    sharpSource = srBitmap,
                    depth = depthResult,
                    fStop = rec.aperture,
                    focalDepth = depthResult.focalDepth,
                    maxBokehEdge = budget.maxBokehEdge
                )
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
                val finalUri = finalSave.uri ?: throw IllegalStateException(finalSave.error ?: "Save failed")
                if (tempPreviewUri != null && tempPreviewUri != finalUri) mediaRepo.deleteUri(tempPreviewUri)
                val totalFinalMs = ((System.nanoTime() - startWallNs) / 1_000_000L).coerceAtLeast(1L)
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
                        framesMerged = srResult.framesMerged,
                        timings = RenderStageTimings(
                            captureMs = rec.captureWallMs,
                            rawSaveMs = rec.rawSaveMs,
                            srMergeMs = srResult.srMergeMs,
                            depthInferenceMs = depthResult.depthInferenceMs,
                            segmentationMs = depthResult.segmentationMs,
                            guidedFilterMs = depthResult.guidedFilterMs,
                            cocMs = depthResult.cocMs,
                            totalFinalMs = totalFinalMs,
                            thermalStatusLabel = budget.thermalLabel,
                            depthBackendLabel = depthResult.backendLabel,
                            framesMerged = srResult.framesMerged
                        )
                    )
                }
                withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }
                depthEngine.clearCacheEntry(jobId)
            } finally {
                if (finalBokeh != null && !finalBokeh.isRecycled) finalBokeh.recycle()
                if (!srBitmap.isRecycled) srBitmap.recycle()
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val msg = t.message ?: t.javaClass.simpleName
            val dngNote = dngStatusSuffix(rec)
            updateRecord(jobId) { it.copy(state = CaptureJobState.FAILED, failureReason = "$msg $dngNote") }
            _statusToast.value = "Render failed: $msg $dngNote"
            throw t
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
            PerfBudget(1024, 280, 2304, 1280, if (isWarm) "$thermalLabel (throttled)" else "Low RAM")
        } else {
            PerfBudget(1152, 350, 3082, 1600, thermalLabel)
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

    private fun writeRawMetadataJson(file: File, m: BayerSuperResEngine.RawMetadata) {
        val obj = JSONObject().apply {
            put("width", m.width)
            put("height", m.height)
            put("rowStrideBytes", m.rowStrideBytes)
            put("pixelStrideBytes", m.pixelStrideBytes)
            put("cfaPattern", m.cfaPattern)
            put("whiteLevel", m.whiteLevel.toDouble())
            put("blackLevel", JSONArray().apply { m.blackLevel.forEach { put(it.toDouble()) } })
            put("wbGains", JSONArray().apply { m.wbGains.forEach { put(it.toDouble()) } })
            put("ccm", JSONArray().apply { m.ccm.forEach { put(it.toDouble()) } })
            put("shortFrameCount", m.shortFrameCount)
            put("shortExposureRatio", m.shortExposureRatio.toDouble())
            put("postRawSensitivityBoost", m.postRawSensitivityBoost)
        }
        file.writeText(obj.toString())
    }

    private fun readRawMetadataJson(file: File): BayerSuperResEngine.RawMetadata? = runCatching {
        if (!file.exists()) return null
        val o = JSONObject(file.readText())
        val blArr = o.getJSONArray("blackLevel")
        val wbArr = o.getJSONArray("wbGains")
        val ccmArr = o.getJSONArray("ccm")
        BayerSuperResEngine.RawMetadata(
            width = o.getInt("width"),
            height = o.getInt("height"),
            rowStrideBytes = o.getInt("rowStrideBytes"),
            cfaPattern = o.getInt("cfaPattern"),
            blackLevel = FloatArray(4) { blArr.getDouble(it).toFloat() },
            whiteLevel = o.getDouble("whiteLevel").toFloat(),
            wbGains = FloatArray(4) { wbArr.getDouble(it).toFloat() },
            ccm = FloatArray(9) { ccmArr.getDouble(it).toFloat() },
            pixelStrideBytes = o.optInt("pixelStrideBytes", 2).coerceAtLeast(2),
            shortFrameCount = o.optInt("shortFrameCount", 0).coerceAtLeast(0),
            shortExposureRatio = o.optDouble("shortExposureRatio", 0.3535).toFloat().coerceIn(0.15f, 0.90f),
            postRawSensitivityBoost = o.optInt("postRawSensitivityBoost", 100).coerceIn(50, 800)
        )
    }.getOrNull()

    private fun writeLedgerToDisk(list: List<PortraitJobRecord>) {
        runCatching {
            val arr = JSONArray()
            for (r in list) {
                val obj = JSONObject().apply {
                    put("jobId", r.jobId)
                    put("baseName", r.baseName)
                    put("state", r.state.name)
                    put("createdMs", r.createdMs)
                    put("isPortrait", r.isPortrait)
                    put("useRawMfsr", r.useRawMfsr)
                    put("useSpectraIsp", r.useSpectraIsp)
                    put("shutterElapsedMs", r.shutterElapsedMs)
                    put("outputResolution", r.outputResolution.name)
                    put("depthQualityMode", r.depthQualityMode.name)
                    put("formatMode", r.formatMode.name)
                    put("saveFlatDng", r.saveFlatDng)
                    put("isBacklitScene", r.isBacklitScene)
                    r.subjectLutPath?.let { put("subjectLutPath", it) }
                    put("subjectLutName", r.subjectLutName)
                    r.backgroundLutPath?.let { put("backgroundLutPath", it) }
                    put("backgroundLutName", r.backgroundLutName)
                    put("lutIntensity", r.lutIntensity.toDouble())
                    r.dngUri?.let { put("dngUri", it.toString()) }
                    put("dngSaved", r.dngSaved)
                    r.dngSaveError?.let { put("dngSaveError", it) }
                    r.previewUri?.let { put("previewUri", it.toString()) }
                    r.rawPortraitUri?.let { put("rawPortraitUri", it.toString()) }
                    r.lumoUri?.let { put("lumoUri", it.toString()) }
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
                    put("surfaceRotation", r.surfaceRotation)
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
                    put("framesMerged", r.framesMerged)
                    put("framesRejected", r.framesRejected)
                    put("hdrShortFramesMerged", r.hdrShortFramesMerged)
                    put("psfDeconvMs", r.psfDeconvMs)
                    put("chromaDenoiseMs", r.chromaDenoiseMs)
                    put("microContrastMs", r.microContrastMs)
                    put("edgeSamMs", r.edgeSamMs)
                    put("lumoGradeMs", r.lumoGradeMs)
                    r.wbTelemetry?.let { put("wbTelemetry", it) }
                    r.rawOutputInfo?.let { put("rawOutputInfo", it) }
                    r.lumoOutputInfo?.let { put("lumoOutputInfo", it) }
                    r.failureReason?.let { put("failureReason", it) }
                    put("attemptCount", r.attemptCount)
                    r.editSessionId?.let { put("editSessionId", it) }
                    put("portraitSessionLimit", r.portraitSessionLimit)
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
            val state = runCatching { CaptureJobState.valueOf(o.getString("state")) }.getOrDefault(CaptureJobState.FAILED)
            val focal = runCatching { FocalPreset.valueOf(o.optString("focalPreset", FocalPreset.STANDARD_2X.name)) }.getOrDefault(FocalPreset.STANDARD_2X)
            val fmt = runCatching { CompanionFormat.valueOf(o.optString("companionFormat", CompanionFormat.JPEG_100.name)) }.getOrDefault(CompanionFormat.JPEG_100)
            val outRes = runCatching { OutputResolution.valueOf(o.optString("outputResolution", OutputResolution.SUPER_RES_24MP.name)) }.getOrDefault(OutputResolution.SUPER_RES_24MP)
            val dQuality = runCatching { DepthQualityMode.valueOf(o.optString("depthQualityMode", DepthQualityMode.FAST_DEPTH_DAV2.name)) }.getOrDefault(DepthQualityMode.FAST_DEPTH_DAV2)
            val fMode = runCatching { FormatMode.valueOf(o.optString("formatMode", FormatMode.RAW_PLUS_LUMO.name)) }.getOrDefault(FormatMode.RAW_PLUS_LUMO)
            val resClass = if (o.has("resolutionClass")) {
                runCatching { ResolutionClass.valueOf(o.getString("resolutionClass")) }.getOrNull()
            } else null

            val parsedDngUri = o.optString("dngUri").takeIf { it.isNotBlank() }?.let(Uri::parse)
            out.add(
                PortraitJobRecord(
                    jobId = o.getString("jobId"),
                    baseName = o.getString("baseName"),
                    state = state,
                    createdMs = o.optLong("createdMs", System.currentTimeMillis()),
                    isPortrait = o.optBoolean("isPortrait", true),
                    useRawMfsr = o.optBoolean("useRawMfsr", false),
                    useSpectraIsp = o.optBoolean("useSpectraIsp", false),
                    shutterElapsedMs = o.optLong("shutterElapsedMs", 0L),
                    outputResolution = outRes,
                    depthQualityMode = dQuality,
                    formatMode = fMode,
                    saveFlatDng = o.optBoolean("saveFlatDng", false),
                    isBacklitScene = o.optBoolean("isBacklitScene", false),
                    subjectLutPath = o.optString("subjectLutPath").takeIf { it.isNotBlank() },
                    subjectLutName = o.optString("subjectLutName", CubeLutEngine.DEFAULT_SUBJECT_LABEL),
                    backgroundLutPath = o.optString("backgroundLutPath").takeIf { it.isNotBlank() },
                    backgroundLutName = o.optString("backgroundLutName", CubeLutEngine.DEFAULT_BACKGROUND_LABEL),
                    lutIntensity = o.optDouble("lutIntensity", 1.0).toFloat().coerceIn(0f, 1f),
                    dngUri = parsedDngUri,
                    dngSaved = o.optBoolean("dngSaved", parsedDngUri != null),
                    dngSaveError = o.optString("dngSaveError").takeIf { it.isNotBlank() },
                    previewUri = o.optString("previewUri").takeIf { it.isNotBlank() }?.let(Uri::parse),
                    rawPortraitUri = o.optString("rawPortraitUri").takeIf { it.isNotBlank() }?.let(Uri::parse),
                    lumoUri = o.optString("lumoUri").takeIf { it.isNotBlank() }?.let(Uri::parse),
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
                    surfaceRotation = o.optInt("surfaceRotation", android.view.Surface.ROTATION_0),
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
                    framesMerged = o.optInt("framesMerged", 0),
                    framesRejected = o.optInt("framesRejected", 0),
                    hdrShortFramesMerged = o.optInt("hdrShortFramesMerged", 0),
                    psfDeconvMs = o.optLong("psfDeconvMs", 0L),
                    chromaDenoiseMs = o.optLong("chromaDenoiseMs", 0L),
                    microContrastMs = o.optLong("microContrastMs", 0L),
                    edgeSamMs = o.optLong("edgeSamMs", 0L),
                    lumoGradeMs = o.optLong("lumoGradeMs", 0L),
                    wbTelemetry = o.optString("wbTelemetry").takeIf { it.isNotBlank() },
                    rawOutputInfo = o.optString("rawOutputInfo").takeIf { it.isNotBlank() },
                    lumoOutputInfo = o.optString("lumoOutputInfo").takeIf { it.isNotBlank() },
                    failureReason = o.optString("failureReason").takeIf { it.isNotBlank() },
                    attemptCount = o.optInt("attemptCount", 0)
                )
            )
        }
        out
    }.getOrDefault(emptyList())
}

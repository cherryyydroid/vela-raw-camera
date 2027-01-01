package com.velaraw.camera.ui.state

import android.app.Application
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.net.Uri
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.palette.graphics.Palette
import com.velaraw.camera.VelaRawApp
import com.velaraw.camera.camera.FocusCoordinateMapper
import com.velaraw.camera.camera.MultiFrameBurstMerger
import com.velaraw.camera.camera.RawCaptureProcessor
import com.velaraw.camera.camera.VelaCameraEngine
import com.velaraw.camera.color.CubeLutEngine
import com.velaraw.camera.data.AspectRatioMode
import com.velaraw.camera.data.AtmosphericPalette
import com.velaraw.camera.data.CaptureJobState
import com.velaraw.camera.data.CaptureMode
import com.velaraw.camera.data.CapturedPhoto
import com.velaraw.camera.data.ClearChemConfig
import com.velaraw.camera.data.FlashMode
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.FormatMode
import com.velaraw.camera.data.LiveTelemetry
import com.velaraw.camera.data.ManualControlsState
import com.velaraw.camera.data.ResolutionClass
import com.velaraw.camera.data.SensorDiagnostics
import com.velaraw.camera.data.VelaSettings
import com.velaraw.camera.editor.PortraitSessionImporter
import com.velaraw.camera.editor.PortraitSessionStore
import com.velaraw.camera.pipeline.PortraitJobManager
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class AppScreen {
    CAMERA,
    GALLERY,
    PORTRAIT_EDITOR,
    SETTINGS,
    DIAGNOSTIC_LAB
}

class VelaViewModel(application: Application) : AndroidViewModel(application) {

    private val app = application as VelaRawApp
    private val settingsRepo = app.settingsRepository
    private val mediaRepo = app.mediaStoreRepository
    private val depthEngine = app.portraitDepthEngine
    private val jobManager = app.portraitJobManager
    val cameraEngine = VelaCameraEngine(application)
    private var lastTapFocusNorm: Pair<Float, Float>? = null
    private var lastTapFocusPreviewZoom: Float = 1.0f

    val settings: StateFlow<VelaSettings> = settingsRepo.settings
    val telemetry: StateFlow<LiveTelemetry> = cameraEngine.telemetry
    val overlayBitmap: StateFlow<Bitmap?> = cameraEngine.overlayBitmap
    val diagnostics: StateFlow<SensorDiagnostics> = cameraEngine.diagnostics
    val cameraError: StateFlow<String?> = cameraEngine.errorMessage
    val portraitJobs: StateFlow<List<PortraitJobManager.PortraitJobRecord>> = jobManager.jobs

    private val _currentScreen = MutableStateFlow(AppScreen.CAMERA)
    val currentScreen: StateFlow<AppScreen> = _currentScreen.asStateFlow()

    private val _activeEditSessionId = MutableStateFlow<String?>(null)
    val activeEditSessionId: StateFlow<String?> = _activeEditSessionId.asStateFlow()

    private val _editSessions = MutableStateFlow<List<PortraitSessionStore.PortraitEditState>>(emptyList())
    val editSessions: StateFlow<List<PortraitSessionStore.PortraitEditState>> = _editSessions.asStateFlow()

    private val _portraitEditStorageBytes = MutableStateFlow(0L)
    val portraitEditStorageBytes: StateFlow<Long> = _portraitEditStorageBytes.asStateFlow()

    private val _isImportingPortrait = MutableStateFlow(false)
    val isImportingPortrait: StateFlow<Boolean> = _isImportingPortrait.asStateFlow()

    private val _captureMode = MutableStateFlow(CaptureMode.PHOTO)
    val captureMode: StateFlow<CaptureMode> = _captureMode.asStateFlow()

    private val _formatMode = MutableStateFlow(FormatMode.RAW_PLUS_LUMO)
    val formatMode: StateFlow<FormatMode> = _formatMode.asStateFlow()

    private val _focalPreset = MutableStateFlow(FocalPreset.WIDE_1X)
    val focalPreset: StateFlow<FocalPreset> = _focalPreset.asStateFlow()

    private val _flashMode = MutableStateFlow(FlashMode.OFF)
    val flashMode: StateFlow<FlashMode> = _flashMode.asStateFlow()

    private val _virtualAperture = MutableStateFlow(settings.value.defaultAperture)
    val virtualAperture: StateFlow<Float> = _virtualAperture.asStateFlow()

    private val _isProDrawerOpen = MutableStateFlow(false)
    val isProDrawerOpen: StateFlow<Boolean> = _isProDrawerOpen.asStateFlow()

    private val _manualState = MutableStateFlow(ManualControlsState())
    val manualState: StateFlow<ManualControlsState> = _manualState.asStateFlow()

    private val _isCapturing = MutableStateFlow(false)
    val isCapturing: StateFlow<Boolean> = _isCapturing.asStateFlow()

    private val _shutterFlashTick = MutableStateFlow(0L)
    val shutterFlashTick: StateFlow<Long> = _shutterFlashTick.asStateFlow()

    private val _lastCaptureToast = MutableStateFlow<String?>(null)
    val lastCaptureToast: StateFlow<String?> = _lastCaptureToast.asStateFlow()

    private val _lastPhoto = MutableStateFlow<CapturedPhoto?>(null)
    val lastPhoto: StateFlow<CapturedPhoto?> = _lastPhoto.asStateFlow()

    private val _atmosphereBitmap = MutableStateFlow<Bitmap?>(null)
    val atmosphereBitmap: StateFlow<Bitmap?> = _atmosphereBitmap.asStateFlow()

    private val _atmospherePalette = MutableStateFlow(AtmosphericPalette())
    val atmospherePalette: StateFlow<AtmosphericPalette> = _atmospherePalette.asStateFlow()

    private val _depthEngineTelemetry = MutableStateFlow("DA-V2 Small INT8 · Checking...")
    val depthEngineTelemetry: StateFlow<String> = _depthEngineTelemetry.asStateFlow()

    private val _edgeSamTelemetry = MutableStateFlow("ML Kit Subject Seg (Full + Multi)")
    val edgeSamTelemetry: StateFlow<String> = _edgeSamTelemetry.asStateFlow()

    init {
        refreshLatestPhoto()
        viewModelScope.launch {
            depthEngine.depthProStatus?.collect { status ->
                if (settings.value.depthQualityMode == com.velaraw.camera.data.DepthQualityMode.DEPTH_PRO_ULTRA) {
                    _depthEngineTelemetry.value = status.formatTelemetry()
                }
            }
        }
        viewModelScope.launch {
            depthEngine.modelStatus?.collect { status ->
                if (settings.value.depthQualityMode == com.velaraw.camera.data.DepthQualityMode.FAST_DEPTH_DAV2 ||
                    depthEngine.depthProStatus?.value?.isActive != true
                ) {
                    _depthEngineTelemetry.value = status.formatTelemetry()
                }
            }
        }
        viewModelScope.launch {
            depthEngine.warmupDepthModel()
        }
        viewModelScope.launch {
            settings.collect { s ->
                pushCameraConfig(s)
            }
        }
        viewModelScope.launch {
            jobManager.latestPortraitPhoto.collect { photo ->
                if (photo != null) {
                    val cur = _lastPhoto.value
                    if (cur == null || cur.jobId == photo.jobId || photo.dateTakenMs >= cur.dateTakenMs) {
                        _lastPhoto.value = photo
                        if (photo.jobState == CaptureJobState.PREVIEW_READY || photo.jobState == CaptureJobState.COMPLETED) {
                            val bmp = mediaRepo.loadSampledBitmap(photo.previewUri, maxEdge = 256)
                            if (bmp != null) extractAtmosphere(bmp)
                        }
                    }
                }
            }
        }
        viewModelScope.launch {
            jobManager.statusToast.collect { msg ->
                if (msg != null) {
                    _lastCaptureToast.value = msg
                    jobManager.clearStatusToast()
                }
            }
        }
    }

    fun startOrientationTracking() {
        cameraEngine.startOrientationTracking()
    }

    fun stopOrientationTracking() {
        cameraEngine.stopOrientationTracking()
    }

    fun getGravityOrientationTelemetry(): String {
        val snap = cameraEngine.getCurrentOrientationSnapshot()
        return "${snap.sensorSourceLabel} · ${snap.deviceOrientationDegrees}°"
    }

    fun retryJob(jobId: String) {
        jobManager.retryJob(jobId)
    }

    fun openCamera(surfaceTexture: SurfaceTexture) {
        cameraEngine.openCamera(surfaceTexture)
        pushCameraConfig(settings.value)
    }

    fun closeCamera() {
        cameraEngine.closeCamera()
    }

    fun navigateTo(screen: AppScreen) {
        _currentScreen.value = screen
        if (screen == AppScreen.SETTINGS || screen == AppScreen.PORTRAIT_EDITOR) {
            refreshPortraitSessions()
        }
    }

    fun selectCaptureMode(mode: CaptureMode) {
        _captureMode.value = mode
        when (mode) {
            CaptureMode.PHOTO -> {
                _isProDrawerOpen.value = false
            }
            CaptureMode.PORTRAIT_3X -> {
                _isProDrawerOpen.value = false
                // Default highlight on 2x (50mm) in Portrait mode (>2x real optical pixels vs 3x)
                _focalPreset.value = FocalPreset.STANDARD_2X
                _virtualAperture.value = settings.value.defaultAperture
            }
            CaptureMode.PRO -> {
                _isProDrawerOpen.value = true
            }
        }
        pushCameraConfig(settings.value)
    }

    fun toggleProDrawer() {
        val next = !_isProDrawerOpen.value
        _isProDrawerOpen.value = next
        if (next && _captureMode.value == CaptureMode.PHOTO) {
            _captureMode.value = CaptureMode.PRO
        } else if (!next && _captureMode.value == CaptureMode.PRO) {
            _captureMode.value = CaptureMode.PHOTO
        }
    }

    fun cycleFormatMode() {
        val next = when (_formatMode.value) {
            FormatMode.RAW_PLUS_LUMO -> FormatMode.RAW_NEUTRAL
            FormatMode.RAW_NEUTRAL -> FormatMode.LUMO_ONLY
            FormatMode.LUMO_ONLY -> FormatMode.RAW_PLUS_LUMO
        }
        _formatMode.value = next
        pushCameraConfig(settings.value)
    }

    fun selectFormatMode(mode: FormatMode) {
        _formatMode.value = mode
        pushCameraConfig(settings.value)
    }

    fun cycleAspectRatio() {
        settingsRepo.update { s ->
            val next = when (s.aspectRatio) {
                AspectRatioMode.RATIO_4_3 -> AspectRatioMode.RATIO_16_9
                AspectRatioMode.RATIO_16_9 -> AspectRatioMode.RATIO_235_1
                AspectRatioMode.RATIO_235_1 -> AspectRatioMode.RATIO_4_3
            }
            s.copy(aspectRatio = next)
        }
    }

    fun cycleFlashMode() {
        val next = when (_flashMode.value) {
            FlashMode.OFF -> FlashMode.AUTO
            FlashMode.AUTO -> FlashMode.ON
            FlashMode.ON -> FlashMode.OFF
        }
        _flashMode.value = next
        pushCameraConfig(settings.value)
    }

    fun toggleHistogramAndScopes() {
        settingsRepo.update { s ->
            // Cycle clean scopes presets: Histogram -> Hist+Zebra+Peaking -> Off -> Histogram
            when {
                s.showHistogram && !s.showHighlightZebra -> s.copy(
                    showHistogram = true,
                    showHighlightZebra = true,
                    showFocusPeaking = true
                )
                s.showHistogram && s.showHighlightZebra -> s.copy(
                    showHistogram = false,
                    showHighlightZebra = false,
                    showFocusPeaking = false
                )
                else -> s.copy(showHistogram = true)
            }
        }
    }

    fun selectFocalPreset(preset: FocalPreset) {
        _focalPreset.value = preset
        pushCameraConfig(settings.value)
    }

    fun setVirtualAperture(fStop: Float) {
        _virtualAperture.value = fStop.coerceIn(1.4f, 16f)
    }

    fun updateManual(transform: (ManualControlsState) -> ManualControlsState) {
        _manualState.update(transform)
        pushCameraConfig(settings.value)
    }

    fun resetManualControls() {
        _manualState.value = ManualControlsState()
        pushCameraConfig(settings.value)
    }

    fun adjustEvByFraction(evDeltaFraction: Float) {
        val diag = diagnostics.value
        val range = diag.evRangeSteps
        val span = (range.last - range.first).coerceAtLeast(1)
        val deltaSteps = (evDeltaFraction * span).toInt()
        if (deltaSteps != 0) {
            _manualState.update { state ->
                state.copy(evBiasSteps = (state.evBiasSteps + deltaSteps).coerceIn(range.first, range.last))
            }
            pushCameraConfig(settings.value)
        }
    }

    fun triggerTapToFocus(normX: Float, normY: Float) {
        lastTapFocusNorm = normX.coerceIn(0.05f, 0.95f) to normY.coerceIn(0.05f, 0.95f)
        lastTapFocusPreviewZoom = _focalPreset.value.multiplier.coerceAtLeast(1.0f)
        cameraEngine.triggerTapToFocus(normX, normY)
    }

    fun updateSettings(transform: (VelaSettings) -> VelaSettings) {
        settingsRepo.update(transform)
    }

    fun updateClearChem(transform: (ClearChemConfig) -> ClearChemConfig) {
        settingsRepo.updateClearChem(transform)
    }

    fun resetClearChem() {
        settingsRepo.resetClearChem()
    }

    fun importCustomCubeLut(context: Context, uri: Uri, isSubject: Boolean) {
        val appCtx = context.applicationContext
        val kindLabel = if (isSubject) "Subject" else "Background"
        viewModelScope.launch(Dispatchers.IO) {
            runCatching {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            }
            val displayName = runCatching {
                appCtx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) c.getString(0) else null
                }
            }.getOrNull()?.takeIf { it.isNotBlank() } ?: uri.lastPathSegment?.substringAfterLast('/') ?: "custom.cube"

            val lutDir = File(appCtx.filesDir, "luts").apply { mkdirs() }
            val targetName = if (isSubject) "subject_custom.cube" else "background_custom.cube"
            val tmpFile = File(lutDir, "$targetName.tmp")
            val targetFile = File(lutDir, targetName)
            val maxBytes = 40L * 1024L * 1024L

            val result = runCatching {
                val input = appCtx.contentResolver.openInputStream(uri)
                    ?: error("Unable to read selected .cube file")
                input.use { src ->
                    tmpFile.outputStream().use { dst ->
                        val buf = ByteArray(64 * 1024)
                        var copied = 0L
                        while (true) {
                            val r = src.read(buf)
                            if (r < 0) break
                            copied += r
                            require(copied <= maxBytes) { "LUT file exceeds 40 MB safety limit" }
                            dst.write(buf, 0, r)
                        }
                        dst.fd.sync()
                    }
                }
                val parsed = tmpFile.inputStream().use { CubeLutEngine.parseCube(it, fallbackTitle = displayName) }
                if (targetFile.exists()) targetFile.delete()
                check(tmpFile.renameTo(targetFile)) { "Failed to persist custom LUT" }
                parsed
            }

            withContext(Dispatchers.Main) {
                result.onSuccess { lut ->
                    val label = "$displayName (${lut.size}³)"
                    settingsRepo.update { s ->
                        if (isSubject) {
                            s.copy(lumoSubjectLutPath = targetFile.absolutePath, lumoSubjectLutName = label)
                        } else {
                            s.copy(lumoBackgroundLutPath = targetFile.absolutePath, lumoBackgroundLutName = label)
                        }
                    }
                    Toast.makeText(appCtx, "Imported $kindLabel LUT: $label", Toast.LENGTH_SHORT).show()
                }.onFailure { err ->
                    runCatching { tmpFile.delete() }
                    Toast.makeText(
                        appCtx,
                        "Invalid .cube LUT: ${err.message?.take(64) ?: err.javaClass.simpleName}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    fun resetLumoLuts() {
        val lutDir = File(app.filesDir, "luts")
        runCatching { File(lutDir, "subject_custom.cube").delete() }
        runCatching { File(lutDir, "background_custom.cube").delete() }
        settingsRepo.update { s ->
            s.copy(
                lumoSubjectLutPath = null,
                lumoSubjectLutName = CubeLutEngine.DEFAULT_SUBJECT_LABEL,
                lumoBackgroundLutPath = null,
                lumoBackgroundLutName = CubeLutEngine.DEFAULT_BACKGROUND_LABEL,
                lumoLutIntensity = 1.0f
            )
        }
        Toast.makeText(app, "Restored built-in LUMO Dual .cube LUTs", Toast.LENGTH_SHORT).show()
    }

    fun clearError() {
        cameraEngine.clearError()
    }

    fun clearCaptureToast() {
        _lastCaptureToast.value = null
    }

    fun capturePhoto() {
        if (_isCapturing.value) return
        val shutterElapsedMs = android.os.SystemClock.elapsedRealtime()
        val s = settings.value
        val mode = _captureMode.value
        val format = _formatMode.value
        val isPortrait = mode == CaptureMode.PORTRAIT_3X
        val activePreset = _focalPreset.value
        val apertureVal = _virtualAperture.value
        val targetRes = s.outputResolution

        val useSpectraPortrait = isPortrait && !s.proRawBurstMode
        val usingRaw = !useSpectraPortrait && cameraEngine.isUsingRawPrimary()
        // Flat .dng saving is strictly OFF by default (only enabled when user toggles Save Flat DNG + Pro RAW Burst).
        val saveFlatDng = s.saveFlatDng && !useSpectraPortrait
        val wantNeutral = true

        // Default Spectra ISP Portrait = single ~0.4s shot. Pro RAW Burst = 6-frame HDR+ Bayer burst.
        val useHdrBurst = usingRaw && (isPortrait || s.multiFrameDetailMerge || targetRes != com.velaraw.camera.data.OutputResolution.NATIVE_16MP)
        val hdrShortFrames = if (useHdrBurst) 1 else 0
        val burstCount = when {
            useSpectraPortrait -> 1
            useHdrBurst -> 6
            usingRaw -> 1
            isPortrait -> 1
            s.multiFrameDetailMerge -> 4
            else -> 1
        }

        _isCapturing.value = true
        _shutterFlashTick.value = System.currentTimeMillis()

        viewModelScope.launch {
            try {
                val (jobId, spoolDir) = jobManager.allocateSpoolDir()
                val baseName = mediaRepo.createTimestampBaseName(
                    prefix = if (isPortrait) "VELA_PORTRAIT" else "VELA"
                )
                val output = cameraEngine.captureStill(
                    wantRaw = saveFlatDng,
                    wantNeutral = wantNeutral,
                    burstCount = burstCount,
                    hdrShortFrameCount = hdrShortFrames,
                    spoolDir = if (usingRaw) spoolDir else null,
                    dngWriter = if (saveFlatDng && usingRaw) {
                        { rawImage, chars, result, rotDeg ->
                            mediaRepo.saveDngWithResult(baseName) { out ->
                                RawCaptureProcessor.writeDngFromImage(
                                    characteristics = chars,
                                    captureResult = result,
                                    rawImage = rawImage,
                                    orientationDegrees = rotDeg,
                                    outputStream = out
                                )
                            }
                        }
                    } else null
                )
                if (output == null) {
                    withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }
                    _lastCaptureToast.value = "Capture timed out — try again"
                    return@launch
                }

                // 1. DEFAULT 2-3s SPECTRA HARDWARE ISP PORTRAIT PATH!
                if (useSpectraPortrait && output.jpegFrames.isNotEmpty()) {
                    withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }
                    val mappedTap = lastTapFocusNorm?.let { (tx, ty) ->
                        FocusCoordinateMapper.previewTapToEdgeSamUpright(
                            tapNormX = tx,
                            tapNormY = ty,
                            previewZoom = lastTapFocusPreviewZoom,
                            targetCropMultiplier = activePreset.multiplier,
                            surfaceRotation = output.surfaceRotation
                        )
                    }
                    val srcMp = output.jpegSize?.let {
                        String.format(java.util.Locale.US, "Spectra ISP %.0fMP (%dx%d)", (it.width.toLong() * it.height.toLong()) / 1_000_000.0, it.width, it.height)
                    } ?: "Spectra ISP 16MP"
                    jobManager.enqueueSpectraPortraitJob(
                        baseName = baseName,
                        jpegBytes = output.jpegFrames.first(),
                        depthQualityMode = s.depthQualityMode,
                        formatMode = format,
                        saveFlatDng = s.saveFlatDng,
                        subjectLutPath = s.lumoSubjectLutPath,
                        subjectLutName = s.lumoSubjectLutName,
                        backgroundLutPath = s.lumoBackgroundLutPath,
                        backgroundLutName = s.lumoBackgroundLutName,
                        lutIntensity = s.lumoLutIntensity,
                        iso = output.appliedIso,
                        exposureTimeNs = output.appliedExposureNs,
                        aperture = apertureVal,
                        focalPreset = activePreset,
                        alreadyAppliedZoom = output.appliedZoomRatio,
                        captureRotationDegrees = output.captureRotationDegrees,
                        deviceOrientationDegrees = output.deviceOrientationDegrees,
                        surfaceRotation = output.surfaceRotation,
                        orientationSourceLabel = output.orientationSourceLabel,
                        orientationFlatFallback = output.orientationFlatFallback,
                        tapFocusNorm = mappedTap,
                        edgeRefinementStrength = s.edgeRefinementStrength,
                        saveDepthMap = s.saveDepthMap,
                        companionFormat = s.companionFormat,
                        captureWallMs = output.captureWallMs,
                        shutterElapsedMs = shutterElapsedMs,
                        jpegSourceSizeLabel = srcMp,
                        portraitSessionLimit = s.portraitSessionLimit,
                        isNative64MpPortrait = output.isPortraitNative64Mp,
                        ultraResPathLabel = output.ultraResPathLabel,
                        activePackageId = output.activePackageId.ifBlank { app.packageName }
                    )
                    _lastCaptureToast.value = "Processing ${activePreset.label} portrait..."
                    return@launch
                }

                var dngSaved = saveFlatDng && output.dngSaved && output.dngUri != null
                var savedDngUri: Uri? = output.dngUri.takeIf { dngSaved }
                var dngSaveError: String? = if (saveFlatDng) output.dngSaveError else null
                var rawSaveMs = output.rawSaveMs

                // Fallback DNG save ONLY when user enabled Save Flat DNG and live Image dngWriter did not run.
                if (saveFlatDng && !dngSaved && output.rawFrames.isNotEmpty() && output.captureResult != null && output.rawSize != null) {
                    val tRaw0 = System.nanoTime()
                    val mergedRaw = withContext(Dispatchers.Default) {
                        if (output.rawFrames.size > 1) {
                            MultiFrameBurstMerger.mergeRawBurst(output.rawFrames, output.whiteLevel)
                        } else {
                            output.rawFrames.first().buffer.duplicate().apply { rewind() }
                        }
                    }
                    if (mergedRaw != null) {
                        val dngRes = mediaRepo.saveDngWithResult(baseName) { out ->
                            RawCaptureProcessor.writeDngFromMergedBuffer(
                                characteristics = output.characteristics,
                                captureResult = output.captureResult,
                                mergedBuffer = mergedRaw,
                                size = output.rawSize,
                                orientationDegrees = output.captureRotationDegrees,
                                outputStream = out
                            )
                        }
                        dngSaved = dngRes.uri != null && dngRes.fileSizeBytes > 0L
                        savedDngUri = dngRes.uri.takeIf { dngSaved }
                        dngSaveError = if (dngSaved) null else (dngRes.error ?: "DNG verification failed (0 bytes)")
                    }
                    rawSaveMs = ((System.nanoTime() - tRaw0) / 1_000_000L).coerceAtLeast(1L)
                }

                // 2. Pro RAW Burst (Slow) Sabre-style HDR+ Bayer MFSR path!
                if (output.rawFrameFiles.isNotEmpty() && output.rawMetadata != null) {
                    val mappedTap = lastTapFocusNorm?.let { (tx, ty) ->
                        FocusCoordinateMapper.previewTapToEdgeSamUpright(
                            tapNormX = tx,
                            tapNormY = ty,
                            previewZoom = lastTapFocusPreviewZoom,
                            targetCropMultiplier = activePreset.multiplier,
                            surfaceRotation = output.surfaceRotation
                        )
                    }
                    val isBacklit = output.sceneStats.skyP90 > 0.80f && output.sceneStats.subjectMidtoneP50 < 0.38f
                    jobManager.enqueueRawMfsrJob(
                        jobId = jobId,
                        baseName = baseName,
                        spoolDir = spoolDir,
                        rawMetadata = output.rawMetadata,
                        isPortrait = isPortrait,
                        outputResolution = targetRes,
                        depthQualityMode = s.depthQualityMode,
                        formatMode = format,
                        saveFlatDng = saveFlatDng,
                        isBacklitScene = isBacklit,
                        subjectLutPath = s.lumoSubjectLutPath,
                        subjectLutName = s.lumoSubjectLutName,
                        backgroundLutPath = s.lumoBackgroundLutPath,
                        backgroundLutName = s.lumoBackgroundLutName,
                        lutIntensity = s.lumoLutIntensity,
                        dngUri = savedDngUri,
                        dngSaved = dngSaved,
                        dngSaveError = dngSaveError,
                        iso = output.appliedIso,
                        exposureTimeNs = output.appliedExposureNs,
                        aperture = apertureVal,
                        focalPreset = activePreset,
                        captureRotationDegrees = output.captureRotationDegrees,
                        deviceOrientationDegrees = output.deviceOrientationDegrees,
                        surfaceRotation = output.surfaceRotation,
                        orientationSourceLabel = output.orientationSourceLabel,
                        orientationFlatFallback = output.orientationFlatFallback,
                        tapFocusNorm = mappedTap,
                        edgeRefinementStrength = s.edgeRefinementStrength,
                        saveDepthMap = s.saveDepthMap,
                        companionFormat = s.companionFormat,
                        captureWallMs = output.captureWallMs,
                        rawSaveMs = rawSaveMs,
                        shutterElapsedMs = shutterElapsedMs
                    )
                    val modeTag = if (isPortrait) "RAW + LUMO ${targetRes.shortLabel}" else targetRes.shortLabel
                    _lastCaptureToast.value = if (saveFlatDng && !dngSaved) {
                        "DNG FAILED (${dngSaveError ?: "unknown"}) · Merging ${output.rawFrameFiles.size}× RAW..."
                    } else if (saveFlatDng) {
                        "DNG saved · Merging ${output.rawFrameFiles.size}× RAW → $modeTag..."
                    } else {
                        "HDR+ ${output.rawFrameFiles.size}× RAW captured · Rendering $modeTag..."
                    }
                    return@launch
                }

                // Clean up unused spool directory if JPEG fallback path runs.
                withContext(Dispatchers.IO) { spoolDir.deleteRecursively() }

                // 3. Portrait JPEG fallback (strictly only when HAL rejects RAW_SENSOR).
                if (isPortrait && output.jpegFrames.isNotEmpty()) {
                    val mappedTap = lastTapFocusNorm?.let { (tx, ty) ->
                        FocusCoordinateMapper.previewTapToEdgeSamUpright(
                            tapNormX = tx,
                            tapNormY = ty,
                            previewZoom = lastTapFocusPreviewZoom,
                            targetCropMultiplier = activePreset.multiplier,
                            surfaceRotation = output.surfaceRotation
                        )
                    }
                    jobManager.enqueuePortraitJob(
                        baseName = baseName,
                        jpegFrames = output.jpegFrames,
                        dngUri = savedDngUri,
                        dngSaved = dngSaved,
                        dngSaveError = dngSaveError,
                        saveFlatDng = saveFlatDng,
                        formatMode = format,
                        iso = output.appliedIso,
                        exposureTimeNs = output.appliedExposureNs,
                        aperture = apertureVal,
                        focalPreset = activePreset,
                        alreadyAppliedZoom = output.appliedZoomRatio,
                        captureRotationDegrees = output.captureRotationDegrees,
                        deviceOrientationDegrees = output.deviceOrientationDegrees,
                        orientationSourceLabel = output.orientationSourceLabel,
                        orientationFlatFallback = output.orientationFlatFallback,
                        tapFocusNorm = mappedTap,
                        edgeRefinementStrength = s.edgeRefinementStrength,
                        saveDepthMap = s.saveDepthMap,
                        companionFormat = s.companionFormat,
                        captureWallMs = output.captureWallMs,
                        rawSaveMs = rawSaveMs
                    )
                    _lastCaptureToast.value = "JPEG fallback · Rendering portrait..."
                    return@launch
                }

                // 4. Normal Photo JPEG fallback (strictly only when HAL rejects RAW_SENSOR).
                var savedPreviewUri: Uri? = null
                var finalW = output.rawSize?.width ?: 0
                var finalH = output.rawSize?.height ?: 0
                if (output.jpegFrames.isNotEmpty()) {
                    val decodedBitmaps = withContext(Dispatchers.Default) {
                        val maxDecodeEdge = if (output.usedMaxRes) 8192 else 4624
                        output.jpegFrames.mapNotNull { bytes ->
                            val upright = RawCaptureProcessor.decodeJpegUpright(
                                bytes = bytes,
                                expectedRotationDegrees = output.captureRotationDegrees,
                                maxLongEdge = maxDecodeEdge
                            )
                            upright?.let {
                                RawCaptureProcessor.centerCropForFocal(it, activePreset, output.appliedZoomRatio)
                            }
                        }
                    }

                    if (decodedBitmaps.isNotEmpty()) {
                        val mergedNeutral = withContext(Dispatchers.Default) {
                            if (decodedBitmaps.size > 1 && decodedBitmaps.first().width <= 2600) {
                                MultiFrameBurstMerger.mergeBitmaps(decodedBitmaps)
                            } else {
                                decodedBitmaps.first()
                            }
                        }

                        finalW = mergedNeutral.width
                        finalH = mergedNeutral.height
                        savedPreviewUri = mediaRepo.saveNeutralBitmap(
                            baseName = baseName,
                            bitmap = mergedNeutral,
                            format = s.companionFormat,
                            iso = output.appliedIso,
                            exposureTimeNs = output.appliedExposureNs,
                            aperture = 1.7f,
                            focalEquivMm = activePreset.equivMm,
                            orientationDegrees = 0
                        )
                        extractAtmosphere(mergedNeutral)

                        decodedBitmaps.forEach { if (it !== mergedNeutral && !it.isRecycled) it.recycle() }
                        if (!mergedNeutral.isRecycled) mergedNeutral.recycle()
                    }
                }

                val summary = buildString {
                    if (savedDngUri != null && savedPreviewUri != null) append("DNG + Neutral saved")
                    else if (savedDngUri != null) append("DNG saved")
                    else if (savedPreviewUri != null) append("Neutral saved (JPEG fallback)")
                    else append(dngSaveError ?: "Capture failed")
                }
                _lastCaptureToast.value = summary

                if (savedPreviewUri != null || savedDngUri != null) {
                    val isNative64 = finalW.toLong() * finalH.toLong() >= 48_000_000L
                    _lastPhoto.value = CapturedPhoto(
                        id = System.currentTimeMillis(),
                        displayName = baseName,
                        previewUri = savedPreviewUri ?: savedDngUri!!,
                        dngUri = savedDngUri,
                        mimeType = if (savedPreviewUri != null) s.companionFormat.mimeType else "image/x-adobe-dng",
                        width = finalW,
                        height = finalH,
                        dateTakenMs = System.currentTimeMillis(),
                        iso = output.appliedIso,
                        exposureTimeNs = output.appliedExposureNs,
                        apertureLabel = "f/1.7",
                        focalEquivMm = activePreset.equivMm,
                        isPortrait = false,
                        isMaxRes = output.usedMaxRes || isNative64,
                        jobState = CaptureJobState.COMPLETED,
                        resolutionClass = if (isNative64) ResolutionClass.NATIVE_64MP else ResolutionClass.NATIVE_16MP_BINNED
                    )
                }
            } finally {
                _isCapturing.value = false
            }
        }
    }

    fun deletePhoto(photo: CapturedPhoto) {
        viewModelScope.launch {
            mediaRepo.deletePhotoSet(photo)
            refreshLatestPhoto()
            if (_currentScreen.value == AppScreen.GALLERY) {
                _currentScreen.value = AppScreen.CAMERA
            }
        }
    }

    fun openInLightroom(context: Context, photo: CapturedPhoto, selectedUri: Uri? = null) {
        val targetUri = selectedUri ?: photo.rawPortraitUri ?: photo.dngUri ?: photo.lumoUri ?: photo.previewUri
        val targetMime = if (targetUri == photo.dngUri) "image/x-adobe-dng" else photo.mimeType

        val lrIntent = Intent(Intent.ACTION_EDIT).apply {
            setDataAndType(targetUri, targetMime)
            setPackage("com.adobe.lrmobile")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val launched = runCatching { context.startActivity(lrIntent) }.isSuccess
        if (!launched) {
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = targetMime
                putExtra(Intent.EXTRA_STREAM, targetUri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val chooser = Intent.createChooser(sendIntent, "Open in Lightroom / Editor")
            runCatching { context.startActivity(chooser) }.onFailure {
                Toast.makeText(context, "No editor app found", Toast.LENGTH_SHORT).show()
            }
        }
    }

    fun openInGallery(context: Context, photo: CapturedPhoto, selectedUri: Uri? = null) {
        val targetUri = selectedUri ?: photo.previewUri
        val viewIntent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(targetUri, photo.mimeType)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(viewIntent, "Open in Lumen Gallery")
        runCatching { context.startActivity(chooser) }.onFailure {
            Toast.makeText(context, "No gallery app found", Toast.LENGTH_SHORT).show()
        }
    }

    fun openPortraitEditor(sessionId: String? = null) {
        _activeEditSessionId.value = sessionId
        refreshPortraitSessions()
        _currentScreen.value = AppScreen.PORTRAIT_EDITOR
    }

    fun openPortraitEditorForPhoto(photo: CapturedPhoto) {
        viewModelScope.launch {
            val directId = photo.editSessionId
            val resolvedId = when {
                !directId.isNullOrBlank() && PortraitSessionStore.baseImageFile(app, directId).exists() -> directId
                else -> {
                    val uriMatch = (photo.lumoUri ?: photo.rawPortraitUri ?: photo.previewUri).toString()
                    PortraitSessionStore.findSessionIdByLatestUri(app, uriMatch)
                }
            }
            if (resolvedId != null) {
                openPortraitEditor(resolvedId)
            } else {
                // Smooth fallback: run ~1s parallel AI import preserving displayName for RAW/LUMO detection!
                importGalleryPhotoToEditor(
                    app,
                    photo.rawPortraitUri ?: photo.unblurredUri ?: photo.previewUri,
                    displayNameHint = photo.displayName
                )
            }
        }
    }

    fun refreshPortraitSessions() {
        viewModelScope.launch {
            _editSessions.value = PortraitSessionStore.listSessions(app)
            _portraitEditStorageBytes.value = PortraitSessionStore.getTotalStorageBytes(app)
        }
    }

    fun importGalleryPhotoToEditor(context: Context, uri: Uri, displayNameHint: String? = null) {
        if (_isImportingPortrait.value) return
        _isImportingPortrait.value = true
        _currentScreen.value = AppScreen.PORTRAIT_EDITOR
        viewModelScope.launch {
            try {
                val s = settings.value
                val newSessionId = PortraitSessionImporter.importFromUri(
                    context = context.applicationContext,
                    uri = uri,
                    depthEngine = depthEngine,
                    defaultAperture = s.defaultAperture,
                    edgeRefinementStrength = s.edgeRefinementStrength,
                    depthQualityMode = s.depthQualityMode,
                    lutIntensity = s.lumoLutIntensity,
                    maxSessionsCap = s.portraitSessionLimit,
                    displayNameHint = displayNameHint
                )
                refreshPortraitSessions()
                if (newSessionId != null) {
                    _activeEditSessionId.value = newSessionId
                } else {
                    Toast.makeText(context, "Unable to import photo for portrait editing", Toast.LENGTH_SHORT).show()
                }
            } catch (t: Throwable) {
                Toast.makeText(context, "Import failed: ${t.message?.take(48) ?: t.javaClass.simpleName}", Toast.LENGTH_SHORT).show()
            } finally {
                _isImportingPortrait.value = false
            }
        }
    }

    fun clearPortraitEditData() {
        viewModelScope.launch {
            val freed = PortraitSessionStore.clearAllSessions(app)
            _editSessions.value = emptyList()
            _activeEditSessionId.value = null
            _portraitEditStorageBytes.value = 0L
            val mb = String.format(java.util.Locale.US, "%.1f MB", freed / (1024.0 * 1024.0))
            Toast.makeText(app, "Cleared portrait edit cache ($mb freed)", Toast.LENGTH_SHORT).show()
        }
    }

    fun loadDualLutsCached() = jobManager.loadDualLutsCached(
        settings.value.lumoSubjectLutPath,
        settings.value.lumoBackgroundLutPath
    )

    fun notifyEditedPhotoSaved() {
        refreshLatestPhoto()
        refreshPortraitSessions()
    }

    private fun refreshLatestPhoto() {
        viewModelScope.launch {
            val latest = mediaRepo.loadLatestPhoto()
            _lastPhoto.value = latest
            if (latest != null) {
                val bmp = mediaRepo.loadSampledBitmap(latest.previewUri, maxEdge = 256)
                if (bmp != null) {
                    extractAtmosphere(bmp)
                }
            }
        }
    }

    private fun extractAtmosphere(source: Bitmap) {
        viewModelScope.launch(Dispatchers.Default) {
            runCatching {
                val small = Bitmap.createScaledBitmap(source, 96, 96, true)
                val palette = Palette.from(small).maximumColorCount(8).generate()
                val primary = palette.getDominantColor(0xFF1E2430.toInt())
                val secondary = palette.getMutedColor(0xFF3A4458.toInt())
                val accent = palette.getVibrantColor(palette.getLightMutedColor(0xFF7B9CC4.toInt()))
                val lightWash = blendColor(0xFFF2F4F7.toInt(), accent, 0.12f)
                val darkWash = blendColor(0xFF0E1117.toInt(), primary, 0.24f)

                _atmospherePalette.value = AtmosphericPalette(
                    primaryArgb = primary,
                    secondaryArgb = secondary,
                    accentArgb = accent,
                    lightWashArgb = lightWash,
                    darkWashArgb = darkWash
                )
                _atmosphereBitmap.value = small
            }
        }
    }

    private fun blendColor(baseArgb: Int, tintArgb: Int, factor: Float): Int {
        val inv = 1f - factor
        val r = (((baseArgb shr 16) and 0xFF) * inv + ((tintArgb shr 16) and 0xFF) * factor).toInt().coerceIn(0, 255)
        val g = (((baseArgb shr 8) and 0xFF) * inv + ((tintArgb shr 8) and 0xFF) * factor).toInt().coerceIn(0, 255)
        val b = ((baseArgb and 0xFF) * inv + (tintArgb and 0xFF) * factor).toInt().coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun pushCameraConfig(s: VelaSettings) {
        cameraEngine.updateConfiguration(
            formatMode = _formatMode.value,
            focalPreset = _focalPreset.value,
            flashMode = _flashMode.value,
            shutterFloor = s.shutterFloor,
            manual = _manualState.value,
            prioritize64Mp = s.prioritize64Mp,
            showHistogram = s.showHistogram,
            showZebra = s.showHighlightZebra,
            showFocusPeaking = s.showFocusPeaking,
            captureMode = _captureMode.value,
            outputResolution = s.outputResolution,
            proRawBurstMode = s.proRawBurstMode
        )
    }

    override fun onCleared() {
        super.onCleared()
        cameraEngine.release()
    }
}

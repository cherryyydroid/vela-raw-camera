package com.velaraw.camera.ui.state

import android.app.Application
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.net.Uri
import android.widget.Toast
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.palette.graphics.Palette
import com.velaraw.camera.VelaRawApp
import com.velaraw.camera.camera.MultiFrameBurstMerger
import com.velaraw.camera.camera.RawCaptureProcessor
import com.velaraw.camera.camera.VelaCameraEngine
import com.velaraw.camera.data.AspectRatioMode
import com.velaraw.camera.data.AtmosphericPalette
import com.velaraw.camera.data.CaptureMode
import com.velaraw.camera.data.CapturedPhoto
import com.velaraw.camera.data.ClearChemConfig
import com.velaraw.camera.data.FlashMode
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.FormatMode
import com.velaraw.camera.data.LiveTelemetry
import com.velaraw.camera.data.ManualControlsState
import com.velaraw.camera.data.SensorDiagnostics
import com.velaraw.camera.data.VelaSettings
import com.velaraw.camera.portrait.BokehRenderer
import com.velaraw.camera.portrait.PortraitDepthEngine
import com.velaraw.camera.portrait.PortraitSuperResEngine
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
    SETTINGS
}

class VelaViewModel(application: Application) : AndroidViewModel(application) {

    private val app = application as VelaRawApp
    private val settingsRepo = app.settingsRepository
    private val mediaRepo = app.mediaStoreRepository
    val cameraEngine = VelaCameraEngine(application)
    private val depthEngine = PortraitDepthEngine(application)
    private var lastTapFocusNorm: Pair<Float, Float>? = null

    val settings: StateFlow<VelaSettings> = settingsRepo.settings
    val telemetry: StateFlow<LiveTelemetry> = cameraEngine.telemetry
    val overlayBitmap: StateFlow<Bitmap?> = cameraEngine.overlayBitmap
    val diagnostics: StateFlow<SensorDiagnostics> = cameraEngine.diagnostics
    val cameraError: StateFlow<String?> = cameraEngine.errorMessage

    private val _currentScreen = MutableStateFlow(AppScreen.CAMERA)
    val currentScreen: StateFlow<AppScreen> = _currentScreen.asStateFlow()

    private val _captureMode = MutableStateFlow(CaptureMode.PHOTO)
    val captureMode: StateFlow<CaptureMode> = _captureMode.asStateFlow()

    private val _formatMode = MutableStateFlow(FormatMode.RAW_PLUS_NEUTRAL)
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

    private val _depthEngineTelemetry = MutableStateFlow("Neural (Depth Anything V2 Small Q8) · Checking...")
    val depthEngineTelemetry: StateFlow<String> = _depthEngineTelemetry.asStateFlow()

    init {
        refreshLatestPhoto()
        viewModelScope.launch {
            depthEngine.modelStatus?.collect { status ->
                _depthEngineTelemetry.value = status.formatTelemetry()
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
    }

    fun selectCaptureMode(mode: CaptureMode) {
        _captureMode.value = mode
        when (mode) {
            CaptureMode.PHOTO -> {
                _isProDrawerOpen.value = false
            }
            CaptureMode.PORTRAIT_3X -> {
                _isProDrawerOpen.value = false
                // Default highlight on 3x (78mm) in Portrait mode
                _focalPreset.value = FocalPreset.PORTRAIT_3X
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
            FormatMode.RAW_DNG -> FormatMode.RAW_PLUS_NEUTRAL
            FormatMode.RAW_PLUS_NEUTRAL -> FormatMode.MAX_64MP
            FormatMode.MAX_64MP -> FormatMode.RAW_DNG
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

    fun clearError() {
        cameraEngine.clearError()
    }

    fun clearCaptureToast() {
        _lastCaptureToast.value = null
    }

    fun capturePhoto() {
        if (_isCapturing.value) return
        val s = settings.value
        val mode = _captureMode.value
        val format = _formatMode.value
        val isPortrait = mode == CaptureMode.PORTRAIT_3X
        val activePreset = _focalPreset.value
        val apertureVal = _virtualAperture.value

        val wantRaw = isPortrait || format == FormatMode.RAW_DNG || format == FormatMode.RAW_PLUS_NEUTRAL || s.dualSaveRawAndNeutral
        val wantNeutral = isPortrait || format == FormatMode.RAW_PLUS_NEUTRAL || format == FormatMode.MAX_64MP || s.dualSaveRawAndNeutral
        val burstCount = when {
            isPortrait && cameraEngine.isPortraitNative64MpAvailable() -> 1
            isPortrait -> 4 // Always capture 4-frame 16MP burst for crisp 2x SR -> 64MP 3x Portrait
            s.multiFrameDetailMerge -> 4
            else -> 1
        }

        _isCapturing.value = true
        _shutterFlashTick.value = System.currentTimeMillis()

        viewModelScope.launch {
            try {
                val output = cameraEngine.captureStill(
                    wantRaw = wantRaw,
                    wantNeutral = wantNeutral,
                    burstCount = burstCount
                )
                if (output == null) {
                    _lastCaptureToast.value = "Capture timed out — try again"
                    return@launch
                }

                val baseName = mediaRepo.createTimestampBaseName(
                    prefix = if (isPortrait) "VELA_PORTRAIT" else "VELA"
                )

                var savedDngUri: Uri? = null
                var savedPreviewUri: Uri? = null
                var savedUnblurredUri: Uri? = null
                var savedDepthUri: Uri? = null
                var finalW = output.rawSize?.width ?: 0
                var finalH = output.rawSize?.height ?: 0
                var portraitFramesMerged = 1
                var portraitUsedNative64 = false

                // 1. Save untouched, uncolored, unblurred linear Bayer .dng (orientation handling untouched)
                if (wantRaw && output.rawFrames.isNotEmpty() && output.captureResult != null && output.rawSize != null) {
                    val mergedRaw = withContext(Dispatchers.Default) {
                        if (output.rawFrames.size > 1) {
                            MultiFrameBurstMerger.mergeRawBurst(output.rawFrames, output.whiteLevel)
                        } else {
                            output.rawFrames.first().buffer.duplicate().apply { rewind() }
                        }
                    }
                    if (mergedRaw != null) {
                        savedDngUri = mediaRepo.saveDng(baseName) { out ->
                            RawCaptureProcessor.writeDngFromMergedBuffer(
                                characteristics = output.characteristics,
                                captureResult = output.captureResult,
                                mergedBuffer = mergedRaw,
                                size = output.rawSize,
                                orientationDegrees = output.sensorOrientation,
                                outputStream = out
                            )
                        }
                    }
                }

                // 2. Process 3x Portrait (64MP 3:4 / 4:3) OR normal companion neutral output
                if (isPortrait && wantNeutral && output.jpegFrames.isNotEmpty()) {
                    val srResult = PortraitSuperResEngine.buildSuperResRoi(
                        jpegFrames = output.jpegFrames,
                        sensorOrientation = output.sensorOrientation,
                        focalPreset = activePreset,
                        alreadyAppliedZoom = output.appliedZoomRatio
                    )
                    portraitFramesMerged = srResult.framesMerged
                    portraitUsedNative64 = srResult.usedNative64Mp

                    val srBitmap = srResult.srRoiBitmap
                    val atmosThumb = Bitmap.createScaledBitmap(srBitmap, 96, 96, true)
                    var bokehLayer: Bitmap? = null
                    var portrait64Bmp: Bitmap? = null

                    try {
                        // Compute hybrid Depth Anything V2 + RGB-guided ML Kit hair matte + CoC on ~1280px working buffer
                        val depthResult = depthEngine.computeDepthMap(
                            source = srBitmap,
                            edgeRefinementStrength = s.edgeRefinementStrength,
                            maxWorkEdge = 1280,
                            fStop = apertureVal,
                            tapFocusNorm = lastTapFocusNorm
                        )

                        if (s.saveDepthMap) {
                            val depthBmp = depthResult.toGrayscaleBitmap()
                            savedDepthUri = mediaRepo.saveDepthMapPng(baseName, depthBmp)
                            depthBmp.recycle()
                        }

                        // Clean neutral black-floor anchor (removes lifted milky haze with identical R/G/B scaling — zero color baking)
                        val blackFloor = BokehRenderer.estimateNeutralBlackFloor(srBitmap)

                        // Creamy, stipple-free linear-light bilateral optical disc bokeh layer (zero skin smoothing, zero color shift)
                        bokehLayer = BokehRenderer.renderBokehLayerFor64Mp(
                            source = srBitmap,
                            depth = depthResult,
                            fStop = apertureVal
                        )

                        // Single-buffer memory-safe 64MP (6936x9248 portrait / 9248x6936 landscape) tile compositor
                        val targetW = srResult.geometry.targetWidth
                        val targetH = srResult.geometry.targetHeight
                        try {
                            portrait64Bmp = BokehRenderer.composite64MpPortraitTiled(
                                sharpSource = srBitmap,
                                bokehLayer = bokehLayer,
                                depth = depthResult,
                                targetWidth = targetW,
                                targetHeight = targetH,
                                fStop = apertureVal,
                                neutralBlackFloor = blackFloor,
                                onFlat64MpReady = { flat64 ->
                                    savedUnblurredUri = mediaRepo.saveNeutralBitmap(
                                        baseName = "${baseName}_FLAT",
                                        bitmap = flat64,
                                        format = s.companionFormat,
                                        iso = output.appliedIso,
                                        exposureTimeNs = output.appliedExposureNs,
                                        aperture = 1.7f,
                                        focalEquivMm = activePreset.equivMm
                                    )
                                }
                            )
                            finalW = portrait64Bmp.width
                            finalH = portrait64Bmp.height

                            savedPreviewUri = mediaRepo.saveNeutralBitmap(
                                baseName = baseName,
                                bitmap = portrait64Bmp,
                                format = s.companionFormat,
                                iso = output.appliedIso,
                                exposureTimeNs = output.appliedExposureNs,
                                aperture = apertureVal,
                                focalEquivMm = activePreset.equivMm
                            )
                        } catch (_: OutOfMemoryError) {
                            // Emergency OOM safeguard on constrained devices: fall back to crisp SR ROI bitmap.
                            portrait64Bmp?.let { if (!it.isRecycled) it.recycle() }
                            portrait64Bmp = null
                            System.gc()
                            savedUnblurredUri = mediaRepo.saveNeutralBitmap(
                                baseName = "${baseName}_FLAT",
                                bitmap = srBitmap,
                                format = s.companionFormat,
                                iso = output.appliedIso,
                                exposureTimeNs = output.appliedExposureNs,
                                aperture = 1.7f,
                                focalEquivMm = activePreset.equivMm
                            )
                            val fallbackBokeh = BokehRenderer.renderProgressiveBokeh(
                                source = srBitmap,
                                depth = depthResult,
                                fStop = apertureVal
                            )
                            finalW = fallbackBokeh.width
                            finalH = fallbackBokeh.height
                            savedPreviewUri = mediaRepo.saveNeutralBitmap(
                                baseName = baseName,
                                bitmap = fallbackBokeh,
                                format = s.companionFormat,
                                iso = output.appliedIso,
                                exposureTimeNs = output.appliedExposureNs,
                                aperture = apertureVal,
                                focalEquivMm = activePreset.equivMm
                            )
                            if (fallbackBokeh !== srBitmap && !fallbackBokeh.isRecycled) fallbackBokeh.recycle()
                        }

                        extractAtmosphere(atmosThumb)
                    } finally {
                        if (portrait64Bmp != null && !portrait64Bmp.isRecycled) portrait64Bmp.recycle()
                        if (bokehLayer != null && !bokehLayer.isRecycled) bokehLayer.recycle()
                        if (!srBitmap.isRecycled) srBitmap.recycle()
                    }
                } else if (wantNeutral && output.jpegFrames.isNotEmpty()) {
                    // Normal 1x Photo / Pro neutral companion pipeline — untouched
                    val decodedBitmaps = withContext(Dispatchers.Default) {
                        val maxDecodeEdge = if (output.usedMaxRes) 8192 else 4096
                        output.jpegFrames.mapNotNull { bytes ->
                            val bmp = RawCaptureProcessor.decodeJpegToNeutralBitmap(
                                bytes = bytes,
                                rotationDegrees = 0, // EXIF/JPEG orientation already applied by HAL
                                maxLongEdge = maxDecodeEdge
                            )
                            bmp?.let {
                                // Ensure portrait orientation matches sensor if HAL didn't rotate pixels
                                val rotated = if (it.width > it.height && output.sensorOrientation == 90) {
                                    RawCaptureProcessor.rotateBitmap(it, 90)
                                } else {
                                    it
                                }
                                RawCaptureProcessor.centerCropForFocal(rotated, activePreset, output.appliedZoomRatio)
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
                            focalEquivMm = activePreset.equivMm
                        )
                        extractAtmosphere(mergedNeutral)

                        decodedBitmaps.forEach { if (it !== mergedNeutral && !it.isRecycled) it.recycle() }
                        if (!mergedNeutral.isRecycled) mergedNeutral.recycle()
                    }
                }

                val summary = buildString {
                    if (isPortrait) {
                        val mp = (finalW.toLong() * finalH.toLong()) / 1_000_000L
                        append("3x Portrait ${mp}MP ")
                        if (portraitUsedNative64) append("(Native) ")
                        else if (portraitFramesMerged > 1) append("(${portraitFramesMerged}× SR) ")
                    }
                    if (savedDngUri != null && savedPreviewUri != null) append("DNG + Neutral saved")
                    else if (savedDngUri != null) append("DNG saved")
                    else if (savedPreviewUri != null) append("Neutral saved")
                    else append("Capture failed")
                    if (!isPortrait && output.rawFrames.size > 1) append(" · 4x merged")
                }
                _lastCaptureToast.value = summary

                if (savedPreviewUri != null || savedDngUri != null) {
                    _lastPhoto.value = CapturedPhoto(
                        id = System.currentTimeMillis(),
                        displayName = baseName,
                        previewUri = savedPreviewUri ?: savedDngUri!!,
                        dngUri = savedDngUri,
                        unblurredUri = savedUnblurredUri,
                        depthUri = savedDepthUri,
                        mimeType = if (savedPreviewUri != null) s.companionFormat.mimeType else "image/x-adobe-dng",
                        width = finalW,
                        height = finalH,
                        dateTakenMs = System.currentTimeMillis(),
                        iso = output.appliedIso,
                        exposureTimeNs = output.appliedExposureNs,
                        apertureLabel = if (isPortrait) String.format("f/%.1f", apertureVal) else "f/1.7",
                        focalEquivMm = activePreset.equivMm,
                        isPortrait = isPortrait,
                        isMaxRes = output.usedMaxRes || (finalW.toLong() * finalH.toLong() >= 48_000_000L)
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

    fun openInLightroom(context: Context, photo: CapturedPhoto) {
        val targetUri = photo.dngUri ?: photo.previewUri
        val targetMime = if (photo.dngUri != null) "image/x-adobe-dng" else photo.mimeType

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
                Toast.makeText(context, "No DNG editor app found", Toast.LENGTH_SHORT).show()
            }
        }
    }

    fun openInGallery(context: Context, photo: CapturedPhoto) {
        val viewIntent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(photo.previewUri, photo.mimeType)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(viewIntent, "Open in Lumen Gallery")
        runCatching { context.startActivity(chooser) }.onFailure {
            Toast.makeText(context, "No gallery app found", Toast.LENGTH_SHORT).show()
        }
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
            captureMode = _captureMode.value
        )
    }

    override fun onCleared() {
        super.onCleared()
        cameraEngine.release()
        depthEngine.close()
    }
}

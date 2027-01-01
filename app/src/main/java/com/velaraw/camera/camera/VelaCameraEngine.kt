package com.velaraw.camera.camera

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import android.view.Surface
import com.velaraw.camera.data.CaptureMode
import com.velaraw.camera.data.FlashMode
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.FormatMode
import com.velaraw.camera.data.LiveTelemetry
import com.velaraw.camera.data.ManualControlsState
import com.velaraw.camera.data.MediaStoreRepository
import com.velaraw.camera.data.MeteringMode
import com.velaraw.camera.data.OutputResolution
import com.velaraw.camera.data.SceneLuminanceStats
import com.velaraw.camera.data.SensorDiagnostics
import com.velaraw.camera.data.ShutterFloor
import java.io.File
import java.io.FileOutputStream
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs

/**
 * Direct Camera2 photography engine — zero CameraX wrappers, zero video recording paths.
 *
 * Manages:
 * - Full-sensor preview stream + lightweight YUV analysis stream (histogram, zebra, peaking, sky/face AE)
 * - Direct full-native 16.0MP (4624×3468) RAW_SENSOR HDR+ burst capture (up to 12 frames streamed to disk:
 *   normal subject-metered frames + short -1.5 EV highlight-protection frames)
 *   for Sabre-style Bayer MFSR (16MP/24MP/32MP); largest 4:3 JPEG fallback only if RAW fails
 * - Face-weighted backlit exposure engine & atomic capture-time gravity orientation lock via [CameraOrientation]
 */
class VelaCameraEngine(private val context: Context) {

    data class StillCaptureOutput(
        val rawFrames: List<MultiFrameBurstMerger.RawBurstFrame>,
        val rawSize: Size?,
        val jpegFrames: List<ByteArray>,
        val captureResult: TotalCaptureResult?,
        val characteristics: CameraCharacteristics,
        val sensorOrientation: Int,
        val appliedIso: Int,
        val appliedExposureNs: Long,
        val appliedZoomRatio: Float,
        val focalPreset: FocalPreset,
        val usedMaxRes: Boolean,
        val whiteLevel: Int,
        val jpegSize: Size? = null,
        val isPortraitNative64Mp: Boolean = false,
        val deviceOrientationDegrees: Int = 0,
        val captureRotationDegrees: Int = sensorOrientation,
        val orientationSourceLabel: String = "TYPE_GRAVITY",
        val orientationFlatFallback: Boolean = false,
        val sceneStats: SceneLuminanceStats = SceneLuminanceStats(),
        val captureWallMs: Long = 0L,
        val previewZoomRatio: Float = 1.0f,
        val rawFrameFiles: List<File> = emptyList(),
        val rawRowStrideBytes: Int = 0,
        val rawPixelStrideBytes: Int = 2,
        val rawMetadata: BayerSuperResEngine.RawMetadata? = null,
        val surfaceRotation: Int = Surface.ROTATION_0,
        val lensFacing: Int = CameraCharacteristics.LENS_FACING_BACK,
        val dngSaved: Boolean = false,
        val dngUri: Uri? = null,
        val dngSaveError: String? = null,
        val rawSaveMs: Long = 0L,
        val ultraResPathLabel: String = "16MP Fallback",
        val activePackageId: String = ""
    )

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val engineScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val gravityTracker = GravityOrientationTracker(context.applicationContext)

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private val sessionExecutor = Executors.newSingleThreadExecutor()

    private var profile: CameraProfile? = CameraCapabilities.discoverPrimaryBackCamera(context)
    private var ultraProbe: UltraHighResCameraProbe.ProbeResult? =
        profile?.let { UltraHighResCameraProbe.probe(context, it.cameraId) }
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewSurfaceTexture: SurfaceTexture? = null
    private var previewSurface: Surface? = null

    private var analysisReader: ImageReader? = null
    private var rawReader: ImageReader? = null
    private var jpegReader: ImageReader? = null

    private var activeRawSize: Size? = null
    private var activeJpegSize: Size? = null
    private var sessionUsesMaxRes: Boolean = false
    private var sessionUsesPortraitStream: Boolean = false
    private var sessionUsingRawPrimary: Boolean = false
    private var activePortraitPhysicalId: String? = null

    private var currentCaptureMode: CaptureMode = CaptureMode.PHOTO
    private var currentFormatMode: FormatMode = FormatMode.RAW_PLUS_LUMO
    private var currentFocalPreset: FocalPreset = FocalPreset.WIDE_1X
    private var currentFlashMode: FlashMode = FlashMode.OFF
    private var currentShutterFloor: ShutterFloor = ShutterFloor.FLOOR_1_20
    private var currentOutputResolution: OutputResolution = OutputResolution.SUPER_RES_24MP
    private var currentManual: ManualControlsState = ManualControlsState()
    private var prioritize64Mp: Boolean = true
    private var proRawBurstMode: Boolean = false
    private var showHistogram: Boolean = true
    private var showZebra: Boolean = false
    private var showFocusPeaking: Boolean = false

    private var lastMeteredIso: Int = 100
    private var lastMeteredExposureNs: Long = 1_000_000_000L / 60L
    private var lastAnalysisTimestampMs: Long = 0L
    private var highlightGuardEv: Float = 0f
    private var lastAppliedHighlightGuardSteps: Int = 0
    @Volatile private var latestSceneStats: SceneLuminanceStats = SceneLuminanceStats()
    @Volatile private var activeFaceMeteringRect: MeteringRectangle? = null

    private val isCapturing = AtomicBoolean(false)
    private val isOpening = AtomicBoolean(false)
    private val captureSessionId = AtomicLong(0L)

    // In-flight single/burst capture collectors
    private val rawFrameCollector = mutableListOf<MultiFrameBurstMerger.RawBurstFrame>()
    private val rawSpoolFileCollector = mutableListOf<File>()
    private val jpegFrameCollector = mutableListOf<ByteArray>()
    private val captureLock = Any()
    private var expectedRawFrames = 0
    private var expectedJpegFrames = 0
    private var rawAcquiredCount = 0
    private var failedRawCount = 0
    private var holdFirstRawForDng = false
    private var pendingDngImage: Image? = null
    private var pendingDngTimestamp: Long = 0L
    private var activeRawSpoolDir: File? = null
    private var lastRawRowStrideBytes: Int = 0
    private var lastRawPixelStrideBytes: Int = 2
    private var pendingRawDone: CompletableDeferred<Unit>? = null
    private var pendingJpegDone: CompletableDeferred<Unit>? = null
    private var pendingFirstResultDone: CompletableDeferred<TotalCaptureResult>? = null
    private val pendingCaptureResults = ConcurrentHashMap<Long, TotalCaptureResult>()
    private var latestCaptureResult: TotalCaptureResult? = null

    private val _telemetry = MutableStateFlow(LiveTelemetry())
    val telemetry: StateFlow<LiveTelemetry> = _telemetry.asStateFlow()

    private val _overlayBitmap = MutableStateFlow<Bitmap?>(null)
    val overlayBitmap: StateFlow<Bitmap?> = _overlayBitmap.asStateFlow()

    private val _diagnostics = MutableStateFlow(profile?.diagnostics ?: SensorDiagnostics())
    val diagnostics: StateFlow<SensorDiagnostics> = _diagnostics.asStateFlow()

    private val _errorMessage = MutableStateFlow<String?>(null)
    val errorMessage: StateFlow<String?> = _errorMessage.asStateFlow()

    fun getPreviewSize(): Size = profile?.previewSize ?: Size(1440, 1080)

    fun getSensorOrientation(): Int = profile?.sensorOrientation ?: 90

    fun startOrientationTracking() {
        gravityTracker.start()
    }

    fun stopOrientationTracking() {
        gravityTracker.stop()
    }

    fun getCurrentOrientationSnapshot(): GravityOrientationTracker.LockedCaptureOrientation {
        val p = profile
        return gravityTracker.lockForCapture(
            sensorOrientation = p?.sensorOrientation ?: 90,
            lensFacing = p?.lensFacing ?: CameraCharacteristics.LENS_FACING_BACK
        )
    }

    fun isUsingRawPrimary(): Boolean = sessionUsingRawPrimary && rawReader != null

    fun clearError() {
        _errorMessage.value = null
    }

    fun startThread() {
        if (cameraThread == null) {
            cameraThread = HandlerThread("VelaCamera2").also { it.start() }
            cameraHandler = Handler(cameraThread!!.looper)
        }
        if (profile == null) {
            profile = CameraCapabilities.discoverPrimaryBackCamera(context)
            ultraProbe = profile?.let { UltraHighResCameraProbe.probe(context, it.cameraId) }
            profile?.let { _diagnostics.value = it.diagnostics }
        }
    }

    @SuppressLint("MissingPermission")
    fun openCamera(surfaceTexture: SurfaceTexture) {
        startThread()
        previewSurfaceTexture = surfaceTexture
        val p = profile ?: run {
            _errorMessage.value = "No rear camera sensor detected."
            return
        }
        if (cameraDevice != null) {
            createCaptureSession()
            return
        }
        if (!isOpening.compareAndSet(false, true)) return

        try {
            cameraManager.openCamera(
                p.cameraId,
                object : CameraDevice.StateCallback() {
                    override fun onOpened(device: CameraDevice) {
                        isOpening.set(false)
                        cameraDevice = device
                        createCaptureSession()
                    }

                    override fun onDisconnected(device: CameraDevice) {
                        isOpening.set(false)
                        device.close()
                        cameraDevice = null
                    }

                    override fun onError(device: CameraDevice, error: Int) {
                        isOpening.set(false)
                        device.close()
                        cameraDevice = null
                        _errorMessage.value = "Camera2 hardware error ($error). Tap to retry."
                    }
                },
                cameraHandler
            )
        } catch (se: SecurityException) {
            isOpening.set(false)
            _errorMessage.value = "Camera permission is required."
        } catch (t: Throwable) {
            isOpening.set(false)
            _errorMessage.value = "Failed to open camera: ${t.message}"
        }
    }

    fun closeCamera() {
        captureSessionId.incrementAndGet()
        isOpening.set(false)
        runCatching { captureSession?.close() }
        captureSession = null
        runCatching { cameraDevice?.close() }
        cameraDevice = null
        releaseReaders()
        runCatching { previewSurface?.release() }
        previewSurface = null
    }

    fun release() {
        closeCamera()
        cameraThread?.quitSafely()
        cameraThread = null
        cameraHandler = null
        sessionExecutor.shutdownNow()
        engineScope.cancel()
    }

    fun isPortraitNative64MpAvailable(): Boolean = profile?.portraitNative64MpSize != null

    fun updateConfiguration(
        formatMode: FormatMode,
        focalPreset: FocalPreset,
        flashMode: FlashMode,
        shutterFloor: ShutterFloor,
        manual: ManualControlsState,
        prioritize64Mp: Boolean,
        showHistogram: Boolean,
        showZebra: Boolean,
        showFocusPeaking: Boolean,
        captureMode: CaptureMode = currentCaptureMode,
        outputResolution: OutputResolution = currentOutputResolution,
        proRawBurstMode: Boolean = this.proRawBurstMode
    ) {
        val wantMaxResBefore = shouldRequestMaxRes(currentFormatMode, this.prioritize64Mp)
        val wantMaxResAfter = shouldRequestMaxRes(formatMode, prioritize64Mp)
        val portraitBefore = currentCaptureMode == CaptureMode.PORTRAIT_3X
        val portraitAfter = captureMode == CaptureMode.PORTRAIT_3X
        val proBurstChanged = this.proRawBurstMode != proRawBurstMode

        currentCaptureMode = captureMode
        currentFormatMode = formatMode
        currentFocalPreset = focalPreset
        currentFlashMode = flashMode
        currentShutterFloor = shutterFloor
        currentOutputResolution = outputResolution
        currentManual = manual
        this.prioritize64Mp = prioritize64Mp
        this.proRawBurstMode = proRawBurstMode
        this.showHistogram = showHistogram
        this.showZebra = showZebra
        this.showFocusPeaking = showFocusPeaking

        if (!showZebra && !showFocusPeaking) {
            _overlayBitmap.value = null
        }

        if (!portraitAfter) {
            highlightGuardEv = 0f
            lastAppliedHighlightGuardSteps = 0
        }

        val sessionNeedsRebuild = wantMaxResBefore != wantMaxResAfter ||
            portraitBefore != portraitAfter ||
            (portraitAfter && proBurstChanged)
        if (sessionNeedsRebuild && cameraDevice != null && previewSurfaceTexture != null) {
            createCaptureSession()
        } else {
            updateRepeatingPreview()
        }
        publishStatusBadge()
    }

    fun triggerTapToFocus(normX: Float, normY: Float) {
        val session = captureSession ?: return
        val device = cameraDevice ?: return
        val p = profile ?: return
        val handler = cameraHandler ?: return
        val preview = previewSurface ?: return

        val activeZoom = currentFocalPreset.multiplier.coerceIn(1.0f, p.diagnostics.maxZoomRatio)
        val mappedRect = FocusCoordinateMapper.previewTapToSensorRect(
            normX = normX,
            normY = normY,
            activeArray = p.activeArrayDefault,
            sensorOrientation = p.sensorOrientation,
            zoomRatio = activeZoom,
            rectFraction = 0.14f
        )
        val focusRect = arrayOf(
            MeteringRectangle(
                mappedRect.left,
                mappedRect.top,
                mappedRect.width(),
                mappedRect.height(),
                MeteringRectangle.METERING_WEIGHT_MAX
            )
        )

        runCatching {
            val triggerBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(preview)
                analysisReader?.surface?.let { addTarget(it) }
                applyCommonPreviewSettings(this, p)
                set(CaptureRequest.CONTROL_AF_REGIONS, focusRect)
                set(CaptureRequest.CONTROL_AE_REGIONS, focusRect)
                if (currentManual.manualFocusDistance == null) {
                    set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_AUTO)
                    set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                }
            }
            session.capture(triggerBuilder.build(), previewCallback, handler)
        }
    }

    /**
     * Executes a pure stills capture directly from full-native 16.0MP RAW_SENSOR (up to 12 frames
     * for Deep HDR+ Sabre-style Bayer MFSR spooled to [spoolDir]), falling back to largest 4:3 JPEG
     * only if RAW is unavailable or session configuration required fallback.
     */
    suspend fun captureStill(
        wantRaw: Boolean,
        wantNeutral: Boolean,
        burstCount: Int,
        hdrShortFrameCount: Int = 0,
        spoolDir: File? = null,
        dngWriter: (suspend (Image, CameraCharacteristics, TotalCaptureResult, Int) -> MediaStoreRepository.SaveResult)? = null
    ): StillCaptureOutput? {
        var device = cameraDevice ?: return null
        var session = captureSession ?: return null
        val p = profile ?: return null
        val handler = cameraHandler ?: return null

        if (!isCapturing.compareAndSet(false, true)) return null
        val captureStartNs = System.nanoTime()

        // Atomically lock physical gravity orientation via centralized CameraOrientation.
        val lockedOrient = gravityTracker.lockForCapture(p.sensorOrientation, p.lensFacing)
        val faceRectSnapshot = activeFaceMeteringRect
        val sceneSnapshot = latestSceneStats.copy(hasFaceLock = faceRectSnapshot != null)
        val previewZoomAtCapture = currentFocalPreset.multiplier.coerceIn(1.0f, p.diagnostics.maxZoomRatio)

        val activeProbe = ultraProbe ?: UltraHighResCameraProbe.probe(context, p.cameraId).also { ultraProbe = it }
        val isPortraitSession = sessionUsesPortraitStream && currentCaptureMode == CaptureMode.PORTRAIT_3X
        var useRaw = (wantRaw || sessionUsingRawPrimary) && rawReader != null && p.diagnostics.supportsRaw
        var fallbackNote64: String? = null

        try {
            // Automatic 64MP daylight switch (Paths A/B/C) when available and ISO <= 250.
            // Falls back silently to 16MP on ISO > 250 or any HAL error without dropping the shot.
            val tryDaylight64 = isPortraitSession &&
                !useRaw &&
                currentManual.manualIso == null &&
                currentManual.manualShutterNs == null &&
                UltraHighResCameraProbe.shouldUse64MpDaylight(activeProbe.has64Mp, lastMeteredIso)

            if (tryDaylight64) {
                val attempt = capture64MpDaylightSingleShot(
                    p = p,
                    probe = activeProbe,
                    lockedOrient = lockedOrient,
                    faceRectSnapshot = faceRectSnapshot,
                    sceneSnapshot = sceneSnapshot,
                    captureStartNs = captureStartNs,
                    previewZoomAtCapture = previewZoomAtCapture,
                    handler = handler
                )
                if (attempt.output != null) {
                    return attempt.output
                }
                fallbackNote64 = attempt.failNote
                // Re-acquire restored primary session/device after one-shot 64MP teardown.
                val restored = awaitRestoredSession(timeoutMs = 2800L)
                if (!restored) return null
                device = cameraDevice ?: return null
                session = captureSession ?: return null
                useRaw = (wantRaw || sessionUsingRawPrimary) && rawReader != null && p.diagnostics.supportsRaw
            }

            val useJpeg = (!useRaw || (wantNeutral && jpegReader != null && !sessionUsingRawPrimary)) && jpegReader != null
            val safeBurst = burstCount.coerceIn(1, 12)
            val safeShort = if (useRaw && safeBurst > 1) {
                hdrShortFrameCount.coerceIn(0, (safeBurst - 1).coerceAtMost(2))
            } else 0
            val normalCount = (safeBurst - safeShort).coerceAtLeast(1)
            val portraitNative64 = isPortraitSession && CameraCapabilities.isNative64MpClass(activeRawSize ?: activeJpegSize)

            val userEvStops = currentManual.evBiasSteps * p.diagnostics.evStepFloat
            val autoHighlightAllowed = (isPortraitSession || faceRectSnapshot != null) &&
                currentManual.manualIso == null &&
                currentManual.manualShutterNs == null &&
                currentManual.evBiasSteps == 0
            val smartHighlightEv = if (autoHighlightAllowed) {
                ExposureEngine.computeSmartHighlightBiasEv(sceneSnapshot)
            } else {
                0f
            }
            val decision = if (isPortraitSession || safeBurst >= 6) {
                ExposureEngine.computeMotionAwarePortraitExposure(
                    meteredIso = lastMeteredIso,
                    meteredExposureNs = lastMeteredExposureNs,
                    userEvBiasStops = userEvStops,
                    sceneStats = sceneSnapshot,
                    manual = currentManual,
                    profile = p
                )
            } else {
                ExposureEngine.computeOptimalExposure(
                    meteredIso = lastMeteredIso,
                    meteredExposureNs = lastMeteredExposureNs,
                    evBiasStops = userEvStops,
                    shutterFloor = currentShutterFloor,
                    manual = currentManual,
                    profile = p
                )
            }

            // Compute -1.5 EV (~0.3535x shutter) highlight-protection exposure for trailing HDR+ frames.
            val shortExposureNs = (decision.exposureTimeNs * 0.3535f).toLong()
                .coerceIn(p.diagnostics.minExposureNs, decision.exposureTimeNs)
            val actualShortExposureRatio = if (p.diagnostics.supportsManualSensor && decision.exposureTimeNs > 0L) {
                (shortExposureNs.toFloat() / decision.exposureTimeNs.toFloat()).coerceIn(0.15f, 0.90f)
            } else {
                0.3535f
            }

            spoolDir?.mkdirs()
            val rawDone = CompletableDeferred<Unit>()
            val jpegDone = CompletableDeferred<Unit>()
            val firstResultDone = CompletableDeferred<TotalCaptureResult>()
            synchronized(captureLock) {
                runCatching { pendingDngImage?.close() }
                pendingDngImage = null
                pendingDngTimestamp = 0L
                rawFrameCollector.clear()
                rawSpoolFileCollector.clear()
                jpegFrameCollector.clear()
                activeRawSpoolDir = if (useRaw) spoolDir else null
                lastRawRowStrideBytes = 0
                lastRawPixelStrideBytes = 2
                rawAcquiredCount = 0
                failedRawCount = 0
                holdFirstRawForDng = useRaw && dngWriter != null
                expectedRawFrames = if (useRaw) safeBurst else 0
                expectedJpegFrames = if (useJpeg) safeBurst else 0
                pendingRawDone = rawDone
                pendingJpegDone = jpegDone
                pendingFirstResultDone = firstResultDone
                latestCaptureResult = null
            }

            if (!useRaw) rawDone.complete(Unit)
            if (!useJpeg) jpegDone.complete(Unit)

            var computedAeShortRatio = actualShortExposureRatio
            val omitStillCrop = useRaw || isPortraitSession || !sessionUsesMaxRes
            val requests = (0 until safeBurst).map { reqIdx ->
                val isShortFrame = reqIdx >= normalCount
                device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    if (useRaw) addTarget(rawReader!!.surface)
                    if (useJpeg) addTarget(jpegReader!!.surface)

                    val useSpectraPortrait = isPortraitSession && !useRaw
                    if (useSpectraPortrait) {
                        ExposureEngine.applySpectraHardwareIsp(this, p)
                    } else {
                        ExposureEngine.applyCinemaFlatIsp(this, p)
                    }

                    if (sessionUsesMaxRes && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        set(
                            CaptureRequest.SENSOR_PIXEL_MODE,
                            CameraMetadata.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION
                        )
                    }

                    // Always capture full uncropped sensor readout on 16MP / RAW / Portrait stills;
                    // apply 1x/2x/3x cleanly in software via BitmapRegionDecoder (no ISP digital-zoom oversharpening).
                    if (omitStillCrop) {
                        try {
                            set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
                        } catch (_: Throwable) {
                            set(CaptureRequest.SCALER_CROP_REGION, p.activeArrayDefault)
                        }
                    } else {
                        applyZoom(this, p, currentFocalPreset, sessionUsesMaxRes)
                    }

                    // Direct manual/motion-aware shutter control when RAW or explicit manual overrides are active.
                    // In default Spectra ISP auto Portrait mode, let Spectra auto-exposure run with face-weighted AE regions.
                    val hasManualExp = currentManual.manualIso != null || currentManual.manualShutterNs != null
                    if (p.diagnostics.supportsManualSensor && (!useSpectraPortrait || hasManualExp)) {
                        val frameExpNs = if (isShortFrame) shortExposureNs else decision.exposureTimeNs
                        set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_SENSITIVITY, decision.iso)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, frameExpNs)
                        set(
                            CaptureRequest.SENSOR_FRAME_DURATION,
                            frameExpNs.coerceAtLeast(33_333_333L)
                        )
                    } else {
                        val guardSteps = if (autoHighlightAllowed && p.diagnostics.evStepFloat > 0f) {
                            kotlin.math.round(smartHighlightEv / p.diagnostics.evStepFloat).toInt()
                        } else 0
                        val normalEvSteps = (currentManual.evBiasSteps + guardSteps).coerceIn(
                            p.diagnostics.evRangeSteps.first,
                            p.diagnostics.evRangeSteps.last
                        )
                        val shortBiasSteps = if (isShortFrame && p.diagnostics.evStepFloat > 0f) {
                            kotlin.math.round(-1.5f / p.diagnostics.evStepFloat).toInt()
                        } else 0
                        val targetEvSteps = (normalEvSteps + shortBiasSteps).coerceIn(
                            p.diagnostics.evRangeSteps.first,
                            p.diagnostics.evRangeSteps.last
                        )
                        if (isShortFrame && p.diagnostics.evStepFloat > 0f) {
                            val deltaEv = (targetEvSteps - normalEvSteps) * p.diagnostics.evStepFloat
                            computedAeShortRatio = Math.pow(2.0, deltaEv.toDouble()).toFloat().coerceIn(0.15f, 0.90f)
                        }
                        set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                        set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, targetEvSteps)
                    }

                    // Flash mode
                    if (p.diagnostics.supportsFlash) {
                        when (currentFlashMode) {
                            FlashMode.OFF -> set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_OFF)
                            FlashMode.ON -> {
                                if (!p.diagnostics.supportsManualSensor) {
                                    set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON_ALWAYS_FLASH)
                                } else {
                                    set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_TORCH)
                                }
                            }
                            FlashMode.AUTO -> {
                                if (!p.diagnostics.supportsManualSensor) {
                                    set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON_AUTO_FLASH)
                                } else {
                                    set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_OFF)
                                }
                            }
                        }
                    }

                    // Manual Focus
                    val mf = currentManual.manualFocusDistance
                    if (mf != null && p.diagnostics.minFocusDistance > 0f) {
                        set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                        set(CaptureRequest.LENS_FOCUS_DISTANCE, mf.coerceIn(0f, p.diagnostics.minFocusDistance))
                    } else {
                        set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                    }

                    // Manual White Balance Kelvin
                    val wb = currentManual.manualWbKelvin
                    if (wb != null) {
                        set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
                        set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
                        set(CaptureRequest.COLOR_CORRECTION_GAINS, ExposureEngine.kelvinToRggbGains(wb))
                    } else {
                        set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
                    }

                    // Strong face-weighted / non-sky subject AE metering so overcast skies don't darken faces
                    when {
                        faceRectSnapshot != null && currentManual.meteringMode == MeteringMode.MATRIX ->
                            set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(faceRectSnapshot))
                        isPortraitSession && currentManual.meteringMode == MeteringMode.MATRIX ->
                            set(
                                CaptureRequest.CONTROL_AE_REGIONS,
                                ExposureEngine.buildPortraitSubjectMeteringRect(p.activeArrayDefault, p.sensorOrientation)
                            )
                        else ->
                            ExposureEngine.buildMeteringRects(p.activeArrayDefault, currentManual.meteringMode)
                                ?.let { set(CaptureRequest.CONTROL_AE_REGIONS, it) }
                    }

                    if (useJpeg) {
                        set(CaptureRequest.JPEG_QUALITY, 100.toByte())
                        set(CaptureRequest.JPEG_ORIENTATION, lockedOrient.captureRotationDegrees)
                    }
                }.build()
            }

            val captureCallback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    result: TotalCaptureResult
                ) {
                    val ts = result.get(CaptureResult.SENSOR_TIMESTAMP)
                    if (ts != null) {
                        pendingCaptureResults[ts] = result
                    }
                    synchronized(captureLock) {
                        if (latestCaptureResult == null) {
                            latestCaptureResult = result
                        }
                        if (pendingDngImage != null && ts != null && ts == pendingDngTimestamp) {
                            pendingFirstResultDone?.complete(result)
                        }
                    }
                }

                override fun onCaptureFailed(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    failure: CaptureFailure
                ) {
                    synchronized(captureLock) {
                        failedRawCount++
                        if (rawAcquiredCount + failedRawCount >= expectedRawFrames) {
                            rawDone.complete(Unit)
                        }
                        if (requests.size == 1) {
                            rawDone.complete(Unit)
                            jpegDone.complete(Unit)
                        }
                    }
                }
            }

            if (requests.size == 1) {
                session.capture(requests.first(), captureCallback, handler)
            } else {
                session.captureBurst(requests, captureCallback, handler)
            }

            val exposureMs = decision.exposureTimeNs / 1_000_000L
            val timeoutMs = ((exposureMs + 950L) * safeBurst + 5000L).coerceAtLeast(9000L)
            withTimeoutOrNull(timeoutMs) {
                rawDone.await()
                jpegDone.await()
            }

            // Wait briefly for frame 0's EXACT timestamp-matched TotalCaptureResult from onCaptureCompleted.
            val dngImgCheck: Image?
            val dngTsCheck: Long
            synchronized(captureLock) {
                dngImgCheck = pendingDngImage
                dngTsCheck = pendingDngTimestamp
            }
            if (dngImgCheck != null && pendingCaptureResults[dngTsCheck] == null) {
                withTimeoutOrNull(1500L) {
                    firstResultDone.await()
                }
            }

            val collectedRaw: MutableList<MultiFrameBurstMerger.RawBurstFrame>
            val collectedRawFiles: MutableList<File>
            val collectedJpeg: List<ByteArray>
            val dngImg: Image?
            val dngTs: Long
            val resultMeta: TotalCaptureResult?
            val capturedStride: Int
            val capturedPixelStride: Int
            val activeSpoolRef: File?
            synchronized(captureLock) {
                collectedRaw = rawFrameCollector.toMutableList()
                collectedRawFiles = rawSpoolFileCollector.toMutableList()
                collectedJpeg = jpegFrameCollector.toList()
                dngImg = pendingDngImage
                dngTs = pendingDngTimestamp
                pendingDngImage = null
                pendingDngTimestamp = 0L
                resultMeta = pendingCaptureResults[dngTs] ?: latestCaptureResult
                capturedStride = lastRawRowStrideBytes
                capturedPixelStride = lastRawPixelStrideBytes
                activeSpoolRef = activeRawSpoolDir
                rawFrameCollector.clear()
                rawSpoolFileCollector.clear()
                jpegFrameCollector.clear()
                activeRawSpoolDir = null
                holdFirstRawForDng = false
                pendingRawDone = null
                pendingJpegDone = null
                pendingFirstResultDone = null
            }
            pendingCaptureResults.clear()

            // GUARANTEE: Write, flush, finalize (IS_PENDING = 0), and verify untouched .dng FIRST
            // BEFORE copying frame 0 bytes to spool, closing the Image, or starting MFSR/portrait work.
            var dngSaved = false
            var dngUri: Uri? = null
            var dngSaveError: String? = null
            var rawSaveMs = 0L
            if (dngImg != null) {
                try {
                    if (dngWriter != null) {
                        val tRaw0 = System.nanoTime()
                        if (resultMeta != null) {
                            val dngPlaneBuf = dngImg.planes.getOrNull(0)?.buffer
                            if (dngPlaneBuf != null) {
                                dngPlaneBuf.rewind()
                                val saveRes = dngWriter(dngImg, p.characteristics, resultMeta, lockedOrient.captureRotationDegrees)
                                dngSaved = saveRes.uri != null && saveRes.fileSizeBytes > 0L
                                dngUri = saveRes.uri.takeIf { dngSaved }
                                dngSaveError = if (dngSaved) null else (saveRes.error ?: "DNG verification failed (0 bytes)")
                            } else {
                                dngSaveError = "RAW_SENSOR frame missing plane 0 buffer"
                            }
                        } else {
                            dngSaveError = "Missing Camera2 TotalCaptureResult metadata for DNG"
                        }
                        rawSaveMs = ((System.nanoTime() - tRaw0) / 1_000_000L).coerceAtLeast(1L)
                    }

                    // Now safely copy frame 0 bytes AFTER DngCreator has finished & finalized MediaStore entry.
                    val planeBuf0 = dngImg.planes.getOrNull(0)?.buffer
                    if (planeBuf0 != null) {
                        planeBuf0.rewind()
                        if (activeSpoolRef != null) {
                            val raw0File = File(activeSpoolRef, "raw_0.bin")
                            val dup0 = planeBuf0.duplicate().apply { rewind() }
                            FileOutputStream(raw0File).channel.use { fc ->
                                while (dup0.hasRemaining()) {
                                    fc.write(dup0)
                                }
                            }
                            collectedRawFiles.add(raw0File)
                        } else {
                            collectedRaw.add(0, MultiFrameBurstMerger.copyRawFrame(dngImg))
                        }
                    }
                } finally {
                    runCatching { dngImg.close() }
                }
            } else if (wantRaw && dngWriter != null && useRaw) {
                dngSaveError = "No RAW_SENSOR frame acquired for DNG"
            }

            collectedRawFiles.sortBy { it.name.removePrefix("raw_").removeSuffix(".bin").toIntOrNull() ?: 0 }

            if (collectedRaw.isEmpty() && collectedRawFiles.isEmpty() && collectedJpeg.isEmpty()) {
                return null
            }

            val captureWallMs = ((System.nanoTime() - captureStartNs) / 1_000_000L).coerceAtLeast(1L)
            val whiteLevel = p.characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
            val appliedZoomRatio = if (omitStillCrop) {
                1.0f
            } else {
                currentFocalPreset.multiplier.coerceAtMost(p.diagnostics.maxZoomRatio)
            }

            val rawSizeFinal = activeRawSize
            val rawMeta = if (useRaw && rawSizeFinal != null && capturedStride > 0) {
                BayerSuperResEngine.extractRawMetadata(
                    width = rawSizeFinal.width,
                    height = rawSizeFinal.height,
                    rowStrideBytes = capturedStride,
                    characteristics = p.characteristics,
                    captureResult = resultMeta,
                    pixelStrideBytes = capturedPixelStride,
                    shortFrameCount = safeShort,
                    shortExposureRatio = computedAeShortRatio
                )
            } else null

            val pathLabel = when {
                fallbackNote64 != null -> "16MP Fallback ($fallbackNote64)"
                activeProbe.has64Mp && lastMeteredIso > UltraHighResCameraProbe.DAYLIGHT_MAX_ISO ->
                    "16MP Fallback (ISO $lastMeteredIso > ${UltraHighResCameraProbe.DAYLIGHT_MAX_ISO})"
                else -> "16MP Fallback"
            }

            return StillCaptureOutput(
                rawFrames = collectedRaw,
                rawSize = rawSizeFinal,
                jpegFrames = collectedJpeg,
                captureResult = resultMeta,
                characteristics = p.characteristics,
                sensorOrientation = p.sensorOrientation,
                appliedIso = resultMeta?.get(CaptureResult.SENSOR_SENSITIVITY) ?: decision.iso,
                appliedExposureNs = resultMeta?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: decision.exposureTimeNs,
                appliedZoomRatio = appliedZoomRatio,
                focalPreset = currentFocalPreset,
                usedMaxRes = sessionUsesMaxRes,
                whiteLevel = whiteLevel,
                jpegSize = activeJpegSize,
                isPortraitNative64Mp = portraitNative64,
                deviceOrientationDegrees = lockedOrient.deviceOrientationDegrees,
                captureRotationDegrees = lockedOrient.captureRotationDegrees,
                orientationSourceLabel = lockedOrient.sensorSourceLabel,
                orientationFlatFallback = lockedOrient.usedFallbackFlatHold,
                sceneStats = sceneSnapshot,
                captureWallMs = captureWallMs,
                previewZoomRatio = previewZoomAtCapture,
                rawFrameFiles = collectedRawFiles,
                rawRowStrideBytes = capturedStride,
                rawPixelStrideBytes = capturedPixelStride,
                rawMetadata = rawMeta,
                surfaceRotation = lockedOrient.surfaceRotation,
                lensFacing = p.lensFacing,
                dngSaved = dngSaved,
                dngUri = dngUri,
                dngSaveError = dngSaveError,
                rawSaveMs = rawSaveMs,
                ultraResPathLabel = pathLabel,
                activePackageId = context.packageName
            )
        } catch (t: Throwable) {
            _errorMessage.value = "Capture failed: ${t.message}"
            return null
        } finally {
            isCapturing.set(false)
            updateRepeatingPreview()
        }
    }

    private fun shouldRequestMaxRes(formatMode: FormatMode, prioritize64: Boolean): Boolean {
        val p = profile ?: return false
        return (formatMode == FormatMode.LUMO_ONLY || (prioritize64 && formatMode != FormatMode.RAW_NEUTRAL)) &&
            p.diagnostics.supportsUltraHighRes
    }

    private fun createCaptureSession(
        forceStandardFallback: Boolean = false,
        forceJpegFallback: Boolean = false
    ) {
        val device = cameraDevice ?: return
        val p = profile ?: return
        val st = previewSurfaceTexture ?: return
        val handler = cameraHandler ?: return

        val token = captureSessionId.incrementAndGet()
        runCatching { captureSession?.close() }
        captureSession = null
        releaseReaders()

        val isPortraitMode = currentCaptureMode == CaptureMode.PORTRAIT_3X
        val useSpectraPortrait = isPortraitMode && !proRawBurstMode
        val useRawPrimary = !forceJpegFallback && !useSpectraPortrait && p.diagnostics.supportsRaw && p.rawSizeDefault != null
        val usePortraitNative64 = !forceStandardFallback && isPortraitMode && !useSpectraPortrait && p.portraitNative64MpSize != null
        val tryMaxRes = !forceStandardFallback && !useSpectraPortrait && (
            shouldRequestMaxRes(currentFormatMode, prioritize64Mp) ||
                (usePortraitNative64 && p.portraitUsesMaxResMap)
            )

        st.setDefaultBufferSize(p.previewSize.width, p.previewSize.height)
        runCatching { previewSurface?.release() }
        previewSurface = Surface(st)

        // Lightweight YUV stream for histogram, zebra, peaking, and backlit sky/subject luminance split.
        val analysisImgReader = ImageReader.newInstance(320, 240, ImageFormat.YUV_420_888, 2).apply {
            setOnImageAvailableListener({ reader ->
                val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    val now = System.currentTimeMillis()
                    if (now - lastAnalysisTimestampMs >= 55L) {
                        lastAnalysisTimestampMs = now
                        val needHistogram = showHistogram || currentCaptureMode == CaptureMode.PORTRAIT_3X
                        val frame = PreviewAnalyzer.analyze(
                            image = img,
                            sensorOrientation = p.sensorOrientation,
                            computeHistogram = needHistogram,
                            showZebra = showZebra,
                            showFocusPeaking = showFocusPeaking
                        )
                        if (frame != null) {
                            val enriched = frame.sceneStats.copy(hasFaceLock = activeFaceMeteringRect != null)
                            latestSceneStats = enriched
                            _telemetry.update {
                                it.copy(
                                    histogram = frame.histogram,
                                    clippingFraction = frame.clippingFraction
                                )
                            }
                            if (showZebra || showFocusPeaking) {
                                _overlayBitmap.value = frame.overlayBitmap
                            }
                            updateHighlightProtectionGuard(enriched, p)
                        }
                    }
                } finally {
                    img.close()
                }
            }, handler)
        }
        analysisReader = analysisImgReader

        val chosenRawSize = if (tryMaxRes && p.rawSizeMaxRes != null) {
            p.rawSizeMaxRes
        } else {
            p.rawSizeDefault
        }
        val chosenJpegSize = if (useSpectraPortrait) {
            p.portraitJpegSize4x3 ?: p.jpegSizeDefault ?: Size(4624, 3468)
        } else if (isPortraitMode) {
            p.portraitNative64MpSize ?: p.portraitJpegSize4x3 ?: p.jpegSizeDefault ?: Size(4624, 3468)
        } else {
            if (tryMaxRes && p.jpegSizeMaxRes != null) {
                p.jpegSizeMaxRes
            } else {
                p.jpegSizeDefault ?: Size(4624, 3468)
            }
        }

        val physicalIdForJpeg = if (!useRawPrimary && usePortraitNative64) p.portraitPhysicalCameraId else null

        activeRawSize = if (useRawPrimary) chosenRawSize else null
        activeJpegSize = if (!useRawPrimary) chosenJpegSize else null
        sessionUsingRawPrimary = useRawPrimary
        sessionUsesPortraitStream = isPortraitMode
        activePortraitPhysicalId = physicalIdForJpeg
        sessionUsesMaxRes = tryMaxRes && (p.rawSizeMaxRes != null || p.jpegSizeMaxRes != null || (usePortraitNative64 && p.portraitUsesMaxResMap))

        val outputs = mutableListOf<OutputConfiguration>()
        outputs.add(OutputConfiguration(previewSurface!!))
        outputs.add(OutputConfiguration(analysisImgReader.surface))

        // Capture directly from full native RAW_SENSOR (16.0MP 4624×3468) for Photo & Portrait!
        // Only allocate JPEG stream as a fallback when RAW_SENSOR is unavailable or rejected by HAL.
        if (useRawPrimary && chosenRawSize != null) {
            rawReader = ImageReader.newInstance(chosenRawSize.width, chosenRawSize.height, ImageFormat.RAW_SENSOR, 12).apply {
                setOnImageAvailableListener({ reader ->
                    val img: Image = reader.acquireNextImage() ?: return@setOnImageAvailableListener
                    var closeImg = true
                    try {
                        val plane = img.planes[0]
                        val stride = plane.rowStride
                        val pStride = plane.pixelStride.coerceAtLeast(2)
                        val spoolDir: File?
                        val frameIdx: Int
                        synchronized(captureLock) {
                            if (expectedRawFrames <= 0) return@setOnImageAvailableListener
                            lastRawRowStrideBytes = stride
                            lastRawPixelStrideBytes = pStride
                            frameIdx = rawAcquiredCount++
                            if (holdFirstRawForDng && pendingDngImage == null) {
                                pendingDngImage = img
                                pendingDngTimestamp = img.timestamp
                                closeImg = false
                                if (rawAcquiredCount + failedRawCount >= expectedRawFrames) {
                                    pendingRawDone?.complete(Unit)
                                }
                                return@setOnImageAvailableListener
                            }
                            spoolDir = activeRawSpoolDir
                        }
                        if (spoolDir != null) {
                            val targetFile = File(spoolDir, "raw_$frameIdx.bin")
                            val dup = plane.buffer.duplicate().apply { rewind() }
                            FileOutputStream(targetFile).channel.use { fc ->
                                while (dup.hasRemaining()) {
                                    fc.write(dup)
                                }
                            }
                            synchronized(captureLock) {
                                rawSpoolFileCollector.add(targetFile)
                                if (rawAcquiredCount + failedRawCount >= expectedRawFrames) {
                                    pendingRawDone?.complete(Unit)
                                }
                            }
                        } else {
                            val frame = MultiFrameBurstMerger.copyRawFrame(img)
                            synchronized(captureLock) {
                                rawFrameCollector.add(frame)
                                if (rawAcquiredCount + failedRawCount >= expectedRawFrames) {
                                    pendingRawDone?.complete(Unit)
                                }
                            }
                        }
                    } finally {
                        if (closeImg) {
                            img.close()
                        }
                    }
                }, handler)
            }
            outputs.add(OutputConfiguration(rawReader!!.surface))
        } else {
            jpegReader = ImageReader.newInstance(chosenJpegSize.width, chosenJpegSize.height, ImageFormat.JPEG, 5).apply {
                setOnImageAvailableListener({ reader ->
                    val img = reader.acquireNextImage() ?: return@setOnImageAvailableListener
                    try {
                        val buf = img.planes[0].buffer
                        val bytes = ByteArray(buf.remaining())
                        buf.get(bytes)
                        synchronized(captureLock) {
                            if (expectedJpegFrames > 0) {
                                jpegFrameCollector.add(bytes)
                                if (jpegFrameCollector.size >= expectedJpegFrames) {
                                    pendingJpegDone?.complete(Unit)
                                }
                            }
                        }
                    } finally {
                        img.close()
                    }
                }, handler)
            }
            val jpegOutputConfig = OutputConfiguration(jpegReader!!.surface).apply {
                if (physicalIdForJpeg != null) {
                    runCatching { setPhysicalCameraId(physicalIdForJpeg) }
                }
            }
            outputs.add(jpegOutputConfig)
        }

        val stateCallback = object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(session: CameraCaptureSession) {
                if (token != captureSessionId.get()) {
                    session.close()
                    return
                }
                captureSession = session
                updateRepeatingPreview()
                publishStatusBadge()
            }

            override fun onConfigureFailed(session: CameraCaptureSession) {
                if (token != captureSessionId.get()) return
                when {
                    !forceStandardFallback && (sessionUsesMaxRes || physicalIdForJpeg != null) ->
                        createCaptureSession(forceStandardFallback = true, forceJpegFallback = forceJpegFallback)
                    !forceJpegFallback && useRawPrimary ->
                        createCaptureSession(forceStandardFallback = true, forceJpegFallback = true)
                    else ->
                        _errorMessage.value = "Failed to configure camera capture session."
                }
            }
        }

        try {
            val sessionConfig = SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                outputs,
                sessionExecutor,
                stateCallback
            )
            device.createCaptureSession(sessionConfig)
        } catch (t: Throwable) {
            when {
                !forceStandardFallback && (sessionUsesMaxRes || physicalIdForJpeg != null) ->
                    createCaptureSession(forceStandardFallback = true, forceJpegFallback = forceJpegFallback)
                !forceJpegFallback && useRawPrimary ->
                    createCaptureSession(forceStandardFallback = true, forceJpegFallback = true)
                else ->
                    _errorMessage.value = "Session error: ${t.message}"
            }
        }
    }

    private fun updateRepeatingPreview() {
        val session = captureSession ?: return
        val device = cameraDevice ?: return
        val p = profile ?: return
        val preview = previewSurface ?: return
        val handler = cameraHandler ?: return

        runCatching {
            val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(preview)
                analysisReader?.surface?.let { addTarget(it) }
                applyCommonPreviewSettings(this, p)
            }
            session.setRepeatingRequest(builder.build(), previewCallback, handler)
        }
    }

    /**
     * Smoothly biases Camera2 AE compensation using backlit face-weighted non-sky statistics.
     * Leaves manual overrides and untouched linear `.dng` metadata accurate.
     */
    private fun updateHighlightProtectionGuard(sceneStats: SceneLuminanceStats, p: CameraProfile) {
        val eligible = (currentCaptureMode == CaptureMode.PORTRAIT_3X || sceneStats.hasFaceLock) &&
            currentManual.manualIso == null &&
            currentManual.manualShutterNs == null &&
            currentManual.evBiasSteps == 0 &&
            !isCapturing.get()

        if (!eligible) {
            if (highlightGuardEv != 0f || lastAppliedHighlightGuardSteps != 0) {
                highlightGuardEv = 0f
                lastAppliedHighlightGuardSteps = 0
            }
            return
        }

        val targetEv = ExposureEngine.computeSmartHighlightBiasEv(sceneStats)
        highlightGuardEv = (highlightGuardEv * 0.65f + targetEv * 0.35f).coerceIn(-0.50f, 0.55f)

        val evStep = p.diagnostics.evStepFloat.takeIf { it > 0f } ?: return
        val maxNegSteps = -(0.50f / evStep).toInt().coerceAtLeast(1)
        val maxPosSteps = (0.55f / evStep).toInt().coerceAtLeast(1)
        val targetSteps = kotlin.math.round(highlightGuardEv / evStep).toInt().coerceIn(maxNegSteps, maxPosSteps)
        if (targetSteps != lastAppliedHighlightGuardSteps) {
            lastAppliedHighlightGuardSteps = targetSteps
            updateRepeatingPreview()
        }
    }

    private fun applyCommonPreviewSettings(builder: CaptureRequest.Builder, p: CameraProfile) {
        if (currentCaptureMode == CaptureMode.PORTRAIT_3X && !proRawBurstMode) {
            ExposureEngine.applySpectraHardwareIsp(builder, p)
        } else {
            ExposureEngine.applyCinemaFlatIsp(builder, p)
        }
        applyZoom(builder, p, currentFocalPreset, maxResActive = false)

        // Keep lightweight hardware face detection enabled so overcast skies never darken faces.
        val faceModes = p.characteristics.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES)
            ?: IntArray(0)
        if (faceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE)) {
            builder.set(
                CaptureRequest.STATISTICS_FACE_DETECT_MODE,
                CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE
            )
        }

        val manualIso = currentManual.manualIso
        val manualShutter = currentManual.manualShutterNs
        if ((manualIso != null || manualShutter != null) && p.diagnostics.supportsManualSensor) {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            val iso = (manualIso ?: lastMeteredIso).coerceIn(p.diagnostics.isoRange.first, p.diagnostics.isoRange.last)
            val exp = (manualShutter ?: lastMeteredExposureNs)
                .coerceIn(p.diagnostics.minExposureNs, p.diagnostics.maxExposureNs.coerceAtMost(200_000_000L))
            builder.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
        } else {
            val guardSteps = if (currentManual.evBiasSteps == 0 &&
                (currentCaptureMode == CaptureMode.PORTRAIT_3X || activeFaceMeteringRect != null)
            ) {
                lastAppliedHighlightGuardSteps
            } else 0
            builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
            builder.set(
                CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
                (currentManual.evBiasSteps + guardSteps).coerceIn(
                    p.diagnostics.evRangeSteps.first,
                    p.diagnostics.evRangeSteps.last
                )
            )
            val faceRect = if (currentManual.meteringMode == MeteringMode.MATRIX) activeFaceMeteringRect else null
            when {
                faceRect != null -> builder.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(faceRect))
                currentCaptureMode == CaptureMode.PORTRAIT_3X && currentManual.meteringMode == MeteringMode.MATRIX ->
                    builder.set(
                        CaptureRequest.CONTROL_AE_REGIONS,
                        ExposureEngine.buildPortraitSubjectMeteringRect(p.activeArrayDefault, p.sensorOrientation)
                    )
                else -> ExposureEngine.buildMeteringRects(p.activeArrayDefault, currentManual.meteringMode)
                    ?.let { builder.set(CaptureRequest.CONTROL_AE_REGIONS, it) }
            }
        }

        val mf = currentManual.manualFocusDistance
        if (mf != null && p.diagnostics.minFocusDistance > 0f) {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
            builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, mf.coerceIn(0f, p.diagnostics.minFocusDistance))
        } else {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }

        val wb = currentManual.manualWbKelvin
        if (wb != null) {
            builder.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
            builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
            builder.set(CaptureRequest.COLOR_CORRECTION_GAINS, ExposureEngine.kelvinToRggbGains(wb))
        } else {
            builder.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
        }

        if (p.diagnostics.supportsFlash) {
            val flash = if (currentFlashMode == FlashMode.ON) {
                CameraMetadata.FLASH_MODE_TORCH
            } else {
                CameraMetadata.FLASH_MODE_OFF
            }
            builder.set(CaptureRequest.FLASH_MODE, flash)
        }
    }

    private fun applyZoom(
        builder: CaptureRequest.Builder,
        p: CameraProfile,
        preset: FocalPreset,
        maxResActive: Boolean
    ): Float {
        if (maxResActive) {
            return 1.0f
        }
        val targetZoom = preset.multiplier.coerceIn(1.0f, p.diagnostics.maxZoomRatio)
        val arr = p.activeArrayDefault
        val cropW = ((arr.width() / targetZoom).toInt().coerceAtLeast(128)) and 1.inv()
        val cropH = ((arr.height() / targetZoom).toInt().coerceAtLeast(128)) and 1.inv()
        val left = (arr.left + (arr.width() - cropW) / 2) and 1.inv()
        val top = (arr.top + (arr.height() - cropH) / 2) and 1.inv()
        val cropRect = Rect(
            left.coerceIn(arr.left, arr.right - cropW),
            top.coerceIn(arr.top, arr.bottom - cropH),
            (left.coerceIn(arr.left, arr.right - cropW) + cropW).coerceAtMost(arr.right),
            (top.coerceIn(arr.top, arr.bottom - cropH) + cropH).coerceAtMost(arr.bottom)
        )
        runCatching { builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f) }
        builder.set(CaptureRequest.SCALER_CROP_REGION, cropRect)
        return targetZoom
    }

    private val previewCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult
        ) {
            val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: lastMeteredIso
            val exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: lastMeteredExposureNs
            val afState = result.get(CaptureResult.CONTROL_AF_STATE)
            val focusDist = result.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: 0f
            val aperture = result.get(CaptureResult.LENS_APERTURE) ?: (profile?.diagnostics?.physicalAperture ?: 1.7f)

            if (currentManual.manualIso == null && currentManual.manualShutterNs == null) {
                lastMeteredIso = iso
                lastMeteredExposureNs = exp
            }

            // Strong face-weighted AE metering (padded 1.15x around cheeks/forehead, METERING_WEIGHT_MAX).
            val faces = result.get(CaptureResult.STATISTICS_FACES)
            val activeArr = profile?.activeArrayDefault
            if (!faces.isNullOrEmpty() && activeArr != null) {
                val primary = faces.maxByOrNull { it.bounds.width() * it.bounds.height() }
                val b = primary?.bounds
                if (b != null && b.width() > 24 && b.height() > 24) {
                    val padX = (b.width() * 0.12f).toInt()
                    val padY = (b.height() * 0.12f).toInt()
                    val clamped = Rect(
                        (b.left - padX).coerceIn(activeArr.left, activeArr.right - 16),
                        (b.top - padY).coerceIn(activeArr.top, activeArr.bottom - 16),
                        (b.right + padX).coerceIn(activeArr.left + 16, activeArr.right),
                        (b.bottom + padY).coerceIn(activeArr.top + 16, activeArr.bottom)
                    )
                    if (clamped.width() >= 16 && clamped.height() >= 16) {
                        activeFaceMeteringRect = MeteringRectangle(clamped, MeteringRectangle.METERING_WEIGHT_MAX)
                    }
                }
            } else {
                activeFaceMeteringRect = null
            }

            val isLocked = afState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
                afState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED

            val current = _telemetry.value
            if (abs(current.iso - iso) > 5 || abs(current.exposureTimeNs - exp) > 500_000L || current.isAfLocked != isLocked) {
                _telemetry.update {
                    it.copy(
                        iso = iso,
                        exposureTimeNs = exp,
                        aperture = aperture,
                        focusDistance = focusDist,
                        wbKelvin = currentManual.manualWbKelvin ?: it.wbKelvin,
                        isAfLocked = isLocked
                    )
                }
            }
        }
    }

    private fun publishStatusBadge() {
        val p = profile ?: return
        val rawSize = activeRawSize ?: p.rawSizeDefault
        val jpegSize = activeJpegSize ?: p.jpegSizeDefault
        val mpRaw = rawSize?.let { (it.width.toLong() * it.height.toLong()) / 1_000_000L } ?: 0L
        val mpJpeg = jpegSize?.let { (it.width.toLong() * it.height.toLong()) / 1_000_000L } ?: 0L
        val targetTag = currentOutputResolution.shortLabel

        val tierMp = when (currentFocalPreset) {
            FocalPreset.WIDE_1X -> "16MP"
            FocalPreset.STANDARD_2X -> "12MP"
            FocalPreset.PORTRAIT_3X -> "8MP"
        }

        val badge = when {
            currentCaptureMode == CaptureMode.PORTRAIT_3X && !proRawBurstMode ->
                "${currentFocalPreset.label} PORTRAIT · SPECTRA ISP $tierMp"
            currentCaptureMode == CaptureMode.PORTRAIT_3X && sessionUsingRawPrimary ->
                "${currentFocalPreset.label} PORTRAIT · ${mpRaw}MP RAW → $targetTag"
            currentCaptureMode == CaptureMode.PORTRAIT_3X ->
                "${currentFocalPreset.label} PORTRAIT · ${mpJpeg}MP JPEG"
            sessionUsesMaxRes && mpRaw >= 48L -> "${mpRaw}MP MAX RAW"
            sessionUsingRawPrimary && mpRaw > 0L -> "${mpRaw}MP RAW → $targetTag MFSR"
            else -> "${mpJpeg}MP JPEG FALLBACK"
        }

        val resLabel = when {
            sessionUsingRawPrimary && rawSize != null -> "${rawSize.width}×${rawSize.height}"
            jpegSize != null -> "${jpegSize.width}×${jpegSize.height}"
            else -> "--"
        }

        _telemetry.update {
            it.copy(
                hardwareStatusBadge = badge,
                activeResolutionLabel = resLabel
            )
        }
    }

    private fun releaseReaders() {
        synchronized(captureLock) {
            runCatching { pendingDngImage?.close() }
            pendingDngImage = null
            pendingDngTimestamp = 0L
        }
        runCatching { analysisReader?.close() }
        analysisReader = null
        runCatching { rawReader?.close() }
        rawReader = null
        runCatching { jpegReader?.close() }
        jpegReader = null
    }

    private data class Attempt64Result(
        val output: StillCaptureOutput?,
        val failNote: String?
    )

    private suspend fun awaitRestoredSession(timeoutMs: Long): Boolean {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            if (cameraDevice != null && captureSession != null && (jpegReader != null || rawReader != null)) {
                return true
            }
            delay(40L)
        }
        return false
    }

    @SuppressLint("MissingPermission")
    private suspend fun capture64MpDaylightSingleShot(
        p: CameraProfile,
        probe: UltraHighResCameraProbe.ProbeResult,
        lockedOrient: GravityOrientationTracker.LockedCaptureOrientation,
        faceRectSnapshot: MeteringRectangle?,
        sceneSnapshot: SceneLuminanceStats,
        captureStartNs: Long,
        previewZoomAtCapture: Float,
        handler: Handler
    ): Attempt64Result {
        val size = probe.jpegSize ?: return Attempt64Result(null, "no size")
        val isOtherCamera = probe.cameraId != p.cameraId
        var tempDevice: CameraDevice? = null
        var tempSession: CameraCaptureSession? = null
        var maxResReader: ImageReader? = null
        var failNote: String? = null

        return try {
            captureSessionId.incrementAndGet()
            runCatching { captureSession?.close() }
            captureSession = null

            val targetDevice: CameraDevice
            val targetChars: CameraCharacteristics
            if (isOtherCamera) {
                runCatching { cameraDevice?.close() }
                cameraDevice = null
                releaseReaders()

                val devDeferred = CompletableDeferred<CameraDevice?>()
                cameraManager.openCamera(
                    probe.cameraId,
                    object : CameraDevice.StateCallback() {
                        override fun onOpened(device: CameraDevice) {
                            devDeferred.complete(device)
                        }
                        override fun onDisconnected(device: CameraDevice) {
                            runCatching { device.close() }
                            devDeferred.complete(null)
                        }
                        override fun onError(device: CameraDevice, error: Int) {
                            runCatching { device.close() }
                            devDeferred.complete(null)
                        }
                    },
                    handler
                )
                tempDevice = withTimeoutOrNull(3000L) { devDeferred.await() }
                targetDevice = tempDevice ?: return Attempt64Result(null, "open id=${probe.cameraId} failed")
                targetChars = cameraManager.getCameraCharacteristics(probe.cameraId)
            } else {
                targetDevice = cameraDevice ?: return Attempt64Result(null, "no device")
                targetChars = p.characteristics
            }

            val jpegDeferred = CompletableDeferred<ByteArray?>()
            val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.JPEG, 2)
            maxResReader = reader
            reader.setOnImageAvailableListener({ r ->
                val img = runCatching { r.acquireNextImage() }.getOrNull() ?: return@setOnImageAvailableListener
                try {
                    val buf = img.planes.getOrNull(0)?.buffer
                    if (buf != null) {
                        val bytes = ByteArray(buf.remaining())
                        buf.get(bytes)
                        jpegDeferred.complete(bytes)
                    } else {
                        jpegDeferred.complete(null)
                    }
                } catch (_: Throwable) {
                    jpegDeferred.complete(null)
                } finally {
                    runCatching { img.close() }
                }
            }, handler)

            val sessionDeferred = CompletableDeferred<CameraCaptureSession?>()
            val sessionConfig = SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                listOf(OutputConfiguration(reader.surface)),
                sessionExecutor,
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        sessionDeferred.complete(session)
                    }
                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        sessionDeferred.complete(null)
                    }
                }
            )
            // Path A requires targeting ONLY the max-resolution ImageReader surface (no preview surface).
            targetDevice.createCaptureSession(sessionConfig)
            tempSession = withTimeoutOrNull(2800L) { sessionDeferred.await() }
            if (tempSession == null) {
                return Attempt64Result(null, "${probe.path.name} cfg failed")
            }

            val resultDeferred = CompletableDeferred<TotalCaptureResult?>()
            val req = targetDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(reader.surface)
                runCatching { ExposureEngine.applySpectraHardwareIsp(this, p) }
                if (probe.usesMaxResMap && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    set(
                        CaptureRequest.SENSOR_PIXEL_MODE,
                        CameraMetadata.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION
                    )
                }
                // Deliberately omit binned SCALER_CROP_REGION / CONTROL_ZOOM_RATIO on 64MP readout.
                set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
                if (!isOtherCamera && faceRectSnapshot != null && currentManual.meteringMode == MeteringMode.MATRIX) {
                    set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(faceRectSnapshot))
                } else if (!isOtherCamera && currentManual.meteringMode == MeteringMode.MATRIX) {
                    set(
                        CaptureRequest.CONTROL_AE_REGIONS,
                        ExposureEngine.buildPortraitSubjectMeteringRect(p.activeArrayDefault, p.sensorOrientation)
                    )
                }
                set(CaptureRequest.JPEG_QUALITY, 100.toByte())
                set(CaptureRequest.JPEG_ORIENTATION, lockedOrient.captureRotationDegrees)
            }.build()

            tempSession.capture(
                req,
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult
                    ) {
                        resultDeferred.complete(result)
                    }
                    override fun onCaptureFailed(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        failure: CaptureFailure
                    ) {
                        resultDeferred.complete(null)
                        jpegDeferred.complete(null)
                    }
                },
                handler
            )

            val bytes = withTimeoutOrNull(4500L) { jpegDeferred.await() }
            if (bytes == null || bytes.isEmpty()) {
                return Attempt64Result(null, "${probe.path.name} timeout")
            }
            val resultMeta = withTimeoutOrNull(350L) { resultDeferred.await() }
            val captureWallMs = ((System.nanoTime() - captureStartNs) / 1_000_000L).coerceAtLeast(1L)
            val whiteLevel = targetChars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023

            val output = StillCaptureOutput(
                rawFrames = emptyList(),
                rawSize = null,
                jpegFrames = listOf(bytes),
                captureResult = resultMeta,
                characteristics = targetChars,
                sensorOrientation = targetChars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: p.sensorOrientation,
                appliedIso = resultMeta?.get(CaptureResult.SENSOR_SENSITIVITY) ?: lastMeteredIso,
                appliedExposureNs = resultMeta?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: lastMeteredExposureNs,
                appliedZoomRatio = 1.0f,
                focalPreset = currentFocalPreset,
                usedMaxRes = probe.usesMaxResMap,
                whiteLevel = whiteLevel,
                jpegSize = size,
                isPortraitNative64Mp = true,
                deviceOrientationDegrees = lockedOrient.deviceOrientationDegrees,
                captureRotationDegrees = lockedOrient.captureRotationDegrees,
                orientationSourceLabel = lockedOrient.sensorSourceLabel,
                orientationFlatFallback = lockedOrient.usedFallbackFlatHold,
                sceneStats = sceneSnapshot,
                captureWallMs = captureWallMs,
                previewZoomRatio = previewZoomAtCapture,
                surfaceRotation = lockedOrient.surfaceRotation,
                lensFacing = p.lensFacing,
                ultraResPathLabel = probe.label,
                activePackageId = context.packageName
            )
            Attempt64Result(output, null)
        } catch (t: Throwable) {
            failNote = t.javaClass.simpleName
            Attempt64Result(null, failNote)
        } finally {
            runCatching { tempSession?.close() }
            runCatching { maxResReader?.close() }
            if (isOtherCamera) {
                runCatching { tempDevice?.close() }
                previewSurfaceTexture?.let { st -> openCamera(st) }
            } else if (cameraDevice != null && previewSurfaceTexture != null) {
                createCaptureSession()
            }
        }
    }
}

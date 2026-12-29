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
import com.velaraw.camera.data.MeteringMode
import com.velaraw.camera.data.SceneLuminanceStats
import com.velaraw.camera.data.SensorDiagnostics
import com.velaraw.camera.data.ShutterFloor
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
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
 * - Full-sensor preview stream + lightweight YUV analysis stream (histogram, zebra, peaking)
 * - Direct RAW_SENSOR capture (64MP max-resolution when exposed by HAL, clean 16MP fallback)
 * - Neutral cinema-flat JPEG companion stream (EDGE_OFF, NR_MINIMAL, flat neutral tone curve)
 * - Motion-aware portrait exposure + max-light 1x exposure & manual overrides
 * - Atomic capture-time gravity orientation locking & face-weighted AE metering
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
        val previewZoomRatio: Float = 1.0f
    )

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val engineScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val gravityTracker = GravityOrientationTracker(context.applicationContext)

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private val sessionExecutor = Executors.newSingleThreadExecutor()

    private var profile: CameraProfile? = CameraCapabilities.discoverPrimaryBackCamera(context)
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
    private var activePortraitPhysicalId: String? = null

    private var currentCaptureMode: CaptureMode = CaptureMode.PHOTO
    private var currentFormatMode: FormatMode = FormatMode.RAW_PLUS_NEUTRAL
    private var currentFocalPreset: FocalPreset = FocalPreset.WIDE_1X
    private var currentFlashMode: FlashMode = FlashMode.OFF
    private var currentShutterFloor: ShutterFloor = ShutterFloor.FLOOR_1_20
    private var currentManual: ManualControlsState = ManualControlsState()
    private var prioritize64Mp: Boolean = true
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
    private val jpegFrameCollector = mutableListOf<ByteArray>()
    private val captureLock = Any()
    private var expectedRawFrames = 0
    private var expectedJpegFrames = 0
    private var pendingRawDone: CompletableDeferred<Unit>? = null
    private var pendingJpegDone: CompletableDeferred<Unit>? = null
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
        val sensorOrient = profile?.sensorOrientation ?: 90
        return gravityTracker.lockForCapture(sensorOrient, isBackCamera = true)
    }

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
        captureMode: CaptureMode = currentCaptureMode
    ) {
        val wantMaxResBefore = shouldRequestMaxRes(currentFormatMode, this.prioritize64Mp)
        val wantMaxResAfter = shouldRequestMaxRes(formatMode, prioritize64Mp)
        val portraitBefore = currentCaptureMode == CaptureMode.PORTRAIT_3X
        val portraitAfter = captureMode == CaptureMode.PORTRAIT_3X

        currentCaptureMode = captureMode
        currentFormatMode = formatMode
        currentFocalPreset = focalPreset
        currentFlashMode = flashMode
        currentShutterFloor = shutterFloor
        currentManual = manual
        this.prioritize64Mp = prioritize64Mp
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

        val sessionNeedsRebuild = wantMaxResBefore != wantMaxResAfter || portraitBefore != portraitAfter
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
     * Executes a pure stills capture (single frame or 4-frame burst merge) with atomic
     * capture-time gravity orientation lock.
     */
    suspend fun captureStill(
        wantRaw: Boolean,
        wantNeutral: Boolean,
        burstCount: Int
    ): StillCaptureOutput? {
        val device = cameraDevice ?: return null
        val session = captureSession ?: return null
        val p = profile ?: return null
        val handler = cameraHandler ?: return null

        if (!isCapturing.compareAndSet(false, true)) return null
        val captureStartNs = System.nanoTime()

        // Atomically lock physical gravity orientation at shutter activation.
        val lockedOrient = gravityTracker.lockForCapture(p.sensorOrientation, isBackCamera = true)
        val sceneSnapshot = latestSceneStats
        val previewZoomAtCapture = currentFocalPreset.multiplier.coerceIn(1.0f, p.diagnostics.maxZoomRatio)

        val useRaw = wantRaw && rawReader != null && p.diagnostics.supportsRaw
        val useJpeg = wantNeutral && jpegReader != null
        val safeBurst = burstCount.coerceIn(1, 4)

        val isPortraitSession = sessionUsesPortraitStream && currentCaptureMode == CaptureMode.PORTRAIT_3X
        val portraitNative64 = isPortraitSession && CameraCapabilities.isNative64MpClass(activeJpegSize)

        try {
            val userEvStops = currentManual.evBiasSteps * p.diagnostics.evStepFloat
            val autoHighlightAllowed = isPortraitSession &&
                currentManual.manualIso == null &&
                currentManual.manualShutterNs == null &&
                currentManual.evBiasSteps == 0
            val smartHighlightEv = if (autoHighlightAllowed) {
                ExposureEngine.computeSmartHighlightBiasEv(sceneSnapshot)
            } else {
                0f
            }
            val decision = if (isPortraitSession) {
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

            val rawDone = CompletableDeferred<Unit>()
            val jpegDone = CompletableDeferred<Unit>()
            synchronized(captureLock) {
                rawFrameCollector.clear()
                jpegFrameCollector.clear()
                expectedRawFrames = if (useRaw) safeBurst else 0
                expectedJpegFrames = if (useJpeg) safeBurst else 0
                pendingRawDone = rawDone
                pendingJpegDone = jpegDone
                latestCaptureResult = null
            }

            if (!useRaw) rawDone.complete(Unit)
            if (!useJpeg) jpegDone.complete(Unit)

            val requests = (0 until safeBurst).map {
                device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    if (useRaw) addTarget(rawReader!!.surface)
                    if (useJpeg) addTarget(jpegReader!!.surface)

                    ExposureEngine.applyCinemaFlatIsp(this, p)

                    if (sessionUsesMaxRes && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        set(
                            CaptureRequest.SENSOR_PIXEL_MODE,
                            CameraMetadata.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION
                        )
                    }

                    // In 3x Portrait mode, always capture full uncropped 4:3 sensor readout (zoom 1.0f)
                    // so HAL never delivers a 9:16 crop or mushy digital zoom.
                    if (isPortraitSession) {
                        try {
                            set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
                        } catch (_: Throwable) {
                            set(CaptureRequest.SCALER_CROP_REGION, p.activeArrayDefault)
                        }
                    } else {
                        applyZoom(this, p, currentFocalPreset, sessionUsesMaxRes)
                    }

                    // Direct low-ISO / motion-aware shutter control when manual sensor is available.
                    if (p.diagnostics.supportsManualSensor) {
                        set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_SENSITIVITY, decision.iso)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, decision.exposureTimeNs)
                        set(
                            CaptureRequest.SENSOR_FRAME_DURATION,
                            decision.exposureTimeNs.coerceAtLeast(33_333_333L)
                        )
                    } else {
                        val guardSteps = if (autoHighlightAllowed && p.diagnostics.evStepFloat > 0f) {
                            kotlin.math.round(smartHighlightEv / p.diagnostics.evStepFloat).toInt()
                        } else 0
                        val targetEvSteps = (currentManual.evBiasSteps + guardSteps).coerceIn(
                            p.diagnostics.evRangeSteps.first,
                            p.diagnostics.evRangeSteps.last
                        )
                        set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                        set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, targetEvSteps)
                    }

                    // Flash mode (only when AE auto/flash applies; manual torch handles continuous fill).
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

                    // Metering region (prefer face-weighted AE in 3x Portrait Matrix mode)
                    val portraitFaceRect = if (isPortraitSession && currentManual.meteringMode == MeteringMode.MATRIX) {
                        activeFaceMeteringRect
                    } else null
                    if (portraitFaceRect != null) {
                        set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(portraitFaceRect))
                    } else {
                        ExposureEngine.buildMeteringRects(p.activeArrayDefault, currentManual.meteringMode)
                            ?.let { set(CaptureRequest.CONTROL_AE_REGIONS, it) }
                    }

                    set(CaptureRequest.JPEG_QUALITY, 100.toByte())
                    set(CaptureRequest.JPEG_ORIENTATION, lockedOrient.captureRotationDegrees)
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
                    }
                }

                override fun onCaptureFailed(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    failure: CaptureFailure
                ) {
                    if (requests.size == 1) {
                        rawDone.complete(Unit)
                        jpegDone.complete(Unit)
                    }
                }
            }

            if (requests.size == 1) {
                session.capture(requests.first(), captureCallback, handler)
            } else {
                session.captureBurst(requests, captureCallback, handler)
            }

            val exposureMs = decision.exposureTimeNs / 1_000_000L
            val timeoutMs = if (isPortraitSession) {
                ((exposureMs + 1400L) * safeBurst + 4500L).coerceAtLeast(8000L)
            } else {
                (exposureMs * safeBurst + 4500L).coerceAtLeast(5000L)
            }
            withTimeoutOrNull(timeoutMs) {
                rawDone.await()
                jpegDone.await()
            }

            val collectedRaw: List<MultiFrameBurstMerger.RawBurstFrame>
            val collectedJpeg: List<ByteArray>
            val resultMeta: TotalCaptureResult?
            synchronized(captureLock) {
                collectedRaw = rawFrameCollector.toList()
                collectedJpeg = jpegFrameCollector.toList()
                resultMeta = latestCaptureResult
                rawFrameCollector.clear()
                jpegFrameCollector.clear()
                pendingRawDone = null
                pendingJpegDone = null
            }
            pendingCaptureResults.clear()

            if (collectedRaw.isEmpty() && collectedJpeg.isEmpty()) {
                return null
            }

            val captureWallMs = ((System.nanoTime() - captureStartNs) / 1_000_000L).coerceAtLeast(1L)
            val whiteLevel = p.characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
            val appliedZoomRatio = if (isPortraitSession || sessionUsesMaxRes) {
                1.0f
            } else {
                currentFocalPreset.multiplier.coerceAtMost(p.diagnostics.maxZoomRatio)
            }

            return StillCaptureOutput(
                rawFrames = collectedRaw,
                rawSize = activeRawSize,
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
                previewZoomRatio = previewZoomAtCapture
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
        return (formatMode == FormatMode.MAX_64MP || (prioritize64 && formatMode != FormatMode.RAW_DNG)) &&
            p.diagnostics.supportsUltraHighRes
    }

    private fun createCaptureSession(forceStandardFallback: Boolean = false) {
        val device = cameraDevice ?: return
        val p = profile ?: return
        val st = previewSurfaceTexture ?: return
        val handler = cameraHandler ?: return

        val token = captureSessionId.incrementAndGet()
        runCatching { captureSession?.close() }
        captureSession = null
        releaseReaders()

        val isPortraitMode = currentCaptureMode == CaptureMode.PORTRAIT_3X
        val usePortraitNative64 = !forceStandardFallback && isPortraitMode && p.portraitNative64MpSize != null
        val tryMaxRes = !forceStandardFallback && (
            shouldRequestMaxRes(currentFormatMode, prioritize64Mp) ||
                (usePortraitNative64 && p.portraitUsesMaxResMap)
            )

        st.setDefaultBufferSize(p.previewSize.width, p.previewSize.height)
        runCatching { previewSurface?.release() }
        previewSurface = Surface(st)

        // Lightweight YUV stream for histogram, highlight zebra, and Sobel focus peaking.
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
                            latestSceneStats = frame.sceneStats
                            _telemetry.update {
                                it.copy(
                                    histogram = frame.histogram,
                                    clippingFraction = frame.clippingFraction
                                )
                            }
                            if (showZebra || showFocusPeaking) {
                                _overlayBitmap.value = frame.overlayBitmap
                            }
                            updateHighlightProtectionGuard(frame.sceneStats, p)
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
        val chosenJpegSize = if (isPortraitMode) {
            // Strictly enforce 4:3 sensor ratio in 3x Portrait mode (never 2160x3840 9:16).
            when {
                usePortraitNative64 && p.portraitNative64MpSize != null -> p.portraitNative64MpSize
                p.portraitJpegSize4x3 != null -> p.portraitJpegSize4x3
                else -> p.jpegSizeDefault ?: Size(4624, 3468)
            }
        } else {
            if (tryMaxRes && p.jpegSizeMaxRes != null) {
                p.jpegSizeMaxRes
            } else {
                p.jpegSizeDefault ?: Size(4000, 3000)
            }
        }

        val physicalIdForJpeg = if (usePortraitNative64) p.portraitPhysicalCameraId else null

        activeRawSize = chosenRawSize
        activeJpegSize = chosenJpegSize
        sessionUsesPortraitStream = isPortraitMode
        activePortraitPhysicalId = physicalIdForJpeg
        sessionUsesMaxRes = tryMaxRes && (p.rawSizeMaxRes != null || p.jpegSizeMaxRes != null || (usePortraitNative64 && p.portraitUsesMaxResMap))

        val outputs = mutableListOf<OutputConfiguration>()
        outputs.add(OutputConfiguration(previewSurface!!))
        outputs.add(OutputConfiguration(analysisImgReader.surface))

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

        if (p.diagnostics.supportsRaw && chosenRawSize != null) {
            rawReader = ImageReader.newInstance(chosenRawSize.width, chosenRawSize.height, ImageFormat.RAW_SENSOR, 6).apply {
                setOnImageAvailableListener({ reader ->
                    val img: Image = reader.acquireNextImage() ?: return@setOnImageAvailableListener
                    try {
                        val frame = MultiFrameBurstMerger.copyRawFrame(img)
                        synchronized(captureLock) {
                            if (expectedRawFrames > 0) {
                                rawFrameCollector.add(frame)
                                if (rawFrameCollector.size >= expectedRawFrames) {
                                    pendingRawDone?.complete(Unit)
                                }
                            }
                        }
                    } finally {
                        img.close()
                    }
                }, handler)
            }
            outputs.add(OutputConfiguration(rawReader!!.surface))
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
                if (!forceStandardFallback && (sessionUsesMaxRes || physicalIdForJpeg != null)) {
                    // Graceful fallback to primary logical sensor's full 4:3 stream (e.g., 16MP burst -> 64MP SR in Portrait).
                    createCaptureSession(forceStandardFallback = true)
                } else {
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
            if (!forceStandardFallback && (sessionUsesMaxRes || physicalIdForJpeg != null)) {
                createCaptureSession(forceStandardFallback = true)
            } else {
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
     * Smoothly biases Camera2 AE compensation gently using smart highlight statistics
     * (ignoring pinpoint specular glints and guarding dim portrait midtones).
     * Leaves manual overrides, normal 1x Photo mode, and linear .dng RAW untouched.
     */
    private fun updateHighlightProtectionGuard(sceneStats: SceneLuminanceStats, p: CameraProfile) {
        val eligible = currentCaptureMode == CaptureMode.PORTRAIT_3X &&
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
        highlightGuardEv = (highlightGuardEv * 0.65f + targetEv * 0.35f).coerceIn(-0.67f, 0.20f)

        val evStep = p.diagnostics.evStepFloat.takeIf { it > 0f } ?: return
        val maxNegSteps = -(0.67f / evStep).toInt().coerceAtLeast(1)
        val maxPosSteps = (0.20f / evStep).toInt().coerceAtLeast(0)
        val targetSteps = kotlin.math.round(highlightGuardEv / evStep).toInt().coerceIn(maxNegSteps, maxPosSteps)
        if (targetSteps != lastAppliedHighlightGuardSteps) {
            lastAppliedHighlightGuardSteps = targetSteps
            updateRepeatingPreview()
        }
    }

    private fun applyCommonPreviewSettings(builder: CaptureRequest.Builder, p: CameraProfile) {
        ExposureEngine.applyCinemaFlatIsp(builder, p)
        applyZoom(builder, p, currentFocalPreset, maxResActive = false)

        // Enable lightweight hardware face detection when supported so 3x Portrait AE favors faces.
        val faceModes = p.characteristics.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES)
            ?: IntArray(0)
        if (currentCaptureMode == CaptureMode.PORTRAIT_3X &&
            faceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE)
        ) {
            builder.set(
                CaptureRequest.STATISTICS_FACE_DETECT_MODE,
                CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE
            )
        } else if (faceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF)) {
            builder.set(
                CaptureRequest.STATISTICS_FACE_DETECT_MODE,
                CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
            )
            activeFaceMeteringRect = null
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
            val guardSteps = if (currentCaptureMode == CaptureMode.PORTRAIT_3X && currentManual.evBiasSteps == 0) {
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
            val faceRect = if (currentCaptureMode == CaptureMode.PORTRAIT_3X && currentManual.meteringMode == MeteringMode.MATRIX) {
                activeFaceMeteringRect
            } else null
            if (faceRect != null) {
                builder.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(faceRect))
            } else {
                ExposureEngine.buildMeteringRects(p.activeArrayDefault, currentManual.meteringMode)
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
            // Keep full 64MP readout for max-res still captures; 2x/3x cropping happens cleanly post-readout.
            return 1.0f
        }
        val targetZoom = preset.multiplier.coerceIn(1.0f, p.diagnostics.maxZoomRatio)
        return try {
            builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, targetZoom)
            targetZoom
        } catch (_: Throwable) {
            val arr = p.activeArrayDefault
            val cropW = (arr.width() / targetZoom).toInt().coerceAtLeast(128)
            val cropH = (arr.height() / targetZoom).toInt().coerceAtLeast(128)
            val left = (arr.width() - cropW) / 2
            val top = (arr.height() - cropH) / 2
            builder.set(CaptureRequest.SCALER_CROP_REGION, Rect(left, top, left + cropW, top + cropH))
            targetZoom
        }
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

            if (currentCaptureMode == CaptureMode.PORTRAIT_3X) {
                val faces = result.get(CaptureResult.STATISTICS_FACES)
                val activeArr = profile?.activeArrayDefault
                if (!faces.isNullOrEmpty() && activeArr != null) {
                    val primary = faces.maxByOrNull { it.bounds.width() * it.bounds.height() }
                    val b = primary?.bounds
                    if (b != null && b.width() > 24 && b.height() > 24) {
                        val clamped = Rect(
                            b.left.coerceIn(activeArr.left, activeArr.right - 16),
                            b.top.coerceIn(activeArr.top, activeArr.bottom - 16),
                            b.right.coerceIn(activeArr.left + 16, activeArr.right),
                            b.bottom.coerceIn(activeArr.top + 16, activeArr.bottom)
                        )
                        if (clamped.width() >= 16 && clamped.height() >= 16) {
                            activeFaceMeteringRect = MeteringRectangle(clamped, 600)
                        }
                    }
                } else {
                    activeFaceMeteringRect = null
                }
            }

            val isLocked = afState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
                afState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED

            // Keep live telemetry readout smooth without unnecessary jitter.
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

        val badge = when {
            currentCaptureMode == CaptureMode.PORTRAIT_3X && CameraCapabilities.isNative64MpClass(jpegSize) ->
                "3x PORTRAIT · ${mpJpeg}MP NATIVE 4:3"
            currentCaptureMode == CaptureMode.PORTRAIT_3X ->
                "3x PORTRAIT · ${mpJpeg}MP×4 SR"
            sessionUsesMaxRes && mpRaw >= 48L -> "${mpRaw}MP MAX RAW"
            sessionUsesMaxRes && mpJpeg >= 48L -> "${mpJpeg}MP MAX · ${mpRaw}MP RAW"
            p.diagnostics.supportsRaw && currentFormatMode == FormatMode.MAX_64MP -> "${mpRaw}MP RAW (HAL BINNED)"
            p.diagnostics.supportsRaw -> "${mpRaw}MP LINEAR DNG"
            else -> "${mpJpeg}MP NEUTRAL"
        }

        val resLabel = when {
            currentCaptureMode == CaptureMode.PORTRAIT_3X && jpegSize != null -> "${jpegSize.width}×${jpegSize.height}"
            currentFormatMode == FormatMode.RAW_DNG && rawSize != null -> "${rawSize.width}×${rawSize.height}"
            sessionUsesMaxRes && jpegSize != null -> "${jpegSize.width}×${jpegSize.height}"
            rawSize != null -> "${rawSize.width}×${rawSize.height}"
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
        runCatching { analysisReader?.close() }
        analysisReader = null
        runCatching { rawReader?.close() }
        rawReader = null
        runCatching { jpegReader?.close() }
        jpegReader = null
    }
}

package com.velaraw.camera.data

import android.net.Uri
import android.util.Size

/**
 * Pure stills capture modes — strictly no video modes exist in Vela Raw.
 */
enum class CaptureMode(val label: String) {
    PHOTO("PHOTO"),
    PORTRAIT_3X("3x PORTRAIT"),
    PRO("PRO")
}

/**
 * Top-bar format selector modes.
 */
enum class FormatMode(val shortLabel: String, val displayLabel: String) {
    RAW_PLUS_LUMO("RAW+LUMO", "RAW + LUMO"),
    RAW_NEUTRAL("RAW", "RAW NEUTRAL"),
    LUMO_ONLY("LUMO", "LUMO COLOR")
}

/**
 * Framing guide ratios overlaid on the full-sensor viewfinder.
 */
enum class AspectRatioMode(val label: String, val ratio: Float) {
    RATIO_4_3("4:3", 4f / 3f),
    RATIO_16_9("16:9", 16f / 9f),
    RATIO_235_1("2.35:1", 2.35f)
}

enum class FlashMode(val label: String) {
    OFF("Off"),
    AUTO("Auto"),
    ON("On")
}

enum class FocalPreset(val label: String, val multiplier: Float, val equivMm: Int) {
    WIDE_1X("1x", 1.0f, 26),
    STANDARD_2X("2x", 2.0f, 50),
    PORTRAIT_3X("3x", 3.0f, 78)
}

enum class MeteringMode(val label: String) {
    MATRIX("Matrix"),
    CENTER("Center"),
    SPOT("Spot")
}

enum class ShutterFloor(val label: String, val denominator: Int, val exposureNs: Long) {
    FLOOR_1_30("1/30s", 30, 1_000_000_000L / 30L),
    FLOOR_1_20("1/20s", 20, 1_000_000_000L / 20L),
    FLOOR_1_15("1/15s", 15, 1_000_000_000L / 15L)
}

enum class CompanionFormat(val label: String, val extension: String, val mimeType: String) {
    JPEG_100("JPEG Q100", "jpg", "image/jpeg"),
    LOSSLESS_PNG("Lossless PNG", "png", "image/png")
}

enum class AppThemeMode(val label: String) {
    DYNAMIC("Dynamic"),
    DARK("Dark"),
    PURE_BLACK("Pure Black")
}

/**
 * Selectable full-sensor output resolution backed by 16MP RAW_SENSOR Sabre-style Bayer MFSR
 * (used when Pro RAW Burst mode is enabled).
 */
enum class OutputResolution(
    val label: String,
    val shortLabel: String,
    val longEdge: Int,
    val shortEdge: Int,
    val targetMp: Int
) {
    NATIVE_16MP("16MP Native", "16MP", 4624, 3468, 16),
    SUPER_RES_24MP("24MP Super-Res (Default)", "24MP", 5656, 4242, 24),
    ULTRA_SR_32MP("32MP Ultra Super-Res", "32MP", 6528, 4896, 32)
}

/**
 * Selectable neural depth engine:
 * - FAST_DEPTH_DAV2 (Default): Instant Flagship Depth Anything V2 Small INT8 (252×336, ~0.6–0.9s warm)
 * - DEPTH_PRO_ULTRA (Optional): Apple Depth Pro 2-S Dynamic INT8 metric depth (288×384, ~4–5s)
 */
enum class DepthQualityMode(val label: String, val shortLabel: String) {
    FAST_DEPTH_DAV2("Instant Flagship (DA-V2 INT8)", "DA-V2 2-3s"),
    DEPTH_PRO_ULTRA("Apple Metric Depth 288×384 (~4-5s)", "Depth Pro 2-S")
}

/**
 * Real-time customizable Clear Chem Liquid Glass settings.
 */
data class ClearChemConfig(
    val blurIntensity: Float = 0.65f,
    val surfaceTint: Float = 0.30f,
    val rimHighlights: Float = 0.78f,
    val lensRefraction: Float = 0.45f,
    val meltNavTransition: Boolean = true,
    val thumbnailCornerRadiusDp: Float = 16f,
    val sheetCornerRadiusDp: Float = 28f,
    val elasticOverscroll: Boolean = true,
    val themeMode: AppThemeMode = AppThemeMode.DYNAMIC
)

/**
 * Complete persisted application preferences.
 */
data class VelaSettings(
    val prioritize64Mp: Boolean = true,
    val outputResolution: OutputResolution = OutputResolution.SUPER_RES_24MP,
    val depthQualityMode: DepthQualityMode = DepthQualityMode.FAST_DEPTH_DAV2,
    val proRawBurstMode: Boolean = false,
    val dualSaveRawAndNeutral: Boolean = true,
    val multiFrameDetailMerge: Boolean = true,
    val shutterFloor: ShutterFloor = ShutterFloor.FLOOR_1_20,
    val aspectRatio: AspectRatioMode = AspectRatioMode.RATIO_4_3,
    val showGrid: Boolean = true,
    val showHistogram: Boolean = true,
    val showFocusPeaking: Boolean = false,
    val showHighlightZebra: Boolean = false,
    val companionFormat: CompanionFormat = CompanionFormat.JPEG_100,
    val defaultAperture: Float = 2.0f,
    val edgeRefinementStrength: Float = 0.78f,
    val saveDepthMap: Boolean = false,
    val saveFlatDng: Boolean = false,
    val lumoSubjectLutPath: String? = null,
    val lumoSubjectLutName: String = "LUMO Subject HNCS (Built-in)",
    val lumoBackgroundLutPath: String? = null,
    val lumoBackgroundLutName: String = "Hasselblad Background (Built-in)",
    val lumoLutIntensity: Float = 1.0f,
    val portraitSessionLimit: Int = 60,
    val clearChem: ClearChemConfig = ClearChemConfig()
)

/**
 * Live Pro manual camera overrides. Null values mean auto max-light algorithm controls them.
 */
data class ManualControlsState(
    val manualIso: Int? = null,
    val manualShutterNs: Long? = null,
    val manualFocusDistance: Float? = null,
    val manualWbKelvin: Int? = null,
    val evBiasSteps: Int = 0,
    val meteringMode: MeteringMode = MeteringMode.MATRIX
)

/**
 * Real-time preview telemetry extracted from Camera2 capture results and YUV analyzer.
 */
data class LiveTelemetry(
    val iso: Int = 100,
    val exposureTimeNs: Long = 1_000_000_000L / 60L,
    val aperture: Float = 1.7f,
    val focusDistance: Float = 0f,
    val wbKelvin: Int = 5200,
    val isAfLocked: Boolean = false,
    val histogram: FloatArray = FloatArray(64),
    val clippingFraction: Float = 0f,
    val hardwareStatusBadge: String = "INITIALIZING",
    val activeResolutionLabel: String = "--"
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is LiveTelemetry) return false
        return iso == other.iso &&
            exposureTimeNs == other.exposureTimeNs &&
            aperture == other.aperture &&
            focusDistance == other.focusDistance &&
            wbKelvin == other.wbKelvin &&
            isAfLocked == other.isAfLocked &&
            histogram.contentEquals(other.histogram) &&
            clippingFraction == other.clippingFraction &&
            hardwareStatusBadge == other.hardwareStatusBadge &&
            activeResolutionLabel == other.activeResolutionLabel
    }

    override fun hashCode(): Int {
        var result = iso
        result = 31 * result + exposureTimeNs.hashCode()
        result = 31 * result + aperture.hashCode()
        result = 31 * result + focusDistance.hashCode()
        result = 31 * result + wbKelvin
        result = 31 * result + isAfLocked.hashCode()
        result = 31 * result + histogram.contentHashCode()
        result = 31 * result + clippingFraction.hashCode()
        result = 31 * result + hardwareStatusBadge.hashCode()
        result = 31 * result + activeResolutionLabel.hashCode()
        return result
    }
}

/**
 * Honest sensor/output resolution classification — never mislabels upscaled output as native.
 */
enum class ResolutionClass(val badge: String) {
    NATIVE_64MP("Native 64MP"),
    SPECTRA_ISP_NATIVE("Spectra ISP Native"),
    NATIVE_16MP_BINNED("Native 16MP RAW"),
    RECONSTRUCTED_SR("Bayer MFSR"),
    UPSCALED_FROM_16MP("Single-Frame 16MP")
}

/**
 * Persistent background capture & portrait rendering lifecycle states.
 */
enum class CaptureJobState(val label: String) {
    CAPTURED("Captured"),
    RAW_SAVED("RAW Saved"),
    PROCESSING("Processing"),
    PREVIEW_READY("Preview Ready"),
    FINAL_SAVING("Saving Final"),
    COMPLETED("Completed"),
    FAILED("Failed"),
    RETRYING("Retrying")
}

/**
 * Measured wall-clock stage timings (ms) for on-device performance benchmarking & Diagnostic Lab.
 */
data class RenderStageTimings(
    val captureMs: Long = 0L,
    val rawSaveMs: Long = 0L,
    val srMergeMs: Long = 0L,
    val depthInferenceMs: Long = 0L,
    val segmentationMs: Long = 0L,
    val guidedFilterMs: Long = 0L,
    val cocMs: Long = 0L,
    val previewReadyMs: Long = 0L,
    val bokehRenderMs: Long = 0L,
    val encodeAndSaveMs: Long = 0L,
    val totalFinalMs: Long = 0L,
    val thermalStatusLabel: String = "Nominal",
    val depthBackendLabel: String = "Unknown",
    val framesMerged: Int = 0,
    val framesRejected: Int = 0,
    val hdrShortFramesMerged: Int = 0,
    val psfDeconvMs: Long = 0L,
    val chromaDenoiseMs: Long = 0L,
    val microContrastMs: Long = 0L,
    val edgeSamMs: Long = 0L,
    val lumoGradeMs: Long = 0L,
    val depthProImageMs: Long = 0L,
    val depthProPatchMs: Long = 0L,
    val depthProDecoderMs: Long = 0L,
    val depthProBatchK: Int = 0,
    val sam2EncoderMs: Long = 0L,
    val sam2DecoderMs: Long = 0L,
    val peakMemoryReport: String = "",
    val subjectLutName: String = "",
    val backgroundLutName: String = "",
    val depthPro2FocalPx: Float = 0f,
    val bokehBackendLabel: String = "CPU",
    val lutBackendLabel: String = "CPU",
    val rawVsLumoMeanDelta: Float = 0f,
    val postRawSensitivityBoost: Int = 100,
    val sam2MaskCoveragePct: Float = 0f,
    val captureModeLabel: String = "Spectra ISP 16MP",
    val lensLabel: String = "2x (50mm)",
    val maskEngineName: String = "ML Kit Subject Seg",
    val parallelAiWallMs: Long = 0L,
    val fusedGpuMs: Long = 0L
)

/**
 * Scene luminance distribution computed from the live YUV stream for backlit face-weighted AE.
 */
data class SceneLuminanceStats(
    val p05: Float = 0.08f,
    val p50: Float = 0.45f,
    val p90: Float = 0.80f,
    val p99: Float = 0.94f,
    val specularFraction: Float = 0f,
    val clippingFraction: Float = 0f,
    val shadowNoiseRisk: Boolean = false,
    val nonSkyClippingFraction: Float = 0f,
    val skyP90: Float = 0.72f,
    val subjectMidtoneP50: Float = 0.45f,
    val hasFaceLock: Boolean = false
)

/**
 * Represents a captured photo asset pair in DCIM/VelaRaw/.
 */
data class CapturedPhoto(
    val id: Long,
    val displayName: String,
    val previewUri: Uri,
    val dngUri: Uri? = null,
    val rawPortraitUri: Uri? = null,
    val lumoUri: Uri? = null,
    val unblurredUri: Uri? = null,
    val depthUri: Uri? = null,
    val mimeType: String,
    val width: Int,
    val height: Int,
    val dateTakenMs: Long,
    val iso: Int? = null,
    val exposureTimeNs: Long? = null,
    val apertureLabel: String? = null,
    val focalEquivMm: Int? = null,
    val isPortrait: Boolean = false,
    val isMaxRes: Boolean = false,
    val jobId: String? = null,
    val jobState: CaptureJobState = CaptureJobState.COMPLETED,
    val resolutionClass: ResolutionClass? = null,
    val sourceResolutionLabel: String? = null,
    val failureReason: String? = null,
    val stageTimings: RenderStageTimings? = null,
    val editSessionId: String? = null
)

/**
 * Camera sensor diagnostics surfaced in Settings & Diagnostic Lab.
 */
data class SensorDiagnostics(
    val cameraId: String = "0",
    val hardwareLevelLabel: String = "Unknown",
    val supportsRaw: Boolean = false,
    val supportsUltraHighRes: Boolean = false,
    val supportsManualSensor: Boolean = false,
    val supportsManualPostProcessing: Boolean = false,
    val supportsManualToneCurve: Boolean = false,
    val supportsEdgeOff: Boolean = false,
    val supportsFlash: Boolean = false,
    val defaultRawSize: Size? = null,
    val maxResRawSize: Size? = null,
    val defaultJpegSize: Size? = null,
    val maxResJpegSize: Size? = null,
    val isoRange: IntRange = 100..3200,
    val minExposureNs: Long = 250_000L,
    val maxExposureNs: Long = 1_000_000_000L,
    val minFocusDistance: Float = 10f,
    val maxZoomRatio: Float = 4f,
    val evStepFloat: Float = 1f / 3f,
    val evRangeSteps: IntRange = -9..9,
    val physicalAperture: Float = 1.7f,
    val focalLengthMm: Float = 4.7f,
    val pixelArraySize: Size? = null,
    val activeArraySize: Size? = null,
    val maxYuvSize: Size? = null,
    val allBackCameraIds: List<String> = emptyList(),
    val physicalCameraIds: List<String> = emptyList(),
    val availableFocalLengthsMm: List<Float> = emptyList(),
    val native64MpPortraitAccessible: Boolean = false,
    val portraitStreamClassLabel: String = "Checking..."
)

/**
 * Palette tones extracted dynamically from the latest photo for Layer 1 living atmosphere.
 */
data class AtmosphericPalette(
    val primaryArgb: Int = 0xFF1A202C.toInt(),
    val secondaryArgb: Int = 0xFF2D3748.toInt(),
    val accentArgb: Int = 0xFF6B8BB8.toInt(),
    val lightWashArgb: Int = 0xFFEAECEF.toInt(),
    val darkWashArgb: Int = 0xFF101318.toInt()
)

/**
 * Standard photographic aperture stops for 3x Portrait virtual lens dial.
 */
object ApertureStops {
    val stops: List<Float> = listOf(1.4f, 1.8f, 2.0f, 2.4f, 2.8f, 4.0f, 5.6f, 8.0f, 11.0f, 16.0f)

    fun format(fStop: Float): String {
        return if (fStop >= 11f) "f/${fStop.toInt()}" else String.format("f/%.1f", fStop)
    }

    fun nearest(value: Float): Float = stops.minByOrNull { kotlin.math.abs(it - value) } ?: 2.0f
}

/**
 * Manual shutter speed stops from 1/4000s up to 1s.
 */
object ShutterStops {
    val stopsNs: List<Long> = listOf(
        250_000L,        // 1/4000
        500_000L,        // 1/2000
        1_000_000L,      // 1/1000
        2_000_000L,      // 1/500
        4_000_000L,      // 1/250
        8_000_000L,      // 1/125
        16_666_667L,     // 1/60
        33_333_333L,     // 1/30
        50_000_000L,     // 1/20
        66_666_667L,     // 1/15
        125_000_000L,    // 1/8
        250_000_000L,    // 1/4
        500_000_000L,    // 1/2
        1_000_000_000L   // 1s
    )

    fun format(exposureNs: Long): String {
        if (exposureNs <= 0L) return "--"
        return if (exposureNs >= 800_000_000L) {
            val sec = exposureNs / 1_000_000_000.0
            if (kotlin.math.abs(sec - 1.0) < 0.08) "1s" else String.format("%.1fs", sec)
        } else if (exposureNs >= 350_000_000L) {
            "1/2s"
        } else {
            val denom = (1_000_000_000.0 / exposureNs).toInt().coerceAtLeast(1)
            "1/${denom}s"
        }
    }
}

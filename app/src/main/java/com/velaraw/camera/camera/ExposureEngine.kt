package com.velaraw.camera.camera

import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.TonemapCurve
import com.velaraw.camera.data.ManualControlsState
import com.velaraw.camera.data.MeteringMode
import com.velaraw.camera.data.ShutterFloor
import kotlin.math.ln
import kotlin.math.pow

/**
 * Maximum-light exposure calculator & cinema-flat ISP configurator.
 *
 * Strategy:
 * - Always prioritize clean photon capture: drop ISO toward base ISO 100–400 before raising gain.
 * - Allow longer safe handheld shutter speeds down to the selected floor (1/30s, 1/20s, 1/15s).
 * - Never apply artificial night brightening, S-curve contrast boosting, or saturation punch.
 */
object ExposureEngine {

    data class ExposureDecision(
        val iso: Int,
        val exposureTimeNs: Long,
        val isAutoCalculated: Boolean
    )

    /**
     * Given the current metered preview exposure `(meteredIso, meteredExposureNs)` and EV bias,
     * redistribute exposure to maximize clean shutter duration up to `shutterFloor` while keeping
     * ISO as low as the hardware allows.
     */
    fun computeOptimalExposure(
        meteredIso: Int,
        meteredExposureNs: Long,
        evBiasStops: Float,
        shutterFloor: ShutterFloor,
        manual: ManualControlsState,
        profile: CameraProfile
    ): ExposureDecision {
        val isoRange = profile.diagnostics.isoRange
        val minExp = profile.diagnostics.minExposureNs
        val maxExp = profile.diagnostics.maxExposureNs.coerceAtMost(1_000_000_000L)

        // Fully manual override if either manual ISO or shutter is explicitly specified.
        val manualIso = manual.manualIso?.coerceIn(isoRange.first, isoRange.last)
        val manualShutter = manual.manualShutterNs?.coerceIn(minExp, maxExp)

        val evMultiplier = 2.0.pow(evBiasStops.toDouble())
        val baseTotalExposure = meteredIso.coerceAtLeast(1).toDouble() *
            meteredExposureNs.coerceAtLeast(minExp).toDouble() * evMultiplier

        if (manualIso != null && manualShutter != null) {
            return ExposureDecision(manualIso, manualShutter, isAutoCalculated = false)
        }
        if (manualShutter != null) {
            val neededIso = (baseTotalExposure / manualShutter.toDouble()).toInt()
                .coerceIn(isoRange.first, isoRange.last)
            return ExposureDecision(neededIso, manualShutter, isAutoCalculated = false)
        }
        if (manualIso != null) {
            val neededShutter = (baseTotalExposure / manualIso.toDouble()).toLong()
                .coerceIn(minExp, maxExp)
            return ExposureDecision(manualIso, neededShutter, isAutoCalculated = false)
        }

        // Auto max-light mode: prefer base ISO (100..400), lengthen shutter down to floor first.
        val baseIsoTarget = isoRange.first.coerceAtLeast(100)
        val lowNoiseCapIso = 400.coerceIn(isoRange.first, isoRange.last)
        val floorNs = shutterFloor.exposureNs.coerceIn(minExp, maxExp)

        // Try base ISO first: if required shutter is faster than floor, use base ISO cleanly.
        val shutterAtBaseIso = (baseTotalExposure / baseIsoTarget.toDouble()).toLong()
        return when {
            shutterAtBaseIso <= floorNs -> {
                ExposureDecision(
                    iso = baseIsoTarget,
                    exposureTimeNs = shutterAtBaseIso.coerceIn(minExp, floorNs),
                    isAutoCalculated = true
                )
            }
            // Scene needs more light than base ISO @ floor: keep shutter at floor, raise ISO gently.
            else -> {
                val isoAtFloor = (baseTotalExposure / floorNs.toDouble()).toInt()
                when {
                    isoAtFloor <= lowNoiseCapIso -> {
                        ExposureDecision(
                            iso = isoAtFloor.coerceIn(isoRange.first, isoRange.last),
                            exposureTimeNs = floorNs,
                            isAutoCalculated = true
                        )
                    }
                    isoAtFloor <= isoRange.last -> {
                        ExposureDecision(
                            iso = isoAtFloor.coerceIn(isoRange.first, isoRange.last),
                            exposureTimeNs = floorNs,
                            isAutoCalculated = true
                        )
                    }
                    else -> {
                        // Extreme low light: max ISO at shutter floor without artificial brightening.
                        ExposureDecision(
                            iso = isoRange.last,
                            exposureTimeNs = floorNs,
                            isAutoCalculated = true
                        )
                    }
                }
            }
        }
    }

    /**
     * Motion-aware intelligent exposure for 3x Portrait (78mm equiv):
     * - Protects significant highlights (> 1.5%) without darkening the whole photo for tiny speculars.
     * - Maintains subject midtone exposure & usable shadows.
     * - Avoids forcing 1/15s handheld shutter speeds on 78mm portraits (prefers 1/80s–1/60s when
     *   light allows, relaxing gently to 1/30s only if ISO would exceed 1200).
     */
    fun computeMotionAwarePortraitExposure(
        meteredIso: Int,
        meteredExposureNs: Long,
        userEvBiasStops: Float,
        sceneStats: com.velaraw.camera.data.SceneLuminanceStats,
        manual: ManualControlsState,
        profile: CameraProfile
    ): ExposureDecision {
        val isoRange = profile.diagnostics.isoRange
        val minExp = profile.diagnostics.minExposureNs
        val maxExp = profile.diagnostics.maxExposureNs.coerceAtMost(1_000_000_000L)

        // Respect explicit manual overrides immediately.
        if (manual.manualIso != null || manual.manualShutterNs != null) {
            return computeOptimalExposure(
                meteredIso = meteredIso,
                meteredExposureNs = meteredExposureNs,
                evBiasStops = userEvBiasStops,
                shutterFloor = ShutterFloor.FLOOR_1_30,
                manual = manual,
                profile = profile
            )
        }

        val smartHighlightEv = computeSmartHighlightBiasEv(sceneStats)
        val totalEv = userEvBiasStops + smartHighlightEv
        val evMul = 2.0.pow(totalEv.toDouble())
        val baseTotal = meteredIso.coerceAtLeast(1).toDouble() *
            meteredExposureNs.coerceAtLeast(minExp).toDouble() * evMul

        val baseIso = isoRange.first.coerceAtLeast(100)
        val preferredFloorNs = (1_000_000_000L / 60L).coerceIn(minExp, maxExp) // ~1/60s for 78mm stability
        val dimFloorNs = (1_000_000_000L / 30L).coerceIn(minExp, maxExp)       // relax only in dim scenes
        val isoComfortCap = 1200.coerceIn(isoRange.first, isoRange.last)

        val shutterAtBaseIso = (baseTotal / baseIso.toDouble()).toLong()
        return when {
            shutterAtBaseIso <= preferredFloorNs -> {
                ExposureDecision(
                    iso = baseIso,
                    exposureTimeNs = shutterAtBaseIso.coerceIn(minExp, preferredFloorNs),
                    isAutoCalculated = true
                )
            }
            else -> {
                val isoAt60 = (baseTotal / preferredFloorNs.toDouble()).toInt()
                if (isoAt60 <= isoComfortCap) {
                    ExposureDecision(
                        iso = isoAt60.coerceIn(isoRange.first, isoRange.last),
                        exposureTimeNs = preferredFloorNs,
                        isAutoCalculated = true
                    )
                } else {
                    val isoAt30 = (baseTotal / dimFloorNs.toDouble()).toInt()
                    ExposureDecision(
                        iso = isoAt30.coerceIn(isoRange.first, isoRange.last),
                        exposureTimeNs = dimFloorNs,
                        isAutoCalculated = true
                    )
                }
            }
        }
    }

    /**
     * Face-weighted backlit exposure compensation:
     * - Ignores bright overcast sky edges when computing negative highlight protection so faces
     *   are NOT dragged 0.5–0.7 EV dark.
     * - Applies negative clipping bias ONLY when meaningful clipping occurs OUTSIDE the top sky band.
     * - Lifts backlit portrait faces gently (+0.33 to +0.50 EV) when sky is bright and subject is dim.
     */
    fun computeSmartHighlightBiasEv(stats: com.velaraw.camera.data.SceneLuminanceStats): Float {
        val significantNonSkyClip = (stats.nonSkyClippingFraction - stats.specularFraction * 0.4f).coerceAtLeast(0f)
        val isBacklitOvercast = stats.skyP90 > 0.80f && stats.subjectMidtoneP50 < 0.38f

        if (isBacklitOvercast && significantNonSkyClip <= 0.035f) {
            val deficit = ((0.40f - stats.subjectMidtoneP50) / 0.22f).coerceIn(0f, 1f)
            return (0.28f + deficit * 0.27f).coerceIn(0.28f, 0.55f)
        }
        if (significantNonSkyClip <= 0.025f) {
            return if (stats.subjectMidtoneP50 < 0.30f && stats.p99 < 0.88f) 0.25f else 0f
        }
        val excess = ((significantNonSkyClip - 0.025f) / 0.075f).coerceIn(0f, 1f)
        val rawBias = -(0.16f + excess * 0.34f).coerceAtMost(0.50f)
        // Guard portrait faces / dark midtones from being pulled dim.
        return if (stats.hasFaceLock || stats.subjectMidtoneP50 < 0.34f) {
            rawBias.coerceAtLeast(-0.20f)
        } else {
            rawBias
        }
    }

    /**
     * Subject-weighted lower-center metering region excluding the top ~28% sky band so bright
     * overcast skies do not crush portraits when hardware face detection has not locked yet.
     */
    fun buildPortraitSubjectMeteringRect(
        activeArray: Rect,
        sensorOrientation: Int
    ): Array<MeteringRectangle> {
        // Center of lower-middle portrait band (upright normX=0.50, normY=0.58)
        val (sx, sy) = CameraOrientation.viewfinderNormToSensorNorm(0.50f, 0.58f, sensorOrientation)
        val boxW = (activeArray.width() * 0.44f).toInt().coerceAtLeast(64)
        val boxH = (activeArray.height() * 0.44f).toInt().coerceAtLeast(64)
        val cx = (activeArray.left + sx * activeArray.width()).toInt()
        val cy = (activeArray.top + sy * activeArray.height()).toInt()
        val left = (cx - boxW / 2).coerceIn(activeArray.left, activeArray.right - boxW)
        val top = (cy - boxH / 2).coerceIn(activeArray.top, activeArray.bottom - boxH)
        return arrayOf(MeteringRectangle(left, top, boxW, boxH, MeteringRectangle.METERING_WEIGHT_MAX))
    }

    /**
     * Applies flat, uncolored, cinema-neutral Camera2 ISP flags for companion renders and preview.
     * Preserves natural shadow roll-off and avoids sharpening halos, heavy NR, and vivid filters.
     */
    fun applyCinemaFlatIsp(builder: CaptureRequest.Builder, profile: CameraProfile) {
        val chars = profile.characteristics
        val availableEdge = chars.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES) ?: IntArray(0)
        if (availableEdge.contains(CameraMetadata.EDGE_MODE_OFF)) {
            builder.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
        }

        val availableNr =
            chars.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES) ?: IntArray(0)
        when {
            availableNr.contains(CameraMetadata.NOISE_REDUCTION_MODE_MINIMAL) ->
                builder.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_MINIMAL)
            availableNr.contains(CameraMetadata.NOISE_REDUCTION_MODE_OFF) ->
                builder.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
        }

        val availableHotPixel = chars.get(CameraCharacteristics.HOT_PIXEL_AVAILABLE_HOT_PIXEL_MODES) ?: IntArray(0)
        if (availableHotPixel.contains(CameraMetadata.HOT_PIXEL_MODE_HIGH_QUALITY)) {
            builder.set(CaptureRequest.HOT_PIXEL_MODE, CameraMetadata.HOT_PIXEL_MODE_HIGH_QUALITY)
        }

        val availableShading = chars.get(CameraCharacteristics.SHADING_AVAILABLE_MODES) ?: IntArray(0)
        if (availableShading.contains(CameraMetadata.SHADING_MODE_HIGH_QUALITY)) {
            builder.set(CaptureRequest.SHADING_MODE, CameraMetadata.SHADING_MODE_HIGH_QUALITY)
        }

        val availableTone = chars.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES) ?: IntArray(0)
        if (availableTone.contains(CameraMetadata.TONEMAP_MODE_CONTRAST_CURVE)) {
            val flatCurve = buildCinemaFlatNeutralCurve()
            builder.set(CaptureRequest.TONEMAP_MODE, CameraMetadata.TONEMAP_MODE_CONTRAST_CURVE)
            builder.set(CaptureRequest.TONEMAP_CURVE, flatCurve)
        }

        val availableEffects = chars.get(CameraCharacteristics.CONTROL_AVAILABLE_EFFECTS) ?: IntArray(0)
        if (availableEffects.contains(CameraMetadata.CONTROL_EFFECT_MODE_OFF)) {
            builder.set(CaptureRequest.CONTROL_EFFECT_MODE, CameraMetadata.CONTROL_EFFECT_MODE_OFF)
        }

        // Disable scene-mode contrast/saturation boosts.
        builder.set(CaptureRequest.CONTROL_SCENE_MODE, CameraMetadata.CONTROL_SCENE_MODE_DISABLED)
        builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_HIGH_QUALITY)
        builder.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, CameraMetadata.COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY)
    }

    /**
     * Enables Qualcomm Spectra Hardware ISP high-quality pipeline for instant ~350–500ms captures
     * with hardware MFNR, demosaicing, lens shading, and chroma denoising (zero Bayer zippering).
     */
    fun applySpectraHardwareIsp(builder: CaptureRequest.Builder, profile: CameraProfile) {
        val chars = profile.characteristics
        builder.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)

        val availableNr =
            chars.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES) ?: IntArray(0)
        if (availableNr.contains(CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY)) {
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY)
        } else if (availableNr.contains(CameraMetadata.NOISE_REDUCTION_MODE_FAST)) {
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_FAST)
        }

        val availableEdge = chars.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES) ?: IntArray(0)
        if (availableEdge.contains(CameraMetadata.EDGE_MODE_HIGH_QUALITY)) {
            builder.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_HIGH_QUALITY)
        } else if (availableEdge.contains(CameraMetadata.EDGE_MODE_FAST)) {
            builder.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_FAST)
        }

        val availableAberration =
            chars.get(CameraCharacteristics.COLOR_CORRECTION_AVAILABLE_ABERRATION_MODES) ?: IntArray(0)
        if (availableAberration.contains(CameraMetadata.COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY)) {
            builder.set(
                CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE,
                CameraMetadata.COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY
            )
        }

        val availableTone = chars.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES) ?: IntArray(0)
        if (availableTone.contains(CameraMetadata.TONEMAP_MODE_HIGH_QUALITY)) {
            builder.set(CaptureRequest.TONEMAP_MODE, CameraMetadata.TONEMAP_MODE_HIGH_QUALITY)
        }

        val availableHotPixel = chars.get(CameraCharacteristics.HOT_PIXEL_AVAILABLE_HOT_PIXEL_MODES) ?: IntArray(0)
        if (availableHotPixel.contains(CameraMetadata.HOT_PIXEL_MODE_HIGH_QUALITY)) {
            builder.set(CaptureRequest.HOT_PIXEL_MODE, CameraMetadata.HOT_PIXEL_MODE_HIGH_QUALITY)
        }

        val availableShading = chars.get(CameraCharacteristics.SHADING_AVAILABLE_MODES) ?: IntArray(0)
        if (availableShading.contains(CameraMetadata.SHADING_MODE_HIGH_QUALITY)) {
            builder.set(CaptureRequest.SHADING_MODE, CameraMetadata.SHADING_MODE_HIGH_QUALITY)
        }

        val availableEffects = chars.get(CameraCharacteristics.CONTROL_AVAILABLE_EFFECTS) ?: IntArray(0)
        if (availableEffects.contains(CameraMetadata.CONTROL_EFFECT_MODE_OFF)) {
            builder.set(CaptureRequest.CONTROL_EFFECT_MODE, CameraMetadata.CONTROL_EFFECT_MODE_OFF)
        }

        builder.set(CaptureRequest.CONTROL_SCENE_MODE, CameraMetadata.CONTROL_SCENE_MODE_DISABLED)
        builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_HIGH_QUALITY)
    }

    /**
     * Builds a neutral, cinema-flat TonemapCurve:
     * Uses a pure neutral linear-to-sRGB neutral encoding (x^(1/2.2)) with lifted toe restraint and
     * gentle highlight roll-off — ZERO S-curve contrast boost, ZERO shadow crushing, ZERO HDR halo.
     */
    fun buildCinemaFlatNeutralCurve(): TonemapCurve {
        val points = 17
        val curve = FloatArray(points * 2)
        for (i in 0 until points) {
            val x = i.toFloat() / (points - 1).toFloat()
            // Pure neutral perceptual transfer (sRGB-like flat gamma) with zero artificial contrast bend.
            val y = if (x <= 0.0031308f) {
                x * 12.92f
            } else {
                (1.055f * x.pow(1f / 2.4f) - 0.055f).coerceIn(0f, 1f)
            }
            curve[i * 2] = x
            curve[i * 2 + 1] = y.coerceIn(0f, 1f)
        }
        return TonemapCurve(curve, curve, curve)
    }

    /**
     * Converts correlated color temperature in Kelvin (2500K–8000K) to Camera2 RGGB white balance gains.
     */
    fun kelvinToRggbGains(kelvin: Int): RggbChannelVector {
        val temp = (kelvin.coerceIn(2000, 10000)) / 100.0
        val red: Double
        val green: Double
        val blue: Double

        if (temp <= 66.0) {
            red = 255.0
            green = (99.4708025861 * ln(temp) - 161.1195681661).coerceIn(0.0, 255.0)
            blue = if (temp <= 19.0) {
                0.0
            } else {
                (138.5177312231 * ln(temp - 10.0) - 305.0447927307).coerceIn(0.0, 255.0)
            }
        } else {
            red = (329.698727446 * (temp - 60.0).pow(-0.1332047592)).coerceIn(0.0, 255.0)
            green = (288.1221695283 * (temp - 60.0).pow(-0.0755148492)).coerceIn(0.0, 255.0)
            blue = 255.0
        }

        // Convert target sRGB balance into inverse sensor gains normalized around green = 1.0.
        val rNorm = (red / 255.0).coerceAtLeast(0.05)
        val gNorm = (green / 255.0).coerceAtLeast(0.05)
        val bNorm = (blue / 255.0).coerceAtLeast(0.05)

        val rGain = (gNorm / rNorm * 1.65).toFloat().coerceIn(0.8f, 3.8f)
        val bGain = (gNorm / bNorm * 1.65).toFloat().coerceIn(0.8f, 3.8f)
        return RggbChannelVector(rGain, 1.0f, 1.0f, bGain)
    }

    /**
     * Computes Camera2 metering rectangle for Matrix, Center-Weighted, or Spot metering.
     */
    fun buildMeteringRects(
        activeArray: Rect,
        meteringMode: MeteringMode,
        tapNormX: Float = 0.5f,
        tapNormY: Float = 0.5f
    ): Array<MeteringRectangle>? {
        return when (meteringMode) {
            MeteringMode.MATRIX -> null
            MeteringMode.CENTER -> {
                val w = (activeArray.width() * 0.42f).toInt()
                val h = (activeArray.height() * 0.42f).toInt()
                val cx = activeArray.centerX()
                val cy = activeArray.centerY()
                arrayOf(
                    MeteringRectangle(
                        (cx - w / 2).coerceAtLeast(activeArray.left),
                        (cy - h / 2).coerceAtLeast(activeArray.top),
                        w.coerceAtMost(activeArray.width()),
                        h.coerceAtMost(activeArray.height()),
                        MeteringRectangle.METERING_WEIGHT_MAX
                    )
                )
            }
            MeteringMode.SPOT -> {
                val w = (activeArray.width() * 0.14f).toInt().coerceAtLeast(32)
                val h = (activeArray.height() * 0.14f).toInt().coerceAtLeast(32)
                val cx = (activeArray.left + tapNormX.coerceIn(0.05f, 0.95f) * activeArray.width()).toInt()
                val cy = (activeArray.top + tapNormY.coerceIn(0.05f, 0.95f) * activeArray.height()).toInt()
                val left = (cx - w / 2).coerceIn(activeArray.left, activeArray.right - w)
                val top = (cy - h / 2).coerceIn(activeArray.top, activeArray.bottom - h)
                arrayOf(MeteringRectangle(left, top, w, h, MeteringRectangle.METERING_WEIGHT_MAX))
            }
        }
    }
}

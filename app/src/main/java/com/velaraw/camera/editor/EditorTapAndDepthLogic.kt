package com.velaraw.camera.editor

import com.velaraw.camera.portrait.BokehRenderer
import com.velaraw.camera.portrait.SubjectSelectionLogic

/**
 * Pure-Kotlin tap-focus, manual depth tuning, and import-source defaults for the standalone
 * non-destructive Portrait Editor (100% JVM unit-testable).
 */
object EditorTapAndDepthLogic {

    const val DEFAULT_FALLOFF_GAMMA = 1.0f
    const val DEFAULT_BLUR_INTENSITY = 1.0f

    const val MIN_SHARP_BAND = 0.01f
    const val MAX_SHARP_BAND = 0.35f
    const val MIN_FALLOFF_GAMMA = 0.4f
    const val MAX_FALLOFF_GAMMA = 2.6f
    const val MIN_APERTURE_FSTOP = 1.4f
    const val MAX_APERTURE_FSTOP = 16.0f

    enum class SourceMode(val serialized: String) {
        SESSION("SESSION"),
        IMPORTED_RAW("IMPORTED_RAW"),
        IMPORTED_LUMO("IMPORTED_LUMO"),
        IMPORTED_GALLERY("IMPORTED_GALLERY");

        companion object {
            fun fromString(raw: String?): SourceMode =
                entries.firstOrNull { it.serialized.equals(raw, ignoreCase = true) } ?: SESSION
        }
    }

    /**
     * Classifies an imported photo filename so already-graded LUMO renders are never double-LUTted.
     */
    fun detectSourceMode(displayName: String?): SourceMode {
        val name = displayName.orEmpty()
        return when {
            name.contains("VELA_LUMO_PORTRAIT", ignoreCase = true) -> SourceMode.IMPORTED_LUMO
            name.contains("VELA_RAW_PORTRAIT", ignoreCase = true) -> SourceMode.IMPORTED_RAW
            else -> SourceMode.IMPORTED_GALLERY
        }
    }

    /**
     * Already-graded `VELA_LUMO_PORTRAIT` imports default `lutIntensity = 0f` so Dual `.cube` LUTs
     * are NOT double-applied unless the user explicitly raises the slider.
     */
    fun defaultLutIntensityFor(sourceMode: SourceMode, preferredUserLut: Float): Float {
        return when (sourceMode) {
            SourceMode.IMPORTED_LUMO -> 0.0f
            else -> preferredUserLut.coerceIn(0.0f, 1.0f)
        }
    }

    fun defaultSharpBandFor(fStop: Float): Float =
        clampSharpBand(BokehRenderer.dofDeadZoneForAperture(clampApertureFStop(fStop)) * 1.35f)

    fun clampFocusPlane(v: Float): Float = if (v.isFinite()) v.coerceIn(0.0f, 1.0f) else 0.72f
    fun clampSharpBand(v: Float): Float = if (v.isFinite()) v.coerceIn(MIN_SHARP_BAND, MAX_SHARP_BAND) else 0.08f
    fun clampFalloffGamma(v: Float): Float = if (v.isFinite()) v.coerceIn(MIN_FALLOFF_GAMMA, MAX_FALLOFF_GAMMA) else DEFAULT_FALLOFF_GAMMA
    fun clampBlurIntensity(v: Float): Float = if (v.isFinite()) v.coerceIn(0.0f, 1.0f) else DEFAULT_BLUR_INTENSITY
    fun clampApertureFStop(v: Float): Float = if (v.isFinite()) v.coerceIn(MIN_APERTURE_FSTOP, MAX_APERTURE_FSTOP) else 2.0f

    /**
     * Maps aperture slider fraction `[0..1]` so left = `f/16` (minimal blur) and right = `f/1.4` (strongest blur).
     */
    fun apertureFractionToFStop(fraction: Float): Float {
        val f = fraction.coerceIn(0f, 1f)
        // Perceptually smooth logarithmic mapping between f/16 (0.0) and f/1.4 (1.0)
        val ratio = MAX_APERTURE_FSTOP / MIN_APERTURE_FSTOP
        val stop = MAX_APERTURE_FSTOP / Math.pow(ratio.toDouble(), f.toDouble()).toFloat()
        return clampApertureFStop(stop)
    }

    fun fStopToApertureFraction(fStop: Float): Float {
        val safe = clampApertureFStop(fStop)
        val ratio = MAX_APERTURE_FSTOP / MIN_APERTURE_FSTOP
        return (kotlin.math.ln((MAX_APERTURE_FSTOP / safe).toDouble()) / kotlin.math.ln(ratio.toDouble()))
            .toFloat()
            .coerceIn(0f, 1f)
    }

    /**
     * Maps Blur Ramp slider `[0..1]` (`0` = Soft gradual ramp gamma `2.2`, `1` = Strong rapid ramp gamma `0.5`).
     */
    fun rampSliderToGamma(slider01: Float): Float {
        val s = slider01.coerceIn(0f, 1f)
        return clampFalloffGamma(2.2f - s * 1.7f)
    }

    fun gammaToRampSlider(gamma: Float): Float {
        val g = clampFalloffGamma(gamma)
        return ((2.2f - g) / 1.7f).coerceIn(0f, 1f)
    }

    fun resolveTapFocus(
        tapNormX: Float,
        tapNormY: Float,
        subjectIds: ByteArray?,
        depthMap: FloatArray,
        imgW: Int,
        imgH: Int,
        forceDepthOnly: Boolean
    ): SubjectSelectionLogic.EditorTapResolution {
        val resolved = SubjectSelectionLogic.resolveEditorTapFocus(
            tapNormX = tapNormX,
            tapNormY = tapNormY,
            subjectIds = if (forceDepthOnly) null else subjectIds,
            depthMap = depthMap,
            imgW = imgW,
            imgH = imgH
        )
        return if (forceDepthOnly) {
            resolved.copy(selectedSubjectId = 0)
        } else {
            resolved
        }
    }
}

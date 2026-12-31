package com.velaraw.camera.data

import android.content.Context
import android.content.SharedPreferences
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Lightweight, synchronous-read settings persistence backed by SharedPreferences + StateFlow.
 */
class SettingsRepository(context: Context) {

    private val prefs: SharedPreferences =
        context.getSharedPreferences("vela_raw_settings", Context.MODE_PRIVATE)

    private val _settings = MutableStateFlow(load())
    val settings: StateFlow<VelaSettings> = _settings.asStateFlow()

    private fun load(): VelaSettings {
        val clearChem = ClearChemConfig(
            blurIntensity = prefs.getFloat(KEY_BLUR, 0.65f),
            surfaceTint = prefs.getFloat(KEY_TINT, 0.30f),
            rimHighlights = prefs.getFloat(KEY_RIM, 0.78f),
            lensRefraction = prefs.getFloat(KEY_REFRACTION, 0.45f),
            meltNavTransition = prefs.getBoolean(KEY_MELT_NAV, true),
            thumbnailCornerRadiusDp = prefs.getFloat(KEY_THUMB_RADIUS, 16f),
            sheetCornerRadiusDp = prefs.getFloat(KEY_SHEET_RADIUS, 28f),
            elasticOverscroll = prefs.getBoolean(KEY_ELASTIC_OVERSCROLL, true),
            themeMode = prefs.getString(KEY_THEME, AppThemeMode.DYNAMIC.name)
                ?.let { runCatching { AppThemeMode.valueOf(it) }.getOrNull() }
                ?: AppThemeMode.DYNAMIC
        )

        return VelaSettings(
            prioritize64Mp = prefs.getBoolean(KEY_PRIORITIZE_64MP, true),
            outputResolution = prefs.getString(KEY_OUTPUT_RESOLUTION, OutputResolution.SUPER_RES_24MP.name)
                ?.let { runCatching { OutputResolution.valueOf(it) }.getOrNull() }
                ?: OutputResolution.SUPER_RES_24MP,
            depthQualityMode = prefs.getString(KEY_DEPTH_QUALITY, DepthQualityMode.FAST_DEPTH_DAV2.name)
                ?.let { runCatching { DepthQualityMode.valueOf(it) }.getOrNull() }
                ?: DepthQualityMode.FAST_DEPTH_DAV2,
            proRawBurstMode = prefs.getBoolean(KEY_PRO_RAW_BURST, false),
            dualSaveRawAndNeutral = prefs.getBoolean(KEY_DUAL_SAVE, true),
            multiFrameDetailMerge = prefs.getBoolean(KEY_MULTI_FRAME, true),
            shutterFloor = prefs.getString(KEY_SHUTTER_FLOOR, ShutterFloor.FLOOR_1_20.name)
                ?.let { runCatching { ShutterFloor.valueOf(it) }.getOrNull() }
                ?: ShutterFloor.FLOOR_1_20,
            aspectRatio = prefs.getString(KEY_ASPECT_RATIO, AspectRatioMode.RATIO_4_3.name)
                ?.let { runCatching { AspectRatioMode.valueOf(it) }.getOrNull() }
                ?: AspectRatioMode.RATIO_4_3,
            showGrid = prefs.getBoolean(KEY_GRID, true),
            showHistogram = prefs.getBoolean(KEY_HISTOGRAM, true),
            showFocusPeaking = prefs.getBoolean(KEY_PEAKING, false),
            showHighlightZebra = prefs.getBoolean(KEY_ZEBRA, false),
            companionFormat = prefs.getString(KEY_COMPANION_FORMAT, CompanionFormat.JPEG_100.name)
                ?.let { runCatching { CompanionFormat.valueOf(it) }.getOrNull() }
                ?: CompanionFormat.JPEG_100,
            defaultAperture = prefs.getFloat(KEY_DEFAULT_APERTURE, 2.0f),
            edgeRefinementStrength = prefs.getFloat(KEY_EDGE_REFINEMENT, 0.78f),
            saveDepthMap = prefs.getBoolean(KEY_SAVE_DEPTH, false),
            saveFlatDng = prefs.getBoolean(KEY_SAVE_FLAT_DNG, false),
            lumoSubjectLutPath = prefs.getString(KEY_SUBJ_LUT_PATH, null)?.takeIf { it.isNotBlank() },
            lumoSubjectLutName = prefs.getString(KEY_SUBJ_LUT_NAME, "LUMO Subject HNCS (Built-in)") ?: "LUMO Subject HNCS (Built-in)",
            lumoBackgroundLutPath = prefs.getString(KEY_BG_LUT_PATH, null)?.takeIf { it.isNotBlank() },
            lumoBackgroundLutName = prefs.getString(KEY_BG_LUT_NAME, "Hasselblad Background (Built-in)") ?: "Hasselblad Background (Built-in)",
            lumoLutIntensity = prefs.getFloat(KEY_LUT_INTENSITY, 1.0f).coerceIn(0f, 1f),
            portraitSessionLimit = prefs.getInt(KEY_PORTRAIT_SESSION_LIMIT, 60).let { if (it in listOf(30, 60, 100)) it else 60 },
            clearChem = clearChem
        )
    }

    fun update(transform: (VelaSettings) -> VelaSettings) {
        val next = transform(_settings.value)
        _settings.value = next
        persist(next)
    }

    fun updateClearChem(transform: (ClearChemConfig) -> ClearChemConfig) {
        update { it.copy(clearChem = transform(it.clearChem)) }
    }

    fun resetClearChem() {
        update { it.copy(clearChem = ClearChemConfig()) }
    }

    private fun persist(s: VelaSettings) {
        prefs.edit().apply {
            putBoolean(KEY_PRIORITIZE_64MP, s.prioritize64Mp)
            putString(KEY_OUTPUT_RESOLUTION, s.outputResolution.name)
            putString(KEY_DEPTH_QUALITY, s.depthQualityMode.name)
            putBoolean(KEY_PRO_RAW_BURST, s.proRawBurstMode)
            putBoolean(KEY_DUAL_SAVE, s.dualSaveRawAndNeutral)
            putBoolean(KEY_MULTI_FRAME, s.multiFrameDetailMerge)
            putString(KEY_SHUTTER_FLOOR, s.shutterFloor.name)
            putString(KEY_ASPECT_RATIO, s.aspectRatio.name)
            putBoolean(KEY_GRID, s.showGrid)
            putBoolean(KEY_HISTOGRAM, s.showHistogram)
            putBoolean(KEY_PEAKING, s.showFocusPeaking)
            putBoolean(KEY_ZEBRA, s.showHighlightZebra)
            putString(KEY_COMPANION_FORMAT, s.companionFormat.name)
            putFloat(KEY_DEFAULT_APERTURE, s.defaultAperture)
            putFloat(KEY_EDGE_REFINEMENT, s.edgeRefinementStrength)
            putBoolean(KEY_SAVE_DEPTH, s.saveDepthMap)
            putBoolean(KEY_SAVE_FLAT_DNG, s.saveFlatDng)
            putString(KEY_SUBJ_LUT_PATH, s.lumoSubjectLutPath)
            putString(KEY_SUBJ_LUT_NAME, s.lumoSubjectLutName)
            putString(KEY_BG_LUT_PATH, s.lumoBackgroundLutPath)
            putString(KEY_BG_LUT_NAME, s.lumoBackgroundLutName)
            putFloat(KEY_LUT_INTENSITY, s.lumoLutIntensity.coerceIn(0f, 1f))
            putInt(KEY_PORTRAIT_SESSION_LIMIT, s.portraitSessionLimit)

            putFloat(KEY_BLUR, s.clearChem.blurIntensity)
            putFloat(KEY_TINT, s.clearChem.surfaceTint)
            putFloat(KEY_RIM, s.clearChem.rimHighlights)
            putFloat(KEY_REFRACTION, s.clearChem.lensRefraction)
            putBoolean(KEY_MELT_NAV, s.clearChem.meltNavTransition)
            putFloat(KEY_THUMB_RADIUS, s.clearChem.thumbnailCornerRadiusDp)
            putFloat(KEY_SHEET_RADIUS, s.clearChem.sheetCornerRadiusDp)
            putBoolean(KEY_ELASTIC_OVERSCROLL, s.clearChem.elasticOverscroll)
            putString(KEY_THEME, s.clearChem.themeMode.name)
            apply()
        }
    }

    companion object {
        private const val KEY_PRIORITIZE_64MP = "prioritize_64mp"
        private const val KEY_OUTPUT_RESOLUTION = "output_resolution"
        private const val KEY_DEPTH_QUALITY = "depth_quality_mode_v2"
        private const val KEY_PRO_RAW_BURST = "pro_raw_burst_mode"
        private const val KEY_DUAL_SAVE = "dual_save"
        private const val KEY_MULTI_FRAME = "multi_frame"
        private const val KEY_SHUTTER_FLOOR = "shutter_floor"
        private const val KEY_ASPECT_RATIO = "aspect_ratio"
        private const val KEY_GRID = "show_grid"
        private const val KEY_HISTOGRAM = "show_histogram"
        private const val KEY_PEAKING = "show_peaking"
        private const val KEY_ZEBRA = "show_zebra"
        private const val KEY_COMPANION_FORMAT = "companion_format"
        private const val KEY_DEFAULT_APERTURE = "default_aperture"
        private const val KEY_EDGE_REFINEMENT = "edge_refinement"
        private const val KEY_SAVE_DEPTH = "save_depth"
        private const val KEY_SAVE_FLAT_DNG = "save_flat_dng"
        private const val KEY_SUBJ_LUT_PATH = "lumo_subj_lut_path"
        private const val KEY_SUBJ_LUT_NAME = "lumo_subj_lut_name"
        private const val KEY_BG_LUT_PATH = "lumo_bg_lut_path"
        private const val KEY_BG_LUT_NAME = "lumo_bg_lut_name"
        private const val KEY_LUT_INTENSITY = "lumo_lut_intensity"
        private const val KEY_PORTRAIT_SESSION_LIMIT = "portrait_session_limit"

        private const val KEY_BLUR = "cc_blur"
        private const val KEY_TINT = "cc_tint"
        private const val KEY_RIM = "cc_rim"
        private const val KEY_REFRACTION = "cc_refraction"
        private const val KEY_MELT_NAV = "cc_melt_nav"
        private const val KEY_THUMB_RADIUS = "cc_thumb_radius"
        private const val KEY_SHEET_RADIUS = "cc_sheet_radius"
        private const val KEY_ELASTIC_OVERSCROLL = "cc_elastic_overscroll"
        private const val KEY_THEME = "cc_theme"
    }
}

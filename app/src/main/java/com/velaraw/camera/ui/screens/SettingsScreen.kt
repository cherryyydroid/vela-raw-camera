package com.velaraw.camera.ui.screens

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.SideEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat
import com.velaraw.camera.camera.CameraCapabilities
import com.velaraw.camera.data.ApertureStops
import com.velaraw.camera.data.AppThemeMode
import com.velaraw.camera.data.AspectRatioMode
import com.velaraw.camera.data.ClearChemConfig
import com.velaraw.camera.data.CompanionFormat
import com.velaraw.camera.data.OutputResolution
import com.velaraw.camera.data.SensorDiagnostics
import com.velaraw.camera.data.ShutterFloor
import com.velaraw.camera.data.VelaSettings
import com.velaraw.camera.ui.glass.DynamicAtmosphereBackground
import com.velaraw.camera.ui.glass.ExhaleToggleSwitch
import com.velaraw.camera.ui.glass.GlassSlider
import com.velaraw.camera.ui.glass.LiquidGlassCapsule
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.elasticOverscroll
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.LocalVelaColors
import com.velaraw.camera.ui.theme.LocalVelaType
import com.velaraw.camera.ui.theme.VelaIcons
import kotlin.math.roundToInt

/**
 * Exhale-styled Settings & Clear Chem Customization Screen:
 * - Dynamic softly-blurred atmospheric background (+ Dark and Pure Black theme modes)
 * - Floating circular translucent back button top-left
 * - Large rounded cards (24–28dp radius) with colorful rounded category icons, thin inner dividers,
 *   muted section headers, and large animated green pill toggles
 */
@Composable
fun SettingsScreen(
    settings: VelaSettings,
    diagnostics: SensorDiagnostics,
    atmosphereBitmap: Bitmap?,
    onBack: () -> Unit,
    onUpdateSettings: ((VelaSettings) -> VelaSettings) -> Unit,
    onUpdateClearChem: ((ClearChemConfig) -> ClearChemConfig) -> Unit,
    onResetClearChem: () -> Unit,
    modifier: Modifier = Modifier,
    depthEngineStatus: String = "DA-V2 Small INT8 · Checking...",
    edgeSamStatus: String = "ML Kit Subject Seg (Full + Multi)",
    gravityOrientationStatus: String = "TYPE_GRAVITY",
    onOpenDiagnosticLab: (() -> Unit)? = null,
    onImportSubjectLut: (() -> Unit)? = null,
    onImportBackgroundLut: (() -> Unit)? = null,
    onResetLumoLuts: (() -> Unit)? = null,
    portraitEditStorageBytes: Long = 0L,
    onClearPortraitEditData: (() -> Unit)? = null
) {
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    val clearChem = LocalClearChem.current
    val scrollState = rememberScrollState()
    val view = LocalView.current

    SideEffect {
        val window = (view.context as? android.app.Activity)?.window
        if (window != null) {
            WindowCompat.getInsetsController(window, view).isAppearanceLightStatusBars = !colors.isDark
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        DynamicAtmosphereBackground(sourceBitmap = atmosphereBitmap)

        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .elasticOverscroll(clearChem.elasticOverscroll)
                .verticalScroll(scrollState)
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp)
        ) {
            // Header row: Floating circular translucent back button + title
            Row(
                modifier = Modifier.fillMaxWidth().padding(bottom = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                LiquidGlassSurface(
                    modifier = Modifier
                        .size(44.dp)
                        .springPressClickable(pressedScale = 0.90f, onClick = onBack),
                    shape = CircleShape,
                    darkChrome = colors.isDark
                ) {
                    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        Image(
                            imageVector = VelaIcons.Back,
                            contentDescription = "Back",
                            colorFilter = ColorFilter.tint(colors.primaryText),
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
                Column {
                    BasicText(
                        text = "Settings",
                        style = typo.displayTitle.copy(color = colors.primaryText)
                    )
                    BasicText(
                        text = "Vela Raw · Pure Stills Cinema Engine",
                        style = typo.itemSubtitle.copy(color = colors.secondaryText)
                    )
                }
            }

            // ------------------------------------------------------------------
            // SECTION 1: CAMERA & RAW ENGINE
            // ------------------------------------------------------------------
            SettingsSectionHeader("CAMERA & RAW ENGINE")
            SettingsCard {
                SettingsToggleRow(
                    icon = VelaIcons.RawSensor,
                    iconBg = Color(0xFFFF453A),
                    title = "Pro RAW Burst (Slow)",
                    subtitle = "Off by default — uses instant Spectra Hardware ISP (2–3s). On: 6-frame software RAW MFSR",
                    checked = settings.proRawBurstMode,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(proRawBurstMode = it) } }
                )
                SettingsDivider()
                SettingsPillSelectorRow(
                    icon = VelaIcons.Aperture,
                    iconBg = Color(0xFF5E5CE6),
                    title = "Depth Quality Mode",
                    subtitle = "DA-V2 Small INT8 (2–3s default) or Apple Metric Depth 288×384 (~4–5s)",
                    options = com.velaraw.camera.data.DepthQualityMode.entries.map { it.shortLabel },
                    selectedIndex = com.velaraw.camera.data.DepthQualityMode.entries.indexOf(settings.depthQualityMode),
                    onSelect = { idx ->
                        onUpdateSettings { s -> s.copy(depthQualityMode = com.velaraw.camera.data.DepthQualityMode.entries[idx]) }
                    }
                )
                SettingsDivider()
                SettingsPillSelectorRow(
                    icon = VelaIcons.RawSensor,
                    iconBg = Color(0xFF0A84FF),
                    title = "Output Resolution (Pro RAW Burst)",
                    subtitle = "16MP native RAW burst merged via HDR+ Bayer MFSR when Pro RAW Burst is ON",
                    options = OutputResolution.entries.map { it.shortLabel },
                    selectedIndex = OutputResolution.entries.indexOf(settings.outputResolution),
                    onSelect = { idx ->
                        onUpdateSettings { s -> s.copy(outputResolution = OutputResolution.entries[idx]) }
                    }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.RawSensor,
                    iconBg = Color(0xFF2B7FFF),
                    title = "Prioritize 64MP Max Res",
                    subtitle = "Enable ultra-high-resolution sensor readout when exposed by HAL",
                    checked = settings.prioritize64Mp,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(prioritize64Mp = it) } }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.Aperture,
                    iconBg = Color(0xFF34C759),
                    title = "Save Flat DNG",
                    subtitle = "Off by default — saves dual finished RAW + LUMO JPEGs without DNG overhead",
                    checked = settings.saveFlatDng,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(saveFlatDng = it) } }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.SparkGlass,
                    iconBg = Color(0xFF5856D6),
                    title = "Multi-Frame Detail Merge",
                    subtitle = "Pro RAW Burst: 5 normal + 1 short (-1.5 EV) RAW with PSF & chroma denoise",
                    checked = settings.multiFrameDetailMerge,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(multiFrameDetailMerge = it) } }
                )
                SettingsDivider()
                SettingsPillSelectorRow(
                    icon = VelaIcons.Sliders,
                    iconBg = Color(0xFFFF9500),
                    title = "Max-Light Shutter Floor",
                    subtitle = "Longest handheld shutter before raising ISO above base",
                    options = ShutterFloor.entries.map { it.label },
                    selectedIndex = ShutterFloor.entries.indexOf(settings.shutterFloor),
                    onSelect = { idx ->
                        onUpdateSettings { s -> s.copy(shutterFloor = ShutterFloor.entries[idx]) }
                    }
                )
                SettingsDivider()
                SettingsPillSelectorRow(
                    icon = VelaIcons.Compare,
                    iconBg = Color(0xFF32ADE6),
                    title = "Cinema Framing Guide",
                    subtitle = "Non-destructive aspect overlay over full 4:3 sensor",
                    options = AspectRatioMode.entries.map { it.label },
                    selectedIndex = AspectRatioMode.entries.indexOf(settings.aspectRatio),
                    onSelect = { idx ->
                        onUpdateSettings { s -> s.copy(aspectRatio = AspectRatioMode.entries[idx]) }
                    }
                )
                SettingsDivider()
                SettingsPillSelectorRow(
                    icon = VelaIcons.RawSensor,
                    iconBg = Color(0xFF64748B),
                    title = "Portrait & Companion Format",
                    subtitle = "High-bitrate sRGB JPEG (Q95) carries EXIF; PNG is lossless",
                    options = CompanionFormat.entries.map { it.label },
                    selectedIndex = CompanionFormat.entries.indexOf(settings.companionFormat),
                    onSelect = { idx ->
                        onUpdateSettings { s -> s.copy(companionFormat = CompanionFormat.entries[idx]) }
                    }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.Histogram,
                    iconBg = Color(0xFF00B8D9),
                    title = "Live Luminance Histogram",
                    subtitle = "Show subtle real-time exposure distribution in viewfinder",
                    checked = settings.showHistogram,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(showHistogram = it) } }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.SparkGlass,
                    iconBg = Color(0xFF00C7BE),
                    title = "Focus Peaking",
                    subtitle = "Highlight sharp in-focus contours via Sobel gradient mask",
                    checked = settings.showFocusPeaking,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(showFocusPeaking = it) } }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.Histogram,
                    iconBg = Color(0xFFFF3B30),
                    title = "Highlight Zebra Warning",
                    subtitle = "Stripe clipped highlights (>= 245 luma) like a cinema camera",
                    checked = settings.showHighlightZebra,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(showHighlightZebra = it) } }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.Compare,
                    iconBg = Color(0xFF8E8E93),
                    title = "Rule-of-Thirds Grid",
                    subtitle = "Subtle hairline composition guide",
                    checked = settings.showGrid,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(showGrid = it) } }
                )
            }

            // LUMO Color LUTs Section (SAF .cube import + intensity + reset)
            SettingsSectionHeader("LUMO COLOR LUTS (.CUBE 3D)")
            SettingsCard {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 13.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    SettingsIconBadge(VelaIcons.SparkGlass, Color(0xFFFF9F0A))
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        BasicText("Subject LUT (Skin & Subject)", style = typo.itemTitle.copy(color = colors.primaryText))
                        BasicText(settings.lumoSubjectLutName, style = typo.itemSubtitle.copy(color = colors.secondaryText))
                    }
                    if (onImportSubjectLut != null) {
                        LiquidGlassCapsule(
                            darkChrome = colors.isDark,
                            modifier = Modifier.springPressClickable(pressedScale = 0.93f, onClick = onImportSubjectLut)
                        ) {
                            BasicText(
                                text = "Import .cube",
                                style = typo.microTelemetry.copy(color = colors.primaryText),
                                modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp)
                            )
                        }
                    }
                }
                SettingsDivider()
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 13.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    SettingsIconBadge(VelaIcons.Aperture, Color(0xFF30B0C7))
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        BasicText("Background LUT (Hasselblad)", style = typo.itemTitle.copy(color = colors.primaryText))
                        BasicText(settings.lumoBackgroundLutName, style = typo.itemSubtitle.copy(color = colors.secondaryText))
                    }
                    if (onImportBackgroundLut != null) {
                        LiquidGlassCapsule(
                            darkChrome = colors.isDark,
                            modifier = Modifier.springPressClickable(pressedScale = 0.93f, onClick = onImportBackgroundLut)
                        ) {
                            BasicText(
                                text = "Import .cube",
                                style = typo.microTelemetry.copy(color = colors.primaryText),
                                modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp)
                            )
                        }
                    }
                }
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.Sliders,
                    iconBg = Color(0xFF34C759),
                    title = "LUT Intensity",
                    valueLabel = "${(settings.lumoLutIntensity * 100).roundToInt()}%",
                    subtitle = "Blend strength for Dual .cube 3D LUTs on LUMO portrait output",
                    value = settings.lumoLutIntensity,
                    valueRange = 0f..1f,
                    onValueChange = { v -> onUpdateSettings { s -> s.copy(lumoLutIntensity = v) } }
                )
                if (onResetLumoLuts != null) {
                    SettingsDivider()
                    Box(
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 11.dp),
                        contentAlignment = Alignment.CenterEnd
                    ) {
                        LiquidGlassCapsule(
                            darkChrome = colors.isDark,
                            modifier = Modifier.springPressClickable(pressedScale = 0.93f, onClick = onResetLumoLuts)
                        ) {
                            BasicText(
                                text = "Reset to Built-In LUMO LUTs",
                                style = typo.microTelemetry.copy(color = colors.primaryText),
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)
                            )
                        }
                    }
                }
            }

            // Hardware Readout Diagnostics Card
            SettingsCard {
                Column(
                    modifier = Modifier.fillMaxWidth().padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    BasicText(
                        text = "SENSOR TELEMETRY · CAM ${diagnostics.cameraId}",
                        style = typo.sectionHeader.copy(color = colors.sectionHeaderText)
                    )
                    DiagnosticLine("Hardware Level", diagnostics.hardwareLevelLabel)
                    DiagnosticLine("RAW_SENSOR (Default)", CameraCapabilities.formatMegapixels(diagnostics.defaultRawSize))
                    DiagnosticLine("RAW_SENSOR (Max Res)", CameraCapabilities.formatMegapixels(diagnostics.maxResRawSize))
                    DiagnosticLine("JPEG (Max Res)", CameraCapabilities.formatMegapixels(diagnostics.maxResJpegSize))
                    DiagnosticLine("ISO Range", "${diagnostics.isoRange.first} – ${diagnostics.isoRange.last}")
                    DiagnosticLine("Optics", "f/${diagnostics.physicalAperture} · ${String.format("%.1f", diagnostics.focalLengthMm)}mm native")
                    DiagnosticLine("Linear Tone Curve", if (diagnostics.supportsManualToneCurve) "Supported" else "Fallback")
                    DiagnosticLine("Pixel Array", diagnostics.pixelArraySize?.let { "${it.width}×${it.height}" } ?: "Unknown")
                    DiagnosticLine("Active Array", diagnostics.activeArraySize?.let { "${it.width}×${it.height}" } ?: "Unknown")
                    DiagnosticLine("Back / Physical IDs", "${diagnostics.allBackCameraIds.joinToString()} / ${diagnostics.physicalCameraIds.joinToString().ifEmpty { "None" }}")
                    DiagnosticLine("Max YUV Stream", diagnostics.maxYuvSize?.let { "${it.width}×${it.height}" } ?: "Unknown")
                    DiagnosticLine("Portrait Stream", diagnostics.portraitStreamClassLabel)
                    DiagnosticLine("Gravity Sensor", gravityOrientationStatus)
                    DiagnosticLine("Depth Engine", depthEngineStatus)
                    DiagnosticLine("Mask Engine", edgeSamStatus)
                    if (onOpenDiagnosticLab != null) {
                        Spacer(modifier = Modifier.height(6.dp))
                        LiquidGlassCapsule(
                            darkChrome = colors.isDark,
                            modifier = Modifier
                                .fillMaxWidth()
                                .springPressClickable(pressedScale = 0.96f, onClick = onOpenDiagnosticLab)
                        ) {
                            Box(
                                modifier = Modifier.fillMaxWidth().padding(vertical = 10.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                BasicText(
                                    text = "Open Portrait Diagnostic Lab",
                                    style = typo.capsuleLabel.copy(color = colors.primaryText)
                                )
                            }
                        }
                    }
                }
            }

            // ------------------------------------------------------------------
            // SECTION 2: 3x PORTRAIT & DEPTH
            // ------------------------------------------------------------------
            SettingsSectionHeader("3x PORTRAIT & DEPTH")
            SettingsCard {
                val apertureIdx = ApertureStops.stops.indexOf(ApertureStops.nearest(settings.defaultAperture))
                    .coerceAtLeast(0)
                SettingsSliderRow(
                    icon = VelaIcons.Aperture,
                    iconBg = Color(0xFFFFB800),
                    title = "Default Aperture",
                    valueLabel = ApertureStops.format(settings.defaultAperture),
                    subtitle = "Starting virtual lens stop when entering 3x Portrait mode",
                    value = apertureIdx.toFloat(),
                    valueRange = 0f..ApertureStops.stops.lastIndex.toFloat(),
                    onValueChange = { idxF ->
                        val stop = ApertureStops.stops[idxF.roundToInt().coerceIn(0, ApertureStops.stops.lastIndex)]
                        onUpdateSettings { s -> s.copy(defaultAperture = stop) }
                    }
                )
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.SparkGlass,
                    iconBg = Color(0xFFAF52DE),
                    title = "Edge Refinement (Hair & Glasses)",
                    valueLabel = "${(settings.edgeRefinementStrength * 100).roundToInt()}%",
                    subtitle = "Guided-filter alpha-matting strength around stray hair and ears",
                    value = settings.edgeRefinementStrength,
                    valueRange = 0f..1f,
                    onValueChange = { v ->
                        onUpdateSettings { s -> s.copy(edgeRefinementStrength = v) }
                    }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.RawSensor,
                    iconBg = Color(0xFF0A84FF),
                    title = "Save Depth Map",
                    subtitle = "Also write grayscale depth PNG to DCIM/VelaRaw",
                    checked = settings.saveDepthMap,
                    onCheckedChange = { onUpdateSettings { s -> s.copy(saveDepthMap = it) } }
                )
                SettingsDivider()
                val limitOptions = listOf(30, 60, 100)
                val limitIdx = limitOptions.indexOf(settings.portraitSessionLimit).coerceAtLeast(1)
                SettingsPillSelectorRow(
                    icon = VelaIcons.RawSensor,
                    iconBg = Color(0xFF5AC8FA),
                    title = "Editable Portrait History Cap",
                    subtitle = "Automatically prune oldest non-destructive edit sessions",
                    options = limitOptions.map { "$it" },
                    selectedIndex = limitIdx,
                    onSelect = { idx ->
                        onUpdateSettings { s -> s.copy(portraitSessionLimit = limitOptions[idx]) }
                    }
                )
                if (onClearPortraitEditData != null) {
                    SettingsDivider()
                    val mbLabel = String.format(java.util.Locale.US, "%.1f MB", portraitEditStorageBytes / (1024.0 * 1024.0))
                    Box(
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
                        contentAlignment = Alignment.CenterEnd
                    ) {
                        LiquidGlassCapsule(
                            darkChrome = colors.isDark,
                            accentTint = if (portraitEditStorageBytes > 0L) Color(0xFF7A2220) else null,
                            modifier = Modifier.springPressClickable(pressedScale = 0.94f, onClick = onClearPortraitEditData)
                        ) {
                            BasicText(
                                text = "Clear Portrait Edit Data ($mbLabel)",
                                style = typo.microTelemetry.copy(
                                    color = if (portraitEditStorageBytes > 0L) Color.White else colors.primaryText
                                ),
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)
                            )
                        }
                    }
                }
            }

            // ------------------------------------------------------------------
            // SECTION 3: CLEAR CHEM (GLASS ENGINE)
            // ------------------------------------------------------------------
            SettingsSectionHeader("CLEAR CHEM · GLASS ENGINE")

            // Live mini Liquid Glass preview updating instantaneously with sliders
            LiquidGlassSurface(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(82.dp),
                shape = RoundedCornerShape(clearChem.sheetCornerRadiusDp.dp),
                darkChrome = colors.isDark
            ) {
                Row(
                    modifier = Modifier.fillMaxSize().padding(horizontal = 20.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        LiquidGlassSurface(
                            modifier = Modifier.size(44.dp),
                            shape = RoundedCornerShape(clearChem.thumbnailCornerRadiusDp.dp),
                            darkChrome = colors.isDark,
                            active = true
                        ) {
                            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                                Image(
                                    imageVector = VelaIcons.SparkGlass,
                                    contentDescription = null,
                                    colorFilter = ColorFilter.tint(Color.White),
                                    modifier = Modifier.size(20.dp)
                                )
                            }
                        }
                        Column {
                            BasicText(
                                text = "Live Glass Specimen",
                                style = typo.itemTitle.copy(color = colors.primaryText)
                            )
                            BasicText(
                                text = "Blur ${(clearChem.blurIntensity * 100).roundToInt()}% · Rim ${(clearChem.rimHighlights * 100).roundToInt()}% · R${clearChem.sheetCornerRadiusDp.roundToInt()}",
                                style = typo.microTelemetry.copy(color = colors.secondaryText)
                            )
                        }
                    }

                    LiquidGlassCapsule(
                        darkChrome = colors.isDark,
                        modifier = Modifier.springPressClickable(pressedScale = 0.92f, onClick = onResetClearChem)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Image(
                                imageVector = VelaIcons.Reset,
                                contentDescription = "Reset glass defaults",
                                colorFilter = ColorFilter.tint(colors.primaryText),
                                modifier = Modifier.size(14.dp)
                            )
                            BasicText(
                                text = "Reset",
                                style = typo.microTelemetry.copy(color = colors.primaryText)
                            )
                        }
                    }
                }
            }

            SettingsCard {
                SettingsPillSelectorRow(
                    icon = VelaIcons.SparkGlass,
                    iconBg = Color(0xFF1C1C1E),
                    title = "Appearance Theme",
                    subtitle = "Dynamic extracts pale atmospheric tones from your latest photo",
                    options = AppThemeMode.entries.map { it.label },
                    selectedIndex = AppThemeMode.entries.indexOf(clearChem.themeMode),
                    onSelect = { idx ->
                        onUpdateClearChem { c -> c.copy(themeMode = AppThemeMode.entries[idx]) }
                    }
                )
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.Aperture,
                    iconBg = Color(0xFF5AC8FA),
                    title = "Blur Intensity",
                    valueLabel = "${(clearChem.blurIntensity * 100).roundToInt()}%",
                    subtitle = "Backdrop atmospheric diffusion behind floating surfaces",
                    value = clearChem.blurIntensity,
                    valueRange = 0f..1f,
                    onValueChange = { v -> onUpdateClearChem { c -> c.copy(blurIntensity = v) } }
                )
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.Compare,
                    iconBg = Color(0xFF6366F1),
                    title = "Surface Tint",
                    valueLabel = "${(clearChem.surfaceTint * 100).roundToInt()}%",
                    subtitle = "Translucent glass density and atmospheric color bleed",
                    value = clearChem.surfaceTint,
                    valueRange = 0f..1f,
                    onValueChange = { v -> onUpdateClearChem { c -> c.copy(surfaceTint = v) } }
                )
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.SparkGlass,
                    iconBg = Color(0xFF34C759),
                    title = "Rim Highlights",
                    valueLabel = "${(clearChem.rimHighlights * 100).roundToInt()}%",
                    subtitle = "Specular luminous border around capsules and sheets",
                    value = clearChem.rimHighlights,
                    valueRange = 0f..1f,
                    onValueChange = { v -> onUpdateClearChem { c -> c.copy(rimHighlights = v) } }
                )
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.RawSensor,
                    iconBg = Color(0xFFFF2D55),
                    title = "Lens Refraction",
                    valueLabel = "${(clearChem.lensRefraction * 100).roundToInt()}%",
                    subtitle = "AGSL caustic sheen strength across glass surfaces",
                    value = clearChem.lensRefraction,
                    valueRange = 0f..1f,
                    onValueChange = { v -> onUpdateClearChem { c -> c.copy(lensRefraction = v) } }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.SparkGlass,
                    iconBg = Color(0xFF007AFF),
                    title = "Melt Nav Bar Transition",
                    subtitle = "On: AGSL liquid morph shader · Off: lightweight GPU fade",
                    checked = clearChem.meltNavTransition,
                    onCheckedChange = { onUpdateClearChem { c -> c.copy(meltNavTransition = it) } }
                )
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.Compare,
                    iconBg = Color(0xFFFF9500),
                    title = "Thumbnail Corner Radius",
                    valueLabel = "${clearChem.thumbnailCornerRadiusDp.roundToInt()}dp",
                    subtitle = "Geometry token for photo previews and capture thumbnail",
                    value = clearChem.thumbnailCornerRadiusDp,
                    valueRange = 8f..28f,
                    onValueChange = { v -> onUpdateClearChem { c -> c.copy(thumbnailCornerRadiusDp = v) } }
                )
                SettingsDivider()
                SettingsSliderRow(
                    icon = VelaIcons.Sliders,
                    iconBg = Color(0xFFAF52DE),
                    title = "Sheet Corner Radius",
                    valueLabel = "${clearChem.sheetCornerRadiusDp.roundToInt()}dp",
                    subtitle = "Geometry token for expandable Pro drawer and glass cards",
                    value = clearChem.sheetCornerRadiusDp,
                    valueRange = 16f..36f,
                    onValueChange = { v -> onUpdateClearChem { c -> c.copy(sheetCornerRadiusDp = v) } }
                )
                SettingsDivider()
                SettingsToggleRow(
                    icon = VelaIcons.Reset,
                    iconBg = Color(0xFF30D158),
                    title = "Elastic Overscroll",
                    subtitle = "Rubber-band spring stretch-and-return on scrollable sheets",
                    checked = clearChem.elasticOverscroll,
                    onCheckedChange = { onUpdateClearChem { c -> c.copy(elasticOverscroll = it) } }
                )
            }

            Spacer(modifier = Modifier.height(24.dp))
        }
    }
}

@Composable
private fun SettingsSectionHeader(text: String) {
    BasicText(
        text = text,
        style = LocalVelaType.current.sectionHeader.copy(
            color = LocalVelaColors.current.sectionHeaderText
        ),
        modifier = Modifier.padding(start = 10.dp, top = 4.dp)
    )
}

@Composable
private fun SettingsCard(content: @Composable ColumnScope.() -> Unit) {
    val colors = LocalVelaColors.current
    val radius = LocalClearChem.current.sheetCornerRadiusDp.coerceIn(22f, 30f).dp
    LiquidGlassSurface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(radius),
        darkChrome = colors.isDark,
        borderWidth = 0.9.dp
    ) {
        Column(modifier = Modifier.fillMaxWidth(), content = content)
    }
}

@Composable
private fun SettingsDivider() {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 62.dp, end = 16.dp)
            .height(0.7.dp)
            .background(LocalVelaColors.current.cardDivider)
    )
}

@Composable
private fun SettingsIconBadge(icon: ImageVector, bgColor: Color) {
    Box(
        modifier = Modifier
            .size(34.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(bgColor),
        contentAlignment = Alignment.Center
    ) {
        Image(
            imageVector = icon,
            contentDescription = null,
            colorFilter = ColorFilter.tint(Color.White),
            modifier = Modifier.size(18.dp)
        )
    }
}

@Composable
private fun SettingsToggleRow(
    icon: ImageVector,
    iconBg: Color,
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 13.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        SettingsIconBadge(icon, iconBg)
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            BasicText(text = title, style = typo.itemTitle.copy(color = colors.primaryText))
            BasicText(text = subtitle, style = typo.itemSubtitle.copy(color = colors.secondaryText))
        }
        ExhaleToggleSwitch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

@Composable
private fun SettingsSliderRow(
    icon: ImageVector,
    iconBg: Color,
    title: String,
    valueLabel: String,
    subtitle: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit
) {
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 13.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            SettingsIconBadge(icon, iconBg)
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                BasicText(text = title, style = typo.itemTitle.copy(color = colors.primaryText))
                BasicText(text = subtitle, style = typo.itemSubtitle.copy(color = colors.secondaryText))
            }
            BasicText(text = valueLabel, style = typo.numericDial.copy(color = colors.primaryText))
        }
        GlassSlider(
            value = value,
            onValueChange = onValueChange,
            valueRange = valueRange,
            modifier = Modifier.padding(start = 46.dp)
        )
    }
}

@Composable
private fun SettingsPillSelectorRow(
    icon: ImageVector,
    iconBg: Color,
    title: String,
    subtitle: String,
    options: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit
) {
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 13.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            SettingsIconBadge(icon, iconBg)
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                BasicText(text = title, style = typo.itemTitle.copy(color = colors.primaryText))
                BasicText(text = subtitle, style = typo.itemSubtitle.copy(color = colors.secondaryText))
            }
        }
        Row(
            modifier = Modifier.fillMaxWidth().padding(start = 46.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            options.forEachIndexed { idx, label ->
                val active = idx == selectedIndex
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clip(CircleShape)
                        .background(
                            if (active) {
                                if (colors.isDark) Color.White else Color(0xFF141821)
                            } else {
                                if (colors.isDark) Color.White.copy(alpha = 0.12f) else Color(0x14000000)
                            }
                        )
                        .springPressClickable(pressedScale = 0.94f) { onSelect(idx) }
                        .padding(vertical = 8.dp),
                    contentAlignment = Alignment.Center
                ) {
                    BasicText(
                        text = label,
                        style = typo.microTelemetry.copy(
                            color = if (active) {
                                if (colors.isDark) Color(0xFF101318) else Color.White
                            } else {
                                colors.primaryText
                            }
                        )
                    )
                }
            }
        }
    }
}

@Composable
private fun DiagnosticLine(label: String, value: String) {
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.Top
    ) {
        BasicText(text = label, style = typo.itemSubtitle.copy(color = colors.secondaryText))
        BasicText(
            text = value,
            style = typo.microTelemetry.copy(
                color = colors.primaryText,
                textAlign = androidx.compose.ui.text.style.TextAlign.End
            ),
            modifier = Modifier.weight(1f).padding(start = 12.dp)
        )
    }
}

package com.velaraw.camera.ui.screens

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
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
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat
import com.velaraw.camera.data.ApertureStops
import com.velaraw.camera.data.SensorDiagnostics
import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.diagnostic.PortraitDiagnosticLab.LayerView
import com.velaraw.camera.ui.glass.DynamicAtmosphereBackground
import com.velaraw.camera.ui.glass.LiquidGlassCapsule
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.elasticOverscroll
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.LocalVelaColors
import com.velaraw.camera.ui.theme.LocalVelaType
import com.velaraw.camera.ui.theme.VelaIcons

/**
 * Developer-only Portrait Diagnostic Lab styled strictly with Exhale Liquid Glass (zero Material):
 * - 9 computational layer views + EdgeSAM tap-point & negative background prompt overlay.
 * - A/B toggle against the legacy single-pass golden-angle disc renderer.
 * - 100% / 200% / 300% actual nearest-neighbor 1:1 crop inspector for GCam detail benchmarking.
 * - HDR+ burst counts, PSF/chroma/micro/EdgeSAM/LUMO timings, 48-zone WB grid, and verified dual output paths.
 */
@Composable
fun DiagnosticLabScreen(
    diagnostics: SensorDiagnostics,
    atmosphereBitmap: Bitmap?,
    onBack: () -> Unit,
    modifier: Modifier = Modifier
) {
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    val clearChem = LocalClearChem.current
    val snapshot by PortraitDiagnosticLab.latest.collectAsState()
    val view = LocalView.current

    SideEffect {
        val window = (view.context as? android.app.Activity)?.window
        if (window != null) {
            WindowCompat.getInsetsController(window, view).isAppearanceLightStatusBars = !colors.isDark
        }
    }

    var selectedView by remember { mutableStateOf(LayerView.FINAL_BOKEH) }
    var compareLegacyAb by remember { mutableStateOf(false) }
    var zoomCropFactor by remember { mutableIntStateOf(1) }

    Box(modifier = modifier.fillMaxSize()) {
        DynamicAtmosphereBackground(sourceBitmap = atmosphereBitmap)

        Column(
            modifier = Modifier
                .fillMaxSize()
                .elasticOverscroll(clearChem.elasticOverscroll)
                .verticalScroll(rememberScrollState())
                .statusBarsPadding()
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            // Header
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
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
                Column(modifier = Modifier.weight(1f)) {
                    BasicText(
                        text = "Portrait Diagnostic Lab",
                        style = typo.displayTitle.copy(color = colors.primaryText)
                    )
                    BasicText(
                        text = "Depth Pro · SAM 2.1 · Dual .cube LUTs · 1:1",
                        style = typo.itemSubtitle.copy(color = colors.secondaryText)
                    )
                }
            }

            if (snapshot == null) {
                LiquidGlassSurface(
                    shape = RoundedCornerShape(clearChem.sheetCornerRadiusDp.dp),
                    darkChrome = colors.isDark,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.fillMaxWidth().padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        BasicText(
                            text = "No Portrait Capture Yet",
                            style = typo.itemTitle.copy(color = colors.primaryText)
                        )
                        BasicText(
                            text = "Shoot one photo in 3x PORTRAIT mode to inspect Depth Pro 1536px / SAM 2.1 Small layers, peak RAM MB, active .cube LUTs, legacy A/B bokeh, and 100%–300% zoom crops.",
                            style = typo.itemSubtitle.copy(
                                color = colors.secondaryText,
                                textAlign = TextAlign.Center
                            )
                        )
                    }
                }

                // Always show sensor audit card even before first portrait shot
                SensorAuditSummaryCard(diagnostics)
                return@Column
            }

            val snap = snapshot!!

            // 9-View Horizontal Pill Selector
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                LayerView.entries.forEach { layer ->
                    val active = layer == selectedView && !compareLegacyAb
                    LiquidGlassCapsule(
                        darkChrome = colors.isDark,
                        active = active,
                        modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                            compareLegacyAb = false
                            selectedView = layer
                        }
                    ) {
                        BasicText(
                            text = layer.shortLabel,
                            style = typo.microTelemetry.copy(
                                color = if (active) Color.White else colors.primaryText
                            ),
                            modifier = Modifier.padding(horizontal = 13.dp, vertical = 8.dp)
                        )
                    }
                }
            }

            // A/B Toggle & 100%/200%/300% Crop Controls
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                LiquidGlassCapsule(
                    darkChrome = colors.isDark,
                    active = compareLegacyAb,
                    accentTint = if (compareLegacyAb) Color(0xFF9C4B16) else null,
                    modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                        compareLegacyAb = !compareLegacyAb
                    }
                ) {
                    BasicText(
                        text = if (compareLegacyAb) "A/B: LEGACY DISC" else "Compare Legacy A/B",
                        style = typo.microTelemetry.copy(
                            color = if (compareLegacyAb) Color.White else colors.primaryText
                        ),
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                    )
                }

                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(1 to "100%", 2 to "200%", 3 to "300%").forEach { (factor, label) ->
                        val active = zoomCropFactor == factor
                        LiquidGlassCapsule(
                            darkChrome = colors.isDark,
                            active = active,
                            modifier = Modifier.springPressClickable(pressedScale = 0.93f) {
                                zoomCropFactor = factor
                            }
                        ) {
                            BasicText(
                                text = label,
                                style = typo.microTelemetry.copy(
                                    color = if (active) Color.White else colors.primaryText
                                ),
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp)
                            )
                        }
                    }
                }
            }

            // Main Viewer Card
            val displayBitmap: Bitmap? = when {
                compareLegacyAb -> snap.legacyAbThumb
                selectedView == LayerView.ORIGINAL -> snap.originalThumb
                selectedView == LayerView.RESOLUTION -> snap.originalThumb
                selectedView == LayerView.RAW_DEPTH -> snap.rawDepthBmp
                selectedView == LayerView.REFINED_DEPTH -> snap.refinedDepthBmp
                selectedView == LayerView.SUBJECT_CONF -> snap.subjectConfBmp
                selectedView == LayerView.ALPHA_MATTE -> snap.alphaMatteBmp
                selectedView == LayerView.FOCAL_PLANE -> snap.focalPlaneBmp
                selectedView == LayerView.COC_MAP -> snap.cocBmp
                selectedView == LayerView.FINAL_BOKEH -> snap.finalBokehThumb
                else -> snap.finalBokehThumb
            }

            LiquidGlassSurface(
                shape = RoundedCornerShape(clearChem.thumbnailCornerRadiusDp.coerceAtLeast(16f).dp),
                darkChrome = true,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.fillMaxWidth().padding(10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (displayBitmap != null && !displayBitmap.isRecycled) {
                        val cropped = remember(displayBitmap, zoomCropFactor) {
                            if (zoomCropFactor <= 1) displayBitmap
                            else PortraitDiagnosticLab.extractActualZoomCrop(displayBitmap, zoomCropFactor)
                        }
                        val imgBmp = remember(cropped) { cropped.asImageBitmap() }
                        val aspect = (cropped.width.toFloat() / cropped.height.coerceAtLeast(1)).coerceIn(0.6f, 1.8f)
                        val showPromptOverlay = zoomCropFactor == 1 && !compareLegacyAb &&
                            (selectedView == LayerView.ORIGINAL || selectedView == LayerView.ALPHA_MATTE)
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .aspectRatio(aspect)
                                .clip(RoundedCornerShape(14.dp))
                                .background(Color.Black),
                            contentAlignment = Alignment.Center
                        ) {
                            Image(
                                bitmap = imgBmp,
                                contentDescription = selectedView.shortLabel,
                                contentScale = ContentScale.Fit,
                                filterQuality = if (zoomCropFactor > 1) FilterQuality.None else FilterQuality.Medium,
                                modifier = Modifier.fillMaxSize()
                            )
                            if (showPromptOverlay) {
                                Canvas(modifier = Modifier.fillMaxSize()) {
                                    // Green crosshair = SAM 2.1 positive prompt (label = 1)
                                    snap.positivePromptNorm?.let { (px, py) ->
                                        val cx = px * size.width
                                        val cy = py * size.height
                                        drawCircle(color = Color(0xFF34C759), radius = 14f, center = Offset(cx, cy), style = Stroke(width = 3f))
                                        drawLine(Color(0xFF34C759), Offset(cx - 22f, cy), Offset(cx + 22f, cy), strokeWidth = 3f)
                                        drawLine(Color(0xFF34C759), Offset(cx, cy - 22f), Offset(cx, cy + 22f), strokeWidth = 3f)
                                    }
                                    // Red rings = Depth Pro negative background prompts (label = 0)
                                    snap.negativePromptsNorm.forEach { (nx, ny) ->
                                        val bx = nx * size.width
                                        val by = ny * size.height
                                        drawCircle(color = Color(0xFFFF453A), radius = 9f, center = Offset(bx, by), style = Stroke(width = 2.5f))
                                    }
                                }
                            }
                        }
                    } else {
                        Box(
                            modifier = Modifier.fillMaxWidth().height(200.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            BasicText(
                                text = "Layer unavailable (model or segmentation inactive)",
                                style = typo.itemSubtitle.copy(color = Color.White.copy(alpha = 0.7f))
                            )
                        }
                    }
                    val overlayHint = if (!compareLegacyAb && (selectedView == LayerView.ORIGINAL || selectedView == LayerView.ALPHA_MATTE) && snap.positivePromptNorm != null) {
                        " · Green=SAM 2.1 tap (+1), Red=Depth bg (-0)"
                    } else ""
                    BasicText(
                        text = if (compareLegacyAb) {
                            "A/B Legacy View: Previous single-pass 20-tap golden-angle disc kernel (shows streaks/halos)."
                        } else {
                            "${selectedView.shortLabel}: ${selectedView.description}$overlayHint"
                        },
                        style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.8f)),
                        modifier = Modifier.padding(horizontal = 4.dp)
                    )
                }
            }

            // Honest Resolution, SAM 2.1, Depth Pro, 48-Zone WB, Dual .cube LUT & Output Audit Card
            val t = snap.timings
            LiquidGlassSurface(
                shape = RoundedCornerShape(22.dp),
                darkChrome = colors.isDark,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    BasicText("DEPTH PRO 2-S, SAM 2.1 & DUAL LUT AUDIT", style = typo.sectionHeader.copy(color = colors.sectionHeaderText))
                    LabRow("Classification", snap.resolutionClass.badge)
                    LabRow("Source Stream", snap.sourceResolutionLabel)
                    LabRow("Output Canvas", snap.outputResolutionLabel)
                    LabRow(
                        "HDR+ Burst & Boost",
                        "${t.framesMerged.coerceAtLeast(snap.framesMerged)}+${t.hdrShortFramesMerged} merged / ${t.framesRejected} rej · boost ${t.postRawSensitivityBoost}"
                    )
                    if (snap.fallbackReason != null) {
                        LabRow("Fallbacks / Notes", snap.fallbackReason)
                    }
                    LabRow("Focal Depth z", String.format(java.util.Locale.US, "%.3f", snap.focalDepth))
                    LabRow("Aperture", "Used ${ApertureStops.format(snap.appliedAperture)} · Rec ${ApertureStops.format(snap.recommendedAperture)}")
                    LabRow("Gravity Lock", snap.orientationSummary)
                    LabRow("Depth Engine", snap.depthEngineTelemetry)
                    if (t.depthPro2FocalPx > 0f) {
                        LabRow("Depth Pro 2-S Focal", String.format(java.util.Locale.US, "%.0f px", t.depthPro2FocalPx))
                    }
                    LabRow("Segmentation Engine", "${snap.edgeSamTelemetry} · cov ${String.format(java.util.Locale.US, "%.1f%%", t.sam2MaskCoveragePct)}")
                    snap.positivePromptNorm?.let { (px, py) ->
                        LabRow("Tap Prompt (+1)", String.format(java.util.Locale.US, "(%.3f, %.3f) · %d bg (-0)", px, py, snap.negativePromptsNorm.size))
                    }
                    if (snap.peakMemoryReport.isNotBlank()) {
                        LabRow("Peak RAM / Phase", snap.peakMemoryReport)
                    }
                    LabRow("48-Zone WB Grid", snap.wbGridTelemetry)
                    LabRow("Subject .cube LUT", snap.subjectLutName.ifBlank { t.subjectLutName }.ifBlank { "Built-in HNCS" })
                    LabRow("Background .cube LUT", snap.backgroundLutName.ifBlank { t.backgroundLutName }.ifBlank { "Built-in Hasselblad" })
                    LabRow("RAW vs LUMO ΔRGB", String.format(java.util.Locale.US, "%.4f mean", t.rawVsLumoMeanDelta))
                    snap.rawOutputInfo?.let { LabRow("RAW Portrait", it) }
                    snap.lumoOutputInfo?.let { LabRow("LUMO Portrait", it) }
                }
            }

            // Performance Breakdown Card
            LiquidGlassSurface(
                shape = RoundedCornerShape(22.dp),
                darkChrome = colors.isDark,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    BasicText("STAGE TIMINGS (MEASURED ON DEVICE)", style = typo.sectionHeader.copy(color = colors.sectionHeaderText))
                    LabRow("Camera2 Capture", "${t.captureMs} ms")
                    LabRow("RAW DNG Save", "${t.rawSaveMs} ms")
                    LabRow("Fast Preview Ready", "${t.previewReadyMs} ms")
                    LabRow("HDR+ Bayer Merge/Demosaic", "${t.srMergeMs} ms")
                    LabRow("PSF Deconvolution", "${t.psfDeconvMs} ms")
                    LabRow("YCbCr Chroma Denoise", "${t.chromaDenoiseMs} ms")
                    LabRow("Upscale + Micro-Contrast", "${t.microContrastMs} ms")
                    LabRow("Depth Inference (${t.depthBackendLabel})", "${t.depthInferenceMs} ms")
                    if (t.sam2EncoderMs > 0L || t.sam2DecoderMs > 0L) {
                        LabRow("SAM 2.1 encoder.onnx", "${t.sam2EncoderMs} ms")
                        LabRow("SAM 2.1 decoder.onnx", "${t.sam2DecoderMs} ms")
                    } else {
                        LabRow("ML Kit Fallback Seg", "${t.segmentationMs} ms")
                    }
                    LabRow("RGB Guided Filter", "${t.guidedFilterMs} ms")
                    LabRow("CoC Computation", "${t.cocMs} ms")
                    LabRow("Bokeh (${t.bokehBackendLabel})", "${t.bokehRenderMs} ms")
                    LabRow("Dual LUT (${t.lutBackendLabel})", "${t.lumoGradeMs} ms")
                    LabRow("Concurrent JPEG Save", "${t.encodeAndSaveMs} ms")
                    LabRow("Total Final Wall Time", String.format(java.util.Locale.US, "%.2f s", t.totalFinalMs / 1000f))
                    LabRow("Thermal State", t.thermalStatusLabel)
                }
            }

            SensorAuditSummaryCard(diagnostics)
            Spacer(modifier = Modifier.height(20.dp))
        }
    }
}

@Composable
private fun SensorAuditSummaryCard(diagnostics: SensorDiagnostics) {
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    LiquidGlassSurface(
        shape = RoundedCornerShape(22.dp),
        darkChrome = colors.isDark,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
            BasicText("HARDWARE CAPABILITY AUDIT", style = typo.sectionHeader.copy(color = colors.sectionHeaderText))
            LabRow("Pixel Array", diagnostics.pixelArraySize?.let { "${it.width}×${it.height}" } ?: "Unknown")
            LabRow("Active Array", diagnostics.activeArraySize?.let { "${it.width}×${it.height}" } ?: "Unknown")
            LabRow("Back / Physical IDs", "${diagnostics.allBackCameraIds.joinToString()} / ${diagnostics.physicalCameraIds.joinToString().ifEmpty { "None" }}")
            LabRow("Max YUV Stream", diagnostics.maxYuvSize?.let { "${it.width}×${it.height}" } ?: "Unknown")
            LabRow("Focal Lengths", diagnostics.availableFocalLengthsMm.joinToString { String.format(java.util.Locale.US, "%.1fmm", it) }.ifEmpty { "--" })
            LabRow("Portrait Stream Class", diagnostics.portraitStreamClassLabel)
        }
    }
}

@Composable
private fun LabRow(label: String, value: String) {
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
                textAlign = TextAlign.End
            ),
            modifier = Modifier.weight(1f).padding(start = 10.dp)
        )
    }
}

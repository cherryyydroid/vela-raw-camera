package com.velaraw.camera.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.dp
import com.velaraw.camera.data.ManualControlsState
import com.velaraw.camera.data.MeteringMode
import com.velaraw.camera.data.SensorDiagnostics
import com.velaraw.camera.data.ShutterStops
import com.velaraw.camera.ui.glass.GlassSlider
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.LocalVelaType
import kotlin.math.roundToInt

/**
 * Floating 28dp (configurable via Clear Chem `sheetCornerRadiusDp`) Liquid Glass sheet
 * exposing ISO, Shutter Speed (1/4000s–1s), Manual Focus, White Balance Kelvin, and Metering.
 */
@Composable
fun ProControlsSheet(
    manual: ManualControlsState,
    diagnostics: SensorDiagnostics,
    liveIso: Int,
    liveShutterNs: Long,
    onUpdateManual: ((ManualControlsState) -> ManualControlsState) -> Unit,
    onResetAll: () -> Unit,
    modifier: Modifier = Modifier
) {
    val clearChem = LocalClearChem.current
    val typo = LocalVelaType.current
    val haptic = LocalHapticFeedback.current
    val sheetShape = RoundedCornerShape(clearChem.sheetCornerRadiusDp.dp)

    val isoMin = diagnostics.isoRange.first.coerceAtLeast(50).toFloat()
    val isoMax = diagnostics.isoRange.last.coerceAtLeast(800).toFloat()
    val shutterStops = ShutterStops.stopsNs.filter {
        it in diagnostics.minExposureNs..diagnostics.maxExposureNs.coerceAtLeast(1_000_000_000L)
    }.ifEmpty { ShutterStops.stopsNs }

    val focusMax = diagnostics.minFocusDistance.coerceAtLeast(1f)

    LiquidGlassSurface(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 14.dp),
        shape = sheetShape,
        darkChrome = true,
        borderWidth = 1.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 18.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            // Header row + Reset pill
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                BasicText(
                    text = "MANUAL OPTICS",
                    style = typo.sectionHeader.copy(color = Color.White.copy(alpha = 0.72f))
                )
                Box(
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.14f))
                        .springPressClickable(pressedScale = 0.92f) {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            onResetAll()
                        }
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                ) {
                    BasicText(
                        text = "AUTO ALL",
                        style = typo.microTelemetry.copy(color = Color(0xFFF6D365))
                    )
                }
            }

            // ISO Row
            ProSliderRow(
                label = "ISO",
                valueText = manual.manualIso?.toString() ?: "AUTO ($liveIso)",
                isManual = manual.manualIso != null,
                onTapLabel = {
                    onUpdateManual { state ->
                        state.copy(manualIso = if (state.manualIso != null) null else liveIso.coerceIn(isoMin.toInt(), isoMax.toInt()))
                    }
                },
                sliderValue = (manual.manualIso?.toFloat() ?: liveIso.toFloat()).coerceIn(isoMin, isoMax),
                valueRange = isoMin..isoMax,
                onValueChange = { v ->
                    val rounded = ((v / 25f).roundToInt() * 25).coerceIn(isoMin.toInt(), isoMax.toInt())
                    onUpdateManual { it.copy(manualIso = rounded) }
                }
            )

            // Shutter Speed Row (1/4000s up to 1s)
            val currentShutterIdx = manual.manualShutterNs?.let { ns ->
                shutterStops.indices.minByOrNull { kotlin.math.abs(shutterStops[it] - ns) } ?: 0
            } ?: shutterStops.indices.minByOrNull { kotlin.math.abs(shutterStops[it] - liveShutterNs) } ?: 0

            ProSliderRow(
                label = "SHUTTER",
                valueText = manual.manualShutterNs?.let { ShutterStops.format(it) }
                    ?: "AUTO (${ShutterStops.format(liveShutterNs)})",
                isManual = manual.manualShutterNs != null,
                onTapLabel = {
                    onUpdateManual { state ->
                        state.copy(manualShutterNs = if (state.manualShutterNs != null) null else shutterStops[currentShutterIdx])
                    }
                },
                sliderValue = currentShutterIdx.toFloat(),
                valueRange = 0f..shutterStops.lastIndex.coerceAtLeast(1).toFloat(),
                onValueChange = { idxF ->
                    val idx = idxF.roundToInt().coerceIn(0, shutterStops.lastIndex)
                    onUpdateManual { it.copy(manualShutterNs = shutterStops[idx]) }
                }
            )

            // Manual Focus Row
            ProSliderRow(
                label = "FOCUS",
                valueText = manual.manualFocusDistance?.let {
                    if (it <= 0.08f) "∞ INF" else String.format("%.1f D", it)
                } ?: "AUTO AF",
                isManual = manual.manualFocusDistance != null,
                onTapLabel = {
                    onUpdateManual { state ->
                        state.copy(manualFocusDistance = if (state.manualFocusDistance != null) null else 1.2f.coerceAtMost(focusMax))
                    }
                },
                sliderValue = (manual.manualFocusDistance ?: 0f).coerceIn(0f, focusMax),
                valueRange = 0f..focusMax,
                onValueChange = { dist ->
                    onUpdateManual { it.copy(manualFocusDistance = dist) }
                }
            )

            // White Balance Kelvin Row
            ProSliderRow(
                label = "WB KELVIN",
                valueText = manual.manualWbKelvin?.let { "${it}K" } ?: "AUTO WB",
                isManual = manual.manualWbKelvin != null,
                onTapLabel = {
                    onUpdateManual { state ->
                        state.copy(manualWbKelvin = if (state.manualWbKelvin != null) null else 5200)
                    }
                },
                sliderValue = (manual.manualWbKelvin ?: 5200).toFloat(),
                valueRange = 2500f..8000f,
                onValueChange = { k ->
                    val stepped = ((k / 100f).roundToInt() * 100).coerceIn(2500, 8000)
                    onUpdateManual { it.copy(manualWbKelvin = stepped) }
                }
            )

            // Metering Mode Capsule Row
            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                BasicText(
                    text = "METERING",
                    style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f))
                )
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    MeteringMode.entries.forEach { mode ->
                        val active = mode == manual.meteringMode
                        Box(
                            modifier = Modifier
                                .clip(CircleShape)
                                .background(
                                    if (active) Color.White.copy(alpha = 0.24f) else Color.White.copy(alpha = 0.08f)
                                )
                                .border(
                                    width = 0.7.dp,
                                    color = if (active) Color(0xFFF6D365).copy(alpha = 0.85f) else Color.White.copy(alpha = 0.14f),
                                    shape = CircleShape
                                )
                                .springPressClickable(pressedScale = 0.92f) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onUpdateManual { it.copy(meteringMode = mode) }
                                }
                                .padding(horizontal = 11.dp, vertical = 5.dp)
                        ) {
                            BasicText(
                                text = mode.label,
                                style = typo.microTelemetry.copy(
                                    color = if (active) Color(0xFFF6D365) else Color.White.copy(alpha = 0.78f)
                                )
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ProSliderRow(
    label: String,
    valueText: String,
    isManual: Boolean,
    onTapLabel: () -> Unit,
    sliderValue: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit
) {
    val typo = LocalVelaType.current
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            BasicText(
                text = label,
                style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.68f))
            )
            BasicText(
                text = valueText,
                style = typo.microTelemetry.copy(
                    color = if (isManual) Color(0xFFF6D365) else Color.White.copy(alpha = 0.88f)
                ),
                modifier = Modifier.springPressClickable(pressedScale = 0.92f) { onTapLabel() }
            )
        }
        GlassSlider(
            value = sliderValue,
            onValueChange = onValueChange,
            valueRange = valueRange,
            activeColor = if (isManual) Color(0xFFF6D365) else Color.White.copy(alpha = 0.85f),
            trackColor = Color.White.copy(alpha = 0.20f),
            thumbSize = 18.dp
        )
    }
}

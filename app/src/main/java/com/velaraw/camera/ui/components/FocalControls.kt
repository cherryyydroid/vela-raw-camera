package com.velaraw.camera.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.dp
import com.velaraw.camera.data.ApertureStops
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.ui.glass.LiquidGlassCapsule
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.LocalVelaType
import kotlin.math.roundToInt

/**
 * Floating glass focal length capsule (`1x` | `2x` | `3x`) and gliding translucent
 * f-stop glass dial (`f/1.4`–`f/16`) shown cleanly above it in `3x PORTRAIT` mode.
 */
@Composable
fun FocalAndApertureControls(
    selectedPreset: FocalPreset,
    isPortraitMode: Boolean,
    virtualAperture: Float,
    onSelectPreset: (FocalPreset) -> Unit,
    onApertureChange: (Float) -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier,
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        AnimatedVisibility(
            visible = isPortraitMode,
            enter = fadeIn(spring(stiffness = Spring.StiffnessMediumLow)) +
                scaleIn(initialScale = 0.88f, animationSpec = spring(dampingRatio = Spring.DampingRatioMediumBouncy)),
            exit = fadeOut(spring(stiffness = Spring.StiffnessMedium)) +
                scaleOut(targetScale = 0.9f)
        ) {
            ApertureGlassDial(
                aperture = virtualAperture,
                onApertureChange = onApertureChange
            )
        }

        FocalGlassCapsule(
            selectedPreset = selectedPreset,
            isPortraitMode = isPortraitMode,
            onSelectPreset = onSelectPreset
        )
    }
}

@Composable
private fun FocalGlassCapsule(
    selectedPreset: FocalPreset,
    isPortraitMode: Boolean,
    onSelectPreset: (FocalPreset) -> Unit
) {
    val typo = LocalVelaType.current
    val clearChem = LocalClearChem.current
    val haptic = LocalHapticFeedback.current
    val presets = remember(isPortraitMode) {
        if (isPortraitMode) listOf(FocalPreset.STANDARD_2X, FocalPreset.PORTRAIT_3X)
        else listOf(FocalPreset.WIDE_1X, FocalPreset.STANDARD_2X, FocalPreset.PORTRAIT_3X)
    }
    val selectedIndex = presets.indexOf(selectedPreset).coerceAtLeast(0)
    val pillWidth = 54.dp
    val indicatorOffset by animateDpAsState(
        targetValue = pillWidth * selectedIndex,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioLowBouncy,
            stiffness = Spring.StiffnessMedium
        ),
        label = "focal_indicator"
    )

    LiquidGlassCapsule(
        modifier = Modifier
            .height(38.dp)
            .width(pillWidth * presets.size + 8.dp),
        darkChrome = true
    ) {
        Box(modifier = Modifier.fillMaxWidth().fillMaxHeight().padding(4.dp)) {
            Box(
                modifier = Modifier
                    .offset(x = indicatorOffset)
                    .width(pillWidth)
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(Color(0xB8090C12))
                    .border(
                        width = 0.8.dp,
                        brush = Brush.linearGradient(
                            listOf(
                                Color.White.copy(alpha = 0.45f * clearChem.rimHighlights),
                                Color.White.copy(alpha = 0.12f * clearChem.rimHighlights)
                            )
                        ),
                        shape = CircleShape
                    )
            )

            Row(modifier = Modifier.fillMaxWidth().fillMaxHeight()) {
                presets.forEach { preset ->
                    val selected = preset == selectedPreset
                    Box(
                        modifier = Modifier
                            .width(pillWidth)
                            .fillMaxHeight()
                            .springPressClickable(pressedScale = 0.9f) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onSelectPreset(preset)
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        BasicText(
                            text = if (selected) "${preset.label}" else "${preset.label}",
                            style = typo.capsuleLabel.copy(
                                color = if (selected) Color(0xFFF6D365) else Color.White.copy(alpha = 0.85f)
                            )
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ApertureGlassDial(
    aperture: Float,
    onApertureChange: (Float) -> Unit
) {
    val typo = LocalVelaType.current
    val haptic = LocalHapticFeedback.current
    val stops = ApertureStops.stops
    var dragAccum by remember { mutableFloatStateOf(0f) }
    val currentIndex = stops.indexOf(ApertureStops.nearest(aperture)).coerceAtLeast(0)

    LiquidGlassCapsule(
        modifier = Modifier
            .height(34.dp)
            .width(236.dp)
            .pointerInput(currentIndex) {
                detectHorizontalDragGestures(
                    onDragStart = { dragAccum = 0f },
                    onHorizontalDrag = { change, dragAmount ->
                        change.consume()
                        dragAccum += dragAmount
                        val stepPx = 30f
                        if (kotlin.math.abs(dragAccum) >= stepPx) {
                            val dir = if (dragAccum < 0) 1 else -1
                            dragAccum = 0f
                            val nextIdx = (currentIndex + dir).coerceIn(0, stops.lastIndex)
                            if (nextIdx != currentIndex) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onApertureChange(stops[nextIdx])
                            }
                        }
                    }
                )
            },
        darkChrome = true
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .fillMaxHeight()
                .padding(horizontal = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            BasicText(
                text = "DEPTH",
                style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.56f))
            )

            // Subtle optical aperture ticks centered on active stop
            Row(
                horizontalArrangement = Arrangement.spacedBy(5.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                stops.forEachIndexed { idx, stop ->
                    val dist = kotlin.math.abs(idx - currentIndex)
                    val tickH = when (dist) {
                        0 -> 14.dp
                        1 -> 10.dp
                        else -> 6.dp
                    }
                    val tickColor = if (dist == 0) Color(0xFFF6D365) else Color.White.copy(alpha = 0.45f)
                    Box(
                        modifier = Modifier
                            .width(2.dp)
                            .height(tickH)
                            .clip(CircleShape)
                            .background(tickColor)
                            .springPressClickable(pressedScale = 0.85f) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onApertureChange(stop)
                            }
                    )
                }
            }

            BasicText(
                text = ApertureStops.format(stops[currentIndex]),
                style = typo.numericDial.copy(color = Color(0xFFF6D365))
            )
        }
    }
}

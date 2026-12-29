package com.velaraw.camera.ui.components

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.Image
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import com.velaraw.camera.data.CapturedPhoto
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.VelaIcons

/**
 * Iconic iOS-inspired floating capture row:
 * - Left: Rounded-square (`thumbnailCornerRadiusDp`, default 16dp) last photo thumbnail inside luminous rim
 * - Center: Double-ring luminous glass/white tactile shutter with spring compression + progress arc
 * - Right: Translucent circular Pro Controls toggle
 */
@Composable
fun MainCaptureRow(
    lastPhoto: CapturedPhoto?,
    isCapturing: Boolean,
    isProDrawerOpen: Boolean,
    onOpenGallery: () -> Unit,
    onShutterClick: () -> Unit,
    onToggleProDrawer: () -> Unit,
    modifier: Modifier = Modifier
) {
    val clearChem = LocalClearChem.current
    val haptic = LocalHapticFeedback.current
    val thumbShape = RoundedCornerShape(clearChem.thumbnailCornerRadiusDp.dp)

    Row(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 32.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        // Left: Last captured photo rounded-square thumbnail inside luminous glass rim
        LiquidGlassSurface(
            modifier = Modifier
                .size(54.dp)
                .springPressClickable(pressedScale = 0.90f) {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    onOpenGallery()
                },
            shape = thumbShape,
            darkChrome = true,
            borderWidth = 1.2.dp
        ) {
            if (lastPhoto != null) {
                AsyncImage(
                    model = lastPhoto.previewUri,
                    contentDescription = "Latest photo preview",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize().clip(thumbShape)
                )
            } else {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(Color.White.copy(alpha = 0.06f)),
                    contentAlignment = Alignment.Center
                ) {
                    Image(
                        imageVector = VelaIcons.Aperture,
                        contentDescription = "No captures yet",
                        colorFilter = ColorFilter.tint(Color.White.copy(alpha = 0.50f)),
                        modifier = Modifier.size(22.dp)
                    )
                }
            }
        }

        // Center: Iconic double-ring luminous shutter button
        TactileShutterButton(
            isCapturing = isCapturing,
            onClick = {
                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                onShutterClick()
            }
        )

        // Right: Translucent circular Pro Controls toggle
        LiquidGlassSurface(
            modifier = Modifier
                .size(54.dp)
                .springPressClickable(pressedScale = 0.90f) {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    onToggleProDrawer()
                },
            shape = CircleShape,
            darkChrome = true,
            active = isProDrawerOpen,
            borderWidth = 1.1.dp
        ) {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Image(
                    imageVector = VelaIcons.Sliders,
                    contentDescription = "Pro manual controls",
                    colorFilter = ColorFilter.tint(
                        if (isProDrawerOpen) Color(0xFFF6D365) else Color.White
                    ),
                    modifier = Modifier.size(22.dp)
                )
            }
        }
    }
}

@Composable
private fun TactileShutterButton(
    isCapturing: Boolean,
    onClick: () -> Unit
) {
    val interactionSource = remember { MutableInteractionSource() }
    val isPressed by interactionSource.collectIsPressedAsState()

    val innerScale by animateFloatAsState(
        targetValue = when {
            isCapturing -> 0.72f
            isPressed -> 0.85f
            else -> 1f
        },
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioMediumBouncy,
            stiffness = Spring.StiffnessHigh
        ),
        label = "shutter_inner_scale"
    )

    val outerScale by animateFloatAsState(
        targetValue = if (isPressed) 0.95f else 1f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioLowBouncy,
            stiffness = Spring.StiffnessMedium
        ),
        label = "shutter_outer_scale"
    )

    val infiniteTransition = rememberInfiniteTransition(label = "capture_spin")
    val spinAngle by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = 360f,
        animationSpec = infiniteRepeatable(
            animation = tween(900, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "spin_deg"
    )

    Box(
        modifier = Modifier
            .size(82.dp)
            .graphicsLayer {
                scaleX = outerScale
                scaleY = outerScale
            }
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                enabled = !isCapturing,
                onClick = onClick
            ),
        contentAlignment = Alignment.Center
    ) {
        // Outer luminous glass ring
        Box(
            modifier = Modifier
                .fillMaxSize()
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.08f))
                .border(
                    width = 3.2.dp,
                    brush = Brush.linearGradient(
                        listOf(
                            Color.White.copy(alpha = 0.98f),
                            Color.White.copy(alpha = 0.70f),
                            Color.White.copy(alpha = 0.90f)
                        )
                    ),
                    shape = CircleShape
                )
        )

        // Inner pure white shutter disc with spring compression
        Box(
            modifier = Modifier
                .size(64.dp)
                .graphicsLayer {
                    scaleX = innerScale
                    scaleY = innerScale
                }
                .clip(CircleShape)
                .background(
                    if (isCapturing) Color.White.copy(alpha = 0.72f) else Color.White
                )
        )

        // Animated capture progress halo during RAW burst / 64MP / depth bokeh processing
        if (isCapturing) {
            Canvas(modifier = Modifier.fillMaxSize().padding(2.dp)) {
                drawArc(
                    color = Color(0xFFF6D365),
                    startAngle = spinAngle,
                    sweepAngle = 110f,
                    useCenter = false,
                    style = Stroke(width = 3.2.dp.toPx(), cap = StrokeCap.Round)
                )
            }
        }
    }
}

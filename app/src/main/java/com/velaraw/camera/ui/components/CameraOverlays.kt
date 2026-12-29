package com.velaraw.camera.ui.components

import android.graphics.Bitmap
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import com.velaraw.camera.data.AspectRatioMode
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.theme.LocalVelaType

/**
 * Displays live Sobel focus peaking & highlight-clipping zebra overlays computed on background thread.
 */
@Composable
fun AnalysisOverlayLayer(
    overlayBitmap: Bitmap?,
    modifier: Modifier = Modifier
) {
    if (overlayBitmap == null || overlayBitmap.isRecycled) return
    val imageBitmap = remember(overlayBitmap) { overlayBitmap.asImageBitmap() }
    Image(
        bitmap = imageBitmap,
        contentDescription = null,
        contentScale = ContentScale.Crop,
        modifier = modifier.fillMaxSize()
    )
}

/**
 * Cinema framing letterbox guides (`4:3`, `16:9`, `2.35:1`) and optional hairline rule-of-thirds grid.
 */
@Composable
fun CinemaFramingGuideOverlay(
    aspectRatioMode: AspectRatioMode,
    showGrid: Boolean,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.fillMaxSize()) {
        val w = size.width
        val h = size.height

        // Calculate framed rectangle inside portrait viewfinder matching the requested aspect guide.
        val portraitTargetRatio = 1f / aspectRatioMode.ratio
        val viewRatio = w / h.coerceAtLeast(1f)
        val frameW: Float
        val frameH: Float

        if (aspectRatioMode == AspectRatioMode.RATIO_4_3) {
            frameW = w
            frameH = h
        } else if (portraitTargetRatio < viewRatio) {
            // Narrower vertical frame (e.g., cinema vertical guide) or horizontal widescreen frame:
            // Show classic cinema letterbox bars horizontally across the 4:3 sensor frame.
            frameW = w
            frameH = (w / aspectRatioMode.ratio).coerceAtMost(h)
        } else {
            frameW = w
            frameH = (w / aspectRatioMode.ratio).coerceAtMost(h)
        }

        val left = (w - frameW) / 2f
        val top = (h - frameH) / 2f

        if (aspectRatioMode != AspectRatioMode.RATIO_4_3) {
            val maskColor = Color.Black.copy(alpha = 0.56f)
            if (top > 1f) {
                drawRect(maskColor, Offset.Zero, Size(w, top))
                drawRect(maskColor, Offset(0f, top + frameH), Size(w, h - (top + frameH)))
            }
            if (left > 1f) {
                drawRect(maskColor, Offset(0f, top), Size(left, frameH))
                drawRect(maskColor, Offset(left + frameW, top), Size(w - (left + frameW), frameH))
            }
            // Delicate hairline cinema border
            drawRect(
                color = Color.White.copy(alpha = 0.34f),
                topLeft = Offset(left, top),
                size = Size(frameW, frameH),
                style = Stroke(width = 1.dp.toPx())
            )
        }

        if (showGrid) {
            val gridColor = Color.White.copy(alpha = 0.16f)
            val strokeW = 0.7.dp.toPx()
            for (i in 1..2) {
                val gx = left + frameW * (i / 3f)
                val gy = top + frameH * (i / 3f)
                drawLine(gridColor, Offset(gx, top), Offset(gx, top + frameH), strokeWidth = strokeW)
                drawLine(gridColor, Offset(left, gy), Offset(left + frameW, gy), strokeWidth = strokeW)
            }
        }
    }
}

/**
 * Glowing tap-to-focus lock reticle with vertical exposure-bias (EV) indicator bar beside it.
 */
@Composable
fun FocusReticleOverlay(
    focusNormPoint: Offset?,
    evFraction: Float, // 0f = -maxEV, 0.5f = 0 EV, 1f = +maxEV
    evLabel: String,
    isAfLocked: Boolean,
    visible: Boolean,
    modifier: Modifier = Modifier
) {
    val alpha by animateFloatAsState(
        targetValue = if (visible && focusNormPoint != null) 1f else 0f,
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "focus_alpha"
    )
    val scale by animateFloatAsState(
        targetValue = if (visible) 1f else 1.35f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioMediumBouncy,
            stiffness = Spring.StiffnessMedium
        ),
        label = "focus_scale"
    )

    if (alpha <= 0.01f || focusNormPoint == null) return

    Canvas(modifier = modifier.fillMaxSize()) {
        val cx = (focusNormPoint.x * size.width).coerceIn(56.dp.toPx(), size.width - 76.dp.toPx())
        val cy = (focusNormPoint.y * size.height).coerceIn(72.dp.toPx(), size.height - 72.dp.toPx())
        val boxHalf = 34.dp.toPx() * scale
        val reticleColor = if (isAfLocked) {
            Color(0xFFF6D365).copy(alpha = alpha)
        } else {
            Color.White.copy(alpha = alpha * 0.92f)
        }

        // Subtle luminous outer glow
        drawRoundRect(
            color = reticleColor.copy(alpha = alpha * 0.25f),
            topLeft = Offset(cx - boxHalf - 2f, cy - boxHalf - 2f),
            size = Size((boxHalf + 2f) * 2, (boxHalf + 2f) * 2),
            cornerRadius = CornerRadius(8.dp.toPx()),
            style = Stroke(width = 3.dp.toPx())
        )

        drawRoundRect(
            color = reticleColor,
            topLeft = Offset(cx - boxHalf, cy - boxHalf),
            size = Size(boxHalf * 2, boxHalf * 2),
            cornerRadius = CornerRadius(7.dp.toPx()),
            style = Stroke(width = 1.4.dp.toPx())
        )

        // Vertical EV slider track right beside reticle
        val trackX = cx + boxHalf + 18.dp.toPx()
        val trackHalfH = 44.dp.toPx()
        drawLine(
            color = Color.White.copy(alpha = alpha * 0.42f),
            start = Offset(trackX, cy - trackHalfH),
            end = Offset(trackX, cy + trackHalfH),
            strokeWidth = 1.5.dp.toPx()
        )
        val sunY = cy + trackHalfH - (evFraction.coerceIn(0f, 1f) * trackHalfH * 2f)
        drawCircle(
            color = Color(0xFFF6D365).copy(alpha = alpha),
            radius = 5.5.dp.toPx(),
            center = Offset(trackX, sunY)
        )
        // Small sun rays
        for (k in 0 until 8) {
            val angle = k * (Math.PI / 4.0)
            val r0 = 8.dp.toPx()
            val r1 = 10.5.dp.toPx()
            drawLine(
                color = Color(0xFFF6D365).copy(alpha = alpha * 0.9f),
                start = Offset(trackX + kotlin.math.cos(angle).toFloat() * r0, sunY + kotlin.math.sin(angle).toFloat() * r0),
                end = Offset(trackX + kotlin.math.cos(angle).toFloat() * r1, sunY + kotlin.math.sin(angle).toFloat() * r1),
                strokeWidth = 1.2.dp.toPx()
            )
        }
    }

    // Floating EV label pill when adjusted
    if (evLabel.isNotEmpty() && visible) {
        Box(
            modifier = modifier.fillMaxSize(),
            contentAlignment = Alignment.TopCenter
        ) {
            LiquidGlassSurface(
                shape = RoundedCornerShape(99.dp),
                darkChrome = true,
                modifier = Modifier.padding(top = 10.dp)
            ) {
                BasicText(
                    text = "EV $evLabel",
                    style = LocalVelaType.current.microTelemetry.copy(color = Color(0xFFF6D365)),
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                )
            }
        }
    }
}

/**
 * Minimal cinema luminance histogram anchored softly near bottom edge of the viewfinder.
 */
@Composable
fun LiveHistogramOverlay(
    histogram: FloatArray,
    clippingFraction: Float,
    modifier: Modifier = Modifier
) {
    val typo = LocalVelaType.current
    val isClipping = clippingFraction > 0.015f

    LiquidGlassSurface(
        modifier = modifier
            .width(122.dp)
            .height(42.dp),
        shape = RoundedCornerShape(12.dp),
        darkChrome = true,
        borderWidth = 0.7.dp
    ) {
        Box(modifier = Modifier.fillMaxSize().padding(horizontal = 7.dp, vertical = 5.dp)) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val w = size.width
                val h = size.height
                if (histogram.isEmpty()) return@Canvas

                val fillPath = Path().apply {
                    moveTo(0f, h)
                    val step = w / (histogram.size - 1).coerceAtLeast(1)
                    for (i in histogram.indices) {
                        val x = i * step
                        val y = h - histogram[i].coerceIn(0f, 1f) * (h - 2f)
                        lineTo(x, y)
                    }
                    lineTo(w, h)
                    close()
                }
                drawPath(
                    path = fillPath,
                    brush = Brush.horizontalGradient(
                        colors = listOf(
                            Color.White.copy(alpha = 0.36f),
                            Color.White.copy(alpha = 0.56f),
                            if (isClipping) Color(0xFFFF5E54).copy(alpha = 0.85f) else Color.White.copy(alpha = 0.65f)
                        )
                    )
                )
            }

            if (isClipping) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .clip(RoundedCornerShape(4.dp))
                        .background(Color(0xCCFF4F47))
                        .padding(horizontal = 3.dp, vertical = 1.dp)
                ) {
                    BasicText(
                        text = "CLIP",
                        style = typo.microTelemetry.copy(color = Color.White)
                    )
                }
            }
        }
    }
}

package com.velaraw.camera.ui.glass

import android.graphics.Bitmap
import android.graphics.RenderEffect
import android.graphics.RuntimeShader
import android.graphics.Shader
import android.os.Build
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.asComposeRenderEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.velaraw.camera.data.AppThemeMode
import com.velaraw.camera.ui.theme.LocalAtmosphere
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.LocalVelaColors

/**
 * AGSL liquid-glass specular refraction overlay shader (API 33+ with pure Compose gradient fallback).
 */
private const val LIQUID_GLASS_SHEEN_AGSL = """
    uniform float2 resolution;
    uniform float rimIntensity;
    uniform float refraction;
    uniform float tintAlpha;

    half4 main(float2 fragCoord) {
        float2 uv = fragCoord / max(resolution, float2(1.0));
        // Subtle radial lens bending shimmer from top-left specular source.
        float2 shifted = uv - float2(0.18, 0.12);
        float dist = length(shifted * float2(1.0, resolution.y / max(resolution.x, 1.0)));
        float caustic = exp(-dist * 3.1) * (0.28 + refraction * 0.42);
        // Bottom edge bounce reflection for realistic glass thickness.
        float bottomBounce = smoothstep(0.65, 1.0, uv.y) * 0.14 * rimIntensity;
        // Edge-thickened glass meniscus glow.
        float edgeX = min(uv.x, 1.0 - uv.x) * 2.0;
        float edgeY = min(uv.y, 1.0 - uv.y) * 2.0;
        float edgeDist = min(edgeX, edgeY);
        float meniscus = (1.0 - smoothstep(0.0, 0.22, edgeDist)) * 0.18 * rimIntensity;

        float lum = clamp(caustic * rimIntensity + bottomBounce + meniscus, 0.0, 0.55);
        return half4(lum, lum * 1.01, lum * 1.04, lum * (0.45 + tintAlpha * 0.5));
    }
"""

/**
 * Layer 1 + Layer 2: Dynamic Atmospheric Environment rendered behind Settings and Gallery Preview.
 * Extracts mood tones from the last captured photo (heavily blurred, balanced for readability).
 */
@Composable
fun DynamicAtmosphereBackground(
    sourceBitmap: Bitmap?,
    modifier: Modifier = Modifier
) {
    val atmosphere = LocalAtmosphere.current
    val clearChem = LocalClearChem.current
    val colors = LocalVelaColors.current

    val blurRadiusPx = remember(clearChem.blurIntensity) {
        28f + clearChem.blurIntensity * 90f
    }

    Box(modifier = modifier.fillMaxSize().background(colors.surfaceBackground)) {
        if (clearChem.themeMode != AppThemeMode.PURE_BLACK) {
            if (sourceBitmap != null && !sourceBitmap.isRecycled) {
                val imgBitmap = remember(sourceBitmap) { sourceBitmap.asImageBitmap() }
                Image(
                    bitmap = imgBitmap,
                    contentDescription = null,
                    contentScale = ContentScale.Crop,
                    modifier = Modifier
                        .fillMaxSize()
                        .graphicsLayer {
                            alpha = if (colors.isDark) 0.34f else 0.24f
                            renderEffect = RenderEffect.createBlurEffect(
                                blurRadiusPx,
                                blurRadiusPx,
                                Shader.TileMode.CLAMP
                            ).asComposeRenderEffect()
                        }
                )
            }

            // Soft layered ambient tone wash from extracted palette.
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(
                        Brush.radialGradient(
                            colors = listOf(
                                Color(atmosphere.accentArgb).copy(alpha = if (colors.isDark) 0.24f else 0.16f),
                                Color(atmosphere.primaryArgb).copy(alpha = if (colors.isDark) 0.18f else 0.06f),
                                Color.Transparent
                            ),
                            center = Offset(240f, 180f),
                            radius = 1200f
                        )
                    )
            )
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(
                        colors.surfaceBackground.copy(alpha = if (colors.isDark) 0.56f else 0.68f)
                    )
            )
        }
    }
}

/**
 * Layer 4: Core Exhale Liquid Glass floating container.
 * Features translucent color bleed, internal specular refraction sheen, and crisp luminous top-left rim.
 */
@Composable
fun LiquidGlassSurface(
    modifier: Modifier = Modifier,
    shape: Shape = RoundedCornerShape(24.dp),
    darkChrome: Boolean = true,
    active: Boolean = false,
    accentTint: Color? = null,
    borderWidth: Dp = 1.dp,
    content: @Composable BoxScope.() -> Unit
) {
    val clearChem = LocalClearChem.current

    val baseFillAlpha = if (active) {
        (0.42f + clearChem.surfaceTint * 0.34f).coerceIn(0.32f, 0.84f)
    } else if (darkChrome) {
        (0.18f + clearChem.surfaceTint * 0.38f).coerceIn(0.14f, 0.68f)
    } else {
        (0.48f + clearChem.surfaceTint * 0.34f).coerceIn(0.42f, 0.90f)
    }

    val fillColor = when {
        accentTint != null -> accentTint.copy(alpha = baseFillAlpha)
        active -> Color(0xFF0A0D12).copy(alpha = baseFillAlpha)
        darkChrome -> Color(0xFF141821).copy(alpha = baseFillAlpha)
        else -> Color.White.copy(alpha = baseFillAlpha)
    }

    val rimStrength = clearChem.rimHighlights.coerceIn(0f, 1f)
    val rimBrush = Brush.linearGradient(
        colors = if (darkChrome || active) {
            listOf(
                Color.White.copy(alpha = 0.14f + 0.44f * rimStrength),
                Color.White.copy(alpha = 0.06f + 0.14f * rimStrength),
                Color.White.copy(alpha = 0.03f + 0.08f * rimStrength),
                Color.White.copy(alpha = 0.10f + 0.22f * rimStrength)
            )
        } else {
            listOf(
                Color.White.copy(alpha = 0.50f + 0.45f * rimStrength),
                Color.White.copy(alpha = 0.18f + 0.20f * rimStrength),
                Color.Black.copy(alpha = 0.05f),
                Color.White.copy(alpha = 0.35f + 0.25f * rimStrength)
            )
        }
    )

    val sheenShader = remember {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            runCatching { RuntimeShader(LIQUID_GLASS_SHEEN_AGSL) }.getOrNull()
        } else null
    }

    Box(
        modifier = modifier
            .clip(shape)
            .background(fillColor)
            .drawBehind {
                if (sheenShader != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    sheenShader.setFloatUniform("resolution", size.width, size.height)
                    sheenShader.setFloatUniform("rimIntensity", rimStrength)
                    sheenShader.setFloatUniform("refraction", clearChem.lensRefraction)
                    sheenShader.setFloatUniform("tintAlpha", clearChem.surfaceTint)
                    val shaderBrush = androidx.compose.ui.graphics.ShaderBrush(sheenShader)
                    drawRect(brush = shaderBrush, alpha = if (darkChrome) 0.32f else 0.24f)
                } else {
                    // Graceful optical sheen gradient fallback for API 31–32.
                    drawRect(
                        brush = Brush.verticalGradient(
                            colors = listOf(
                                Color.White.copy(alpha = 0.16f * rimStrength),
                                Color.Transparent,
                                Color.White.copy(alpha = 0.06f * rimStrength)
                            )
                        )
                    )
                }
            }
            .border(width = borderWidth, brush = rimBrush, shape = shape),
        content = content
    )
}

@Composable
fun LiquidGlassCapsule(
    modifier: Modifier = Modifier,
    darkChrome: Boolean = true,
    active: Boolean = false,
    accentTint: Color? = null,
    content: @Composable BoxScope.() -> Unit
) {
    LiquidGlassSurface(
        modifier = modifier,
        shape = CircleShape,
        darkChrome = darkChrome,
        active = active,
        accentTint = accentTint,
        content = content
    )
}

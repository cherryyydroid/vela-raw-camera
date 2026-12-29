package com.velaraw.camera.ui.glass

import android.graphics.RuntimeShader
import android.os.Build
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import com.velaraw.camera.data.CaptureMode
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.LocalVelaType
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * AGSL Signed-Distance-Field (SDF) metaball smooth-minimum liquid melt shader.
 * Morphs the active pill indicator organically like living liquid glass as it glides
 * between PHOTO, 3x PORTRAIT, and PRO — or merges with the Pro drawer expansion.
 */
private const val MELT_CAPSULE_AGSL = """
    uniform float2 resolution;
    uniform float activeCenterX;
    uniform float stretchFactor;
    uniform float drawerMelt;
    uniform float rimStrength;
    uniform float tintAlpha;

    float sdRoundedBox(float2 p, float2 b, float r) {
        float2 q = abs(p) - b + r;
        return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
    }

    float smin(float a, float b, float k) {
        float h = clamp(0.5 + 0.5 * (b - a) / max(k, 0.001), 0.0, 1.0);
        return mix(b, a, h) - k * h * (1.0 - h);
    }

    half4 main(float2 fragCoord) {
        float2 hRes = resolution * 0.5;
        float h = resolution.y;
        float halfPillW = resolution.x * (0.165 + stretchFactor * 0.045);
        float pillR = (h - 10.0) * 0.5;

        // Primary moving glass droplet
        float2 pMain = fragCoord - float2(activeCenterX, hRes.y);
        float dMain = sdRoundedBox(pMain, float2(halfPillW, pillR), pillR);

        // Trailing metaball bridge stretching during fast spring velocity
        float2 pOuter = fragCoord - float2(hRes.x, hRes.y);
        float dOuter = sdRoundedBox(pOuter, float2(hRes.x - 1.0, hRes.y - 1.0), hRes.y);

        // Subtle liquid neck rising toward Pro drawer when open
        float2 pNeck = fragCoord - float2(activeCenterX, 0.0);
        float dNeck = length(pNeck * float2(0.72, 1.1)) - (drawerMelt * h * 0.85);

        float k = 14.0 + stretchFactor * 16.0 + drawerMelt * 18.0;
        float dBlob = drawerMelt > 0.01 ? smin(dMain, dNeck, k) : dMain;

        float mask = 1.0 - smoothstep(-1.2, 1.5, dBlob);
        float outerRim = (1.0 - smoothstep(0.0, 2.2, abs(dOuter + 1.0))) * 0.45 * rimStrength;
        float blobRim = (1.0 - smoothstep(0.0, 2.0, abs(dBlob + 0.8))) * (0.42 + 0.35 * rimStrength);

        // Dark translucent active interior with top-left specular gloss
        float gloss = smoothstep(h, 0.0, fragCoord.y) * 0.22 * rimStrength;
        float alpha = clamp(mask * (0.52 + tintAlpha * 0.28) + blobRim * 0.65 + outerRim * 0.4, 0.0, 0.92);

        float3 base = float3(0.06, 0.07, 0.10) * mask;
        float3 specular = float3(0.95, 0.97, 1.0) * (blobRim + gloss * mask + outerRim);
        float3 col = base + specular;
        return half4(col * alpha, alpha);
    }
"""

/**
 * Bottom Floating Liquid Glass Capsule containing STRICTLY:
 * PHOTO | 3x PORTRAIT | PRO (zero video tabs).
 */
@Composable
fun LiquidMeltNavBar(
    currentMode: CaptureMode,
    isProDrawerOpen: Boolean,
    onSelectMode: (CaptureMode) -> Unit,
    modifier: Modifier = Modifier
) {
    val clearChem = LocalClearChem.current
    val typo = LocalVelaType.current
    val haptic = LocalHapticFeedback.current
    val modes = remember { listOf(CaptureMode.PHOTO, CaptureMode.PORTRAIT_3X, CaptureMode.PRO) }
    val targetIndex = modes.indexOf(currentMode).coerceAtLeast(0).toFloat()

    // Bouncy spring tracking for tactile liquid inertia
    val animatedIndex by animateFloatAsState(
        targetValue = targetIndex,
        animationSpec = spring(
            dampingRatio = if (clearChem.meltNavTransition) Spring.DampingRatioLowBouncy else Spring.DampingRatioNoBouncy,
            stiffness = if (clearChem.meltNavTransition) Spring.StiffnessMediumLow else Spring.StiffnessMedium
        ),
        label = "melt_nav_index"
    )

    val meltBridge by animateFloatAsState(
        targetValue = if (isProDrawerOpen && clearChem.meltNavTransition) 1f else 0f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioMediumBouncy,
            stiffness = Spring.StiffnessMediumLow
        ),
        label = "melt_drawer_bridge"
    )

    val meltShader = remember {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            runCatching { RuntimeShader(MELT_CAPSULE_AGSL) }.getOrNull()
        } else null
    }

    val stretch = abs(targetIndex - animatedIndex).coerceIn(0f, 1f)
    val rimStrength = clearChem.rimHighlights.coerceIn(0f, 1f)

    LiquidGlassCapsule(
        modifier = modifier
            .height(52.dp)
            .fillMaxWidth(0.90f),
        darkChrome = true
    ) {
        BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
            val totalWidth = maxWidth
            val segmentWidth = totalWidth / modes.size

            if (clearChem.meltNavTransition && meltShader != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                // Full AGSL metaball liquid melt pill layer
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .drawBehind {
                            val centerX = (animatedIndex + 0.5f) * (size.width / modes.size.toFloat())
                            meltShader.setFloatUniform("resolution", size.width, size.height)
                            meltShader.setFloatUniform("activeCenterX", centerX)
                            meltShader.setFloatUniform("stretchFactor", stretch)
                            meltShader.setFloatUniform("drawerMelt", meltBridge)
                            meltShader.setFloatUniform("rimStrength", rimStrength)
                            meltShader.setFloatUniform("tintAlpha", clearChem.surfaceTint)
                            drawRect(brush = ShaderBrush(meltShader))
                        }
                )
            } else {
                // Lightweight GPU fade / pill slide fallback (Melt transition OFF or API 31–32)
                Box(
                    modifier = Modifier
                        .padding(5.dp)
                        .offset {
                            val segPx = (segmentWidth.toPx())
                            IntOffset((animatedIndex * segPx).roundToInt(), 0)
                        }
                        .width(segmentWidth - 10.dp)
                        .fillMaxHeight()
                        .graphicsLayer {
                            scaleX = 1f + stretch * 0.08f
                            alpha = if (clearChem.meltNavTransition) 0.96f else 0.90f
                        }
                        .clip(CircleShape)
                        .background(Color(0xB80A0D12))
                        .border(
                            width = 0.8.dp,
                            brush = Brush.linearGradient(
                                listOf(
                                    Color.White.copy(alpha = 0.45f * rimStrength),
                                    Color.White.copy(alpha = 0.12f * rimStrength)
                                )
                            ),
                            shape = CircleShape
                        )
                )
            }

            Row(
                modifier = Modifier.fillMaxSize(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceEvenly
            ) {
                modes.forEach { mode ->
                    val selected = mode == currentMode
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .springPressClickable(pressedScale = 0.94f) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onSelectMode(mode)
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        BasicText(
                            text = mode.label,
                            style = typo.capsuleLabel.copy(
                                color = if (selected) Color.White else Color.White.copy(alpha = 0.68f)
                            )
                        )
                    }
                }
            }
        }
    }
}

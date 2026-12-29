package com.velaraw.camera.ui.glass

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.unit.Velocity
import kotlinx.coroutines.launch
import kotlin.math.abs

/**
 * Elastic spring overscroll modifier providing subtle rubber-band stretch-and-return physics
 * on scrollable Settings and Pro sheets (controlled by Clear Chem `elasticOverscroll` toggle).
 */
@Composable
fun Modifier.elasticOverscroll(enabled: Boolean): Modifier {
    if (!enabled) return this

    val scope = rememberCoroutineScope()
    val offsetY = remember { Animatable(0f) }

    val connection = remember {
        object : NestedScrollConnection {
            override fun onPostScroll(
                consumed: Offset,
                available: Offset,
                source: NestedScrollSource
            ): Offset {
                if (source == NestedScrollSource.UserInput && available.y != 0f) {
                    val damped = available.y * 0.28f
                    val next = (offsetY.value + damped).coerceIn(-110f, 110f)
                    scope.launch { offsetY.snapTo(next) }
                    return Offset(0f, available.y)
                }
                return Offset.Zero
            }

            override fun onPreScroll(available: Offset, source: NestedScrollSource): Offset {
                if (source == NestedScrollSource.UserInput && abs(offsetY.value) > 0.5f) {
                    val opposite = (offsetY.value > 0f && available.y < 0f) ||
                        (offsetY.value < 0f && available.y > 0f)
                    if (opposite) {
                        val next = offsetY.value + available.y * 0.45f
                        scope.launch {
                            if ((offsetY.value > 0f && next < 0f) || (offsetY.value < 0f && next > 0f)) {
                                offsetY.snapTo(0f)
                            } else {
                                offsetY.snapTo(next)
                            }
                        }
                        return Offset(0f, available.y)
                    }
                }
                return Offset.Zero
            }

            override suspend fun onPostFling(consumed: Velocity, available: Velocity): Velocity {
                offsetY.animateTo(
                    targetValue = 0f,
                    animationSpec = spring(
                        dampingRatio = Spring.DampingRatioLowBouncy,
                        stiffness = Spring.StiffnessMediumLow
                    )
                )
                return Velocity.Zero
            }
        }
    }

    return this
        .nestedScroll(connection)
        .graphicsLayer {
            val stretch = abs(offsetY.value) / 1400f
            translationY = offsetY.value
            scaleY = 1f + stretch
            transformOrigin = androidx.compose.ui.graphics.TransformOrigin(
                pivotFractionX = 0.5f,
                pivotFractionY = if (offsetY.value >= 0f) 0f else 1f
            )
        }
}

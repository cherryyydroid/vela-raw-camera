package com.velaraw.camera.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.velaraw.camera.ui.glass.LiquidGlassCapsule
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalVelaType
import com.velaraw.camera.ui.theme.VelaIcons

/**
 * Pure Exhale Liquid Glass camera permission prompt — zero Material dialogs.
 */
@Composable
fun PermissionScreen(
    onRequestPermission: () -> Unit,
    modifier: Modifier = Modifier
) {
    val typo = LocalVelaType.current

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(
                Brush.verticalGradient(
                    colors = listOf(Color(0xFF131822), Color(0xFF0A0C10), Color(0xFF050608))
                )
            )
            .padding(28.dp),
        contentAlignment = Alignment.Center
    ) {
        LiquidGlassSurface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(30.dp),
            darkChrome = true
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 26.dp, vertical = 34.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                LiquidGlassSurface(
                    modifier = Modifier.size(64.dp),
                    shape = CircleShape,
                    darkChrome = true,
                    active = true
                ) {
                    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        Image(
                            imageVector = VelaIcons.Aperture,
                            contentDescription = null,
                            colorFilter = ColorFilter.tint(Color.White),
                            modifier = Modifier.size(30.dp)
                        )
                    }
                }

                BasicText(
                    text = "Vela Raw",
                    style = typo.displayTitle.copy(color = Color.White)
                )

                BasicText(
                    text = "Pure stills photography with linear Bayer DNG output and flagship 3x portraits. Camera access is required to drive the sensor directly. No microphone or video permissions are used.",
                    style = typo.itemSubtitle.copy(
                        color = Color.White.copy(alpha = 0.72f),
                        textAlign = TextAlign.Center
                    )
                )

                Spacer(modifier = Modifier.height(8.dp))

                LiquidGlassCapsule(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                        .springPressClickable(pressedScale = 0.96f, onClick = onRequestPermission),
                    darkChrome = false,
                    accentTint = Color.White
                ) {
                    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        BasicText(
                            text = "Enable Camera Sensor",
                            style = typo.itemTitle.copy(color = Color(0xFF101318))
                        )
                    }
                }
            }
        }
    }
}

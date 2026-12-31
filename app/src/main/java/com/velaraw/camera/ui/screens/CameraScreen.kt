package com.velaraw.camera.ui.screens

import android.graphics.SurfaceTexture
import android.view.TextureView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectVerticalDragGestures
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.WindowCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.velaraw.camera.data.CaptureMode
import com.velaraw.camera.data.FlashMode
import com.velaraw.camera.data.ShutterStops
import com.velaraw.camera.ui.components.AnalysisOverlayLayer
import com.velaraw.camera.ui.components.CinemaFramingGuideOverlay
import com.velaraw.camera.ui.components.FocalAndApertureControls
import com.velaraw.camera.ui.components.FocusReticleOverlay
import com.velaraw.camera.ui.components.LiveHistogramOverlay
import com.velaraw.camera.ui.components.MainCaptureRow
import com.velaraw.camera.ui.components.ProControlsSheet
import com.velaraw.camera.ui.glass.LiquidGlassCapsule
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.LiquidMeltNavBar
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.state.AppScreen
import com.velaraw.camera.ui.state.VelaViewModel
import com.velaraw.camera.ui.theme.LocalVelaType
import com.velaraw.camera.ui.theme.VelaIcons
import kotlinx.coroutines.delay

/**
 * Full-bleed iOS-ergonomic viewfinder wrapped in Exhale Liquid Glass floating chrome.
 * Pure stills photography ONLY — zero video buttons, tabs, or recording controls.
 */
@Composable
fun CameraScreen(
    viewModel: VelaViewModel,
    modifier: Modifier = Modifier
) {
    val settings by viewModel.settings.collectAsState()
    val telemetry by viewModel.telemetry.collectAsState()
    val overlayBitmap by viewModel.overlayBitmap.collectAsState()
    val diagnostics by viewModel.diagnostics.collectAsState()
    val captureMode by viewModel.captureMode.collectAsState()
    val formatMode by viewModel.formatMode.collectAsState()
    val focalPreset by viewModel.focalPreset.collectAsState()
    val flashMode by viewModel.flashMode.collectAsState()
    val virtualAperture by viewModel.virtualAperture.collectAsState()
    val isProDrawerOpen by viewModel.isProDrawerOpen.collectAsState()
    val manualState by viewModel.manualState.collectAsState()
    val isCapturing by viewModel.isCapturing.collectAsState()
    val shutterFlashTick by viewModel.shutterFlashTick.collectAsState()
    val lastPhoto by viewModel.lastPhoto.collectAsState()
    val captureToast by viewModel.lastCaptureToast.collectAsState()
    val cameraError by viewModel.cameraError.collectAsState()

    val typo = LocalVelaType.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val view = LocalView.current
    var textureViewRef by remember { mutableStateOf<TextureView?>(null) }

    SideEffect {
        val window = (view.context as? android.app.Activity)?.window
        if (window != null) {
            WindowCompat.getInsetsController(window, view).isAppearanceLightStatusBars = false
        }
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                val tv = textureViewRef
                val st = tv?.surfaceTexture
                if (tv != null && tv.isAvailable && st != null) {
                    viewModel.openCamera(st)
                }
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    var focusPoint by remember { mutableStateOf<Offset?>(null) }
    var focusVisible by remember { mutableStateOf(false) }
    var focusKey by remember { mutableStateOf(0L) }
    var evDragAccum by remember { mutableFloatStateOf(0f) }

    var flashAlphaTarget by remember { mutableFloatStateOf(0f) }
    val flashAlpha by animateFloatAsState(
        targetValue = flashAlphaTarget,
        animationSpec = spring(stiffness = Spring.StiffnessHigh),
        label = "shutter_flash"
    )

    // Brief tactile shutter blink
    LaunchedEffect(shutterFlashTick) {
        if (shutterFlashTick > 0L) {
            flashAlphaTarget = 0.55f
            delay(65)
            flashAlphaTarget = 0f
        }
    }

    // Auto-hide focus reticle softly after 3.2s
    LaunchedEffect(focusKey) {
        if (focusKey > 0L) {
            focusVisible = true
            delay(3200)
            focusVisible = false
        }
    }

    // Auto-clear subtle save notification capsule
    LaunchedEffect(captureToast) {
        if (captureToast != null) {
            delay(2300)
            viewModel.clearCaptureToast()
        }
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        // Layer 1 + 3: Live edge-to-edge Camera2 viewfinder (4:3 sensor aspect fitted cleanly)
        Box(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTapGestures { offset ->
                        val nx = (offset.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                        val ny = (offset.y / size.height.coerceAtLeast(1)).coerceIn(0f, 1f)
                        focusPoint = Offset(nx, ny)
                        focusKey = System.currentTimeMillis()
                        viewModel.triggerTapToFocus(nx, ny)
                    }
                }
                .pointerInput(focusVisible) {
                    detectVerticalDragGestures(
                        onDragStart = { evDragAccum = 0f },
                        onVerticalDrag = { change, dragAmount ->
                            change.consume()
                            focusKey = System.currentTimeMillis()
                            if (focusPoint == null) focusPoint = Offset(0.5f, 0.45f)
                            evDragAccum -= dragAmount
                            if (kotlin.math.abs(evDragAccum) > 36f) {
                                viewModel.adjustEvByFraction(if (evDragAccum > 0f) 0.08f else -0.08f)
                                evDragAccum = 0f
                            }
                        }
                    )
                },
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(3f / 4f)
            ) {
                AndroidView(
                    factory = { ctx ->
                        TextureView(ctx).apply {
                            isOpaque = true
                            textureViewRef = this
                            surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                                override fun onSurfaceTextureAvailable(
                                    surface: SurfaceTexture,
                                    width: Int,
                                    height: Int
                                ) {
                                    viewModel.openCamera(surface)
                                }

                                override fun onSurfaceTextureSizeChanged(
                                    surface: SurfaceTexture,
                                    width: Int,
                                    height: Int
                                ) = Unit

                                override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                                    textureViewRef = null
                                    viewModel.closeCamera()
                                    return true
                                }

                                override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit
                            }
                        }
                    },
                    modifier = Modifier.fillMaxSize()
                )

                // Live Focus Peaking + Highlight Zebra mask
                AnalysisOverlayLayer(overlayBitmap = overlayBitmap)

                // Cinema Framing Guides (4:3, 16:9, 2.35:1) + hairline rule-of-thirds grid
                CinemaFramingGuideOverlay(
                    aspectRatioMode = settings.aspectRatio,
                    showGrid = settings.showGrid
                )

                // Focus lock reticle & vertical EV indicator
                val evSpan = (diagnostics.evRangeSteps.last - diagnostics.evRangeSteps.first).coerceAtLeast(1)
                val evFraction = ((manualState.evBiasSteps - diagnostics.evRangeSteps.first).toFloat() / evSpan).coerceIn(0f, 1f)
                val evValue = manualState.evBiasSteps * diagnostics.evStepFloat
                val evText = if (manualState.evBiasSteps == 0) "" else String.format("%+.1f", evValue)

                FocusReticleOverlay(
                    focusNormPoint = focusPoint,
                    evFraction = evFraction,
                    evLabel = evText,
                    isAfLocked = telemetry.isAfLocked,
                    visible = focusVisible
                )

                // Subtle bottom-left live luminance histogram when enabled
                if (settings.showHistogram) {
                    LiveHistogramOverlay(
                        histogram = telemetry.histogram,
                        clippingFraction = telemetry.clippingFraction,
                        modifier = Modifier
                            .align(Alignment.BottomStart)
                            .padding(start = 14.dp, bottom = 14.dp)
                    )
                }

                // Subtle exposure telemetry pill on bottom-right of viewfinder
                LiquidGlassCapsule(
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(end = 14.dp, bottom = 16.dp),
                    darkChrome = true
                ) {
                    BasicText(
                        text = "ISO ${telemetry.iso}  ·  ${ShutterStops.format(telemetry.exposureTimeNs)}",
                        style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.90f)),
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                    )
                }
            }
        }

        // Subtle shutter release optical veil
        if (flashAlpha > 0.01f) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = flashAlpha))
            )
        }

        // Atmospheric top gradient scrim for guaranteed glass readability
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(126.dp)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(Color.Black.copy(alpha = 0.56f), Color.Transparent)
                    )
                )
        )

        // Layer 4: Top Floating Glass Pill Row
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(top = 10.dp, start = 14.dp, end = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                // Format toggle: RAW + LUMO | RAW NEUTRAL | LUMO COLOR
                LiquidGlassCapsule(
                    modifier = Modifier
                        .height(38.dp)
                        .springPressClickable(pressedScale = 0.93f) { viewModel.cycleFormatMode() },
                    darkChrome = true
                ) {
                    Box(
                        modifier = Modifier.padding(horizontal = 14.dp).height(38.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        BasicText(
                            text = formatMode.displayLabel,
                            style = typo.capsuleLabel.copy(
                                color = if (formatMode.shortLabel == "LUMO" || formatMode.shortLabel == "RAW+LUMO") {
                                    Color(0xFFF6D365)
                                } else {
                                    Color.White
                                }
                            )
                        )
                    }
                }

                // Compact utility cluster: Aspect, Histogram/Zebra, Flash, Settings
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    LiquidGlassCapsule(
                        modifier = Modifier
                            .height(38.dp)
                            .springPressClickable(pressedScale = 0.92f) { viewModel.cycleAspectRatio() },
                        darkChrome = true
                    ) {
                        Box(
                            modifier = Modifier.padding(horizontal = 11.dp).height(38.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            BasicText(
                                text = settings.aspectRatio.label,
                                style = typo.capsuleLabel.copy(color = Color.White)
                            )
                        }
                    }

                    LiquidGlassSurface(
                        modifier = Modifier
                            .size(38.dp)
                            .springPressClickable(pressedScale = 0.90f) { viewModel.toggleHistogramAndScopes() },
                        shape = CircleShape,
                        darkChrome = true,
                        active = settings.showHistogram || settings.showHighlightZebra
                    ) {
                        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                            Image(
                                imageVector = VelaIcons.Histogram,
                                contentDescription = "Toggle histogram and zebra scopes",
                                colorFilter = ColorFilter.tint(
                                    when {
                                        settings.showHighlightZebra -> Color(0xFFFFA94D)
                                        settings.showHistogram -> Color(0xFF56D8FF)
                                        else -> Color.White.copy(alpha = 0.72f)
                                    }
                                ),
                                modifier = Modifier.size(18.dp)
                            )
                        }
                    }

                    LiquidGlassSurface(
                        modifier = Modifier
                            .size(38.dp)
                            .springPressClickable(pressedScale = 0.90f) { viewModel.cycleFlashMode() },
                        shape = CircleShape,
                        darkChrome = true,
                        active = flashMode == FlashMode.ON
                    ) {
                        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                            Image(
                                imageVector = when (flashMode) {
                                    FlashMode.OFF -> VelaIcons.FlashOff
                                    FlashMode.AUTO -> VelaIcons.FlashAuto
                                    FlashMode.ON -> VelaIcons.FlashOn
                                },
                                contentDescription = "Flash mode ${flashMode.label}",
                                colorFilter = ColorFilter.tint(
                                    if (flashMode == FlashMode.ON) Color(0xFFF6D365) else Color.White
                                ),
                                modifier = Modifier.size(18.dp)
                            )
                        }
                    }

                    LiquidGlassSurface(
                        modifier = Modifier
                            .size(38.dp)
                            .springPressClickable(pressedScale = 0.90f) { viewModel.navigateTo(AppScreen.SETTINGS) },
                        shape = CircleShape,
                        darkChrome = true
                    ) {
                        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                            Image(
                                imageVector = VelaIcons.Settings,
                                contentDescription = "Settings and Clear Chem",
                                colorFilter = ColorFilter.tint(Color.White),
                                modifier = Modifier.size(19.dp)
                            )
                        }
                    }
                }
            }

            // Minimal hardware capability pill + transient capture/error notification
            val statusText = cameraError ?: captureToast ?: telemetry.hardwareStatusBadge
            val isAlert = cameraError != null
            LiquidGlassCapsule(
                darkChrome = true,
                accentTint = if (isAlert) Color(0xFF8C2420) else null,
                modifier = Modifier.springPressClickable(enabled = isAlert) { viewModel.clearError() }
            ) {
                BasicText(
                    text = statusText,
                    style = typo.microTelemetry.copy(
                        color = if (captureToast != null) Color(0xFF7BE89A) else Color.White.copy(alpha = 0.78f)
                    ),
                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 4.dp)
                )
            }
        }

        // Bottom atmospheric bleed scrim
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(260.dp)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.68f))
                    )
                )
        )

        // Layer 4 + 5: Lower Floating Controls Stack
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(bottom = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Expandable Pro Controls Liquid Glass sheet
            AnimatedVisibility(
                visible = isProDrawerOpen,
                enter = fadeIn(spring(stiffness = Spring.StiffnessMediumLow)) +
                    slideInVertically(
                        initialOffsetY = { it / 2 },
                        animationSpec = spring(
                            dampingRatio = Spring.DampingRatioLowBouncy,
                            stiffness = Spring.StiffnessMediumLow
                        )
                    ),
                exit = fadeOut(spring(stiffness = Spring.StiffnessMedium)) +
                    slideOutVertically(targetOffsetY = { it / 2 })
            ) {
                ProControlsSheet(
                    manual = manualState,
                    diagnostics = diagnostics,
                    liveIso = telemetry.iso,
                    liveShutterNs = telemetry.exposureTimeNs,
                    onUpdateManual = { viewModel.updateManual(it) },
                    onResetAll = { viewModel.resetManualControls() }
                )
            }

            // Above-shutter Focal Capsule (1x | 2x | 3x) + Portrait f-stop glass dial
            AnimatedVisibility(
                visible = !isProDrawerOpen,
                enter = fadeIn(spring(stiffness = Spring.StiffnessMedium)),
                exit = fadeOut(spring(stiffness = Spring.StiffnessMedium))
            ) {
                FocalAndApertureControls(
                    selectedPreset = focalPreset,
                    isPortraitMode = captureMode == CaptureMode.PORTRAIT_3X,
                    virtualAperture = virtualAperture,
                    onSelectPreset = { viewModel.selectFocalPreset(it) },
                    onApertureChange = { viewModel.setVirtualAperture(it) }
                )
            }

            // Quick "Edit Blur" floating pill right after shooting a portrait
            AnimatedVisibility(
                visible = !isProDrawerOpen && (lastPhoto?.isPortrait == true || lastPhoto?.editSessionId != null),
                enter = fadeIn(spring(stiffness = Spring.StiffnessMedium)),
                exit = fadeOut(spring(stiffness = Spring.StiffnessMedium))
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 32.dp),
                    horizontalArrangement = Arrangement.Start
                ) {
                    LiquidGlassCapsule(
                        darkChrome = true,
                        accentTint = Color(0xFF1F3B5E).copy(alpha = 0.72f),
                        modifier = Modifier.springPressClickable(pressedScale = 0.93f) {
                            lastPhoto?.let { viewModel.openPortraitEditorForPhoto(it) }
                        }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Image(
                                imageVector = VelaIcons.Aperture,
                                contentDescription = "Edit blur",
                                colorFilter = ColorFilter.tint(Color(0xFFF6D365)),
                                modifier = Modifier.size(13.dp)
                            )
                            BasicText(
                                text = "Edit Blur",
                                style = typo.microTelemetry.copy(color = Color.White)
                            )
                        }
                    }
                }
            }

            // Main Capture Row (Thumbnail | Shutter | Pro Toggle)
            MainCaptureRow(
                lastPhoto = lastPhoto,
                isCapturing = isCapturing,
                isProDrawerOpen = isProDrawerOpen,
                onOpenGallery = {
                    if (lastPhoto != null) {
                        viewModel.navigateTo(AppScreen.GALLERY)
                    }
                },
                onShutterClick = { viewModel.capturePhoto() },
                onToggleProDrawer = { viewModel.toggleProDrawer() }
            )

            Spacer(modifier = Modifier.height(2.dp))

            // Bottom Floating Capsule Navigation: PHOTO | 3x PORTRAIT | PRO with AGSL Melt shader
            LiquidMeltNavBar(
                currentMode = captureMode,
                isProDrawerOpen = isProDrawerOpen,
                onSelectMode = { viewModel.selectCaptureMode(it) }
            )
        }
    }
}

package com.velaraw.camera.ui.screens

import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.asComposeRenderEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat
import coil.compose.AsyncImage
import com.velaraw.camera.VelaRawApp
import com.velaraw.camera.data.ApertureStops
import com.velaraw.camera.data.CaptureJobState
import com.velaraw.camera.data.CapturedPhoto
import com.velaraw.camera.data.ShutterStops
import com.velaraw.camera.portrait.BokehRenderer
import com.velaraw.camera.ui.glass.DynamicAtmosphereBackground
import com.velaraw.camera.ui.glass.GlassSlider
import com.velaraw.camera.ui.glass.LiquidGlassCapsule
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalClearChem
import com.velaraw.camera.ui.theme.LocalVelaColors
import com.velaraw.camera.ui.theme.LocalVelaType
import com.velaraw.camera.ui.theme.VelaIcons
import kotlinx.coroutines.launch

/**
 * Full-screen preview screen over dynamic atmospheric blurred background.
 * Supports elastic drag-down dismissal, pinch-to-zoom, paired RAW / LUMO toggle capsule,
 * live AGSL aperture & manual focus-plane scrubbing, persistent job status / retry,
 * and direct Lightroom Mobile handoff.
 */
@Composable
fun GalleryPreviewScreen(
    photo: CapturedPhoto,
    atmosphereBitmap: Bitmap?,
    onBack: () -> Unit,
    onOpenLightroom: (CapturedPhoto, Uri) -> Unit,
    onOpenGallery: (CapturedPhoto, Uri) -> Unit,
    onDelete: (CapturedPhoto) -> Unit,
    modifier: Modifier = Modifier,
    onRetryJob: ((String) -> Unit)? = null,
    onOpenDiagnosticLab: (() -> Unit)? = null
) {
    val context = LocalContext.current
    val view = LocalView.current
    val mediaRepo = remember { (context.applicationContext as VelaRawApp).mediaStoreRepository }
    val colors = LocalVelaColors.current
    val typo = LocalVelaType.current
    val clearChem = LocalClearChem.current
    val scope = rememberCoroutineScope()

    SideEffect {
        val window = (view.context as? android.app.Activity)?.window
        if (window != null) {
            WindowCompat.getInsetsController(window, view).isAppearanceLightStatusBars = !colors.isDark
        }
    }

    val hasRawLumoPair = photo.rawPortraitUri != null && photo.lumoUri != null
    var showRawVariant by remember(photo.id) { mutableStateOf(false) }
    var showUnblurred by remember { mutableStateOf(false) }
    var showDeleteConfirm by remember { mutableStateOf(false) }
    var zoomScale by remember { mutableFloatStateOf(1f) }
    val dismissOffsetY = remember { Animatable(0f) }

    // Interactive AGSL aperture & manual focus-plane preview when saved depth map & unblurred frame exist.
    var flatBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var depthBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var liveAperture by remember { mutableFloatStateOf(2.4f) }
    var liveFocusPlane by remember { mutableFloatStateOf(0.94f) }
    var useLiveBokehPreview by remember { mutableStateOf(false) }

    LaunchedEffect(photo.id, photo.unblurredUri, photo.depthUri) {
        if (photo.unblurredUri != null && photo.depthUri != null) {
            flatBitmap = mediaRepo.loadSampledBitmap(photo.unblurredUri, maxEdge = 1024)
            depthBitmap = mediaRepo.loadSampledBitmap(photo.depthUri, maxEdge = 512)
        } else {
            flatBitmap = null
            depthBitmap = null
            useLiveBokehPreview = false
        }
    }

    val liveEffect = remember(depthBitmap, liveAperture, liveFocusPlane, flatBitmap, useLiveBokehPreview) {
        if (useLiveBokehPreview && flatBitmap != null && depthBitmap != null) {
            BokehRenderer.createPreviewRenderEffect(
                depthBitmap = depthBitmap!!,
                width = flatBitmap!!.width,
                height = flatBitmap!!.height,
                fStop = liveAperture,
                focalDepthOverride = liveFocusPlane
            )
        } else {
            null
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        // Layer 1 + 2: Living blurred photo atmospheric backdrop
        DynamicAtmosphereBackground(sourceBitmap = atmosphereBitmap)

        Box(
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    translationY = dismissOffsetY.value
                    val progress = (dismissOffsetY.value / 700f).coerceIn(0f, 1f)
                    scaleX = 1f - progress * 0.08f
                    scaleY = 1f - progress * 0.08f
                }
                .pointerInput(zoomScale) {
                    detectVerticalDragGestures(
                        onDragEnd = {
                            if (dismissOffsetY.value > 180f) {
                                onBack()
                            } else {
                                scope.launch {
                                    dismissOffsetY.animateTo(
                                        0f,
                                        spring(dampingRatio = Spring.DampingRatioMediumBouncy)
                                    )
                                }
                            }
                        },
                        onVerticalDrag = { change, dragAmount ->
                            if (zoomScale <= 1.05f && dragAmount > 0f || dismissOffsetY.value > 0f) {
                                change.consume()
                                scope.launch {
                                    dismissOffsetY.snapTo((dismissOffsetY.value + dragAmount).coerceAtLeast(0f))
                                }
                            }
                        }
                    )
                }
        ) {
            // Layer 3: Sharp rounded preview card
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(top = 104.dp, bottom = 154.dp, start = 14.dp, end = 14.dp),
                contentAlignment = Alignment.Center
            ) {
                val cardShape = RoundedCornerShape(clearChem.thumbnailCornerRadiusDp.coerceAtLeast(16f).dp)
                LiquidGlassSurface(
                    shape = cardShape,
                    darkChrome = true,
                    borderWidth = 1.dp,
                    modifier = Modifier
                        .fillMaxSize()
                        .pointerInput(Unit) {
                            detectTransformGestures { _, _, zoom, _ ->
                                zoomScale = (zoomScale * zoom).coerceIn(1f, 4f)
                            }
                        }
                ) {
                    if (useLiveBokehPreview && flatBitmap != null && !flatBitmap!!.isRecycled) {
                        val imgBmp = remember(flatBitmap) { flatBitmap!!.asImageBitmap() }
                        Image(
                            bitmap = imgBmp,
                            contentDescription = "Interactive bokeh preview",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .fillMaxSize()
                                .clip(cardShape)
                                .graphicsLayer {
                                    scaleX = zoomScale
                                    scaleY = zoomScale
                                    renderEffect = liveEffect?.asComposeRenderEffect()
                                }
                        )
                    } else {
                        val displayUri = when {
                            showUnblurred && photo.unblurredUri != null -> photo.unblurredUri
                            hasRawLumoPair && showRawVariant -> photo.rawPortraitUri!!
                            hasRawLumoPair -> photo.lumoUri!!
                            else -> photo.previewUri
                        }
                        AsyncImage(
                            model = displayUri,
                            contentDescription = photo.displayName,
                            contentScale = ContentScale.Fit,
                            modifier = Modifier
                                .fillMaxSize()
                                .clip(cardShape)
                                .graphicsLayer {
                                    scaleX = zoomScale
                                    scaleY = zoomScale
                                }
                        )
                    }
                }
            }

            val activeShareUri: Uri = when {
                hasRawLumoPair && showRawVariant -> photo.rawPortraitUri!!
                hasRawLumoPair -> photo.lumoUri!!
                else -> photo.previewUri
            }

            // Top bar: Floating back button + RAW/LUMO badge/toggle + delete
            Row(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .padding(top = 12.dp, start = 16.dp, end = 16.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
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
                            contentDescription = "Back to camera",
                            colorFilter = ColorFilter.tint(colors.primaryText),
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }

                // Metadata & Job State badge (or interactive RAW | LUMO toggle capsule when paired!)
                val badgeBg = when (photo.jobState) {
                    CaptureJobState.FAILED -> Color(0xFF8C1E1A)
                    CaptureJobState.PROCESSING, CaptureJobState.PREVIEW_READY, CaptureJobState.FINAL_SAVING, CaptureJobState.RETRYING -> Color(0xFF1D3F66)
                    else -> null
                }
                if (photo.jobState == CaptureJobState.COMPLETED && hasRawLumoPair) {
                    LiquidGlassCapsule(darkChrome = colors.isDark) {
                        Row(
                            modifier = Modifier.padding(3.dp),
                            horizontalArrangement = Arrangement.spacedBy(2.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            LiquidGlassCapsule(
                                darkChrome = showRawVariant,
                                active = showRawVariant,
                                accentTint = if (showRawVariant) Color(0xFF1E3A5F) else null,
                                modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                                    useLiveBokehPreview = false
                                    showUnblurred = false
                                    showRawVariant = true
                                }
                            ) {
                                BasicText(
                                    text = "RAW",
                                    style = typo.capsuleLabel.copy(
                                        color = if (showRawVariant) Color.White else colors.secondaryText
                                    ),
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                                )
                            }
                            LiquidGlassCapsule(
                                darkChrome = !showRawVariant,
                                active = !showRawVariant,
                                accentTint = if (!showRawVariant) Color(0xFF7A5612) else null,
                                modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                                    useLiveBokehPreview = false
                                    showUnblurred = false
                                    showRawVariant = false
                                }
                            ) {
                                BasicText(
                                    text = "LUMO",
                                    style = typo.capsuleLabel.copy(
                                        color = if (!showRawVariant) Color(0xFFF6D365) else colors.secondaryText
                                    ),
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                                )
                            }
                        }
                    }
                } else {
                    LiquidGlassCapsule(darkChrome = colors.isDark, accentTint = badgeBg) {
                        val label = when (photo.jobState) {
                            CaptureJobState.FAILED -> if (photo.dngUri != null) "FAILED · DNG SAFE" else "FAILED"
                            CaptureJobState.RAW_SAVED, CaptureJobState.PROCESSING, CaptureJobState.RETRYING -> "RENDERING PORTRAIT..."
                            CaptureJobState.PREVIEW_READY -> "PREVIEW · FINALIZING..."
                            CaptureJobState.FINAL_SAVING -> "SAVING FINAL..."
                            CaptureJobState.CAPTURED -> "CAPTURED"
                            CaptureJobState.COMPLETED -> buildString {
                                if (photo.dngUri != null) append("DNG + ")
                                when {
                                    photo.lumoUri != null && photo.rawPortraitUri != null -> append("RAW + LUMO")
                                    photo.lumoUri != null -> append("LUMO")
                                    photo.rawPortraitUri != null -> append("RAW PORTRAIT")
                                    else -> append(photo.resolutionClass?.badge ?: if (!photo.mimeType.contains("dng")) "NEUTRAL" else "DNG")
                                }
                                if (photo.isPortrait) append(" · 3x")
                            }.ifEmpty { "RAW + LUMO" }
                        }
                        BasicText(
                            text = label,
                            style = typo.capsuleLabel.copy(
                                color = if (badgeBg != null) Color.White else colors.primaryText
                            ),
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                        )
                    }
                }

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (photo.unblurredUri != null && !hasRawLumoPair) {
                        LiquidGlassSurface(
                            modifier = Modifier
                                .size(44.dp)
                                .springPressClickable(pressedScale = 0.90f) {
                                    useLiveBokehPreview = false
                                    showUnblurred = !showUnblurred
                                },
                            shape = CircleShape,
                            darkChrome = colors.isDark,
                            active = showUnblurred
                        ) {
                            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                                Image(
                                    imageVector = VelaIcons.Compare,
                                    contentDescription = "Toggle flat original",
                                    colorFilter = ColorFilter.tint(
                                        if (showUnblurred) Color(0xFFF6D365) else colors.primaryText
                                    ),
                                    modifier = Modifier.size(20.dp)
                                )
                            }
                        }
                    }

                    LiquidGlassSurface(
                        modifier = Modifier
                            .size(44.dp)
                            .springPressClickable(pressedScale = 0.90f) { showDeleteConfirm = true },
                        shape = CircleShape,
                        darkChrome = colors.isDark
                    ) {
                        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                            Image(
                                imageVector = VelaIcons.Trash,
                                contentDescription = "Delete photo",
                                colorFilter = ColorFilter.tint(colors.highlightRed),
                                modifier = Modifier.size(19.dp)
                            )
                        }
                    }
                }
            }

            // Bottom metadata + failure retry + AGSL aperture/focus-plane sliders + Lightroom/Gallery action pills
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 18.dp, vertical = 14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                if (photo.jobState == CaptureJobState.FAILED && photo.jobId != null && onRetryJob != null) {
                    LiquidGlassSurface(
                        shape = RoundedCornerShape(20.dp),
                        darkChrome = true,
                        accentTint = Color(0xFF4F1D1B),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            BasicText(
                                text = photo.failureReason ?: if (photo.dngUri != null) {
                                    "Portrait render failed (DNG safe)"
                                } else {
                                    "Portrait render failed (Flat DNG off)"
                                },
                                style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.9f)),
                                modifier = Modifier.weight(1f).padding(end = 10.dp)
                            )
                            LiquidGlassCapsule(
                                darkChrome = true,
                                modifier = Modifier.springPressClickable(pressedScale = 0.93f) {
                                    onRetryJob(photo.jobId)
                                }
                            ) {
                                BasicText(
                                    text = "Retry",
                                    style = typo.microTelemetry.copy(color = Color.White),
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                                )
                            }
                        }
                    }
                }

                if (flatBitmap != null && depthBitmap != null) {
                    LiquidGlassSurface(
                        shape = RoundedCornerShape(20.dp),
                        darkChrome = colors.isDark,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                            verticalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                BasicText(
                                    text = if (useLiveBokehPreview) "LIVE AGSL APERTURE" else "REFOCUS PREVIEW",
                                    style = typo.microTelemetry.copy(color = colors.secondaryText)
                                )
                                BasicText(
                                    text = ApertureStops.format(liveAperture),
                                    style = typo.microTelemetry.copy(color = colors.primaryText)
                                )
                            }
                            GlassSlider(
                                value = liveAperture,
                                onValueChange = {
                                    useLiveBokehPreview = true
                                    liveAperture = it
                                },
                                valueRange = 1.4f..16f,
                                thumbSize = 18.dp
                            )
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                BasicText(
                                    text = "FOCUS PLANE",
                                    style = typo.microTelemetry.copy(color = colors.secondaryText)
                                )
                                BasicText(
                                    text = String.format(java.util.Locale.US, "%.2f", liveFocusPlane),
                                    style = typo.microTelemetry.copy(color = colors.primaryText)
                                )
                            }
                            GlassSlider(
                                value = liveFocusPlane,
                                onValueChange = {
                                    useLiveBokehPreview = true
                                    liveFocusPlane = it
                                },
                                valueRange = 0.08f..0.98f,
                                thumbSize = 16.dp
                            )
                        }
                    }
                }

                // Exposure & resolution telemetry pill
                val details = buildList {
                    if (photo.width > 0 && photo.height > 0) add("${photo.width}×${photo.height}")
                    photo.focalEquivMm?.let { add("${it}mm") }
                    photo.apertureLabel?.let { add(it) }
                    photo.iso?.let { add("ISO $it") }
                    photo.exposureTimeNs?.let { add(ShutterStops.format(it)) }
                }.joinToString("  ·  ")

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    if (details.isNotEmpty()) {
                        val variantPrefix = when {
                            hasRawLumoPair && showRawVariant -> "RAW PORTRAIT  ·  "
                            hasRawLumoPair -> "LUMO COLOR  ·  "
                            showUnblurred -> "FLAT UNBLURRED  ·  "
                            else -> ""
                        }
                        BasicText(
                            text = "$variantPrefix$details",
                            style = typo.microTelemetry.copy(color = colors.secondaryText)
                        )
                    }
                    if (photo.isPortrait && onOpenDiagnosticLab != null) {
                        LiquidGlassCapsule(
                            darkChrome = colors.isDark,
                            modifier = Modifier.springPressClickable(pressedScale = 0.93f, onClick = onOpenDiagnosticLab)
                        ) {
                            BasicText(
                                text = "Lab",
                                style = typo.microTelemetry.copy(color = colors.primaryText),
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                            )
                        }
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    LiquidGlassCapsule(
                        modifier = Modifier
                            .weight(1f)
                            .height(50.dp)
                            .springPressClickable(pressedScale = 0.95f) { onOpenLightroom(photo, activeShareUri) },
                        darkChrome = true,
                        accentTint = Color(0xFF10243C)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxSize(),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Image(
                                imageVector = VelaIcons.RawSensor,
                                contentDescription = null,
                                colorFilter = ColorFilter.tint(Color(0xFF69C2FF)),
                                modifier = Modifier.size(18.dp)
                            )
                            val lrLabel = when {
                                hasRawLumoPair && showRawVariant -> "  Grade RAW in Lightroom"
                                hasRawLumoPair -> "  Open LUMO in Lightroom"
                                photo.dngUri != null -> "  Open DNG in Lightroom"
                                else -> "  Open in Lightroom"
                            }
                            BasicText(
                                text = lrLabel,
                                style = typo.capsuleLabel.copy(color = Color.White)
                            )
                        }
                    }

                    LiquidGlassCapsule(
                        modifier = Modifier
                            .height(50.dp)
                            .springPressClickable(pressedScale = 0.94f) { onOpenGallery(photo, activeShareUri) },
                        darkChrome = colors.isDark
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 18.dp).height(50.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Image(
                                imageVector = VelaIcons.Share,
                                contentDescription = "Open in Lumen Gallery or share",
                                colorFilter = ColorFilter.tint(colors.primaryText),
                                modifier = Modifier.size(18.dp)
                            )
                            BasicText(
                                text = "  Gallery",
                                style = typo.capsuleLabel.copy(color = colors.primaryText)
                            )
                        }
                    }
                }
            }
        }

        // Delete confirmation Liquid Glass modal capsule
        AnimatedVisibility(
            visible = showDeleteConfirm,
            enter = fadeIn(spring()),
            exit = fadeOut(spring())
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.45f))
                    .springPressClickable(pressedScale = 1f) { showDeleteConfirm = false },
                contentAlignment = Alignment.Center
            ) {
                LiquidGlassSurface(
                    shape = RoundedCornerShape(28.dp),
                    darkChrome = true,
                    modifier = Modifier.padding(horizontal = 32.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        BasicText(
                            text = "Delete Photo Set?",
                            style = typo.itemTitle.copy(color = Color.White)
                        )
                        BasicText(
                            text = "Removes the neutral render and any paired DNG/depth files from DCIM/VelaRaw.",
                            style = typo.itemSubtitle.copy(color = Color.White.copy(alpha = 0.72f))
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            LiquidGlassCapsule(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(44.dp)
                                    .springPressClickable(pressedScale = 0.94f) { showDeleteConfirm = false },
                                darkChrome = true
                            ) {
                                Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                                    BasicText("Cancel", style = typo.capsuleLabel.copy(color = Color.White))
                                }
                            }
                            LiquidGlassCapsule(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(44.dp)
                                    .springPressClickable(pressedScale = 0.94f) {
                                        showDeleteConfirm = false
                                        onDelete(photo)
                                    },
                                darkChrome = true,
                                accentTint = Color(0xFF9C221D)
                            ) {
                                Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                                    BasicText("Delete", style = typo.capsuleLabel.copy(color = Color.White))
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

package com.velaraw.camera.ui.screens

import android.graphics.Bitmap
import android.opengl.GLSurfaceView
import android.widget.Toast
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.WindowCompat
import coil.compose.AsyncImage
import com.velaraw.camera.VelaRawApp
import com.velaraw.camera.color.CubeLutEngine
import com.velaraw.camera.data.ApertureStops
import com.velaraw.camera.editor.EditorTapAndDepthLogic
import com.velaraw.camera.editor.PortraitSessionStore
import com.velaraw.camera.editor.RefineBrushEngine
import com.velaraw.camera.editor.TiledPortraitExporter
import com.velaraw.camera.gpu.PortraitEditorGlEngine
import com.velaraw.camera.ui.glass.DynamicAtmosphereBackground
import com.velaraw.camera.ui.glass.GlassSlider
import com.velaraw.camera.ui.glass.LiquidGlassCapsule
import com.velaraw.camera.ui.glass.LiquidGlassSurface
import com.velaraw.camera.ui.glass.springPressClickable
import com.velaraw.camera.ui.theme.LocalVelaType
import com.velaraw.camera.ui.theme.VelaIcons
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

private enum class EditorTab(val label: String) {
    BLUR("Blur"),
    DEPTH_TUNE("Depth Tune"),
    REFINE_BRUSH("Refine Brush")
}

private val APERTURE_TICK_STOPS = listOf(16f, 8f, 5.6f, 4.0f, 2.8f, 2.0f, 1.4f)

/**
 * **Standalone Non-Destructive Portrait & Blur Editor** (Exhale Liquid Glass UI, OpenGL ES 3.0 ONLY).
 *
 * Uses [PortraitEditorGlEngine] identically across the ~1080p live GPU preview and full-res
 * overlapping tiled export (`VELA_EDIT_*.jpg` — never overwrites original RAW/LUMO captures).
 *
 * - **Auto Subject Lock** vs **Depth-Only** quick toggle pill.
 * - **Tab 1 — Blur**: Continuous `f/16 ↔ f/1.4` Aperture slider (stop ticks), `0%–100%` Blur Intensity,
 *   and `RAW (0%)` | `LUMO (100%)` | continuous `LUMO` slider.
 * - **Tab 2 — Depth Tune**: `Focus Plane (Near ↔ Far)` with temporary translucent depth-band overlay,
 *   `Sharp Zone (Tight ↔ Wide)`, and `Blur Ramp (Soft ↔ Strong)`.
 * - **Tab 3 — Refine Brush**: Keep Sharp (green) / Blur (amber), Brush Size, 15-step Undo, Reset Mask,
 *   pinch-to-zoom (`1x–5x`), and two-finger pan.
 */
@Composable
fun PortraitEditorScreen(
    initialSessionId: String?,
    sessions: List<PortraitSessionStore.PortraitEditState>,
    isImporting: Boolean,
    atmosphereBitmap: Bitmap?,
    loadDualLuts: () -> Pair<CubeLutEngine.CubeLut3D, CubeLutEngine.CubeLut3D>,
    onSelectSession: (String) -> Unit,
    onImportFromGallery: () -> Unit,
    onExportComplete: () -> Unit,
    onBack: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val view = LocalView.current
    val haptic = LocalHapticFeedback.current
    val typo = LocalVelaType.current
    val scope = rememberCoroutineScope()
    val mediaRepo = remember { (context.applicationContext as VelaRawApp).mediaStoreRepository }

    SideEffect {
        val window = (view.context as? android.app.Activity)?.window
        if (window != null) {
            WindowCompat.getInsetsController(window, view).isAppearanceLightStatusBars = false
        }
    }

    var activeSessionId by remember(initialSessionId, sessions) {
        mutableStateOf(initialSessionId ?: sessions.firstOrNull()?.sessionId)
    }
    LaunchedEffect(initialSessionId) {
        if (initialSessionId != null) activeSessionId = initialSessionId
    }

    var loadedSession by remember { mutableStateOf<PortraitSessionStore.LoadedSession?>(null) }
    var originalState by remember { mutableStateOf<PortraitSessionStore.PortraitEditState?>(null) }
    var editState by remember { mutableStateOf<PortraitSessionStore.PortraitEditState?>(null) }
    var brushEngine by remember { mutableStateOf<RefineBrushEngine?>(null) }
    var undoCount by remember { mutableIntStateOf(0) }
    var lutsPair by remember { mutableStateOf<Pair<CubeLutEngine.CubeLut3D, CubeLutEngine.CubeLut3D>?>(null) }

    var activeTab by remember { mutableStateOf(EditorTab.BLUR) }
    val isBrushMode = activeTab == EditorTab.REFINE_BRUSH
    var activeBrushTool by remember { mutableStateOf(RefineBrushEngine.BrushTool.KEEP_SHARP) }
    var brushSizeNorm by remember { mutableFloatStateOf(0.055f) }
    var showSessionStrip by remember { mutableStateOf(false) }
    var saveDualPair by remember { mutableStateOf(false) }
    var isExporting by remember { mutableStateOf(false) }
    var exportProgress by remember { mutableFloatStateOf(0f) }
    var showOriginal by remember { mutableStateOf(false) }
    var showFocusBand by remember { mutableStateOf(false) }
    var focusBandTick by remember { mutableIntStateOf(0) }
    var lastSavedSubjectId by remember { mutableIntStateOf(-1) }

    var zoomScale by remember { mutableFloatStateOf(1f) }
    var panNormX by remember { mutableFloatStateOf(0f) }
    var panNormY by remember { mutableFloatStateOf(0f) }
    var glViewSize by remember { mutableStateOf(IntSize(1, 1)) }
    var lastHapticStop by remember { mutableFloatStateOf(2.0f) }

    var reticleNorm by remember { mutableStateOf<Offset?>(null) }
    var reticleLabel by remember { mutableStateOf<String?>(null) }
    var reticleTick by remember { mutableIntStateOf(0) }

    val renderer = remember { PortraitEditorGlEngine.LiveEditorRenderer() }
    var glSurfaceRef by remember { mutableStateOf<GLSurfaceView?>(null) }

    LaunchedEffect(reticleTick) {
        if (reticleTick > 0) {
            delay(1800)
            reticleLabel = null
            reticleNorm = null
        }
    }

    LaunchedEffect(focusBandTick) {
        if (focusBandTick > 0) {
            showFocusBand = true
            delay(950)
            showFocusBand = false
        }
    }

    LaunchedEffect(activeSessionId) {
        val sid = activeSessionId ?: return@LaunchedEffect
        val loaded = PortraitSessionStore.loadSessionBundle(context, sid, previewMaxEdge = 1080)
        val luts = lutsPair ?: withContext(Dispatchers.IO) { loadDualLuts() }.also { lutsPair = it }
        if (loaded != null) {
            val prev = loadedSession
            loadedSession = loaded
            originalState = loaded.state
            editState = loaded.state
            lastSavedSubjectId = if (loaded.state.selectedSubjectId != 0) loaded.state.selectedSubjectId else -1
            lastHapticStop = ApertureStops.nearest(loaded.state.apertureFStop)
            saveDualPair = false
            val engine = RefineBrushEngine(loaded.dmW, loaded.dmH, loaded.brushMask)
            brushEngine = engine
            undoCount = 0
            zoomScale = 1f; panNormX = 0f; panNormY = 0f
            renderer.loadScene(
                previewBmp = loaded.previewBitmap,
                depthRgArgb = loaded.depthRgArgb,
                matteBytes = loaded.matteBytes,
                subjectIds = loaded.subjectIds,
                brushMask = engine.getMaskRef(),
                dmW = loaded.dmW,
                dmH = loaded.dmH,
                subjLut = luts.first,
                bgLut = luts.second
            )
            renderer.updateParams(
                PortraitEditorGlEngine.RenderParams(
                    focusX = loaded.state.focusX,
                    focusY = loaded.state.focusY,
                    focalDepth = loaded.state.focalDepth,
                    selectedSubjectId = loaded.state.selectedSubjectId,
                    sharpBand = loaded.state.sharpBand,
                    falloffGamma = loaded.state.falloffGamma,
                    apertureFStop = loaded.state.apertureFStop,
                    blurIntensity = loaded.state.blurIntensity,
                    lutIntensity = loaded.state.lutIntensity,
                    showBrushOverlay = isBrushMode,
                    showFocusBandOverlay = false,
                    showOriginal = showOriginal,
                    zoom = 1f,
                    panNormX = 0f,
                    panNormY = 0f
                )
            )
            glSurfaceRef?.requestRender()
            if (prev != null && prev.previewBitmap !== loaded.previewBitmap && !prev.previewBitmap.isRecycled) {
                prev.previewBitmap.recycle()
            }
        }
    }

    LaunchedEffect(editState, isBrushMode, showFocusBand, showOriginal, zoomScale, panNormX, panNormY) {
        val st = editState ?: return@LaunchedEffect
        renderer.updateParams(
            PortraitEditorGlEngine.RenderParams(
                focusX = st.focusX,
                focusY = st.focusY,
                focalDepth = st.focalDepth,
                selectedSubjectId = st.selectedSubjectId,
                sharpBand = st.sharpBand,
                falloffGamma = st.falloffGamma,
                apertureFStop = st.apertureFStop,
                blurIntensity = st.blurIntensity,
                lutIntensity = st.lutIntensity,
                showBrushOverlay = isBrushMode,
                showFocusBandOverlay = showFocusBand && !isBrushMode,
                showOriginal = showOriginal,
                zoom = zoomScale,
                panNormX = panNormX,
                panNormY = panNormY
            )
        )
        glSurfaceRef?.requestRender()
    }

    DisposableEffect(Unit) {
        onDispose {
            glSurfaceRef?.onPause()
            loadedSession?.previewBitmap?.let { if (!it.isRecycled) it.recycle() }
        }
    }

    fun screenToImageUv(pos: Offset): Pair<Float, Float>? {
        val s = loadedSession ?: return null
        val vw = glViewSize.width.toFloat().coerceAtLeast(1f)
        val vh = glViewSize.height.toFloat().coerceAtLeast(1f)
        val imgAspect = s.previewBitmap.width.toFloat() / s.previewBitmap.height.coerceAtLeast(1).toFloat()
        val viewAspect = vw / vh
        val fitW: Float
        val fitH: Float
        if (imgAspect > viewAspect) {
            fitW = vw
            fitH = vw / imgAspect
        } else {
            fitH = vh
            fitW = vh * imgAspect
        }
        val left = (vw - fitW) * 0.5f
        val top = (vh - fitH) * 0.5f
        val fitU = (pos.x - left) / fitW.coerceAtLeast(1f)
        val fitV = (pos.y - top) / fitH.coerceAtLeast(1f)
        if (fitU < -0.02f || fitU > 1.02f || fitV < -0.02f || fitV > 1.02f) return null
        val imgU = ((fitU - 0.5f) / zoomScale.coerceAtLeast(1f) + 0.5f - panNormX).coerceIn(0f, 1f)
        val imgV = ((fitV - 0.5f) / zoomScale.coerceAtLeast(1f) + 0.5f - panNormY).coerceIn(0f, 1f)
        return imgU to imgV
    }

    fun imageUvToScreen(u: Float, v: Float): Offset {
        val s = loadedSession ?: return Offset.Zero
        val vw = glViewSize.width.toFloat().coerceAtLeast(1f)
        val vh = glViewSize.height.toFloat().coerceAtLeast(1f)
        val imgAspect = s.previewBitmap.width.toFloat() / s.previewBitmap.height.coerceAtLeast(1).toFloat()
        val viewAspect = vw / vh
        val fitW: Float
        val fitH: Float
        if (imgAspect > viewAspect) {
            fitW = vw
            fitH = vw / imgAspect
        } else {
            fitH = vh
            fitW = vh * imgAspect
        }
        val left = (vw - fitW) * 0.5f
        val top = (vh - fitH) * 0.5f
        val fitU = (u + panNormX - 0.5f) * zoomScale + 0.5f
        val fitV = (v + panNormY - 0.5f) * zoomScale + 0.5f
        return Offset(left + fitU * fitW, top + fitV * fitH)
    }

    val isCameraSession = editState?.sourceMode == EditorTapAndDepthLogic.SourceMode.SESSION.serialized

    Box(modifier = modifier.fillMaxSize().background(Color(0xFF0A0C10))) {
        DynamicAtmosphereBackground(sourceBitmap = atmosphereBitmap)

        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
        ) {
            // Top Floating Glass Bar
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 9.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(horizontalArrangement = Arrangement.spacedBy(7.dp), verticalAlignment = Alignment.CenterVertically) {
                    LiquidGlassSurface(
                        modifier = Modifier
                            .size(40.dp)
                            .springPressClickable(pressedScale = 0.90f, onClick = onBack),
                        shape = CircleShape,
                        darkChrome = true
                    ) {
                        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                            Image(
                                imageVector = VelaIcons.Back,
                                contentDescription = "Back",
                                colorFilter = ColorFilter.tint(Color.White),
                                modifier = Modifier.size(18.dp)
                            )
                        }
                    }

                    LiquidGlassCapsule(
                        darkChrome = true,
                        active = showSessionStrip,
                        modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                            showSessionStrip = !showSessionStrip
                        }
                    ) {
                        BasicText(
                            text = "Portraits (${sessions.size})",
                            style = typo.microTelemetry.copy(color = Color.White),
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)
                        )
                    }

                    LiquidGlassCapsule(
                        darkChrome = true,
                        modifier = Modifier.springPressClickable(pressedScale = 0.94f, enabled = !isImporting) {
                            onImportFromGallery()
                        }
                    ) {
                        BasicText(
                            text = if (isImporting) "Analyzing..." else "Open Photo",
                            style = typo.microTelemetry.copy(color = Color(0xFF7BE89A)),
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)
                        )
                    }
                }

                val canExport = loadedSession != null && editState != null && !isExporting && !isImporting
                LiquidGlassCapsule(
                    darkChrome = true,
                    accentTint = if (canExport) Color(0xFF1E5631) else null,
                    modifier = Modifier.springPressClickable(pressedScale = 0.93f, enabled = canExport) {
                        val s = loadedSession ?: return@springPressClickable
                        val st = editState ?: return@springPressClickable
                        val eng = brushEngine ?: return@springPressClickable
                        isExporting = true
                        exportProgress = 0.05f
                        scope.launch {
                            val luts = lutsPair ?: withContext(Dispatchers.IO) { loadDualLuts() }.also { lutsPair = it }
                            val exportPair = saveDualPair && isCameraSession
                            val res = TiledPortraitExporter.exportSession(
                                context = context,
                                mediaRepo = mediaRepo,
                                session = s,
                                state = st,
                                brushMask = eng.snapshotMask(),
                                subjectLut = luts.first,
                                backgroundLut = luts.second,
                                saveDualPair = exportPair,
                                onProgress = { exportProgress = it }
                            )
                            isExporting = false
                            if (res.primaryUri != null) {
                                val msg = if (exportPair) {
                                    "Saved RAW + LUMO edit pair (${res.tileCount} tiles)"
                                } else {
                                    "Saved VELA_EDIT copy (${res.tileCount} tiles)"
                                }
                                Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                                onExportComplete()
                            } else {
                                Toast.makeText(context, res.error ?: "Export failed", Toast.LENGTH_LONG).show()
                            }
                        }
                    }
                ) {
                    val label = when {
                        isExporting -> "Saving ${(exportProgress * 100).roundToInt()}%"
                        saveDualPair && isCameraSession -> "Save Pair"
                        else -> "Save Copy"
                    }
                    BasicText(
                        text = label,
                        style = typo.capsuleLabel.copy(color = Color.White),
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
                    )
                }
            }

            // Collapsible "Vela Portraits" session strip
            AnimatedVisibility(visible = showSessionStrip) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState())
                        .padding(horizontal = 12.dp, vertical = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    sessions.forEach { sess ->
                        val active = sess.sessionId == activeSessionId
                        val baseThumb = File(PortraitSessionStore.sessionDir(context, sess.sessionId), PortraitSessionStore.BASE_JPG)
                        LiquidGlassSurface(
                            shape = RoundedCornerShape(12.dp),
                            darkChrome = true,
                            active = active,
                            borderWidth = if (active) 1.5.dp else 0.8.dp,
                            modifier = Modifier
                                .width(64.dp)
                                .height(80.dp)
                                .springPressClickable(pressedScale = 0.94f) {
                                    activeSessionId = sess.sessionId
                                    onSelectSession(sess.sessionId)
                                    showSessionStrip = false
                                }
                        ) {
                            Box(modifier = Modifier.fillMaxSize()) {
                                AsyncImage(
                                    model = baseThumb,
                                    contentDescription = sess.lensLabel,
                                    contentScale = ContentScale.Crop,
                                    modifier = Modifier.fillMaxSize().clip(RoundedCornerShape(12.dp))
                                )
                                BasicText(
                                    text = ApertureStops.format(sess.apertureFStop),
                                    style = typo.microTelemetry.copy(color = Color.White),
                                    modifier = Modifier
                                        .align(Alignment.BottomCenter)
                                        .background(Color.Black.copy(alpha = 0.58f), RoundedCornerShape(4.dp))
                                        .padding(horizontal = 4.dp, vertical = 1.dp)
                                )
                            }
                        }
                    }
                }
            }

            // Main OpenGL ES 3.0 Live Viewport (~1080p GPU Preview)
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(horizontal = 10.dp, vertical = 4.dp)
                    .clip(RoundedCornerShape(20.dp))
                    .background(Color(0xFF0A0C10))
                    .onSizeChanged { glViewSize = it }
                    .pointerInput(isBrushMode, activeBrushTool, brushSizeNorm, loadedSession, zoomScale, panNormX, panNormY) {
                        awaitEachGesture {
                            val firstDown = awaitFirstDown(requireUnconsumed = false)
                            val downTime = firstDown.uptimeMillis
                            val downPos = firstDown.position
                            var movedTotal = 0f
                            var longPressTriggered = false
                            var strokeStarted = false
                            var lastBrushUv: Pair<Float, Float>? = null

                            while (true) {
                                val event = awaitPointerEvent()
                                val pressed = event.changes.filter { it.pressed }
                                if (pressed.isEmpty()) break

                                if (pressed.size >= 2) {
                                    val zoomDelta = event.calculateZoom()
                                    val panDelta = event.calculatePan()
                                    val nextZoom = (zoomScale * zoomDelta).coerceIn(1f, 5f)
                                    val maxPan = ((nextZoom - 1f) / (2f * nextZoom)).coerceAtLeast(0f)
                                    panNormX = (panNormX + panDelta.x / glViewSize.width.coerceAtLeast(1) / nextZoom).coerceIn(-maxPan, maxPan)
                                    panNormY = (panNormY + panDelta.y / glViewSize.height.coerceAtLeast(1) / nextZoom).coerceIn(-maxPan, maxPan)
                                    zoomScale = nextZoom
                                    event.changes.forEach { it.consume() }
                                    continue
                                }

                                val cur = pressed.first()
                                movedTotal = maxOf(movedTotal, (cur.position - downPos).getDistance())

                                if (isBrushMode) {
                                    val uv = screenToImageUv(cur.position)
                                    val eng = brushEngine
                                    if (uv != null && eng != null) {
                                        if (!strokeStarted) {
                                            eng.beginStroke()
                                            strokeStarted = true
                                        }
                                        val prev = lastBrushUv
                                        if (prev != null) {
                                            eng.applyLine(prev.first, prev.second, uv.first, uv.second, brushSizeNorm, activeBrushTool)
                                        } else {
                                            eng.applyDab(uv.first, uv.second, brushSizeNorm, activeBrushTool)
                                        }
                                        lastBrushUv = uv
                                        undoCount = eng.undoCount()
                                        renderer.updateBrushMask(eng.getMaskRef())
                                        glSurfaceRef?.requestRender()
                                        cur.consume()
                                    }
                                } else {
                                    if (zoomScale > 1.02f && movedTotal > 10f) {
                                        val pan = event.calculatePan()
                                        val maxPan = ((zoomScale - 1f) / (2f * zoomScale)).coerceAtLeast(0f)
                                        panNormX = (panNormX + pan.x / glViewSize.width.coerceAtLeast(1) / zoomScale).coerceIn(-maxPan, maxPan)
                                        panNormY = (panNormY + pan.y / glViewSize.height.coerceAtLeast(1) / zoomScale).coerceIn(-maxPan, maxPan)
                                        cur.consume()
                                    } else if (!longPressTriggered && movedTotal < 18f && cur.uptimeMillis - downTime > 360L) {
                                        longPressTriggered = true
                                        showOriginal = true
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                    }
                                }
                            }

                            if (longPressTriggered) {
                                showOriginal = false
                            } else if (!isBrushMode && movedTotal < 22f) {
                                val uv = screenToImageUv(downPos)
                                val s = loadedSession
                                val st = editState
                                if (uv != null && s != null && st != null) {
                                    val res = EditorTapAndDepthLogic.resolveTapFocus(
                                        tapNormX = uv.first,
                                        tapNormY = uv.second,
                                        subjectIds = s.subjectIds,
                                        depthMap = s.depthFloat,
                                        imgW = s.dmW,
                                        imgH = s.dmH,
                                        forceDepthOnly = false
                                    )
                                    if (res.selectedSubjectId > 0) lastSavedSubjectId = res.selectedSubjectId
                                    editState = st.copy(
                                        focusX = uv.first,
                                        focusY = uv.second,
                                        selectedSubjectId = res.selectedSubjectId,
                                        focalDepth = res.focalDepth
                                    )
                                    reticleNorm = Offset(uv.first, uv.second)
                                    reticleLabel = if (res.selectedSubjectId > 0) "Subject Locked" else "Depth Focus"
                                    reticleTick++
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                            }
                        }
                    },
                contentAlignment = Alignment.Center
            ) {
                if (loadedSession != null) {
                    AndroidView(
                        factory = { ctx ->
                            GLSurfaceView(ctx).apply {
                                setEGLContextClientVersion(3)
                                preserveEGLContextOnPause = true
                                setRenderer(renderer)
                                renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
                                glSurfaceRef = this
                            }
                        },
                        modifier = Modifier.fillMaxSize()
                    )

                    reticleNorm?.let { r ->
                        Canvas(modifier = Modifier.fillMaxSize()) {
                            val pt = imageUvToScreen(r.x, r.y)
                            val col = if (reticleLabel == "Subject Locked") Color(0xFFF6D365) else Color(0xFF56D8FF)
                            drawCircle(col, radius = 34f, center = pt, style = Stroke(width = 3f))
                            drawCircle(col.copy(alpha = 0.35f), radius = 12f, center = pt)
                        }
                    }

                    val pillText = when {
                        showOriginal -> "Original"
                        showFocusBand && !isBrushMode -> "Focus Band"
                        reticleLabel != null -> reticleLabel
                        zoomScale > 1.05f -> String.format(Locale.US, "%.1fx", zoomScale)
                        else -> null
                    }
                    if (pillText != null) {
                        LiquidGlassCapsule(
                            darkChrome = true,
                            accentTint = when {
                                showOriginal -> Color(0xFF7A5612)
                                showFocusBand -> Color(0xFF165B73)
                                else -> null
                            },
                            modifier = Modifier.align(Alignment.TopCenter).padding(top = 12.dp)
                        ) {
                            BasicText(
                                text = pillText,
                                style = typo.capsuleLabel.copy(color = Color.White),
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                            )
                        }
                    }
                } else {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier.padding(24.dp)
                    ) {
                        BasicText(
                            text = if (isImporting) "Running ML Kit + DA-V2 Depth..." else "Select a Portrait to Edit",
                            style = typo.itemTitle.copy(color = Color.White)
                        )
                        if (!isImporting) {
                            LiquidGlassCapsule(
                                darkChrome = true,
                                accentTint = Color(0xFF1E5631),
                                modifier = Modifier.springPressClickable(pressedScale = 0.94f, onClick = onImportFromGallery)
                            ) {
                                BasicText(
                                    text = "Open RAW / LUMO / Gallery Photo",
                                    style = typo.capsuleLabel.copy(color = Color.White),
                                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp)
                                )
                            }
                        }
                    }
                }
            }

            // Quick utility bar above dock: Auto Subject Lock vs Depth-Only | Pair toggle | Reset All
            val st = editState
            if (st != null) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 12.dp, vertical = 2.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val isDepthOnly = st.selectedSubjectId == 0
                    LiquidGlassCapsule(
                        darkChrome = true,
                        active = !isDepthOnly,
                        accentTint = if (!isDepthOnly) Color(0xFF234A6E) else Color(0xFF4A3720),
                        modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                            editState = if (isDepthOnly) {
                                st.copy(selectedSubjectId = lastSavedSubjectId)
                            } else {
                                if (st.selectedSubjectId != 0) lastSavedSubjectId = st.selectedSubjectId
                                st.copy(selectedSubjectId = 0)
                            }
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                    ) {
                        BasicText(
                            text = if (isDepthOnly) "Depth-Only" else "Auto Subject Lock",
                            style = typo.microTelemetry.copy(
                                color = if (isDepthOnly) Color(0xFFFFD180) else Color(0xFF8CD3FF)
                            ),
                            modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp)
                        )
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        if (isCameraSession) {
                            LiquidGlassCapsule(
                                darkChrome = true,
                                active = saveDualPair,
                                accentTint = if (saveDualPair) Color(0xFF7A5612) else null,
                                modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                                    saveDualPair = !saveDualPair
                                }
                            ) {
                                BasicText(
                                    text = if (saveDualPair) "Pair ON" else "Copy",
                                    style = typo.microTelemetry.copy(
                                        color = if (saveDualPair) Color(0xFFF6D365) else Color.White.copy(alpha = 0.85f)
                                    ),
                                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 6.dp)
                                )
                            }
                        }
                        LiquidGlassCapsule(
                            darkChrome = true,
                            modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                                originalState?.let { editState = it }
                                brushEngine?.let { eng ->
                                    eng.reset(pushUndo = true)
                                    undoCount = eng.undoCount()
                                    renderer.updateBrushMask(eng.getMaskRef())
                                    glSurfaceRef?.requestRender()
                                }
                                zoomScale = 1f; panNormX = 0f; panNormY = 0f
                            }
                        ) {
                            BasicText(
                                text = "Reset All",
                                style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.88f)),
                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 6.dp)
                            )
                        }
                    }
                }
            }

            // Tabbed Frosted Bottom Dock (Tab 1: Blur | Tab 2: Depth Tune | Tab 3: Refine Brush)
            LiquidGlassSurface(
                shape = RoundedCornerShape(24.dp),
                darkChrome = true,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 8.dp)
            ) {
                Column(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 11.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    // 3-Tab Switcher
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        EditorTab.entries.forEach { tab ->
                            val active = tab == activeTab
                            LiquidGlassCapsule(
                                darkChrome = true,
                                active = active,
                                accentTint = if (active) Color(0xFF284B73) else null,
                                modifier = Modifier
                                    .weight(1f)
                                    .springPressClickable(pressedScale = 0.95f) { activeTab = tab }
                            ) {
                                Box(
                                    modifier = Modifier.fillMaxWidth().padding(vertical = 7.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    BasicText(
                                        text = tab.label,
                                        style = typo.microTelemetry.copy(
                                            color = if (active) Color.White else Color.White.copy(alpha = 0.65f)
                                        )
                                    )
                                }
                            }
                        }
                    }

                    if (st != null) {
                        when (activeTab) {
                            // TAB 1 — BLUR (Default)
                            EditorTab.BLUR -> {
                                val apFrac = EditorTapAndDepthLogic.fStopToApertureFraction(st.apertureFStop)
                                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                        BasicText("APERTURE (f/16 ↔ f/1.4)", style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f)))
                                        BasicText(ApertureStops.format(st.apertureFStop), style = typo.numericDial.copy(color = Color(0xFFF6D365)))
                                    }
                                    GlassSlider(
                                        value = apFrac,
                                        valueRange = 0f..1f,
                                        onValueChange = { frac ->
                                            val fStop = EditorTapAndDepthLogic.apertureFractionToFStop(frac)
                                            editState = st.copy(apertureFStop = fStop)
                                            val near = APERTURE_TICK_STOPS.minByOrNull { abs(it - fStop) } ?: 2.0f
                                            if (near != lastHapticStop && abs(fStop - near) < 0.14f) {
                                                lastHapticStop = near
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            }
                                        },
                                        activeColor = Color(0xFFF6D365),
                                        trackColor = Color.White.copy(alpha = 0.22f),
                                        thumbSize = 20.dp
                                    )
                                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                        APERTURE_TICK_STOPS.forEach { stop ->
                                            val lbl = if (stop >= 8f) "f/${stop.toInt()}" else if (stop == 4f || stop == 2f) "f/${stop.toInt()}" else "f/$stop"
                                            BasicText(
                                                text = lbl,
                                                style = typo.microTelemetry.copy(
                                                    color = if (abs(st.apertureFStop - stop) < 0.25f) Color(0xFFF6D365) else Color.White.copy(alpha = 0.42f)
                                                )
                                            )
                                        }
                                    }
                                }

                                // Blur Intensity (0% - 100%) fine multiplier
                                Column(verticalArrangement = Arrangement.spacedBy(1.dp)) {
                                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                        BasicText("BLUR INTENSITY", style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f)))
                                        BasicText("${(st.blurIntensity * 100).roundToInt()}%", style = typo.numericDial.copy(color = Color.White))
                                    }
                                    GlassSlider(
                                        value = st.blurIntensity,
                                        valueRange = 0f..1f,
                                        onValueChange = { v -> editState = st.copy(blurIntensity = EditorTapAndDepthLogic.clampBlurIntensity(v)) },
                                        activeColor = Color(0xFF7BE89A),
                                        trackColor = Color.White.copy(alpha = 0.22f),
                                        thumbSize = 18.dp
                                    )
                                }

                                // Look Switch: RAW (0%) | LUMO (100%) | continuous slider
                                Column(verticalArrangement = Arrangement.spacedBy(1.dp)) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                                            BasicText("LOOK", style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f)))
                                            LiquidGlassCapsule(
                                                darkChrome = true,
                                                active = st.lutIntensity < 0.02f,
                                                modifier = Modifier.springPressClickable(pressedScale = 0.92f) {
                                                    editState = st.copy(lutIntensity = 0f)
                                                }
                                            ) {
                                                BasicText("RAW (0%)", style = typo.microTelemetry.copy(color = Color.White), modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp))
                                            }
                                            LiquidGlassCapsule(
                                                darkChrome = true,
                                                active = st.lutIntensity > 0.98f,
                                                modifier = Modifier.springPressClickable(pressedScale = 0.92f) {
                                                    editState = st.copy(lutIntensity = 1f)
                                                }
                                            ) {
                                                BasicText("LUMO (100%)", style = typo.microTelemetry.copy(color = Color(0xFFF6D365)), modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp))
                                            }
                                        }
                                        BasicText("${(st.lutIntensity * 100).roundToInt()}%", style = typo.numericDial.copy(color = Color.White))
                                    }
                                    GlassSlider(
                                        value = st.lutIntensity,
                                        valueRange = 0f..1f,
                                        onValueChange = { v -> editState = st.copy(lutIntensity = v.coerceIn(0f, 1f)) },
                                        activeColor = Color(0xFF56D8FF),
                                        trackColor = Color.White.copy(alpha = 0.22f),
                                        thumbSize = 18.dp
                                    )
                                }
                            }

                            // TAB 2 — DEPTH TUNE (Depth Metering Rescue)
                            EditorTab.DEPTH_TUNE -> {
                                // Focus Plane (Near = 1.0 left <-> Far = 0.0 right)
                                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                        BasicText("FOCUS PLANE (NEAR ↔ FAR)", style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f)))
                                        BasicText(String.format(Locale.US, "%.2f", st.focalDepth), style = typo.numericDial.copy(color = Color(0xFF56D8FF)))
                                    }
                                    GlassSlider(
                                        value = 1f - st.focalDepth,
                                        valueRange = 0f..1f,
                                        onValueChange = { inv ->
                                            editState = st.copy(
                                                focalDepth = EditorTapAndDepthLogic.clampFocusPlane(1f - inv)
                                            )
                                            focusBandTick++
                                        },
                                        activeColor = Color(0xFF56D8FF),
                                        trackColor = Color.White.copy(alpha = 0.22f),
                                        thumbSize = 19.dp
                                    )
                                }

                                // Sharp Zone (Tight <-> Wide)
                                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                        BasicText("SHARP ZONE (TIGHT ↔ WIDE)", style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f)))
                                        BasicText(String.format(Locale.US, "%.2f", st.sharpBand), style = typo.numericDial.copy(color = Color.White))
                                    }
                                    GlassSlider(
                                        value = st.sharpBand,
                                        valueRange = EditorTapAndDepthLogic.MIN_SHARP_BAND..EditorTapAndDepthLogic.MAX_SHARP_BAND,
                                        onValueChange = { v ->
                                            editState = st.copy(sharpBand = EditorTapAndDepthLogic.clampSharpBand(v))
                                            focusBandTick++
                                        },
                                        activeColor = Color(0xFF7BE89A),
                                        trackColor = Color.White.copy(alpha = 0.22f),
                                        thumbSize = 18.dp
                                    )
                                }

                                // Blur Ramp (Soft <-> Strong)
                                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    val rampPos = EditorTapAndDepthLogic.gammaToRampSlider(st.falloffGamma)
                                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                        BasicText("BLUR RAMP (SOFT ↔ STRONG)", style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f)))
                                        BasicText(String.format(Locale.US, "γ %.2f", st.falloffGamma), style = typo.numericDial.copy(color = Color.White))
                                    }
                                    GlassSlider(
                                        value = rampPos,
                                        valueRange = 0f..1f,
                                        onValueChange = { s ->
                                            editState = st.copy(falloffGamma = EditorTapAndDepthLogic.rampSliderToGamma(s))
                                        },
                                        activeColor = Color(0xFFF6D365),
                                        trackColor = Color.White.copy(alpha = 0.22f),
                                        thumbSize = 18.dp
                                    )
                                }
                            }

                            // TAB 3 — REFINE BRUSH (Subject Selection Rescue)
                            EditorTab.REFINE_BRUSH -> {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                        LiquidGlassCapsule(
                                            darkChrome = true,
                                            active = activeBrushTool == RefineBrushEngine.BrushTool.KEEP_SHARP,
                                            accentTint = if (activeBrushTool == RefineBrushEngine.BrushTool.KEEP_SHARP) Color(0xFF1D6E3B) else null,
                                            modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                                                activeBrushTool = RefineBrushEngine.BrushTool.KEEP_SHARP
                                            }
                                        ) {
                                            BasicText("Keep Sharp", style = typo.microTelemetry.copy(color = Color(0xFF7BE89A)), modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp))
                                        }
                                        LiquidGlassCapsule(
                                            darkChrome = true,
                                            active = activeBrushTool == RefineBrushEngine.BrushTool.BLUR,
                                            accentTint = if (activeBrushTool == RefineBrushEngine.BrushTool.BLUR) Color(0xFF8C530F) else null,
                                            modifier = Modifier.springPressClickable(pressedScale = 0.94f) {
                                                activeBrushTool = RefineBrushEngine.BrushTool.BLUR
                                            }
                                        ) {
                                            BasicText("Blur", style = typo.microTelemetry.copy(color = Color(0xFFFFB74D)), modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp))
                                        }
                                    }
                                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                        LiquidGlassCapsule(
                                            darkChrome = true,
                                            modifier = Modifier.springPressClickable(pressedScale = 0.93f, enabled = undoCount > 0) {
                                                val eng = brushEngine ?: return@springPressClickable
                                                if (eng.undo()) {
                                                    undoCount = eng.undoCount()
                                                    renderer.updateBrushMask(eng.getMaskRef())
                                                    glSurfaceRef?.requestRender()
                                                }
                                            }
                                        ) {
                                            BasicText(
                                                text = "Undo ($undoCount)",
                                                style = typo.microTelemetry.copy(color = Color.White.copy(alpha = if (undoCount > 0) 1f else 0.4f)),
                                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 6.dp)
                                            )
                                        }
                                        LiquidGlassCapsule(
                                            darkChrome = true,
                                            modifier = Modifier.springPressClickable(pressedScale = 0.93f) {
                                                val eng = brushEngine ?: return@springPressClickable
                                                eng.reset(pushUndo = true)
                                                undoCount = eng.undoCount()
                                                renderer.updateBrushMask(eng.getMaskRef())
                                                glSurfaceRef?.requestRender()
                                            }
                                        ) {
                                            BasicText("Reset Mask", style = typo.microTelemetry.copy(color = Color.White), modifier = Modifier.padding(horizontal = 9.dp, vertical = 6.dp))
                                        }
                                    }
                                }
                                Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                    BasicText("SIZE", style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.65f)))
                                    GlassSlider(
                                        value = brushSizeNorm,
                                        valueRange = 0.015f..0.14f,
                                        onValueChange = { brushSizeNorm = it },
                                        activeColor = if (activeBrushTool == RefineBrushEngine.BrushTool.KEEP_SHARP) Color(0xFF7BE89A) else Color(0xFFFFB74D),
                                        trackColor = Color.White.copy(alpha = 0.22f),
                                        thumbSize = 18.dp,
                                        modifier = Modifier.weight(1f)
                                    )
                                    BasicText("${(brushSizeNorm * 1000).roundToInt()}", style = typo.microTelemetry.copy(color = Color.White))
                                }
                                BasicText(
                                    text = "1 finger paints · 2 fingers pinch-zoom (1x–5x) & pan",
                                    style = typo.microTelemetry.copy(color = Color.White.copy(alpha = 0.48f))
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

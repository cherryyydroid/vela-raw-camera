package com.velaraw.camera

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.core.content.ContextCompat
import com.velaraw.camera.ui.screens.CameraScreen
import com.velaraw.camera.ui.screens.DiagnosticLabScreen
import com.velaraw.camera.ui.screens.GalleryPreviewScreen
import com.velaraw.camera.ui.screens.PermissionScreen
import com.velaraw.camera.ui.screens.PortraitEditorScreen
import com.velaraw.camera.ui.screens.SettingsScreen
import com.velaraw.camera.ui.state.AppScreen
import com.velaraw.camera.ui.state.VelaViewModel
import com.velaraw.camera.ui.theme.VelaRawTheme

class MainActivity : ComponentActivity() {

    private val viewModel: VelaViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)

        setContent {
            val settings by viewModel.settings.collectAsState()
            val atmosphere by viewModel.atmospherePalette.collectAsState()
            val atmosphereBitmap by viewModel.atmosphereBitmap.collectAsState()
            val screen by viewModel.currentScreen.collectAsState()
            val lastPhoto by viewModel.lastPhoto.collectAsState()
            val diagnostics by viewModel.diagnostics.collectAsState()
            val activeEditSessionId by viewModel.activeEditSessionId.collectAsState()
            val editSessions by viewModel.editSessions.collectAsState()
            val portraitEditStorageBytes by viewModel.portraitEditStorageBytes.collectAsState()
            val isImportingPortrait by viewModel.isImportingPortrait.collectAsState()

            var hasCameraPermission by remember {
                mutableStateOf(
                    ContextCompat.checkSelfPermission(
                        this,
                        Manifest.permission.CAMERA
                    ) == PackageManager.PERMISSION_GRANTED
                )
            }

            val permissionLauncher = rememberLauncherForActivityResult(
                contract = ActivityResultContracts.RequestPermission()
            ) { granted ->
                hasCameraPermission = granted
            }

            val subjectLutLauncher = rememberLauncherForActivityResult(
                contract = ActivityResultContracts.OpenDocument()
            ) { uri ->
                if (uri != null) viewModel.importCustomCubeLut(this@MainActivity, uri, isSubject = true)
            }

            val backgroundLutLauncher = rememberLauncherForActivityResult(
                contract = ActivityResultContracts.OpenDocument()
            ) { uri ->
                if (uri != null) viewModel.importCustomCubeLut(this@MainActivity, uri, isSubject = false)
            }

            val galleryImportLauncher = rememberLauncherForActivityResult(
                contract = ActivityResultContracts.OpenDocument()
            ) { uri ->
                if (uri != null) viewModel.importGalleryPhotoToEditor(this@MainActivity, uri)
            }

            VelaRawTheme(
                clearChem = settings.clearChem,
                atmosphere = atmosphere
            ) {
                if (!hasCameraPermission) {
                    PermissionScreen(
                        onRequestPermission = {
                            permissionLauncher.launch(Manifest.permission.CAMERA)
                        }
                    )
                } else {
                    AnimatedContent(
                        targetState = screen,
                        modifier = Modifier.fillMaxSize(),
                        transitionSpec = {
                            when (targetState) {
                                AppScreen.SETTINGS, AppScreen.DIAGNOSTIC_LAB -> {
                                    (slideInHorizontally(
                                        initialOffsetX = { it / 3 },
                                        animationSpec = spring(
                                            dampingRatio = Spring.DampingRatioLowBouncy,
                                            stiffness = Spring.StiffnessMediumLow
                                        )
                                    ) + fadeIn(spring(stiffness = Spring.StiffnessMedium))) togetherWith
                                        fadeOut(spring(stiffness = Spring.StiffnessMedium))
                                }
                                AppScreen.GALLERY, AppScreen.PORTRAIT_EDITOR -> {
                                    (scaleIn(
                                        initialScale = 0.90f,
                                        animationSpec = spring(
                                            dampingRatio = Spring.DampingRatioMediumBouncy,
                                            stiffness = Spring.StiffnessMedium
                                        )
                                    ) + fadeIn()) togetherWith fadeOut()
                                }
                                AppScreen.CAMERA -> {
                                    fadeIn(spring(stiffness = Spring.StiffnessMediumLow)) togetherWith
                                        (slideOutHorizontally(
                                            targetOffsetX = { it / 3 },
                                            animationSpec = spring(stiffness = Spring.StiffnessMedium)
                                        ) + fadeOut())
                                }
                            }
                        },
                        label = "vela_screen_nav"
                    ) { activeScreen ->
                        when (activeScreen) {
                            AppScreen.CAMERA -> CameraScreen(viewModel = viewModel)
                            AppScreen.GALLERY -> {
                                val photo = lastPhoto
                                if (photo != null) {
                                    GalleryPreviewScreen(
                                        photo = photo,
                                        atmosphereBitmap = atmosphereBitmap,
                                        onBack = { viewModel.navigateTo(AppScreen.CAMERA) },
                                        onOpenLightroom = { p, activeUri -> viewModel.openInLightroom(this@MainActivity, p, activeUri) },
                                        onOpenGallery = { p, activeUri -> viewModel.openInGallery(this@MainActivity, p, activeUri) },
                                        onDelete = { viewModel.deletePhoto(it) },
                                        onRetryJob = { viewModel.retryJob(it) },
                                        onOpenDiagnosticLab = { viewModel.navigateTo(AppScreen.DIAGNOSTIC_LAB) },
                                        onOpenPortraitEditor = { p -> viewModel.openPortraitEditorForPhoto(p) },
                                        onImportToEditor = { galleryImportLauncher.launch(arrayOf("image/*")) }
                                    )
                                } else {
                                    CameraScreen(viewModel = viewModel)
                                }
                            }
                            AppScreen.PORTRAIT_EDITOR -> {
                                PortraitEditorScreen(
                                    initialSessionId = activeEditSessionId,
                                    sessions = editSessions,
                                    isImporting = isImportingPortrait,
                                    atmosphereBitmap = atmosphereBitmap,
                                    loadDualLuts = { viewModel.loadDualLutsCached() },
                                    onSelectSession = { sid -> viewModel.openPortraitEditor(sid) },
                                    onImportFromGallery = { galleryImportLauncher.launch(arrayOf("image/*")) },
                                    onExportComplete = { viewModel.notifyEditedPhotoSaved() },
                                    onBack = { viewModel.navigateTo(AppScreen.CAMERA) }
                                )
                            }
                            AppScreen.SETTINGS -> {
                                val depthStatus by viewModel.depthEngineTelemetry.collectAsState()
                                val edgeSamStatus by viewModel.edgeSamTelemetry.collectAsState()
                                SettingsScreen(
                                    settings = settings,
                                    diagnostics = diagnostics,
                                    atmosphereBitmap = atmosphereBitmap,
                                    depthEngineStatus = depthStatus,
                                    edgeSamStatus = edgeSamStatus,
                                    gravityOrientationStatus = viewModel.getGravityOrientationTelemetry(),
                                    onOpenDiagnosticLab = { viewModel.navigateTo(AppScreen.DIAGNOSTIC_LAB) },
                                    onImportSubjectLut = { subjectLutLauncher.launch(arrayOf("*/*")) },
                                    onImportBackgroundLut = { backgroundLutLauncher.launch(arrayOf("*/*")) },
                                    onResetLumoLuts = { viewModel.resetLumoLuts() },
                                    portraitEditStorageBytes = portraitEditStorageBytes,
                                    onClearPortraitEditData = { viewModel.clearPortraitEditData() },
                                    onBack = { viewModel.navigateTo(AppScreen.CAMERA) },
                                    onUpdateSettings = { viewModel.updateSettings(it) },
                                    onUpdateClearChem = { viewModel.updateClearChem(it) },
                                    onResetClearChem = { viewModel.resetClearChem() }
                                )
                            }
                            AppScreen.DIAGNOSTIC_LAB -> {
                                DiagnosticLabScreen(
                                    diagnostics = diagnostics,
                                    atmosphereBitmap = atmosphereBitmap,
                                    onBack = { viewModel.navigateTo(AppScreen.SETTINGS) }
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.startOrientationTracking()
    }

    override fun onPause() {
        super.onPause()
        viewModel.stopOrientationTracking()
        viewModel.closeCamera()
    }
}

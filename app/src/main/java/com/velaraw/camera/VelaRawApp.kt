package com.velaraw.camera

import android.app.Application
import com.google.android.gms.common.moduleinstall.ModuleInstall
import com.google.android.gms.common.moduleinstall.ModuleInstallRequest
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import com.velaraw.camera.data.MediaStoreRepository
import com.velaraw.camera.data.SettingsRepository
import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.pipeline.PortraitJobManager
import com.velaraw.camera.portrait.PortraitDepthEngine

class VelaRawApp : Application() {
    lateinit var settingsRepository: SettingsRepository
        private set

    lateinit var mediaStoreRepository: MediaStoreRepository
        private set

    lateinit var portraitDepthEngine: PortraitDepthEngine
        private set

    lateinit var portraitJobManager: PortraitJobManager
        private set

    override fun onCreate() {
        super.onCreate()
        settingsRepository = SettingsRepository(this)
        mediaStoreRepository = MediaStoreRepository(this)
        portraitDepthEngine = PortraitDepthEngine(this)
        portraitJobManager = PortraitJobManager(this, mediaStoreRepository, portraitDepthEngine)
        portraitJobManager.ensureRecovered()
        PortraitDiagnosticLab.loadPersisted(this)
        prefetchMlKitSubjectSegmentation()
    }

    private fun prefetchMlKitSubjectSegmentation() {
        runCatching {
            val client = SubjectSegmentation.getClient(
                SubjectSegmenterOptions.Builder()
                    .enableForegroundConfidenceMask()
                    .enableMultipleSubjects(
                        SubjectSegmenterOptions.SubjectResultOptions.Builder()
                            .enableConfidenceMask()
                            .build()
                    )
                    .build()
            )
            val req = ModuleInstallRequest.newBuilder()
                .addApi(client)
                .build()
            ModuleInstall.getClient(this).installModules(req)
        }
    }
}

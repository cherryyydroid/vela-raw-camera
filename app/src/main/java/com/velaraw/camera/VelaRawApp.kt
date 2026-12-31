package com.velaraw.camera

import android.app.Application
import com.velaraw.camera.data.MediaStoreRepository
import com.velaraw.camera.data.SettingsRepository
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
        com.velaraw.camera.diagnostic.PortraitDiagnosticLab.loadPersisted(this)
    }
}

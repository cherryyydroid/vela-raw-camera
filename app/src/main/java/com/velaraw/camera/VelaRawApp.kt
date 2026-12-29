package com.velaraw.camera

import android.app.Application
import com.velaraw.camera.data.MediaStoreRepository
import com.velaraw.camera.data.SettingsRepository

class VelaRawApp : Application() {
    lateinit var settingsRepository: SettingsRepository
        private set

    lateinit var mediaStoreRepository: MediaStoreRepository
        private set

    override fun onCreate() {
        super.onCreate()
        settingsRepository = SettingsRepository(this)
        mediaStoreRepository = MediaStoreRepository(this)
    }
}

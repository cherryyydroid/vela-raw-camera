package com.velaraw.camera.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DualPortraitDefaultsTest {

    @Test
    fun settings_disableFlatDngByDefault_andKeep24MpDefault() {
        val defaults = VelaSettings()
        assertFalse("Flat .dng saving must be OFF by default", defaults.saveFlatDng)
        assertEquals(OutputResolution.SUPER_RES_24MP, defaults.outputResolution)
        assertEquals(4242, defaults.outputResolution.shortEdge)
        assertEquals(5656, defaults.outputResolution.longEdge)
    }

    @Test
    fun formatMode_exposesRawPlusLumoDefaultPill() {
        assertEquals("RAW + LUMO", FormatMode.RAW_PLUS_LUMO.displayLabel)
        assertEquals("RAW+LUMO", FormatMode.RAW_PLUS_LUMO.shortLabel)
        assertEquals("RAW NEUTRAL", FormatMode.RAW_NEUTRAL.displayLabel)
        assertEquals("LUMO COLOR", FormatMode.LUMO_ONLY.displayLabel)
    }

    @Test
    fun mediaStore_pairsDualRawAndLumo24MpPortraitsByTimestamp() {
        val base = "VELA_PORTRAIT_20261231_101530_123"
        val rawName = MediaStoreRepository.rawPortraitBaseName(base)
        val lumoName = MediaStoreRepository.lumoPortraitBaseName(base)

        assertEquals("VELA_RAW_PORTRAIT_20261231_101530_123", rawName)
        assertEquals("VELA_LUMO_PORTRAIT_20261231_101530_123", lumoName)
        assertEquals(100, MediaStoreRepository.PORTRAIT_JPEG_QUALITY)

        val keyRaw = MediaStoreRepository.extractPairKeyStatic("$rawName.jpg")
        val keyLumo = MediaStoreRepository.extractPairKeyStatic("$lumoName.jpg")
        val keyDng = MediaStoreRepository.extractPairKeyStatic("$base.dng")
        val keyDepth = MediaStoreRepository.extractPairKeyStatic("${base}_DEPTH.png")

        assertEquals(keyRaw, keyLumo)
        assertEquals(keyRaw, keyDng)
        assertEquals(keyRaw, keyDepth)
        assertTrue(keyRaw.isNotEmpty())
    }
}

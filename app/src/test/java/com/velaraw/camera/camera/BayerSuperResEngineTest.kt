package com.velaraw.camera.camera

import android.hardware.camera2.CameraCharacteristics
import com.velaraw.camera.data.OutputResolution
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class BayerSuperResEngineTest {

    @Test
    fun channelForPixel_matchesAllFourBayerPatterns() {
        // RGGB
        val rggb = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(0, 0, rggb))
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(1, 0, rggb))
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(0, 1, rggb))
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(1, 1, rggb))

        // GRBG
        val grbg = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(0, 0, grbg))
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(1, 0, grbg))
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(0, 1, grbg))
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(1, 1, grbg))

        // GBRG
        val gbrg = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(0, 0, gbrg))
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(1, 0, gbrg))
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(0, 1, gbrg))
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(1, 1, gbrg))

        // BGGR
        val bggr = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(0, 0, bggr))
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(1, 0, bggr))
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(0, 1, bggr))
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(1, 1, bggr))
    }

    @Test
    fun computeTargetCanvasSize_honorsOrientationAndNative64MpPassThrough() {
        assertEquals(4624 to 3468, BayerSuperResEngine.computeTargetCanvasSize(4624, 3468, OutputResolution.NATIVE_16MP))
        assertEquals(5656 to 4242, BayerSuperResEngine.computeTargetCanvasSize(4624, 3468, OutputResolution.SUPER_RES_24MP))
        assertEquals(6528 to 4896, BayerSuperResEngine.computeTargetCanvasSize(4624, 3468, OutputResolution.ULTRA_SR_32MP))
        // Portrait raw dimensions keep portrait canvas order and even alignment
        assertEquals(4242 to 5656, BayerSuperResEngine.computeTargetCanvasSize(3468, 4624, OutputResolution.SUPER_RES_24MP))
        // Native 64MP sensor is passed through untouched
        assertEquals(9248 to 6936, BayerSuperResEngine.computeTargetCanvasSize(9248, 6936, OutputResolution.SUPER_RES_24MP))
    }

    @Test
    fun huberAndWienerWeights_suppressOutliersMonotonically() {
        assertEquals(1.0f, BayerSuperResEngine.huberWeight(0.01f, 0.05f), 1e-5f)
        val mid = BayerSuperResEngine.huberWeight(0.10f, 0.05f)
        val large = BayerSuperResEngine.huberWeight(0.50f, 0.05f)
        assertEquals(0.50f, mid, 1e-5f)
        assertEquals(0.10f, large, 1e-5f)
        assertTrue(BayerSuperResEngine.huberWeight(100f, 0.05f) >= 0.05f)

        assertEquals(1.0f, BayerSuperResEngine.wienerWeight(0f, 0.01f), 1e-5f)
        val wSmall = BayerSuperResEngine.wienerWeight(0.005f, 0.01f)
        val wLarge = BayerSuperResEngine.wienerWeight(0.5f, 0.01f)
        assertTrue(wSmall > wLarge)
        assertTrue(wLarge >= 0.08f)
    }
}

package com.velaraw.camera.camera

import com.velaraw.camera.data.SceneLuminanceStats
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ExposureEngineTest {

    @Test
    fun backlitOvercastSkyWithDimFace_liftsExposureInsteadOfDarkening() {
        val stats = SceneLuminanceStats(
            p05 = 0.06f,
            p50 = 0.42f,
            p90 = 0.88f,
            p99 = 0.98f,
            specularFraction = 0.01f,
            clippingFraction = 0.14f,       // bright overcast sky clips overall frame
            nonSkyClippingFraction = 0.01f, // subject / ground is NOT clipping
            skyP90 = 0.92f,
            subjectMidtoneP50 = 0.24f,
            hasFaceLock = true
        )
        val bias = ExposureEngine.computeSmartHighlightBiasEv(stats)
        assertTrue("Expected positive backlit lift, got $bias", bias in 0.28f..0.55f)
    }

    @Test
    fun severeNonSkyClippingWithoutFaceLock_biasesDownward() {
        val stats = SceneLuminanceStats(
            p05 = 0.10f,
            p50 = 0.62f,
            p90 = 0.93f,
            p99 = 0.99f,
            specularFraction = 0.01f,
            clippingFraction = 0.12f,
            nonSkyClippingFraction = 0.10f,
            skyP90 = 0.76f,
            subjectMidtoneP50 = 0.58f,
            hasFaceLock = false
        )
        val bias = ExposureEngine.computeSmartHighlightBiasEv(stats)
        assertTrue("Expected negative clipping bias, got $bias", bias <= -0.45f && bias >= -0.50f)
    }

    @Test
    fun nonSkyClippingWithFaceLock_capsNegativeBiasToProtectFace() {
        val stats = SceneLuminanceStats(
            p05 = 0.08f,
            p50 = 0.50f,
            p90 = 0.90f,
            p99 = 0.99f,
            specularFraction = 0.01f,
            clippingFraction = 0.11f,
            nonSkyClippingFraction = 0.09f,
            skyP90 = 0.70f,
            subjectMidtoneP50 = 0.42f,
            hasFaceLock = true
        )
        val bias = ExposureEngine.computeSmartHighlightBiasEv(stats)
        assertEquals(-0.20f, bias, 1e-4f)
    }

    @Test
    fun balancedScene_appliesZeroBias() {
        val stats = SceneLuminanceStats(
            p05 = 0.08f,
            p50 = 0.46f,
            p90 = 0.78f,
            p99 = 0.90f,
            specularFraction = 0.005f,
            clippingFraction = 0.01f,
            nonSkyClippingFraction = 0.005f,
            skyP90 = 0.72f,
            subjectMidtoneP50 = 0.44f,
            hasFaceLock = false
        )
        assertEquals(0f, ExposureEngine.computeSmartHighlightBiasEv(stats), 1e-4f)
    }
}

package com.velaraw.camera

import android.hardware.camera2.CameraCharacteristics
import com.velaraw.camera.camera.BayerSuperResEngine
import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.portrait.PortraitDepthEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class OverhaulVerificationTest {

    @Test
    fun malvarHeCutlerDemosaic_eliminatesRgbZipperingOnSharpVerticalAndDiagonalNeutralEdges() {
        val w = 48
        val h = 48
        val r = FloatArray(w * h)
        val g = FloatArray(w * h)
        val b = FloatArray(w * h)

        val cases = listOf(
            "Vertical B&W step" to { x: Int, _: Int -> if (x >= 24) 1.0f else 0.0f },
            "Diagonal B&W step" to { x: Int, y: Int -> if (x + y >= 48) 1.0f else 0.0f }
        )

        for ((label, fn) in cases) {
            val mosaic = FloatArray(w * h) { idx ->
                val x = idx % w
                val y = idx / w
                fn(x, y)
            }
            BayerSuperResEngine.demosaicMalvarHeCutler(
                mosaic = mosaic,
                w = w,
                h = h,
                cfaPattern = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB,
                outR = r,
                outG = g,
                outB = b
            )

            var maxRg = 0f
            var maxBg = 0f
            for (y in 4 until h - 4) {
                for (x in 4 until w - 4) {
                    val i = y * w + x
                    val dr = abs(r[i] - g[i])
                    val db = abs(b[i] - g[i])
                    if (dr > maxRg) maxRg = dr
                    if (db > maxBg) maxBg = db
                }
            }
            assertTrue("$label max |R-G| must be < 0.03 (got $maxRg)", maxRg < 0.03f)
            assertTrue("$label max |B-G| must be < 0.03 (got $maxBg)", maxBg < 0.03f)
        }
    }

    @Test
    fun postRawSensitivityBoost200_scalesLinearExposureExactly2x() {
        assertEquals(2.0f, BayerSuperResEngine.postRawSensitivityGain(200), 1e-5f)
        assertEquals(0.50f, BayerSuperResEngine.applyPostRawSensitivityBoost(0.25f, 200), 1e-5f)
        assertEquals(0.25f, BayerSuperResEngine.applyPostRawSensitivityBoost(0.25f, 100), 1e-5f)
        assertEquals(0.375f, BayerSuperResEngine.applyPostRawSensitivityBoost(0.25f, 150), 1e-5f)
        // NaN guard
        assertEquals(0.0f, BayerSuperResEngine.applyPostRawSensitivityBoost(Float.NaN, 200), 1e-5f)
    }

    @Test
    fun diagnosticLabJson_persistsAcrossColdReads() {
        val tempFile = File(System.getProperty("java.io.tmpdir"), "vela_diag_${System.nanoTime()}/last_portrait_diag.json")
        try {
            val saved = PortraitDiagnosticLab.PersistedTelemetry(
                jobId = "job-42",
                displayName = "VELA_PORTRAIT_20261231_174158",
                stage = "COMPLETED",
                timestampMs = 1798720000000L,
                sourceResolutionLabel = "16.0MP RAW_SENSOR 4624x3468",
                outputResolutionLabel = "4242×5656",
                framesMerged = 5,
                framesRejected = 1,
                hdrShortFramesMerged = 1,
                postRawSensitivityBoost = 185,
                burstMergeMs = 2400L,
                depthEngineName = "Apple Depth Pro 2-S INT8",
                depthInferenceMs = 2600L,
                depthPro2FocalPx = 1120.5f,
                sam2EngineName = "SAM 2.1 Hiera-Small",
                sam2Ms = 3100L,
                sam2MaskCoveragePct = 38.4f,
                bokehBackend = "GLES30-GPU",
                bokehMs = 320L,
                lutBackend = "GLES30-3DLUT",
                lutMs = 410L,
                rawVsLumoMeanRgbDelta = 0.052f,
                subjectLutName = "LUMO Subject HNCS (Built-in)",
                backgroundLutName = "Hasselblad Background (Built-in)",
                rawOutputInfo = "DCIM/VelaRaw/VELA_RAW_PORTRAIT.jpg (4242×5656, 5120 KB)",
                lumoOutputInfo = "DCIM/VelaRaw/VELA_LUMO_PORTRAIT.jpg (4242×5656, 5210 KB)",
                totalRenderMs = 11200L,
                errorsAndFallbacks = "DepthPro2 OutOfMemoryError -> DA-V2 fallback"
            )
            PortraitDiagnosticLab.writeTelemetryToFile(tempFile, saved)

            val loaded = PortraitDiagnosticLab.readTelemetryFromFile(tempFile)
            assertNotNull("Cold read must recover persisted telemetry", loaded)
            assertEquals("job-42", loaded!!.jobId)
            assertEquals("COMPLETED", loaded.stage)
            assertEquals(185, loaded.postRawSensitivityBoost)
            assertEquals(1120.5f, loaded.depthPro2FocalPx, 1e-2f)
            assertEquals(38.4f, loaded.sam2MaskCoveragePct, 1e-2f)
            assertEquals("GLES30-GPU", loaded.bokehBackend)
            assertEquals("GLES30-3DLUT", loaded.lutBackend)
            assertEquals(0.052f, loaded.rawVsLumoMeanRgbDelta, 1e-4f)
            assertTrue(loaded.errorsAndFallbacks.contains("OutOfMemoryError"))
        } finally {
            tempFile.parentFile?.deleteRecursively()
        }
    }

    @Test
    fun simulatedUltraDepthOom_triggersAutomaticFallbackAndCompletesDualExport() {
        val errors = ArrayList<String>()
        var fallbackRan = false
        val depthMap = PortraitDepthEngine.runUltraWithGuaranteedFallback(
            runUltra = { throw OutOfMemoryError("Simulated Depth Pro 2-S OOM") },
            runFallback = {
                fallbackRan = true
                FloatArray(64) { 0.45f }
            },
            onErrorRecorded = { errors.add(it) }
        )
        assertTrue("Fallback must run after Ultra Depth OOM", fallbackRan)
        assertNotNull("Dual portrait export must still receive fallback depth", depthMap)
        assertEquals(64, depthMap!!.size)
        assertEquals(1, errors.size)
        assertTrue("Failure log must record OutOfMemoryError", errors[0].contains("OutOfMemoryError"))
    }
}

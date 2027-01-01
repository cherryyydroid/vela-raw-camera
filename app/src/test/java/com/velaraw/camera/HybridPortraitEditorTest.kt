package com.velaraw.camera

import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.editor.EditorTapAndDepthLogic
import com.velaraw.camera.editor.PortraitSessionStore
import com.velaraw.camera.editor.RefineBrushEngine
import com.velaraw.camera.editor.TiledExportMath
import com.velaraw.camera.gpu.PortraitEditorGlEngine
import com.velaraw.camera.portrait.SubjectSelectionLogic
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class HybridPortraitEditorTest {

    // (a) PortraitSessionStore: 16-bit RG depth packing (< 1e-4), state.json persistence (incl. sharpBand/falloffGamma/blurIntensity), and pruning
    @Test
    fun portraitSessionStore_depthRg16RoundTrip_stateJson_andPruning() {
        val w = 64
        val h = 64
        val input = FloatArray(w * h) { i -> i.toFloat() / (w * h - 1).toFloat() }
        val packed = PortraitSessionStore.packDepth16Rg(input, w, h)
        val unpacked = PortraitSessionStore.unpackDepth16Rg(packed)
        val maxErr = PortraitSessionStore.maxRoundTripError(input, unpacked)
        assertTrue("Expected 16-bit RG round-trip error < 1e-4, got $maxErr", maxErr < 1e-4f)

        val state = PortraitSessionStore.PortraitEditState(
            sessionId = "sess_abc123",
            createdAtMs = 1_735_000_000_000L,
            sourceMode = EditorTapAndDepthLogic.SourceMode.IMPORTED_RAW.serialized,
            lensLabel = "2x (50mm)",
            width = 3000,
            height = 4000,
            focusX = 0.42f,
            focusY = 0.37f,
            selectedSubjectId = 2,
            focalDepth = 0.78f,
            sharpBand = 0.14f,
            falloffGamma = 1.65f,
            apertureFStop = 2.4f,
            blurIntensity = 0.72f,
            lutIntensity = 0.85f,
            hasBrushEdits = true,
            latestRawUri = "content://media/raw/1",
            latestLumoUri = "content://media/lumo/2",
            iso = 400,
            exposureTimeNs = 33_333_333L,
            focalEquivMm = 50
        )
        val parsed = PortraitSessionStore.PortraitEditState.fromJson(state.toJson())
        assertNotNull(parsed)
        assertEquals(state.sessionId, parsed!!.sessionId)
        assertEquals(state.sourceMode, parsed.sourceMode)
        assertEquals(state.createdAtMs, parsed.createdAtMs)
        assertEquals(state.selectedSubjectId, parsed.selectedSubjectId)
        assertEquals(state.sharpBand, parsed.sharpBand, 0.001f)
        assertEquals(state.falloffGamma, parsed.falloffGamma, 0.001f)
        assertEquals(state.apertureFStop, parsed.apertureFStop, 0.001f)
        assertEquals(state.blurIntensity, parsed.blurIntensity, 0.001f)
        assertEquals(state.focusX, parsed.focusX, 0.001f)
        assertEquals(state.lutIntensity, parsed.lutIntensity, 0.001f)
        assertTrue(parsed.hasBrushEdits)

        // Backward-compatibility check for legacy "fStop" JSON key
        val legacy = PortraitSessionStore.PortraitEditState.fromJson("""{"sessionId":"old_1","fStop":4.0,"focalDepth":0.6}""")
        assertNotNull(legacy)
        assertEquals(4.0f, legacy!!.apertureFStop, 0.001f)
        assertEquals(EditorTapAndDepthLogic.SourceMode.SESSION.serialized, legacy.sourceMode)

        // Rolling cache pruning
        val tmpRoot = Files.createTempDirectory("vela_sessions_test").toFile()
        try {
            for (i in 1..5) {
                val d = File(tmpRoot, "s_$i").apply { mkdirs() }
                val st = state.copy(sessionId = "s_$i", createdAtMs = i * 1000L)
                File(d, PortraitSessionStore.STATE_JSON).writeText(st.toJson())
            }
            val removed = PortraitSessionStore.pruneOldSessions(tmpRoot, maxSessions = 3)
            assertEquals(2, removed)
            val remaining = tmpRoot.listFiles { f -> f.isDirectory }!!.map { it.name }.toSet()
            assertEquals(setOf("s_3", "s_4", "s_5"), remaining)
        } finally {
            tmpRoot.deleteRecursively()
        }
    }

    // (b) EditorTapAndDepthLogic: subject tap lock, background depth-only, manual clamping, slider math, and LUMO import defaulting 0f
    @Test
    fun editorTapAndDepthLogic_tapLock_clamping_andLumoImportDefaults() {
        val w = 100
        val h = 100
        val s1 = SubjectSelectionLogic.SubjectMaskCandidate(
            startX = 10, startY = 20, width = 30, height = 60,
            confidenceMask = FloatArray(30 * 60) { 0.95f }
        )
        val s2 = SubjectSelectionLogic.SubjectMaskCandidate(
            startX = 60, startY = 25, width = 25, height = 50,
            confidenceMask = FloatArray(25 * 50) { 0.92f }
        )
        val (ids, count) = SubjectSelectionLogic.buildSubjectIdMap(listOf(s1, s2), w, h)
        assertEquals(2, count)

        val depth = FloatArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            when {
                x in 10..39 && y in 20..79 -> 0.86f
                x in 60..84 && y in 25..74 -> 0.62f
                else -> 0.18f
            }
        }

        // Subject tap lock
        val hit1 = EditorTapAndDepthLogic.resolveTapFocus(0.25f, 0.50f, ids, depth, w, h, forceDepthOnly = false)
        assertEquals(1, hit1.selectedSubjectId)
        assertEquals(0.86f, hit1.focalDepth, 0.02f)

        // Force depth-only rescue overrides subject ID to 0 even when tapping a subject
        val forced = EditorTapAndDepthLogic.resolveTapFocus(0.25f, 0.50f, ids, depth, w, h, forceDepthOnly = true)
        assertEquals(0, forced.selectedSubjectId)
        assertEquals(0.86f, forced.focalDepth, 0.02f)

        // Empty background tap switches to depth-only focus
        val hitBg = EditorTapAndDepthLogic.resolveTapFocus(0.50f, 0.05f, ids, depth, w, h, forceDepthOnly = false)
        assertEquals(0, hitBg.selectedSubjectId)
        assertEquals(0.18f, hitBg.focalDepth, 0.02f)

        // Manual clamping checks
        assertEquals(0.0f, EditorTapAndDepthLogic.clampFocusPlane(-0.4f), 0.0001f)
        assertEquals(1.0f, EditorTapAndDepthLogic.clampFocusPlane(1.7f), 0.0001f)
        assertEquals(EditorTapAndDepthLogic.MIN_SHARP_BAND, EditorTapAndDepthLogic.clampSharpBand(0.0f), 0.0001f)
        assertEquals(EditorTapAndDepthLogic.MAX_SHARP_BAND, EditorTapAndDepthLogic.clampSharpBand(0.9f), 0.0001f)
        assertEquals(EditorTapAndDepthLogic.MIN_FALLOFF_GAMMA, EditorTapAndDepthLogic.clampFalloffGamma(0.1f), 0.0001f)
        assertEquals(EditorTapAndDepthLogic.MAX_FALLOFF_GAMMA, EditorTapAndDepthLogic.clampFalloffGamma(9.0f), 0.0001f)
        assertEquals(0.0f, EditorTapAndDepthLogic.clampBlurIntensity(-1f), 0.0001f)
        assertEquals(1.0f, EditorTapAndDepthLogic.clampBlurIntensity(2f), 0.0001f)

        // Aperture f/16 (0.0) <-> f/1.4 (1.0) & ramp slider round-trips
        assertEquals(16.0f, EditorTapAndDepthLogic.apertureFractionToFStop(0f), 0.01f)
        assertEquals(1.4f, EditorTapAndDepthLogic.apertureFractionToFStop(1f), 0.01f)
        assertEquals(2.8f, EditorTapAndDepthLogic.apertureFractionToFStop(EditorTapAndDepthLogic.fStopToApertureFraction(2.8f)), 0.02f)
        assertEquals(1.2f, EditorTapAndDepthLogic.rampSliderToGamma(EditorTapAndDepthLogic.gammaToRampSlider(1.2f)), 0.02f)

        // Source mode detection & imported LUMO defaulting lutIntensity = 0f (no double LUT!)
        val lumoMode = EditorTapAndDepthLogic.detectSourceMode("VELA_LUMO_PORTRAIT_20261231_120000.jpg")
        val rawMode = EditorTapAndDepthLogic.detectSourceMode("VELA_RAW_PORTRAIT_20261231_120000.jpg")
        val galMode = EditorTapAndDepthLogic.detectSourceMode("IMG_20261231.jpg")
        assertEquals(EditorTapAndDepthLogic.SourceMode.IMPORTED_LUMO, lumoMode)
        assertEquals(EditorTapAndDepthLogic.SourceMode.IMPORTED_RAW, rawMode)
        assertEquals(EditorTapAndDepthLogic.SourceMode.IMPORTED_GALLERY, galMode)
        assertEquals(0.0f, EditorTapAndDepthLogic.defaultLutIntensityFor(lumoMode, 1.0f), 0.0001f)
        assertEquals(1.0f, EditorTapAndDepthLogic.defaultLutIntensityFor(rawMode, 1.0f), 0.0001f)
        assertEquals(0.8f, EditorTapAndDepthLogic.defaultLutIntensityFor(galMode, 0.8f), 0.0001f)
    }

    // (c) RefineBrushEngine: Keep Sharp (>128), Force Blur (<128), 15-step Undo rollback, and Reset back to 128
    @Test
    fun refineBrushEngine_feathering_undo15_andReset() {
        val brush = RefineBrushEngine(width = 80, height = 80)
        assertFalse(brush.isModified())
        assertFalse(brush.canUndo())

        brush.beginStroke()
        brush.applyDab(0.5f, 0.5f, radiusNorm = 0.12f, tool = RefineBrushEngine.BrushTool.KEEP_SHARP, strength = 1f)
        assertTrue(brush.isModified())
        val m1 = brush.snapshotMask()
        assertEquals(255, m1[40 * 80 + 40].toInt() and 0xFF)
        val edge = m1[40 * 80 + 48].toInt() and 0xFF
        assertTrue("Expected feathered Keep Sharp edge > 128 && < 255, got $edge", edge in 129..254)

        brush.beginStroke()
        brush.applyDab(0.2f, 0.2f, radiusNorm = 0.10f, tool = RefineBrushEngine.BrushTool.BLUR, strength = 1f)
        val m2 = brush.snapshotMask()
        assertEquals(0, m2[16 * 80 + 16].toInt() and 0xFF)
        assertTrue((m2[16 * 80 + 21].toInt() and 0xFF) < 128)

        for (step in 1..20) {
            brush.beginStroke()
            brush.applyDab(0.1f + step * 0.03f, 0.8f, 0.05f, RefineBrushEngine.BrushTool.KEEP_SHARP, 1f)
        }
        assertEquals(RefineBrushEngine.MAX_UNDO_STEPS, brush.undoCount())
        var undos = 0
        while (brush.undo()) undos++
        assertEquals(RefineBrushEngine.MAX_UNDO_STEPS, undos)

        brush.reset(pushUndo = true)
        assertFalse(brush.isModified())
        assertEquals(128, brush.snapshotMask()[0].toInt() and 0xFF)
    }

    // (d) TiledExportMath: 100% coverage on 16MP / 12MP / 8MP with zero out-of-bounds and apronPx >= maxBlurRadiusPx
    @Test
    fun tiledExportMath_fullCoverage_noBoundsError_andApronConstraint() {
        val resolutions = listOf(
            3468 to 4624, // 16MP
            3000 to 4000, // 12MP
            2448 to 3264  // 8MP
        )
        for ((w, h) in resolutions) {
            val maxBlur = PortraitEditorGlEngine.computeFullMaxBlurRadiusPx(w, h, 1.4f, 1.0f)
            val apron = TiledExportMath.computeApronPx(maxBlur)
            assertTrue("apron ($apron) must be >= maxBlur ($maxBlur) and >= 64", apron >= maxBlur && apron >= 64)

            val tiles = TiledExportMath.computeTiles(w, h, tileInner = 1024, maxBlurRadiusPx = maxBlur)
            assertTrue(tiles.isNotEmpty())

            var coveredPixels = 0L
            for (t in tiles) {
                assertTrue(t.innerX >= 0 && t.innerY >= 0)
                assertTrue(t.innerX + t.innerW <= w && t.innerY + t.innerH <= h)
                assertTrue(t.paddedX >= 0 && t.paddedY >= 0)
                assertTrue(t.paddedX + t.paddedW <= w && t.paddedY + t.paddedH <= h)
                assertEquals(t.innerX - t.paddedX, t.innerOffsetInPaddedX)
                assertEquals(t.innerY - t.paddedY, t.innerOffsetInPaddedY)
                assertTrue(t.innerOffsetInPaddedX + t.innerW <= t.paddedW)
                assertTrue(t.innerOffsetInPaddedY + t.innerH <= t.paddedH)
                if (t.innerX > 0) assertTrue(t.innerOffsetInPaddedX >= apron)
                if (t.innerY > 0) assertTrue(t.innerOffsetInPaddedY >= apron)
                coveredPixels += t.innerW.toLong() * t.innerH.toLong()
            }
            assertEquals("100% coverage for ${w}x$h", w.toLong() * h.toLong(), coveredPixels)
        }
    }

    @Test
    fun totalWallTime_neverLessThanSequentialPhaseSum() {
        val phaseSum = 420L + 780L + 510L + 290L
        assertEquals(2450L, PortraitDiagnosticLab.computeTrueTotalWallMs(10_000L, 12_450L, phaseSum))
        assertEquals(phaseSum, PortraitDiagnosticLab.computeTrueTotalWallMs(10_000L, 10_500L, phaseSum))
    }
}

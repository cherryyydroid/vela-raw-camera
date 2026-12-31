package com.velaraw.camera

import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.editor.PortraitSessionStore
import com.velaraw.camera.editor.RefineBrushEngine
import com.velaraw.camera.editor.TiledExportMath
import com.velaraw.camera.gpu.HybridPortraitGlEngine
import com.velaraw.camera.portrait.SubjectSelectionLogic
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class HybridPortraitEditorTest {

    // (b+) Editor tap-focus logic: tap subject -> locks full subject ID; empty background -> depth-only; no tap -> foreground mask
    @Test
    fun editorTapFocus_locksFullSubjectOrSwitchesToDepthOnly() {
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

        // Tap inside subject 1 -> locks entire subject ID 1
        val hit1 = SubjectSelectionLogic.resolveEditorTapFocus(0.25f, 0.50f, ids, depth, w, h)
        assertEquals(1, hit1.selectedSubjectId)
        assertEquals(0.86f, hit1.focalDepth, 0.02f)

        // Tap inside subject 2 -> locks entire subject ID 2
        val hit2 = SubjectSelectionLogic.resolveEditorTapFocus(0.72f, 0.45f, ids, depth, w, h)
        assertEquals(2, hit2.selectedSubjectId)
        assertEquals(0.62f, hit2.focalDepth, 0.02f)

        // Tap empty far background (well outside 6% radius) -> depth-only focus (selectedSubjectId == 0)
        val hitBg = SubjectSelectionLogic.resolveEditorTapFocus(0.50f, 0.05f, ids, depth, w, h)
        assertEquals(0, hitBg.selectedSubjectId)
        assertEquals(0.18f, hitBg.focalDepth, 0.02f)

        // No tap -> foreground mask mode (selectedSubjectId == -1)
        val fg = FloatArray(w * h) { i -> if (ids[i].toInt() != 0) 0.95f else 0f }
        val noTap = SubjectSelectionLogic.selectSubjectMask(w, h, fg, listOf(s1, s2), depth, tapNorm = null)
        assertEquals(-1, noTap.selectedSubjectId)
        assertTrue(noTap.usedMlKit)
    }

    // (d) PortraitSessionStore 16-bit RG depth packing round-trip (< 1e-4), state.json persistence, and rolling cap pruning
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
            lensLabel = "2x (50mm)",
            width = 3000,
            height = 4000,
            focusX = 0.42f,
            focusY = 0.37f,
            selectedSubjectId = 2,
            focalDepth = 0.78f,
            fStop = 2.4f,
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
        assertEquals(state.createdAtMs, parsed.createdAtMs)
        assertEquals(state.selectedSubjectId, parsed.selectedSubjectId)
        assertEquals(state.fStop, parsed.fStop, 0.001f)
        assertEquals(state.focusX, parsed.focusX, 0.001f)
        assertEquals(state.lutIntensity, parsed.lutIntensity, 0.001f)
        assertTrue(parsed.hasBrushEdits)

        // Rolling cap pruning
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

    // (e) RefineBrushEngine Keep Sharp / Blur feathering, 15-step Undo stack, and Reset
    @Test
    fun refineBrushEngine_feathering_undo15_andReset() {
        val brush = RefineBrushEngine(width = 80, height = 80)
        assertFalse(brush.isModified())
        assertFalse(brush.canUndo())

        // Keep Sharp stroke creates 255 core with feathered transition between 128 and 255
        brush.beginStroke()
        brush.applyDab(0.5f, 0.5f, radiusNorm = 0.12f, tool = RefineBrushEngine.BrushTool.KEEP_SHARP, strength = 1f)
        assertTrue(brush.isModified())
        val m1 = brush.snapshotMask()
        val center = m1[40 * 80 + 40].toInt() and 0xFF
        val edge = m1[40 * 80 + 48].toInt() and 0xFF
        assertEquals(255, center)
        assertTrue("Expected feathered edge > 128 && < 255, got $edge", edge in 129..254)

        // Force Blur stroke pushes pixels toward 0
        brush.beginStroke()
        brush.applyDab(0.2f, 0.2f, radiusNorm = 0.10f, tool = RefineBrushEngine.BrushTool.BLUR, strength = 1f)
        val m2 = brush.snapshotMask()
        assertEquals(0, m2[16 * 80 + 16].toInt() and 0xFF)

        // 15-step undo cap enforcement
        for (step in 1..20) {
            brush.beginStroke()
            brush.applyDab(0.1f + step * 0.03f, 0.8f, 0.05f, RefineBrushEngine.BrushTool.KEEP_SHARP, 1f)
        }
        assertEquals(RefineBrushEngine.MAX_UNDO_STEPS, brush.undoCount())
        var undos = 0
        while (brush.undo()) undos++
        assertEquals(RefineBrushEngine.MAX_UNDO_STEPS, undos)

        // Reset restores uniform 128 default
        brush.reset(pushUndo = true)
        assertFalse(brush.isModified())
        assertEquals(128, brush.snapshotMask()[0].toInt() and 0xFF)
    }

    // (f) TiledExportMath apron-padded tile coverage across 16MP / 12MP / 8MP
    @Test
    fun tiledExportMath_fullCoverage_noBoundsError_andApronConstraint() {
        val resolutions = listOf(
            3468 to 4624, // 16MP 1x
            3000 to 4000, // 12MP 2x
            2448 to 3264  // 8MP 3x
        )
        for ((w, h) in resolutions) {
            val maxBlur = HybridPortraitGlEngine.computeFullMaxBlurRadiusPx(w, h, 1.4f)
            val apron = TiledExportMath.computeApronPx(maxBlur)
            assertTrue("apron ($apron) must be >= maxBlur ($maxBlur) and >= 64", apron >= maxBlur && apron >= 64)

            val tiles = TiledExportMath.computeTiles(w, h, tileInner = 1024, maxBlurRadiusPx = maxBlur)
            assertTrue(tiles.isNotEmpty())

            var coveredPixels = 0L
            for (t in tiles) {
                // Zero out-of-bounds checks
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
            assertEquals("100% non-overlapping coverage for ${w}x$h", w.toLong() * h.toLong(), coveredPixels)
        }
    }

    // (g) True Final Wall Time regression check
    @Test
    fun totalWallTime_neverLessThanSequentialPhaseSum() {
        val phaseSum = 420L + 780L + 510L + 290L // 2000ms
        assertEquals(2450L, PortraitDiagnosticLab.computeTrueTotalWallMs(10_000L, 12_450L, phaseSum))
        assertEquals(phaseSum, PortraitDiagnosticLab.computeTrueTotalWallMs(10_000L, 10_500L, phaseSum))
    }
}

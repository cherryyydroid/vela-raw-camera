package com.velaraw.camera

import com.velaraw.camera.camera.RawCaptureProcessor
import com.velaraw.camera.data.DepthQualityMode
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.VelaSettings
import com.velaraw.camera.diagnostic.PortraitDiagnosticLab
import com.velaraw.camera.portrait.MonocularDepthEstimator
import com.velaraw.camera.portrait.OcclusionAwareBokehRenderer
import com.velaraw.camera.portrait.SubjectSelectionLogic
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Verifies the 2–3 second flagship Portrait architecture overhaul:
 * (a) DA-V2 Small INT8 `[1, 3, 336, 252]` / `[1, 3, 252, 336]` multiple-of-14 shape & ImageNet norm.
 * (b) Smart full-subject selection (tap hit -> full subject; tap miss -> depth connected; no tap -> foreground).
 * (c) Wide focal sharp band keeps torso/shoulders (`alpha >= 0.85` & `focalDepth ± sharpBand`) at CoC = 0.
 * (d) TRUE end-to-end wall-clock timer strictly >= sum of sequential phases (no partial-timer bug).
 */
class SpeedOverhaulVerificationTest {

    @Test
    fun a_dav2SmallInt8_exactMultipleOf14ShapeAndImageNetNormalization() {
        // 3:4 portrait -> (252, 336) => tensor [1, 3, 336, 252]
        val (pw, ph) = MonocularDepthEstimator.computeInputSize(srcW = 3000, srcH = 4000)
        assertEquals(252, pw)
        assertEquals(336, ph)
        assertEquals(0, pw % 14)
        assertEquals(0, ph % 14)

        // 4:3 landscape -> (336, 252) => tensor [1, 3, 252, 336]
        val (lw, lh) = MonocularDepthEstimator.computeInputSize(srcW = 4000, srcH = 3000)
        assertEquals(336, lw)
        assertEquals(252, lh)
        assertEquals(0, lw % 14)
        assertEquals(0, lh % 14)

        // ImageNet NCHW normalization check on (0, 255, 128)
        val px = intArrayOf(
            (0xFF shl 24) or (0 shl 16) or (255 shl 8) or 128,
            (0xFF shl 24) or (124 shl 16) or (116 shl 8) or 104
        )
        val nchw = MonocularDepthEstimator.packRgbImageNetChw(px, width = 2, height = 1)
        assertEquals(6, nchw.size)
        // Pixel 0: R=0 -> (0 - 0.485)/0.229, G=1 -> (1 - 0.456)/0.224, B=128/255
        assertEquals((0f - 0.485f) / 0.229f, nchw[0], 1e-4f)
        assertEquals((1f - 0.456f) / 0.224f, nchw[2], 1e-4f)
        assertEquals(((128f / 255f) - 0.406f) / 0.225f, nchw[4], 1e-4f)
        // Pixel 1 sits near ImageNet mean -> values close to 0
        assertTrue(kotlin.math.abs(nchw[1]) < 0.02f)
        assertTrue(kotlin.math.abs(nchw[3]) < 0.02f)
        assertTrue(kotlin.math.abs(nchw[5]) < 0.02f)
    }

    @Test
    fun b_smartSubjectSelection_handlesTapHitTapMissAndNoTapFullForeground() {
        val w = 100
        val h = 100
        val depth = FloatArray(w * h) { 0.12f }
        // Person subject on left half (full head-to-torso: x=10..45, y=15..90)
        val subjMask = FloatArray(36 * 76) { 0.95f }
        val person = SubjectSelectionLogic.SubjectMaskCandidate(
            startX = 10, startY = 15, width = 36, height = 76, confidenceMask = subjMask
        )
        // Background mug/object on right side (NOT in ML Kit subjects list), uniform depth 0.52
        for (y in 40..65) {
            for (x in 65..85) {
                depth[y * w + x] = 0.52f
            }
        }
        // Full foreground mask covering person
        val fgMask = SubjectSelectionLogic.expandSubjectMask(person, w, h)

        // 1. Tap hits person head -> MUST return FULL head-to-torso mask (not head-only!)
        val tapHit = SubjectSelectionLogic.selectSubjectMask(
            imgW = w, imgH = h,
            foregroundMask = fgMask,
            subjects = listOf(person),
            depthMap = depth,
            tapNorm = 0.25f to 0.25f
        )
        assertTrue(tapHit.usedMlKit)
        assertTrue("Expected full-body torso pixel at (25, 80) to be masked", tapHit.mask[80 * w + 25] > 0.9f)
        assertTrue("Full subject coverage should exceed 25%, got ${tapHit.coveragePct}", tapHit.coveragePct > 25f)

        // 2. Tap misses ML Kit subjects (hits right-side mug) -> Depth-Guided Connected Component Mask!
        val tapMiss = SubjectSelectionLogic.selectSubjectMask(
            imgW = w, imgH = h,
            foregroundMask = fgMask,
            subjects = listOf(person),
            depthMap = depth,
            tapNorm = 0.75f to 0.52f
        )
        assertFalse(tapMiss.usedMlKit)
        assertEquals("Depth-Guided Connected", tapMiss.engineName)
        assertTrue("Connected mask must cover tapped mug interior", tapMiss.mask[55 * w + 75] > 0.8f)
        assertTrue("Connected mask must NOT leak to far background", tapMiss.mask[10 * w + 90] < 0.05f)

        // 3. No tap -> returns full foregroundConfidenceMask
        val noTap = SubjectSelectionLogic.selectSubjectMask(
            imgW = w, imgH = h,
            foregroundMask = fgMask,
            subjects = listOf(person),
            depthMap = depth,
            tapNorm = null
        )
        assertTrue(noTap.usedMlKit)
        assertEquals("ML Kit Subject Seg", noTap.engineName)
        assertTrue(noTap.mask[80 * w + 25] > 0.9f)
        assertTrue(noTap.mask[55 * w + 75] < 0.05f)
    }

    @Test
    fun c_wideFocalSharpBand_locksTorsoAndShouldersSharpWhileBackgroundRampsSmoothly() {
        val focal = 0.68f
        // Confident subject pixels (alpha >= 0.85) MUST stay CoC = 0 even at depth variations on torso/hands.
        assertEquals(0f, OcclusionAwareBokehRenderer.computeSignedCoc(0.45f, focal, 0.86f, 1.8f), 1e-6f)
        assertEquals(0f, OcclusionAwareBokehRenderer.computeSignedCoc(0.95f, focal, 0.90f, 1.4f), 1e-6f)

        // Nearby background within focalDepth ± sharpBand stays crisp (CoC = 0)
        assertEquals(0f, OcclusionAwareBokehRenderer.computeSignedCoc(focal - 0.06f, focal, 0.0f, 2.0f), 1e-6f)

        // Midground & far background ramp smoothly into stronger negative CoC
        val midBg = OcclusionAwareBokehRenderer.computeSignedCoc(0.42f, focal, 0.0f, 2.0f)
        val farBg = OcclusionAwareBokehRenderer.computeSignedCoc(0.10f, focal, 0.0f, 2.0f)
        assertTrue("Mid-ground should blur softly ($midBg)", midBg < -0.05f)
        assertTrue("Far background ($farBg) must blur more strongly than mid-ground ($midBg)", farBg < midBg)
    }

    @Test
    fun d_trueTotalWallTime_neverUnderreportsBelowSequentialPhases() {
        // Case 1: Real end-to-end elapsed time (2650ms) exceeds sequential phase sum (2300ms) -> reports 2650ms.
        val real = PortraitDiagnosticLab.computeTrueTotalWallMs(
            shutterElapsedMs = 10_000L,
            commitElapsedMs = 12_650L,
            minPhaseSumMs = 2_300L
        )
        assertEquals(2_650L, real)

        // Case 2: Regression guard when timer started late (e.g., partial stage = 400ms < sequential sum 2100ms).
        val guarded = PortraitDiagnosticLab.computeTrueTotalWallMs(
            shutterElapsedMs = 12_000L,
            commitElapsedMs = 12_400L,
            minPhaseSumMs = 2_100L
        )
        assertTrue("Total wall time must be >= sequential sum, got $guarded", guarded >= 2_100L)

        // Verify Spectra ISP tier sizes and default settings
        assertEquals(3468 to 4624, RawCaptureProcessor.portraitTierOutputSize(FocalPreset.WIDE_1X, true))
        assertEquals(3000 to 4000, RawCaptureProcessor.portraitTierOutputSize(FocalPreset.STANDARD_2X, true))
        assertEquals(2448 to 3264, RawCaptureProcessor.portraitTierOutputSize(FocalPreset.PORTRAIT_3X, true))
        assertEquals(4000 to 3000, RawCaptureProcessor.portraitTierOutputSize(FocalPreset.STANDARD_2X, false))

        val defaults = VelaSettings()
        assertEquals(DepthQualityMode.FAST_DEPTH_DAV2, defaults.depthQualityMode)
        assertFalse(defaults.proRawBurstMode)
        assertFalse(defaults.saveFlatDng)
        assertEquals(50, FocalPreset.STANDARD_2X.equivMm)
    }
}

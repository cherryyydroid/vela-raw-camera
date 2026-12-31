package com.velaraw.camera.portrait

import com.velaraw.camera.ml.OnnxModelStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class OcclusionBokehAndStoreTest {

    @Test
    fun signedCoc_locksSubjectSharpAndSeparatesForegroundFromBackground() {
        val focal = 0.65f
        val subjectCoc = OcclusionAwareBokehRenderer.computeSignedCoc(
            inverseDepth = 0.65f, focalDepth = focal, subjectAlpha = 0.95f, fStop = 2.0f
        )
        assertEquals("Confident subject must lock CoC = 0", 0f, subjectCoc, 1e-5f)

        val bgCoc = OcclusionAwareBokehRenderer.computeSignedCoc(
            inverseDepth = 0.10f, focalDepth = focal, subjectAlpha = 0.0f, fStop = 2.0f
        )
        val fgCoc = OcclusionAwareBokehRenderer.computeSignedCoc(
            inverseDepth = 0.98f, focalDepth = focal, subjectAlpha = 0.0f, fStop = 2.0f
        )
        assertTrue("Background CoC must be strictly negative, got $bgCoc", bgCoc < -0.2f)
        assertTrue("Foreground occluder CoC must be strictly positive, got $fgCoc", fgCoc > 0.2f)
    }

    @Test
    fun occlusionBokeh_isolatesBackgroundFromSubjectColorAndScattersForegroundOverSubject() {
        val w = 48
        val h = 48
        val src = IntArray(w * h)
        val depth = FloatArray(w * h)
        val matte = FloatArray(w * h)
        val fgCov = ByteArray(w * h)

        // Left half: far dark background (0, 0, 20), depth 0.08, matte 0.
        // Right half: bright red sharp subject (255, 0, 0), depth 0.65, matte 1.
        for (y in 0 until h) {
            for (x in 0 until w) {
                val i = y * w + x
                if (x < 24) {
                    src[i] = (0xFF shl 24) or 20
                    depth[i] = 0.08f
                    matte[i] = 0f
                } else {
                    src[i] = (0xFF shl 24) or (255 shl 16)
                    depth[i] = 0.65f
                    matte[i] = 1f
                }
            }
        }

        val isolated = OcclusionAwareBokehRenderer.renderOcclusionBufferLinear(
            srcArgb = src,
            inverseDepth = depth,
            subjectMatte = matte,
            width = w,
            height = h,
            focalDepth = 0.65f,
            fStop = 1.4f,
            maxRadiusPx = 10,
            fgCoverageOut = fgCov
        )
        // Background pixel 2px beside the bright red subject must NOT get red subject color halo bleed!
        val bgEdgePx = isolated[24 * w + 22]
        val redBleed = (bgEdgePx ushr 16) and 0xFF
        assertTrue("Red subject must NOT bleed into background, got R=$redBleed", redBleed < 5)

        // Now place a bright green foreground occluder dot (depth 0.99, matte 0) right over center of subject.
        for (y in 20..26) {
            for (x in 30..36) {
                val i = y * w + x
                src[i] = (0xFF shl 24) or (255 shl 8)
                depth[i] = 0.99f
                matte[i] = 0f
            }
        }
        val occluded = OcclusionAwareBokehRenderer.renderOcclusionBufferLinear(
            srcArgb = src,
            inverseDepth = depth,
            subjectMatte = matte,
            width = w,
            height = h,
            focalDepth = 0.65f,
            fStop = 1.4f,
            maxRadiusPx = 12,
            fgCoverageOut = fgCov
        )
        // Subject pixel right next to the closer green occluder must receive soft green foreground scatter.
        val nearFgIdx = 23 * w + 38
        val greenScatter = (occluded[nearFgIdx] ushr 8) and 0xFF
        assertTrue("Foreground occluder should scatter over subject, got G=$greenScatter", greenScatter > 15)
        assertTrue("fgCoverageOut must mark foreground scatter pixel > 0", (fgCov[nearFgIdx].toInt() and 0xFF) > 0)
    }

    @Test
    fun sequentialSessionCoordinator_neverExceedsOneConcurrentOnnxSession() {
        val coord = OnnxModelStore.SequentialSessionCoordinator()
        val pool = Executors.newFixedThreadPool(6)
        val latch = CountDownLatch(12)
        val failures = AtomicInteger(0)

        try {
            repeat(12) {
                pool.submit {
                    try {
                        coord.runExclusiveSession {
                            Thread.sleep(15)
                        }
                    } catch (_: Throwable) {
                        failures.incrementAndGet()
                    } finally {
                        latch.countDown()
                    }
                }
            }
            assertTrue(latch.await(5, TimeUnit.SECONDS))
            assertEquals("No sequential violations should occur", 0, failures.get())
            assertEquals("Peak concurrent ONNX sessions MUST be exactly 1", 1, coord.peakConcurrentSessions.get())
            assertEquals("No active sessions left after completion", 0, coord.activeSessions.get())
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun atomicModelExtraction_enforcesFreeSpaceExactLengthAndCleansUpTmp() {
        val tempDir = File(System.getProperty("java.io.tmpdir"), "vela_store_test_${System.nanoTime()}").apply { mkdirs() }
        try {
            val target = File(tempDir, "model.onnx")
            val payload = ByteArray(1024) { (it % 127).toByte() }

            // 1. Low free space (< 700 MB) must fail cleanly without creating target or .tmp.
            val lowSpace = OnnxModelStore.extractStreamAtomically(
                targetFile = target,
                expectedBytes = payload.size.toLong(),
                minValidBytes = 512L,
                availableFreeBytes = 200L * 1024L * 1024L
            ) { ByteArrayInputStream(payload) }
            assertTrue(lowSpace is OnnxModelStore.ExtractResult.Failed)
            assertFalse(target.exists())
            assertFalse(File(tempDir, "model.onnx.tmp").exists())

            // 2. Byte-count mismatch must fail and delete .tmp cleanly.
            val mismatch = OnnxModelStore.extractStreamAtomically(
                targetFile = target,
                expectedBytes = 2048L,
                minValidBytes = 512L,
                availableFreeBytes = 900L * 1024L * 1024L
            ) { ByteArrayInputStream(payload) }
            assertTrue(mismatch is OnnxModelStore.ExtractResult.Failed)
            assertFalse(target.exists())
            assertFalse(File(tempDir, "model.onnx.tmp").exists())

            // 3. Valid exact-length extraction commits atomically and leaves no .tmp behind.
            val ok = OnnxModelStore.extractStreamAtomically(
                targetFile = target,
                expectedBytes = payload.size.toLong(),
                minValidBytes = 512L,
                availableFreeBytes = 900L * 1024L * 1024L
            ) { ByteArrayInputStream(payload) }
            assertTrue(ok is OnnxModelStore.ExtractResult.Ready && ok.freshlyExtracted)
            assertTrue(target.exists() && target.length() == payload.size.toLong())
            assertFalse(File(tempDir, "model.onnx.tmp").exists())

            // 4. Subsequent call takes fast path without re-extracting.
            val cached = OnnxModelStore.extractStreamAtomically(
                targetFile = target,
                expectedBytes = payload.size.toLong(),
                minValidBytes = 512L,
                availableFreeBytes = 10L
            ) { error("Fast path must not re-open asset stream") }
            assertTrue(cached is OnnxModelStore.ExtractResult.Ready && !cached.freshlyExtracted)
        } finally {
            tempDir.deleteRecursively()
        }
    }
}

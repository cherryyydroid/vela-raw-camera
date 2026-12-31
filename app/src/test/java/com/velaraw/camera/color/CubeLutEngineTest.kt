package com.velaraw.camera.color

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File

class CubeLutEngineTest {

    private fun serializeIdentityCube(size: Int, domMin: Float = 0f, domMax: Float = 1f): String {
        val sb = StringBuilder(size * size * size * 28)
        sb.appendLine("# Synthetic identity LUT for JVM verification")
        sb.appendLine("TITLE \"Identity_${size}\"")
        sb.appendLine("LUT_3D_SIZE $size")
        sb.appendLine("DOMAIN_MIN $domMin $domMin $domMin")
        sb.appendLine("DOMAIN_MAX $domMax $domMax $domMax")
        val inv = 1f / (size - 1)
        for (b in 0 until size) {
            for (g in 0 until size) {
                for (r in 0 until size) {
                    sb.append(r * inv).append(' ').append(g * inv).append(' ').append(b * inv).append('\n')
                }
            }
        }
        return sb.toString()
    }

    @Test
    fun parseAndInterpolate_17_33_64_identityErrorBelow1e5() {
        val out = FloatArray(3)
        val testPoints = arrayOf(
            floatArrayOf(0.0f, 0.0f, 0.0f),
            floatArrayOf(1.0f, 1.0f, 1.0f),
            floatArrayOf(0.13f, 0.47f, 0.89f),
            floatArrayOf(0.82f, 0.61f, 0.43f), // warm skin tone across simplex
            floatArrayOf(0.27f, 0.72f, 0.19f), // foliage green
            floatArrayOf(0.55f, 0.31f, 0.78f),
            floatArrayOf(0.91f, 0.11f, 0.48f),
            floatArrayOf(0.12f, 0.88f, 0.54f)
        )

        for (size in listOf(17, 33, 64)) {
            val cubeText = serializeIdentityCube(size)
            val lut = CubeLutEngine.parseCube(ByteArrayInputStream(cubeText.toByteArray(Charsets.UTF_8)))
            assertEquals(size, lut.size)
            assertEquals("Identity_$size", lut.title)

            var maxErr = 0f
            for (p in testPoints) {
                lut.sampleTetrahedral(p[0], p[1], p[2], out)
                for (c in 0..2) {
                    assertTrue("Output must be finite & in [0..1]", out[c].isFinite() && out[c] in 0f..1f)
                    val err = kotlin.math.abs(out[c] - p[c])
                    if (err > maxErr) maxErr = err
                }
            }
            assertTrue("Identity error for ${size}^3 must be < 1e-5, got $maxErr", maxErr < 1e-5f)
        }
    }

    @Test
    fun parseCube_honorsDomainMinAndDomainMaxAndGuardsNonFinite() {
        val cubeText = serializeIdentityCube(17, domMin = 0.2f, domMax = 0.8f)
        val lut = CubeLutEngine.parseCube(ByteArrayInputStream(cubeText.toByteArray(Charsets.UTF_8)))
        val out = FloatArray(3)
        // Input at domainMin maps to 0.0; domainMax maps to 1.0; midpoint maps to 0.5
        lut.sampleTetrahedral(0.2f, 0.5f, 0.8f, out)
        assertEquals(0.0f, out[0], 1e-4f)
        assertEquals(0.5f, out[1], 1e-4f)
        assertEquals(1.0f, out[2], 1e-4f)

        // NaN/Inf inputs never propagate NaN
        lut.sampleTetrahedral(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, out)
        assertTrue(out.all { it.isFinite() && it in 0f..1f })
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseCube_rejects1DLut() {
        val bad = "LUT_1D_SIZE 33\n0 0 0\n"
        CubeLutEngine.parseCube(ByteArrayInputStream(bad.toByteArray(Charsets.UTF_8)))
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseCube_rejectsTruncatedCube() {
        val bad = "LUT_3D_SIZE 17\n0 0 0\n0.1 0.1 0.1\n"
        CubeLutEngine.parseCube(ByteArrayInputStream(bad.toByteArray(Charsets.UTF_8)))
    }

    @Test
    fun bundledLumoDualCubeAssets_parseCleanlyAndPreserveSkinWhileDeepeningFoliage() {
        val candidates = listOf(
            File("src/main/assets/luts"),
            File("app/src/main/assets/luts")
        )
        val lutDir = candidates.firstOrNull { it.isDirectory }
            ?: error("Bundled luts directory not found from ${File(".").absolutePath}")

        val subjFile = File(lutDir, "lumo_subject_hncs.cube")
        val bgFile = File(lutDir, "lumo_background_hasselblad.cube")
        assertTrue("Missing lumo_subject_hncs.cube", subjFile.isFile)
        assertTrue("Missing lumo_background_hasselblad.cube", bgFile.isFile)

        val subj = subjFile.inputStream().use { CubeLutEngine.parseCube(it) }
        val bg = bgFile.inputStream().use { CubeLutEngine.parseCube(it) }
        assertEquals(33, subj.size)
        assertEquals(33, bg.size)

        val outS = FloatArray(3)
        val outB = FloatArray(3)
        // Warm tan Indian skin tone must stay warm & natural (never pale washed-out white/blue!)
        subj.sampleTetrahedral(0.68f, 0.49f, 0.36f, outS)
        assertTrue("Skin must stay finite & unclipped: ${outS.toList()}", outS.all { it.isFinite() && it in 0f..1f })
        assertTrue("Skin warmth (R > G > B) must be preserved: ${outS.toList()}", outS[0] > outS[1] && outS[1] > outS[2])
        assertTrue("Skin must not be bleached pale: ${outS[0]}", outS[0] < 0.78f)

        // Bright neon yellow-green foliage in background LUT must deepen cleanly
        bg.sampleTetrahedral(0.55f, 0.80f, 0.25f, outB)
        assertTrue("Background green must stay finite: ${outB.toList()}", outB.all { it.isFinite() && it in 0f..1f })
        assertTrue("Neon foliage yellow/green should deepen, got ${outB[1]} vs 0.80", outB[1] <= 0.80f)

        // Black floor stays cleanly anchored (no milky lifted blacks)
        bg.sampleTetrahedral(0.0f, 0.0f, 0.0f, outB)
        assertTrue("Black floor should stay deep (< 0.03), got ${outB.toList()}", outB.all { it < 0.03f })
    }

    @Test
    fun applyDualLutsArgbStripInPlace_blendsSubjectAndBackgroundWithoutDoubleGrading() {
        val w = 16
        val h = 16
        val strip = IntArray(w * h) { (0xFF shl 24) or (128 shl 16) or (128 shl 8) or 128 }
        val matte = FloatArray(w * h) { idx -> if ((idx % w) < 8) 1.0f else 0.0f }

        // Subject LUT forces pure red; Background LUT forces pure blue.
        val redData = FloatArray(2 * 2 * 2 * 3) { i -> if (i % 3 == 0) 1f else 0f }
        val blueData = FloatArray(2 * 2 * 2 * 3) { i -> if (i % 3 == 2) 1f else 0f }
        val redLut = CubeLutEngine.CubeLut3D("Red", 2, floatArrayOf(0f, 0f, 0f), floatArrayOf(1f, 1f, 1f), redData)
        val blueLut = CubeLutEngine.CubeLut3D("Blue", 2, floatArrayOf(0f, 0f, 0f), floatArrayOf(1f, 1f, 1f), blueData)

        CubeLutEngine.applyDualLutsArgbStripInPlace(
            argbStrip = strip,
            width = w,
            startY = 0,
            rows = h,
            totalHeight = h,
            wbGrid = null,
            subjectMatte = matte,
            matteW = w,
            matteH = h,
            subjectLut = redLut,
            backgroundLut = blueLut,
            lutIntensity = 1.0f
        )

        val subjPx = strip[2] // x=2 (subject)
        val bgPx = strip[14]  // x=14 (background)
        assertEquals(255, (subjPx ushr 16) and 0xFF)
        assertEquals(0, subjPx and 0xFF)
        assertEquals(0, (bgPx ushr 16) and 0xFF)
        assertEquals(255, bgPx and 0xFF)
    }
}

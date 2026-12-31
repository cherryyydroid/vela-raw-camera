package com.velaraw.camera.color

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import kotlin.math.abs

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
            floatArrayOf(0.82f, 0.61f, 0.43f),
            floatArrayOf(0.27f, 0.72f, 0.19f),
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
                    val err = abs(out[c] - p[c])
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
        lut.sampleTetrahedral(0.2f, 0.5f, 0.8f, out)
        assertEquals(0.0f, out[0], 1e-4f)
        assertEquals(0.5f, out[1], 1e-4f)
        assertEquals(1.0f, out[2], 1e-4f)

        lut.sampleTetrahedral(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, out)
        assertTrue(out.all { it.isFinite() && it in 0f..1f })
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseCube_rejects1DLut() {
        CubeLutEngine.parseCube(ByteArrayInputStream("LUT_1D_SIZE 33\n0 0 0\n".toByteArray(Charsets.UTF_8)))
    }

    @Test(expected = IllegalArgumentException::class)
    fun parseCube_rejectsTruncatedCube() {
        CubeLutEngine.parseCube(ByteArrayInputStream("LUT_3D_SIZE 17\n0 0 0\n0.1 0.1 0.1\n".toByteArray(Charsets.UTF_8)))
    }

    @Test
    fun bundledLumoDualCubeAssets_produceVisiblePopOverRawWithSafeSkinAndFoliage() {
        val lutDir = listOf(File("src/main/assets/luts"), File("app/src/main/assets/luts"))
            .firstOrNull { it.isDirectory }
            ?: error("Bundled luts directory not found from ${File(".").absolutePath}")

        val subj = File(lutDir, "lumo_subject_hncs.cube").inputStream().use { CubeLutEngine.parseCube(it) }
        val bg = File(lutDir, "lumo_background_hasselblad.cube").inputStream().use { CubeLutEngine.parseCube(it) }
        assertEquals(33, subj.size)
        assertEquals(33, bg.size)

        val patches = arrayOf(
            floatArrayOf(0.00f, 0.00f, 0.00f),
            floatArrayOf(0.15f, 0.15f, 0.15f),
            floatArrayOf(0.50f, 0.50f, 0.50f),
            floatArrayOf(0.80f, 0.80f, 0.80f),
            floatArrayOf(1.00f, 1.00f, 1.00f),
            floatArrayOf(0.68f, 0.49f, 0.36f), // Indian skin
            floatArrayOf(0.48f, 0.32f, 0.22f), // Deep skin
            floatArrayOf(0.55f, 0.80f, 0.25f), // Neon leaf
            floatArrayOf(0.20f, 0.48f, 0.18f), // Forest green
            floatArrayOf(0.38f, 0.62f, 0.90f), // Sky blue
            floatArrayOf(0.85f, 0.22f, 0.18f), // Red
            floatArrayOf(0.90f, 0.52f, 0.20f)  // Orange
        )
        val outS = FloatArray(3)
        val outB = FloatArray(3)
        var subjDelta = 0f
        var bgDelta = 0f
        for (p in patches) {
            subj.sampleTetrahedral(p[0], p[1], p[2], outS)
            bg.sampleTetrahedral(p[0], p[1], p[2], outB)
            assertTrue(outS.all { it.isFinite() && it in 0f..1f })
            assertTrue(outB.all { it.isFinite() && it in 0f..1f })
            subjDelta += (abs(outS[0] - p[0]) + abs(outS[1] - p[1]) + abs(outS[2] - p[2])) / 3f
            bgDelta += (abs(outB[0] - p[0]) + abs(outB[1] - p[1]) + abs(outB[2] - p[2])) / 3f
        }
        subjDelta /= patches.size
        bgDelta /= patches.size
        assertTrue("Subject LUMO LUT mean RGB delta vs RAW must be > 0.03, got $subjDelta", subjDelta > 0.03f)
        assertTrue("Background Hasselblad LUT mean RGB delta vs RAW must be > 0.03, got $bgDelta", bgDelta > 0.03f)

        // Warm tan Indian skin tone preserved (R > G > B, never washed pale)
        subj.sampleTetrahedral(0.68f, 0.49f, 0.36f, outS)
        assertTrue("Skin warmth (R > G > B) must be preserved: ${outS.toList()}", outS[0] > outS[1] && outS[1] > outS[2])
        assertTrue("Skin must not bleach pale: ${outS[0]}", outS[0] < 0.80f)

        // Foliage green deepens cleanly (no neon lift) & black floor stays anchored
        bg.sampleTetrahedral(0.55f, 0.80f, 0.25f, outB)
        assertTrue("Neon leaf green should deepen <= 0.80, got ${outB[1]}", outB[1] <= 0.80f)
        bg.sampleTetrahedral(0.0f, 0.0f, 0.0f, outB)
        assertTrue("Black floor should stay deep (< 0.03), got ${outB.toList()}", outB.all { it < 0.03f })
    }

    @Test
    fun applyDualLutsArgbStripInPlace_blendsSubjectAndBackgroundWithoutDoubleGrading() {
        val w = 16
        val h = 16
        val strip = IntArray(w * h) { (0xFF shl 24) or (128 shl 16) or (128 shl 8) or 128 }
        val matte = FloatArray(w * h) { idx -> if ((idx % w) < 8) 1.0f else 0.0f }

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

        assertEquals(255, (strip[2] ushr 16) and 0xFF)
        assertEquals(0, strip[2] and 0xFF)
        assertEquals(0, (strip[14] ushr 16) and 0xFF)
        assertEquals(255, strip[14] and 0xFF)
    }
}

package com.velaraw.camera.ml

import com.velaraw.camera.portrait.DepthPro2Estimator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class Float16AndDepthProTest {

    @Test
    fun float16RoundTrip_preservesZeroNegativeSubnormalsAndClampsOverflow() {
        val posZeroBits = Float16Converter.floatToHalfBits(0.0f)
        val negZeroBits = Float16Converter.floatToHalfBits(-0.0f)
        assertEquals(0x0000, posZeroBits.toInt() and 0xFFFF)
        assertEquals(0x8000, negZeroBits.toInt() and 0xFFFF)
        assertEquals(0.0f, Float16Converter.halfBitsToFloat(posZeroBits), 0f)
        assertEquals(-0.0f, Float16Converter.halfBitsToFloat(negZeroBits), 0f)

        val normals = floatArrayOf(1.0f, -1.0f, 0.5f, -0.25f, 3.5f, -42.25f, 1000.0f, 65504.0f, -65504.0f)
        for (v in normals) {
            val back = Float16Converter.halfBitsToFloat(Float16Converter.floatToHalfBits(v))
            val tol = (abs(v) * 1e-3f).coerceAtLeast(1e-4f)
            assertEquals("Round-trip mismatch for $v", v, back, tol)
        }

        val clampedNan = Float16Converter.halfBitsToFloat(Float16Converter.floatToClampedHalfBits(Float.NaN))
        assertFalse(clampedNan.isNaN())
        assertEquals(0.0f, clampedNan, 0f)
    }

    @Test
    fun depthPro2MultipleOf32Dimensions_preservesAspectForPortraitAndLandscape() {
        val (pw, ph) = DepthPro2Estimator.computeMultipleOf32Size(srcW = 900, srcH = 1200)
        assertEquals(288, pw)
        assertEquals(384, ph)
        assertEquals(0, pw % 32)
        assertEquals(0, ph % 32)

        val (lw, lh) = DepthPro2Estimator.computeMultipleOf32Size(srcW = 1200, srcH = 900)
        assertEquals(384, lw)
        assertEquals(288, lh)
        assertEquals(0, lw % 32)
        assertEquals(0, lh % 32)
    }

    @Test
    fun depthPro2Uint8ChwPacking_writesRawBytesWithoutNormalization() {
        val w = 2
        val h = 2
        // Distinct pixels: (10,20,30), (200,150,50), (0,255,128), (255,0,255)
        val px = intArrayOf(
            (0xFF shl 24) or (10 shl 16) or (20 shl 8) or 30,
            (0xFF shl 24) or (200 shl 16) or (150 shl 8) or 50,
            (0xFF shl 24) or (0 shl 16) or (255 shl 8) or 128,
            (0xFF shl 24) or (255 shl 16) or (0 shl 8) or 255
        )
        val buf = DepthPro2Estimator.packArgbToDirectUint8Chw(px, w, h)
        assertTrue("Buffer must be direct native-order ByteBuffer", buf.isDirect)
        assertEquals(3 * w * h, buf.remaining())

        // R plane, then G plane, then B plane (raw 0..255 unsigned bytes)
        val bytes = IntArray(3 * w * h) { buf.get().toInt() and 0xFF }
        assertEquals(listOf(10, 200, 0, 255), bytes.slice(0..3))
        assertEquals(listOf(20, 150, 255, 0), bytes.slice(4..7))
        assertEquals(listOf(30, 50, 128, 255), bytes.slice(8..11))
    }

    @Test
    fun depthPro2SanitizeNonFiniteDepth_replacesNaNAndInfinityWithLocalNeighbors() {
        val w = 4
        val h = 4
        val raw = FloatArray(w * h) { 2.0f }
        raw[5] = Float.NaN
        raw[6] = Float.POSITIVE_INFINITY
        raw[10] = Float.NEGATIVE_INFINITY

        val clean = DepthPro2Estimator.sanitizeNonFiniteDepth(raw, w, h)
        assertTrue("Every depth pixel must be finite", clean.all { it.isFinite() })
        assertEquals(2.0f, clean[5], 1e-4f)
        assertEquals(2.0f, clean[6], 1e-4f)
        assertEquals(2.0f, clean[10], 1e-4f)

        val norm = DepthPro2Estimator.normalizeInverseDepthRobust(floatArrayOf(0.1f, 0.5f, 1.0f, 1.8f, Float.NaN))
        assertTrue(norm.all { it.isFinite() && it in 0f..1f })
        assertTrue(norm[3] > norm[0])
    }
}

package com.velaraw.camera.ml

import com.velaraw.camera.portrait.DepthProSplitEstimator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class Float16AndDepthProTest {

    @Test
    fun float16RoundTrip_preservesZeroNegativeSubnormalsAndClampsOverflow() {
        // Exact signed zero preservation
        val posZeroBits = Float16Converter.floatToHalfBits(0.0f)
        val negZeroBits = Float16Converter.floatToHalfBits(-0.0f)
        assertEquals(0x0000, posZeroBits.toInt() and 0xFFFF)
        assertEquals(0x8000, negZeroBits.toInt() and 0xFFFF)
        assertEquals(0.0f, Float16Converter.halfBitsToFloat(posZeroBits), 0f)
        assertEquals(-0.0f, Float16Converter.halfBitsToFloat(negZeroBits), 0f)

        // Exact/near-exact normal values across Depth Pro input & inverse depth ranges
        val normals = floatArrayOf(1.0f, -1.0f, 0.5f, -0.25f, 3.5f, -42.25f, 1000.0f, 65504.0f, -65504.0f)
        for (v in normals) {
            val back = Float16Converter.halfBitsToFloat(Float16Converter.floatToHalfBits(v))
            val tol = (abs(v) * 1e-3f).coerceAtLeast(1e-4f)
            assertEquals("Round-trip mismatch for $v", v, back, tol)
        }

        // Smallest positive float16 subnormal (~5.96e-8) and normal boundary (~6.10e-5)
        val minSubnormal = 5.9604645e-8f
        val subBack = Float16Converter.halfBitsToFloat(Float16Converter.floatToHalfBits(minSubnormal))
        assertTrue("Subnormal should remain positive & finite: $subBack", subBack > 0f && subBack.isFinite())
        assertEquals(minSubnormal, subBack, 1e-9f)

        // Underflow to zero
        assertEquals(0.0f, Float16Converter.halfBitsToFloat(Float16Converter.floatToHalfBits(1e-10f)), 0f)

        // Overflow -> ±Inf for raw floatToHalfBits, clamped finite for floatToClampedHalfBits
        assertTrue(Float16Converter.halfBitsToFloat(Float16Converter.floatToHalfBits(100_000f)).isInfinite())
        val clampedPos = Float16Converter.halfBitsToFloat(Float16Converter.floatToClampedHalfBits(100_000f))
        val clampedNeg = Float16Converter.halfBitsToFloat(Float16Converter.floatToClampedHalfBits(-100_000f))
        val clampedNan = Float16Converter.halfBitsToFloat(Float16Converter.floatToClampedHalfBits(Float.NaN))
        assertTrue(clampedPos.isFinite() && clampedPos == 65504.0f)
        assertTrue(clampedNeg.isFinite() && clampedNeg == -65504.0f)
        assertEquals(0.0f, clampedNan, 0f)
    }

    @Test
    fun directHalfBuffer_roundTripsNativeOrderWithoutShortBufferContract() {
        val values = floatArrayOf(-1.0f, -0.5f, 0.0f, 0.125f, 0.75f, 1.0f, 12.5f, Float.NaN, 999999f)
        val directBuf = Float16Converter.packToDirectHalfBuffer(values)
        assertTrue("Buffer must be direct native-order ByteBuffer", directBuf.isDirect)
        assertEquals(values.size * 2, directBuf.capacity())

        val unpacked = Float16Converter.unpackHalfBufferToFloatArray(directBuf, values.size)
        assertEquals(values.size, unpacked.size)
        assertEquals(-1.0f, unpacked[0], 1e-3f)
        assertEquals(-0.5f, unpacked[1], 1e-3f)
        assertEquals(0.0f, unpacked[2], 1e-4f)
        assertEquals(0.125f, unpacked[3], 1e-3f)
        assertEquals(0.75f, unpacked[4], 1e-3f)
        assertEquals(1.0f, unpacked[5], 1e-3f)
        assertEquals(12.5f, unpacked[6], 1e-2f)
        assertFalse(unpacked[7].isNaN())
        assertEquals(0.0f, unpacked[7], 0f)
        assertEquals(65504.0f, unpacked[8], 1f)
    }

    @Test
    fun depthProPatchBatches_coverAll35PatchesForK2AndK1() {
        val k2 = DepthProSplitEstimator.buildPatchBatches(totalPatches = 35, batchSize = 2)
        assertEquals(18, k2.size) // 17 pairs + 1 trailing singleton [34]
        assertTrue(k2.dropLast(1).all { it.size == 2 })
        assertEquals(1, k2.last().size)
        val flat2 = k2.flatMap { it.toList() }
        assertEquals((0L..34L).toList(), flat2)

        val k1 = DepthProSplitEstimator.buildPatchBatches(totalPatches = 35, batchSize = 1)
        assertEquals(35, k1.size)
        assertTrue(k1.all { it.size == 1 })
        val flat1 = k1.flatMap { it.toList() }
        assertEquals((0L..34L).toList(), flat1)
    }

    @Test
    fun depthProRobustNormalizationAndUnstretch_clampsSkySpikesAndPreservesOrdering() {
        val raw = FloatArray(1000) { i ->
            when {
                i < 5 -> -50.0f // outlier sky spike
                i > 997 -> 120.0f // single noisy near pixel
                else -> (i / 1000f) * 2.0f + 0.1f
            }
        }
        val norm = DepthProSplitEstimator.normalizeInverseDepthRobust(raw)
        assertEquals(raw.size, norm.size)
        assertTrue(norm.all { it in 0f..1f && it.isFinite() })
        assertEquals(0f, norm[0], 1e-4f)
        assertEquals(1f, norm[999], 1e-4f)
        assertTrue("Foreground must stay strictly greater than background", norm[900] > norm[200])

        val src = FloatArray(16 * 16) { idx -> (idx % 16) / 15f }
        val dst = DepthProSplitEstimator.unstretchBilinear(src, 16, 16, 24, 32)
        assertEquals(24 * 32, dst.size)
        assertTrue(dst[0] < dst[23])
    }
}

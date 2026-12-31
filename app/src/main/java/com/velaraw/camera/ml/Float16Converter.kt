package com.velaraw.camera.ml

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure Kotlin IEEE-754 binary16 (float16) <-> binary32 (float32) bit converter.
 * Zero Android dependencies (`android.util.Half` is NOT used) so JVM unit tests run identically.
 */
object Float16Converter {

    /**
     * Converts a 32-bit IEEE-754 float to 16-bit IEEE-754 float16 raw bits stored in a [Short].
     * Uses round-to-nearest-even semantics; handles zero, signed zero, subnormals, overflow (±Inf), and NaN.
     */
    fun floatToHalfBits(value: Float): Short {
        val fBits = java.lang.Float.floatToRawIntBits(value)
        val sign = (fBits ushr 16) and 0x8000
        var valBits = fBits and 0x7FFFFFFF

        // NaN or Infinity
        if (valBits >= 0x7F800000) {
            return if (valBits > 0x7F800000) {
                // Preserve quiet NaN with non-zero payload
                (sign or 0x7E00 or ((valBits ushr 13) and 0x01FF).coerceAtLeast(1)).toShort()
            } else {
                (sign or 0x7C00).toShort()
            }
        }

        // Value too large for float16 (max finite = 65504.0): round up to ±Inf
        if (valBits >= 0x47800000) {
            return (sign or 0x7C00).toShort()
        }

        // Normalized float16 range (exp >= -14 => f32 biased exp >= 113 => 0x38800000)
        if (valBits >= 0x38800000) {
            val expMant = valBits - 0x38000000
            val lsb = (expMant ushr 13) and 1
            val rounded = (expMant + 0x0FFF + lsb) ushr 13
            return (sign or rounded).toShort()
        }

        // Too small even for smallest float16 subnormal (~5.96e-8)
        if (valBits < 0x33000000) {
            return sign.toShort()
        }

        // Subnormal float16 (biased exp in 102..112)
        val shift = 113 - (valBits ushr 23)
        val mant = (valBits and 0x007FFFFF) or 0x00800000
        val roundBit = 1 shl (shift + 12)
        val stickyMask = roundBit - 1
        var halfMant = mant ushr (shift + 13)
        val halfway = mant and roundBit
        val sticky = mant and stickyMask
        if (halfway != 0 && (sticky != 0 || (halfMant and 1) != 0)) {
            halfMant += 1
        }
        return (sign or halfMant).toShort()
    }

    /**
     * Converts a 16-bit IEEE-754 float16 raw bit pattern (in a [Short]) to 32-bit IEEE-754 [Float].
     */
    fun halfBitsToFloat(bits: Short): Float {
        val h = bits.toInt() and 0xFFFF
        val sign = (h and 0x8000) shl 16
        val exp = (h ushr 10) and 0x1F
        val mant = h and 0x03FF

        val fBits = when (exp) {
            0 -> {
                if (mant == 0) {
                    sign // ±0.0
                } else {
                    // Normalize subnormal
                    var m = mant
                    var e = -14
                    while ((m and 0x0400) == 0) {
                        m = m shl 1
                        e -= 1
                    }
                    m = m and 0x03FF
                    sign or ((e + 127) shl 23) or (m shl 13)
                }
            }
            31 -> {
                if (mant == 0) {
                    sign or 0x7F800000 // ±Inf
                } else {
                    sign or 0x7FC00000 or (mant shl 13) // Quiet NaN
                }
            }
            else -> {
                sign or ((exp + 112) shl 23) or (mant shl 13)
            }
        }
        return java.lang.Float.intBitsToFloat(fBits)
    }

    /** Clamps finite floats safely inside finite float16 range before packing (prevents ±Inf in tensors). */
    fun floatToClampedHalfBits(value: Float): Short {
        if (!value.isFinite()) return 0
        return floatToHalfBits(value.coerceIn(-65504f, 65504f))
    }

    /** Allocates a native-order direct [ByteBuffer] sized for [elementCount] IEEE-754 float16 elements. */
    fun allocateDirectHalfBuffer(elementCount: Int): ByteBuffer =
        ByteBuffer.allocateDirect(elementCount * 2).order(ByteOrder.nativeOrder())

    /** Packs a [FloatArray] into a freshly allocated native-order direct float16 [ByteBuffer]. */
    fun packToDirectHalfBuffer(values: FloatArray): ByteBuffer {
        val buf = allocateDirectHalfBuffer(values.size)
        for (i in values.indices) {
            buf.putShort(floatToClampedHalfBits(values[i]))
        }
        buf.rewind()
        return buf
    }

    /** Reads [elementCount] float16 values from [buffer] (starting at position 0) into a [FloatArray]. */
    fun unpackHalfBufferToFloatArray(buffer: ByteBuffer, elementCount: Int): FloatArray {
        val dup = buffer.duplicate().order(ByteOrder.nativeOrder()).apply { rewind() }
        val out = FloatArray(elementCount)
        val avail = dup.remaining() / 2
        val n = minOf(elementCount, avail)
        for (i in 0 until n) {
            out[i] = halfBitsToFloat(dup.getShort())
        }
        return out
    }
}

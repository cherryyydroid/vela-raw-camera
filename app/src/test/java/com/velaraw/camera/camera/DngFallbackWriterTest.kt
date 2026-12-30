package com.velaraw.camera.camera

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class DngFallbackWriterTest {

    @Test
    fun writeDng_producesValidTiffHeader_c65aTag_sortedIfd_andUntouchedBayerBytes() {
        val w = 16
        val h = 12
        val paddedStride = w * 2 + 16
        val rawBuf = ByteBuffer.allocateDirect(paddedStride * h).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val sample = ((y * w + x) * 3 + 64).coerceAtMost(1023)
                rawBuf.putShort(y * paddedStride + x * 2, sample.toShort())
            }
        }

        val meta = DngFallbackWriter.DngMetadata(
            width = w,
            height = h,
            cfaPattern = 0, // RGGB
            exifOrientation = 6, // ROTATE_90
            blackLevel = intArrayOf(64, 64, 64, 64),
            whiteLevel = 1023,
            calibrationIlluminant1 = DngFallbackWriter.ILLUMINANT_D65
        )

        val baos = ByteArrayOutputStream()
        DngFallbackWriter.writeDng(rawBuf, paddedStride, 2, meta, baos)
        val bytes = baos.toByteArray()
        assertTrue("Expected non-empty DNG output", bytes.size > 200 + w * h * 2)

        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        // Verify little-endian TIFF header
        assertEquals('I'.code.toByte(), buf.get(0))
        assertEquals('I'.code.toByte(), buf.get(1))
        assertEquals(42.toShort(), buf.getShort(2))
        val ifdOffset = buf.getInt(4)
        assertEquals(8, ifdOffset)

        val entryCount = buf.getShort(ifdOffset).toInt() and 0xFFFF
        assertTrue("Expected >= 25 IFD0 tags, got $entryCount", entryCount >= 25)

        val tags = LinkedHashMap<Int, Triple<Int, Int, Int>>() // tag -> (type, count, valueOrOffset)
        var prevTag = -1
        for (i in 0 until entryCount) {
            val base = ifdOffset + 2 + i * 12
            val tag = buf.getShort(base).toInt() and 0xFFFF
            val type = buf.getShort(base + 2).toInt() and 0xFFFF
            val count = buf.getInt(base + 4)
            val valOff = buf.getInt(base + 8)
            assertTrue("IFD0 tags must be strictly ascending: prev=$prevTag cur=$tag", tag > prevTag)
            prevTag = tag
            tags[tag] = Triple(type, count, valOff)
        }

        // Core TIFF / DNG 1.4 tags
        assertEquals(0, tags[0x00FE]!!.third)      // NewSubfileType = 0
        assertEquals(w, tags[0x0100]!!.third)      // ImageWidth
        assertEquals(h, tags[0x0101]!!.third)      // ImageLength
        assertEquals(16, tags[0x0102]!!.third and 0xFFFF) // BitsPerSample = 16
        assertEquals(1, tags[0x0103]!!.third and 0xFFFF)  // Compression = 1
        assertEquals(32803, tags[0x0106]!!.third and 0xFFFF) // PhotometricInterpretation = CFA
        assertEquals(6, tags[0x0112]!!.third and 0xFFFF)  // Orientation = ROTATE_90
        assertEquals(1, tags[0x0115]!!.third and 0xFFFF)  // SamplesPerPixel = 1
        assertEquals(w * h * 2, tags[0x0117]!!.third)     // StripByteCounts
        assertEquals(1023, tags[0xC61D]!!.third)          // WhiteLevel
        assertEquals(21, tags[0xC65A]!!.third and 0xFFFF) // CalibrationIlluminant1 (0xc65a) = D65 (21)

        // DNGVersion = 1.4.0.0
        val verBase = ifdOffset + 2 + tags.keys.indexOf(0xC612) * 12 + 8
        assertArrayEquals(byteArrayOf(1, 4, 0, 0), bytes.copyOfRange(verBase, verBase + 4))

        // ActiveArea = [top=0, left=0, bottom=h, right=w]
        val activeOff = tags[0xC68D]!!.third
        assertEquals(0, buf.getInt(activeOff))
        assertEquals(0, buf.getInt(activeOff + 4))
        assertEquals(h, buf.getInt(activeOff + 8))
        assertEquals(w, buf.getInt(activeOff + 12))

        // Verify untouched pixel payload matches source values (stride padding cleanly stripped)
        val stripOff = tags[0x0111]!!.third
        assertEquals(64, buf.getShort(stripOff).toInt() and 0xFFFF)
        val lastExpected = ((h - 1) * w + (w - 1)) * 3 + 64
        assertEquals(lastExpected, buf.getShort(stripOff + (w * h - 1) * 2).toInt() and 0xFFFF)
    }
}

package com.velaraw.camera.camera

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.BlackLevelPattern
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.RggbChannelVector
import android.media.Image
import java.io.BufferedOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

/**
 * Spec-compliant Kotlin DNG 1.4 (Little-Endian TIFF 6.0) fallback writer.
 *
 * Automatically invoked when Android's `DngCreator` rejects a device HAL's incomplete metadata
 * (such as OnePlus CPH2381 OxygenOS throwing `Missing metadata fields for tag CalibrationIlluminant1 (c65a)`
 * during multi-frame RAW_SENSOR bursts).
 *
 * Preserves 100% untouched 16-bit linear Bayer sensor codes and writes ascending-sorted DNG 1.4
 * IFD0 tags so Adobe Lightroom Mobile and RawTherapee open the resulting `.dng` cleanly.
 */
object DngFallbackWriter {

    private const val TYPE_BYTE = 1
    private const val TYPE_ASCII = 2
    private const val TYPE_SHORT = 3
    private const val TYPE_LONG = 4
    private const val TYPE_RATIONAL = 5
    private const val TYPE_SRATIONAL = 10

    // Standard DNG 1.4 illuminant codes
    const val ILLUMINANT_D65 = 21

    // Well-conditioned D65 XYZ-to-camera fallback matrix (used only when HAL omits SENSOR_COLOR_TRANSFORM1).
    val DEFAULT_D65_COLOR_MATRIX_1 = floatArrayOf(
        0.6722f, -0.0635f, -0.0963f,
        -0.4287f, 1.2460f, 0.2028f,
        -0.0908f, 0.2162f, 0.5668f
    )

    data class DngMetadata(
        val width: Int,
        val height: Int,
        val cfaPattern: Int,          // CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_*
        val exifOrientation: Int,     // 1, 3, 6, 8
        val blackLevel: IntArray,     // 4 entries in 2x2 pattern order (0,0),(1,0),(0,1),(1,1)
        val whiteLevel: Int,
        val calibrationIlluminant1: Int = ILLUMINANT_D65,
        val colorMatrix1: FloatArray = DEFAULT_D65_COLOR_MATRIX_1,
        val asShotNeutral: FloatArray = floatArrayOf(0.52f, 1.0f, 0.62f),
        val baselineExposureEv: Float = 0f,
        val description: String = "Vela Raw — Linear DNG 1.4 (Fallback)",
        val make: String = "Vela Raw",
        val model: String = "Vela Raw Camera",
        val software: String = "Vela Raw"
    )

    private class IfdEntry(
        val tag: Int,
        val type: Int,
        val count: Int,
        val inlineBytes: ByteArray? = null,
        val extBytes: ByteArray? = null
    )

    fun extractMetadata(
        width: Int,
        height: Int,
        characteristics: CameraCharacteristics,
        captureResult: TotalCaptureResult?,
        orientationDegrees: Int
    ): DngMetadata {
        val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
            ?: CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB
        val whiteLevel = (characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023)
            .coerceIn(255, 65535)

        val black = IntArray(4) { 64 }
        val dynBlack = captureResult?.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
        if (dynBlack != null && dynBlack.size >= 4) {
            for (i in 0..3) black[i] = dynBlack[i].roundToInt().coerceIn(0, whiteLevel - 1)
        } else {
            val pattern: BlackLevelPattern? =
                characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            if (pattern != null) {
                pattern.copyTo(black, 0)
                for (i in 0..3) black[i] = black[i].coerceIn(0, whiteLevel - 1)
            }
        }

        val illum1 = (characteristics.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 0)
            .takeIf { it in 1..24 } ?: ILLUMINANT_D65

        val cm1 = extractColorMatrix(characteristics.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1))
            ?: DEFAULT_D65_COLOR_MATRIX_1

        val neutral = extractAsShotNeutral(captureResult)

        return DngMetadata(
            width = width,
            height = height,
            cfaPattern = cfa,
            exifOrientation = CameraOrientation.toExifOrientation(orientationDegrees),
            blackLevel = black,
            whiteLevel = whiteLevel,
            calibrationIlluminant1 = illum1,
            colorMatrix1 = cm1,
            asShotNeutral = neutral,
            baselineExposureEv = 0f
        )
    }

    fun writeFromRawImage(
        characteristics: CameraCharacteristics,
        captureResult: TotalCaptureResult?,
        rawImage: Image,
        orientationDegrees: Int,
        outputStream: OutputStream
    ) {
        val plane = rawImage.planes.getOrNull(0)
            ?: throw IllegalStateException("RAW_SENSOR Image has no plane 0")
        plane.buffer.rewind()
        val meta = extractMetadata(
            width = rawImage.width,
            height = rawImage.height,
            characteristics = characteristics,
            captureResult = captureResult,
            orientationDegrees = orientationDegrees
        )
        writeDng(
            rawBuffer = plane.buffer,
            rowStrideBytes = plane.rowStride,
            pixelStrideBytes = plane.pixelStride.coerceAtLeast(2),
            meta = meta,
            outputStream = outputStream
        )
    }

    fun writeFromByteBuffer(
        characteristics: CameraCharacteristics,
        captureResult: TotalCaptureResult?,
        rawBuffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStrideBytes: Int,
        pixelStrideBytes: Int = 2,
        orientationDegrees: Int,
        outputStream: OutputStream
    ) {
        rawBuffer.rewind()
        val meta = extractMetadata(
            width = width,
            height = height,
            characteristics = characteristics,
            captureResult = captureResult,
            orientationDegrees = orientationDegrees
        )
        writeDng(
            rawBuffer = rawBuffer,
            rowStrideBytes = rowStrideBytes,
            pixelStrideBytes = pixelStrideBytes.coerceAtLeast(2),
            meta = meta,
            outputStream = outputStream
        )
    }

    /**
     * Pure-Kotlin DNG 1.4 TIFF encoder writing untouched little-endian 16-bit Bayer samples.
     * Safe for direct JVM unit testing with zero Android framework dependencies.
     */
    fun writeDng(
        rawBuffer: ByteBuffer,
        rowStrideBytes: Int,
        pixelStrideBytes: Int,
        meta: DngMetadata,
        outputStream: OutputStream
    ) {
        val w = meta.width
        val h = meta.height
        require(w > 0 && h > 0) { "Invalid DNG dimensions: ${w}x$h" }
        require(rowStrideBytes > 0) { "Invalid DNG rowStrideBytes: $rowStrideBytes" }
        require(pixelStrideBytes >= 2) { "Invalid DNG pixelStrideBytes: $pixelStrideBytes" }

        val stripByteCount = w.toLong() * h.toLong() * 2L
        require(stripByteCount in 2L..0xFFFFFFFFL) { "Unsupported DNG strip byte count: $stripByteCount" }

        // Build IFD0 entries strictly sorted by ascending tag ID per TIFF 6.0 spec.
        val entries = ArrayList<IfdEntry>(29)
        entries.add(longEntry(0x00FE, 0))                               // NewSubfileType = full-res
        entries.add(longEntry(0x0100, w))                               // ImageWidth
        entries.add(longEntry(0x0101, h))                               // ImageLength
        entries.add(shortEntry(0x0102, 16))                             // BitsPerSample
        entries.add(shortEntry(0x0103, 1))                              // Compression = Uncompressed
        entries.add(shortEntry(0x0106, 32803))                          // PhotometricInterpretation = CFA
        entries.add(asciiEntry(0x010E, meta.description))               // ImageDescription
        entries.add(asciiEntry(0x010F, meta.make))                      // Make
        entries.add(asciiEntry(0x0110, meta.model))                     // Model
        val stripOffsetsEntryIndex = entries.size
        entries.add(longEntry(0x0111, 0))                               // StripOffsets (patched below)
        entries.add(shortEntry(0x0112, meta.exifOrientation))           // Orientation
        entries.add(shortEntry(0x0115, 1))                              // SamplesPerPixel
        entries.add(longEntry(0x0116, h))                               // RowsPerStrip
        entries.add(longEntry(0x0117, stripByteCount.toInt()))          // StripByteCounts
        entries.add(shortEntry(0x011C, 1))                              // PlanarConfiguration = Chunky
        entries.add(asciiEntry(0x0131, meta.software))                  // Software
        entries.add(shortPairEntry(0x828D, 2, 2))                       // CFARepeatPatternDim = 2x2
        entries.add(byte4Entry(0x828E, cfaPatternBytes(meta.cfaPattern))) // CFAPattern
        entries.add(byte4Entry(0xC612, byteArrayOf(1, 4, 0, 0)))        // DNGVersion = 1.4.0.0
        entries.add(byte4Entry(0xC613, byteArrayOf(1, 4, 0, 0)))        // DNGBackwardVersion = 1.4.0.0
        entries.add(asciiEntry(0xC614, meta.model))                     // UniqueCameraModel
        entries.add(shortPairEntry(0xC619, 2, 2))                       // BlackLevelRepeatDim = 2x2
        entries.add(rationalsEntry(0xC61A, meta.blackLevel, 1000))      // BlackLevel (4 rationals)
        entries.add(longEntry(0xC61D, meta.whiteLevel))                 // WhiteLevel
        entries.add(srationalMatrixEntry(0xC621, meta.colorMatrix1, 10_000)) // ColorMatrix1 (9 srationals)
        entries.add(floatRationalsEntry(0xC628, meta.asShotNeutral, 10_000)) // AsShotNeutral (3 rationals)
        entries.add(singleSrationalEntry(0xC62A, (meta.baselineExposureEv * 100f).roundToInt(), 100)) // BaselineExposure
        entries.add(shortEntry(0xC65A, meta.calibrationIlluminant1))    // CalibrationIlluminant1 (21 = D65)
        entries.add(longArrayEntry(0xC68D, intArrayOf(0, 0, h, w)))     // ActiveArea (top, left, bottom, right)

        // Ensure strict ascending tag order
        entries.sortBy { it.tag }
        val stripIdx = entries.indexOfFirst { it.tag == 0x0111 }

        val ifdStart = 8
        val ifdSize = 2 + entries.size * 12 + 4
        var extOffset = ifdStart + ifdSize
        // Align external data area to 4 bytes
        extOffset = (extOffset + 3) and 3.inv()
        val extPaddingAfterIfd = extOffset - (ifdStart + ifdSize)

        val extOffsets = IntArray(entries.size)
        var cursor = extOffset
        for (i in entries.indices) {
            val ext = entries[i].extBytes
            if (ext != null && ext.size > 4) {
                extOffsets[i] = cursor
                cursor += ext.size
                if (cursor % 2 != 0) cursor++ // Keep WORD alignment for TIFF compliance
            }
        }
        // Align raw Bayer strip to 4-byte boundary.
        val stripStart = (cursor + 3) and 3.inv()
        val padBeforeStrip = stripStart - cursor

        entries[stripIdx] = longEntry(0x0111, stripStart)
        check(stripIdx >= 0 && stripOffsetsEntryIndex >= 0)

        val out = BufferedOutputStream(outputStream, 256 * 1024)

        // 1. TIFF Little-Endian Header (8 bytes)
        val header = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        header.put('I'.code.toByte())
        header.put('I'.code.toByte())
        header.putShort(42.toShort())
        header.putInt(ifdStart)
        out.write(header.array())

        // 2. IFD0 Directory
        val ifdBuf = ByteBuffer.allocate(ifdSize).order(ByteOrder.LITTLE_ENDIAN)
        ifdBuf.putShort(entries.size.toShort())
        for (i in entries.indices) {
            val e = entries[i]
            ifdBuf.putShort(e.tag.toShort())
            ifdBuf.putShort(e.type.toShort())
            ifdBuf.putInt(e.count)
            val inline = e.inlineBytes
            val ext = e.extBytes
            if (inline != null) {
                ifdBuf.put(inline)
                if (inline.size < 4) ifdBuf.put(ByteArray(4 - inline.size))
            } else if (ext != null && ext.size <= 4) {
                ifdBuf.put(ext)
                if (ext.size < 4) ifdBuf.put(ByteArray(4 - ext.size))
            } else {
                ifdBuf.putInt(extOffsets[i])
            }
        }
        ifdBuf.putInt(0) // Next IFD offset = 0 (single IFD0)
        out.write(ifdBuf.array())

        if (extPaddingAfterIfd > 0) out.write(ByteArray(extPaddingAfterIfd))

        // 3. External Tag Values
        var writeCursor = extOffset
        for (i in entries.indices) {
            val ext = entries[i].extBytes
            if (ext != null && ext.size > 4) {
                out.write(ext)
                writeCursor += ext.size
                if (writeCursor % 2 != 0) {
                    out.write(0)
                    writeCursor++
                }
            }
        }
        if (padBeforeStrip > 0) out.write(ByteArray(padBeforeStrip))

        // 4. Untouched 16-bit linear Bayer sensor bytes streamed row-by-row (Long-safe bounds check).
        val dup = rawBuffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val maxValidOffset = dup.limit().toLong() - 2L
        val rowOut = ByteArray(w * 2)
        val rowByteWrap = ByteBuffer.wrap(rowOut).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until h) {
            rowByteWrap.clear()
            for (x in 0 until w) {
                val byteIdx = BayerSuperResEngine.computeRawByteOffset(x, y, rowStrideBytes, pixelStrideBytes)
                val sample = if (byteIdx in 0L..maxValidOffset) dup.getShort(byteIdx.toInt()) else 0
                rowByteWrap.putShort(sample)
            }
            out.write(rowOut)
        }
        out.flush()
    }

    private fun extractColorMatrix(transform: ColorSpaceTransform?): FloatArray? {
        if (transform == null) return null
        val out = FloatArray(9)
        var nonZero = 0
        for (row in 0..2) {
            for (col in 0..2) {
                val v = transform.getElement(col, row).toFloat()
                if (!v.isFinite()) return null
                out[row * 3 + col] = v
                if (v != 0f) nonZero++
            }
        }
        return if (nonZero >= 3) out else null
    }

    private fun extractAsShotNeutral(captureResult: TotalCaptureResult?): FloatArray {
        val neutralPoint = captureResult?.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)
        if (neutralPoint != null && neutralPoint.size >= 3) {
            val r = neutralPoint[0].toFloat()
            val g = neutralPoint[1].toFloat()
            val b = neutralPoint[2].toFloat()
            if (r.isFinite() && g.isFinite() && b.isFinite() && r > 0.01f && g > 0.01f && b > 0.01f) {
                return floatArrayOf((r / g).coerceIn(0.1f, 4.0f), 1.0f, (b / g).coerceIn(0.1f, 4.0f))
            }
        }
        val gains: RggbChannelVector? = captureResult?.get(CaptureResult.COLOR_CORRECTION_GAINS)
        if (gains != null) {
            val gAvg = ((gains.greenEven + gains.greenOdd) * 0.5f).coerceAtLeast(0.05f)
            val nr = (gAvg / gains.red.coerceAtLeast(0.05f)).coerceIn(0.1f, 4.0f)
            val nb = (gAvg / gains.blue.coerceAtLeast(0.05f)).coerceIn(0.1f, 4.0f)
            return floatArrayOf(nr, 1.0f, nb)
        }
        return floatArrayOf(0.52f, 1.0f, 0.62f)
    }

    /** Standard TIFF/EP CFAPattern codes: 0=Red, 1=Green, 2=Blue. */
    private fun cfaPatternBytes(cfaArrangement: Int): ByteArray = when (cfaArrangement) {
        1 -> byteArrayOf(1, 0, 2, 1) // GRBG
        2 -> byteArrayOf(1, 2, 0, 1) // GBRG
        3 -> byteArrayOf(2, 1, 1, 0) // BGGR
        else -> byteArrayOf(0, 1, 1, 2) // RGGB (0)
    }

    private fun shortEntry(tag: Int, value: Int): IfdEntry {
        val b = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putShort(value.toShort()).array()
        return IfdEntry(tag, TYPE_SHORT, 1, inlineBytes = b)
    }

    private fun shortPairEntry(tag: Int, a: Int, bVal: Int): IfdEntry {
        val b = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(a.toShort())
            .putShort(bVal.toShort())
            .array()
        return IfdEntry(tag, TYPE_SHORT, 2, inlineBytes = b)
    }

    private fun longEntry(tag: Int, value: Int): IfdEntry {
        val b = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(value).array()
        return IfdEntry(tag, TYPE_LONG, 1, inlineBytes = b)
    }

    private fun byte4Entry(tag: Int, values: ByteArray): IfdEntry =
        IfdEntry(tag, TYPE_BYTE, 4, inlineBytes = values.copyOf(4))

    private fun asciiEntry(tag: Int, text: String): IfdEntry {
        val bytes = (text + "\u0000").toByteArray(Charsets.US_ASCII)
        return if (bytes.size <= 4) {
            IfdEntry(tag, TYPE_ASCII, bytes.size, inlineBytes = bytes)
        } else {
            IfdEntry(tag, TYPE_ASCII, bytes.size, extBytes = bytes)
        }
    }

    private fun longArrayEntry(tag: Int, values: IntArray): IfdEntry {
        val buf = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach { buf.putInt(it) }
        return IfdEntry(tag, TYPE_LONG, values.size, extBytes = buf.array())
    }

    private fun rationalsEntry(tag: Int, values: IntArray, denominator: Int): IfdEntry {
        val buf = ByteBuffer.allocate(values.size * 8).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach {
            buf.putInt(it * denominator)
            buf.putInt(denominator)
        }
        return IfdEntry(tag, TYPE_RATIONAL, values.size, extBytes = buf.array())
    }

    private fun floatRationalsEntry(tag: Int, values: FloatArray, denominator: Int): IfdEntry {
        val buf = ByteBuffer.allocate(values.size * 8).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach {
            buf.putInt((it.coerceAtLeast(0f) * denominator).roundToInt())
            buf.putInt(denominator)
        }
        return IfdEntry(tag, TYPE_RATIONAL, values.size, extBytes = buf.array())
    }

    private fun srationalMatrixEntry(tag: Int, values: FloatArray, denominator: Int): IfdEntry {
        val buf = ByteBuffer.allocate(values.size * 8).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach {
            buf.putInt((it * denominator).roundToInt())
            buf.putInt(denominator)
        }
        return IfdEntry(tag, TYPE_SRATIONAL, values.size, extBytes = buf.array())
    }

    private fun singleSrationalEntry(tag: Int, numerator: Int, denominator: Int): IfdEntry {
        val buf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(numerator)
            .putInt(denominator)
        return IfdEntry(tag, TYPE_SRATIONAL, 1, extBytes = buf.array())
    }
}

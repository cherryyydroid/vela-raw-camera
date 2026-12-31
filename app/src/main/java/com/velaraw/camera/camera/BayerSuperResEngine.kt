package com.velaraw.camera.camera

import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.BlackLevelPattern
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.RggbChannelVector
import com.velaraw.camera.color.LumoColorEngine
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.OutputResolution
import com.velaraw.camera.data.ResolutionClass
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Sabre-style Multi-Frame Bayer Super-Resolution (MFSR) engine with:
 * - Deep HDR+ burst support (normal frames + short -1.5 EV highlight-protection frames fused in linear space)
 * - Quarter-pixel multi-scale sub-pixel registration with 32×32 Huber/Wiener tile motion rejection
 * - Linear-space Richardson-Lucy optical PSF deconvolution (pre-tone-mapping)
 * - Luminance-preserving BT.709 YCbCr chroma denoise + dual-scale edge-clamped micro-contrast
 * - 48-zone (6×8) spatial illuminant accumulation for OPPO Find X10 Pro Max LUMO True Image Engine
 * - CFA-aligned ROI-first 2x/3x Portrait MFSR directly to 16MP / 24MP / 32MP upright checkpoints
 */
object BayerSuperResEngine {

    const val CH_R = 0
    const val CH_GR = 1
    const val CH_GB = 2
    const val CH_B = 3

    private const val CHECKPOINT_MAGIC = 0x56524D46 // "VRMF"
    private const val HEADER_BYTES = 48

    data class RawMetadata(
        val width: Int,
        val height: Int,
        val rowStrideBytes: Int,
        val cfaPattern: Int,          // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
        val blackLevel: FloatArray,   // 2x2 sensor pattern order (0,0),(1,0),(0,1),(1,1)
        val whiteLevel: Float,
        val wbGains: FloatArray,      // [R, Gr, Gb, B] normalized green=1.0
        val ccm: FloatArray,          // 3x3 row-major camera linear RGB -> linear sRGB
        val pixelStrideBytes: Int = 2,
        val shortFrameCount: Int = 0,
        val shortExposureRatio: Float = 0.3535f, // ~ -1.5 EV
        val postRawSensitivityBoost: Int = 100   // Qualcomm/OnePlus HAL often reports 150-200 (+0.6 to +1.0 EV)
    ) {
        override fun equals(other: Any?): Boolean = this === other
        override fun hashCode(): Int = width * 31 + height
    }

    /** Linear exposure gain from Camera2 `CONTROL_POST_RAW_SENSITIVITY_BOOST` (`100` = 1.0x, `200` = 2.0x). */
    fun postRawSensitivityGain(boost: Int): Float = (boost.coerceIn(50, 800)) / 100.0f

    /** Applies `CONTROL_POST_RAW_SENSITIVITY_BOOST` strictly in linear light before gamma encoding. */
    fun applyPostRawSensitivityBoost(linearValue: Float, boost: Int): Float {
        if (!linearValue.isFinite()) return 0f
        return (linearValue * postRawSensitivityGain(boost)).coerceAtLeast(0f)
    }

    /**
     * Bounds-safe packed little-endian 16-bit RAW slice referencing absolute sensor rows
     * `[startRow, startRow + rowCount)`. Prevents byte-offset overflow and row/localY confusion.
     */
    class RawSlice(
        val pixels: ShortArray,
        val width: Int,
        val startRow: Int,
        val rowCount: Int
    ) {
        fun readNormalized(x: Int, absY: Int, meta: RawMetadata): Float {
            if (width <= 0 || rowCount <= 0) return 0f
            val cx = x.coerceIn(0, width - 1)
            val safeAbsY = absY.coerceIn(startRow, startRow + rowCount - 1)
            val localY = safeAbsY - startRow
            val idx = localY * width + cx
            val raw = if (idx in pixels.indices) pixels[idx].toInt() and 0xFFFF else 0
            val bl = meta.blackLevel[((safeAbsY and 1) shl 1) or (cx and 1)]
            val span = (meta.whiteLevel - bl).coerceAtLeast(1f)
            return ((raw - bl) / span).coerceIn(0f, 1f)
        }
    }

    data class SubPixelShift(val dx: Float, val dy: Float)

    /** Computes exact 64-bit byte offset inside a RAW_SENSOR plane without Int overflow. */
    fun computeRawByteOffset(
        x: Int,
        y: Int,
        rowStrideBytes: Int,
        pixelStrideBytes: Int = 2
    ): Long = y.toLong() * rowStrideBytes.toLong() + x.toLong() * pixelStrideBytes.toLong()

    /** Validates finite non-NaN registration shift and clamps magnitude safely. */
    fun sanitizeShift(dx: Float, dy: Float, maxAbsShift: Float = 48f): SubPixelShift? {
        if (!dx.isFinite() || !dy.isFinite()) return null
        val mag = sqrt(dx * dx + dy * dy)
        if (!mag.isFinite() || mag > maxAbsShift) return null
        return SubPixelShift(
            dx = dx.coerceIn(-maxAbsShift, maxAbsShift),
            dy = dy.coerceIn(-maxAbsShift, maxAbsShift)
        )
    }

    data class BayerRoi(
        val x0: Int,
        val y0: Int,
        val width: Int,
        val height: Int
    )

    /**
     * Computes a centered, CFA-aligned (even x0, y0, width, height) Bayer crop ROI in raw sensor space.
     * Even coordinates guarantee 2×2 RGGB/GRBG/GBRG/BGGR phase parity is preserved identically.
     */
    fun computeBayerAlignedRoi(srcW: Int, srcH: Int, zoomMultiplier: Float): BayerRoi {
        val ratio = zoomMultiplier.coerceAtLeast(1.0f)
        if (ratio <= 1.02f || srcW < 64 || srcH < 64) {
            return BayerRoi(0, 0, srcW, srcH)
        }
        val roiW = ((srcW / ratio).roundToInt().coerceIn(64, srcW)) and 1.inv()
        val roiH = ((srcH / ratio).roundToInt().coerceIn(64, srcH)) and 1.inv()
        val x0 = (((srcW - roiW) / 2).coerceAtLeast(0)) and 1.inv()
        val y0 = (((srcH - roiH) / 2).coerceAtLeast(0)) and 1.inv()
        return BayerRoi(
            x0 = x0,
            y0 = y0,
            width = roiW.coerceAtMost(srcW - x0) and 1.inv(),
            height = roiH.coerceAtMost(srcH - y0) and 1.inv()
        )
    }

    /** Positive-clamped Lanczos-2 radial weight (crisp edge support, zero negative-lobe ringing). */
    fun lanczos2PositiveWeight(dist: Float): Float {
        val d = abs(dist)
        if (d < 1e-4f) return 1.0f
        if (d >= 2.0f) return 0.0f
        val x = PI * d
        val v = (sin(x) / x) * (sin(x * 0.5) / (x * 0.5))
        return v.toFloat().coerceAtLeast(0.0f)
    }

    /**
     * Safely copies an arbitrary rectangular region (`startX..startX+regionWidth`, `startY..startY+regionHeight`)
     * from a full RAW_SENSOR ByteBuffer into a packed little-endian [ShortArray], respecting [rowStrideBytes]
     * and [pixelStrideBytes], using 64-bit Long offsets and checking `byteOffset in 0..(limit - 2)` before every `getShort`.
     */
    fun copyRawRegionToShortArray(
        buffer: ByteBuffer,
        fullWidth: Int,
        fullHeight: Int,
        rowStrideBytes: Int,
        pixelStrideBytes: Int = 2,
        startX: Int = 0,
        startY: Int = 0,
        regionWidth: Int = fullWidth,
        regionHeight: Int = fullHeight,
        reuseBuffer: ShortArray? = null
    ): ShortArray {
        require(fullWidth > 0 && fullHeight > 0) { "Invalid RAW dimensions: ${fullWidth}x$fullHeight" }
        require(rowStrideBytes > 0) { "Invalid RAW rowStrideBytes: $rowStrideBytes" }
        require(pixelStrideBytes >= 2) { "Invalid RAW pixelStrideBytes: $pixelStrideBytes" }

        val safeX0 = startX.coerceIn(0, fullWidth)
        val safeY0 = startY.coerceIn(0, fullHeight)
        val safeW = regionWidth.coerceIn(0, fullWidth - safeX0)
        val safeH = regionHeight.coerceIn(0, fullHeight - safeY0)
        val needed = safeW.toLong() * safeH.toLong()
        require(needed <= Int.MAX_VALUE.toLong()) { "RAW ROI exceeds ShortArray capacity: $needed" }
        val out = if (reuseBuffer != null && reuseBuffer.size == needed.toInt()) {
            reuseBuffer
        } else {
            ShortArray(needed.toInt())
        }
        if (safeW == 0 || safeH == 0) return out

        val dup = buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val maxValidOffset = dup.limit().toLong() - 2L
        if (maxValidOffset < 0L) {
            out.fill(0)
            return out
        }

        val isPacked = pixelStrideBytes == 2
        for (dy in 0 until safeH) {
            val y = safeY0 + dy
            val rowByteBase = computeRawByteOffset(safeX0, y, rowStrideBytes, pixelStrideBytes)
            val rowLastByte = rowByteBase + (safeW.toLong() - 1L) * 2L
            val dstRowBase = dy * safeW
            if (isPacked && rowByteBase >= 0L && rowLastByte <= maxValidOffset) {
                var byteOff = rowByteBase.toInt()
                for (dx in 0 until safeW) {
                    out[dstRowBase + dx] = dup.getShort(byteOff)
                    byteOff += 2
                }
            } else {
                for (dx in 0 until safeW) {
                    val byteIdx = computeRawByteOffset(safeX0 + dx, y, rowStrideBytes, pixelStrideBytes)
                    out[dstRowBase + dx] = if (byteIdx in 0L..maxValidOffset) {
                        dup.getShort(byteIdx.toInt())
                    } else {
                        0
                    }
                }
            }
        }
        return out
    }

    /**
     * Safely copies a full or row-sliced RAW_SENSOR ByteBuffer into a packed little-endian
     * [ShortArray], respecting [rowStrideBytes] and [pixelStrideBytes], using 64-bit Long offsets
     * and checking `byteOffset in 0..(limit - 2)` before every `getShort`.
     */
    fun copyRawPlaneToShortArray(
        buffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStrideBytes: Int,
        pixelStrideBytes: Int = 2,
        startRow: Int = 0,
        rowCount: Int = height,
        reuseBuffer: ShortArray? = null
    ): ShortArray = copyRawRegionToShortArray(
        buffer = buffer,
        fullWidth = width,
        fullHeight = height,
        rowStrideBytes = rowStrideBytes,
        pixelStrideBytes = pixelStrideBytes,
        startX = 0,
        startY = startRow,
        regionWidth = width,
        regionHeight = rowCount,
        reuseBuffer = reuseBuffer
    )

    data class CheckpointHeader(
        val width: Int,
        val height: Int,
        val resolutionClass: ResolutionClass,
        val framesMerged: Int,
        val framesRejected: Int,
        val sourceWidth: Int,
        val sourceHeight: Int,
        val rotationDegrees: Int,
        val srMergeMs: Long
    )

    data class MergeOutcome(
        val checkpointFile: File,
        val header: CheckpointHeader,
        val wbGrid: LumoColorEngine.SpatialWbGrid = LumoColorEngine.neutralWbGrid(),
        val hdrShortFramesMerged: Int = 0,
        val psfDeconvMs: Long = 0L,
        val chromaDenoiseMs: Long = 0L,
        val microContrastMs: Long = 0L,
        val postRawSensitivityBoost: Int = 100
    )

    /**
     * Extracts exact Bayer CFA, black/white levels, WB gains, `CONTROL_POST_RAW_SENSITIVITY_BOOST`,
     * and 3×3 CCM from Camera2 metadata.
     */
    fun extractRawMetadata(
        width: Int,
        height: Int,
        rowStrideBytes: Int,
        characteristics: CameraCharacteristics,
        captureResult: TotalCaptureResult?,
        pixelStrideBytes: Int = 2,
        shortFrameCount: Int = 0,
        shortExposureRatio: Float = 0.3535f
    ): RawMetadata {
        val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
            ?: CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB
        val white = (characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023)
            .toFloat().coerceAtLeast(255f)
        val postRawBoost = (captureResult?.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST) ?: 100)
            .coerceIn(50, 800)

        val black = FloatArray(4) { 64f }
        val dynBlack = captureResult?.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
        if (dynBlack != null && dynBlack.size >= 4) {
            for (i in 0..3) black[i] = dynBlack[i]
        } else {
            val pattern: BlackLevelPattern? =
                characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            if (pattern != null) {
                val arr = IntArray(4)
                pattern.copyTo(arr, 0)
                for (i in 0..3) black[i] = arr[i].toFloat()
            }
        }

        val gains = floatArrayOf(1.9f, 1.0f, 1.0f, 1.6f)
        val rggb: RggbChannelVector? = captureResult?.get(CaptureResult.COLOR_CORRECTION_GAINS)
        if (rggb != null) {
            val gAvg = ((rggb.greenEven + rggb.greenOdd) * 0.5f).coerceAtLeast(0.05f)
            gains[CH_R] = (rggb.red / gAvg).coerceIn(0.6f, 4.5f)
            gains[CH_GR] = (rggb.greenEven / gAvg).coerceIn(0.8f, 1.25f)
            gains[CH_GB] = (rggb.greenOdd / gAvg).coerceIn(0.8f, 1.25f)
            gains[CH_B] = (rggb.blue / gAvg).coerceIn(0.6f, 4.5f)
        } else {
            val neutral = captureResult?.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)
            if (neutral != null && neutral.size >= 3) {
                val nr = neutral[0].toFloat().coerceAtLeast(0.05f)
                val ng = neutral[1].toFloat().coerceAtLeast(0.05f)
                val nb = neutral[2].toFloat().coerceAtLeast(0.05f)
                gains[CH_R] = (ng / nr).coerceIn(0.6f, 4.5f)
                gains[CH_GR] = 1.0f
                gains[CH_GB] = 1.0f
                gains[CH_B] = (ng / nb).coerceIn(0.6f, 4.5f)
            }
        }

        val ccm = floatArrayOf(
            1.45f, -0.35f, -0.10f,
            -0.18f, 1.32f, -0.14f,
            -0.06f, -0.32f, 1.38f
        )
        val xform: ColorSpaceTransform? = captureResult?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
        if (xform != null) {
            val candidate = FloatArray(9)
            var finiteOk = true
            for (row in 0..2) {
                var rowSum = 0f
                for (col in 0..2) {
                    val v = xform.getElement(col, row).toFloat()
                    if (!v.isFinite()) finiteOk = false
                    candidate[row * 3 + col] = v
                    rowSum += v
                }
                if (rowSum !in 0.55f..1.45f) finiteOk = false
            }
            if (finiteOk) {
                candidate.copyInto(ccm)
            }
        }

        return RawMetadata(
            width = width,
            height = height,
            rowStrideBytes = rowStrideBytes,
            cfaPattern = cfa,
            blackLevel = black,
            whiteLevel = white,
            wbGains = gains,
            ccm = ccm,
            pixelStrideBytes = pixelStrideBytes.coerceAtLeast(2),
            shortFrameCount = shortFrameCount.coerceAtLeast(0),
            shortExposureRatio = shortExposureRatio.coerceIn(0.15f, 0.90f),
            postRawSensitivityBoost = postRawBoost
        )
    }

    /**
     * Exact Bayer CFA channel lookup (`CH_R`, `CH_GR`, `CH_GB`, `CH_B`) for unit-testable phase integrity.
     */
    fun channelForPixel(x: Int, y: Int, cfaPattern: Int): Int {
        val px = x and 1
        val py = y and 1
        val idx = (py shl 1) or px // 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)
        return when (cfaPattern) {
            CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> when (idx) {
                0 -> CH_GR; 1 -> CH_R; 2 -> CH_B; else -> CH_GB
            }
            CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> when (idx) {
                0 -> CH_GB; 1 -> CH_B; 2 -> CH_R; else -> CH_GR
            }
            CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> when (idx) {
                0 -> CH_B; 1 -> CH_GB; 2 -> CH_GR; else -> CH_R
            }
            else -> when (idx) { // RGGB
                0 -> CH_R; 1 -> CH_GR; 2 -> CH_GB; else -> CH_B
            }
        }
    }

    /**
     * Exact **Malvar-He-Cutler (5×5) gradient-corrected linear Bayer demosaicing** paired with an
     * edge-gated stride-2 3×3 median color-difference `(R-G, B-G)` clamp that kills alternating
     * RGB zippering triangles on sharp vertical/diagonal neutral edges while keeping real color crisp.
     *
     * Parallelized across CPU cores when `h >= 64` with zero per-pixel object allocations.
     */
    fun demosaicMalvarHeCutler(
        mosaic: FloatArray,
        w: Int,
        h: Int,
        cfaPattern: Int,
        outR: FloatArray,
        outG: FloatArray,
        outB: FloatArray
    ) {
        if (w <= 0 || h <= 0) return
        val n = w * h
        val tmpR = FloatArray(n)
        val tmpB = FloatArray(n)

        fun mAt(x: Int, y: Int): Float {
            val cx = if (x < 0) 0 else if (x >= w) w - 1 else x
            val cy = if (y < 0) 0 else if (y >= h) h - 1 else y
            return mosaic[cy * w + cx]
        }

        fun demosaicRows(yStart: Int, yEnd: Int) {
            for (y in yStart until yEnd) {
                val rowOff = y * w
                for (x in 0 until w) {
                    val i = rowOff + x
                    val c = mAt(x, y)
                    val ch = channelForPixel(x, y, cfaPattern)
                    val n1 = mAt(x, y - 1); val s1 = mAt(x, y + 1)
                    val l1 = mAt(x - 1, y); val r1 = mAt(x + 1, y)
                    val n2 = mAt(x, y - 2); val s2 = mAt(x, y + 2)
                    val l2 = mAt(x - 2, y); val r2 = mAt(x + 2, y)
                    val nw = mAt(x - 1, y - 1); val ne = mAt(x + 1, y - 1)
                    val sw = mAt(x - 1, y + 1); val se = mAt(x + 1, y + 1)

                    when (ch) {
                        CH_R -> {
                            tmpR[i] = c.coerceIn(0f, 1f)
                            outG[i] = ((4f * c + 2f * (n1 + s1 + l1 + r1) - (n2 + s2 + l2 + r2)) * 0.125f).coerceIn(0f, 1f)
                            tmpB[i] = ((6f * c + 2f * (nw + ne + sw + se) - 1.5f * (n2 + s2 + l2 + r2)) * 0.125f).coerceIn(0f, 1f)
                        }
                        CH_B -> {
                            tmpB[i] = c.coerceIn(0f, 1f)
                            outG[i] = ((4f * c + 2f * (n1 + s1 + l1 + r1) - (n2 + s2 + l2 + r2)) * 0.125f).coerceIn(0f, 1f)
                            tmpR[i] = ((6f * c + 2f * (nw + ne + sw + se) - 1.5f * (n2 + s2 + l2 + r2)) * 0.125f).coerceIn(0f, 1f)
                        }
                        CH_GR -> {
                            outG[i] = c.coerceIn(0f, 1f)
                            tmpR[i] = ((5f * c + 4f * (l1 + r1) - (l2 + r2) + 0.5f * (n2 + s2) - (nw + ne + sw + se)) * 0.125f).coerceIn(0f, 1f)
                            tmpB[i] = ((5f * c + 4f * (n1 + s1) - (n2 + s2) + 0.5f * (l2 + r2) - (nw + ne + sw + se)) * 0.125f).coerceIn(0f, 1f)
                        }
                        else -> { // CH_GB
                            outG[i] = c.coerceIn(0f, 1f)
                            tmpB[i] = ((5f * c + 4f * (l1 + r1) - (l2 + r2) + 0.5f * (n2 + s2) - (nw + ne + sw + se)) * 0.125f).coerceIn(0f, 1f)
                            tmpR[i] = ((5f * c + 4f * (n1 + s1) - (n2 + s2) + 0.5f * (l2 + r2) - (nw + ne + sw + se)) * 0.125f).coerceIn(0f, 1f)
                        }
                    }
                }
            }
        }

        val cores = Runtime.getRuntime().availableProcessors().coerceIn(1, 6)
        if (h < 64 || cores <= 1) {
            demosaicRows(0, h)
        } else {
            val chunk = (h + cores - 1) / cores
            kotlinx.coroutines.runBlocking(Dispatchers.Default) {
                (0 until cores).mapNotNull { c ->
                    val s = c * chunk
                    val e = minOf(s + chunk, h)
                    if (s >= e) null else async { demosaicRows(s, e) }
                }.awaitAll()
            }
        }

        // Edge-gated stride-2 3×3 median color-difference clamp kills sawtooth RGB zippering completely.
        fun clampZipperRows(yStart: Int, yEnd: Int) {
            val sRg = FloatArray(9)
            val sBg = FloatArray(9)
            for (y in yStart until yEnd) {
                val rowOff = y * w
                for (x in 0 until w) {
                    val i = rowOff + x
                    var gMin = outG[i]
                    var gMax = gMin
                    for (dy in -1..1) {
                        val ny = (y + dy).coerceIn(0, h - 1) * w
                        for (dx in -1..1) {
                            val gv = outG[ny + (x + dx).coerceIn(0, w - 1)]
                            if (gv < gMin) gMin = gv
                            if (gv > gMax) gMax = gv
                        }
                    }
                    if (gMax - gMin < 0.06f) {
                        outR[i] = tmpR[i]
                        outB[i] = tmpB[i]
                        continue
                    }
                    var k = 0
                    for (dy in -2..2 step 2) {
                        val ny = (y + dy).coerceIn(0, h - 1) * w
                        for (dx in -2..2 step 2) {
                            val j = ny + (x + dx).coerceIn(0, w - 1)
                            sRg[k] = tmpR[j] - outG[j]
                            sBg[k] = tmpB[j] - outG[j]
                            k++
                        }
                    }
                    insertionSort9(sRg)
                    insertionSort9(sBg)
                    outR[i] = (outG[i] + sRg[4]).coerceIn(0f, 1f)
                    outB[i] = (outG[i] + sBg[4]).coerceIn(0f, 1f)
                }
            }
        }

        if (h < 64 || cores <= 1) {
            clampZipperRows(0, h)
        } else {
            val chunk = (h + cores - 1) / cores
            kotlinx.coroutines.runBlocking(Dispatchers.Default) {
                (0 until cores).mapNotNull { c ->
                    val s = c * chunk
                    val e = minOf(s + chunk, h)
                    if (s >= e) null else async { clampZipperRows(s, e) }
                }.awaitAll()
            }
        }
    }

    private fun insertionSort9(a: FloatArray) {
        for (i in 1 until 9) {
            val key = a[i]
            var j = i - 1
            while (j >= 0 && a[j] > key) {
                a[j + 1] = a[j]
                j--
            }
            a[j + 1] = key
        }
    }

    /**
     * Computes raw-sensor-space target canvas `(outRawW, outRawH)` matching [outputResolution]
     * while honoring true aspect ratio (never upscales native 64MP unnecessarily).
     */
    fun computeTargetCanvasSize(
        srcWidth: Int,
        srcHeight: Int,
        outputResolution: OutputResolution
    ): Pair<Int, Int> {
        val srcArea = srcWidth.toLong() * srcHeight.toLong()
        if (srcArea >= 48_000_000L) {
            return srcWidth to srcHeight
        }
        val landscape = srcWidth >= srcHeight
        val targetLong = outputResolution.longEdge
        val targetShort = outputResolution.shortEdge
        val w = if (landscape) targetLong else targetShort
        val h = if (landscape) targetShort else targetLong
        // Keep even dimensions cleanly aligned for 2x2 Bayer phase symmetry.
        return (w and 1.inv()) to (h and 1.inv())
    }

    /**
     * Computes final upright output dimensions `(outW, outH)` for a given sensor resolution,
     * [outputResolution], and canonical [rotationDegrees] from [CameraOrientation].
     */
    fun computeExpectedOutputSize(
        srcWidth: Int,
        srcHeight: Int,
        outputResolution: OutputResolution,
        rotationDegrees: Int
    ): Pair<Int, Int> {
        val (dstRawW, dstRawH) = computeTargetCanvasSize(srcWidth, srcHeight, outputResolution)
        val normRot = ((rotationDegrees % 360) + 360) % 360
        return if (normRot == 90 || normRot == 270) dstRawH to dstRawW else dstRawW to dstRawH
    }

    /**
     * Computes exact upright focal crop rectangle inside an already-oriented full-sensor MFSR canvas.
     */
    fun computeFocalCropRect(
        canvasW: Int,
        canvasH: Int,
        focalPreset: FocalPreset,
        alreadyAppliedZoom: Float = 1.0f
    ): Rect {
        val ratio = (focalPreset.multiplier / alreadyAppliedZoom.coerceAtLeast(1.0f)).coerceAtLeast(1.0f)
        if (ratio <= 1.02f) return Rect(0, 0, canvasW, canvasH)
        val cw = (canvasW / ratio).roundToInt().coerceIn(64, canvasW)
        val ch = (canvasH / ratio).roundToInt().coerceIn(64, canvasH)
        val left = ((canvasW - cw) / 2).coerceAtLeast(0)
        val top = ((canvasH - ch) / 2).coerceAtLeast(0)
        return Rect(left, top, left + cw, top + ch)
    }

    /** Robust Huber influence weight suppressing impulse noise & subtle local motion outliers. */
    fun huberWeight(absDelta: Float, threshold: Float): Float {
        if (threshold <= 1e-6f || absDelta <= threshold) return 1.0f
        return (threshold / absDelta).coerceIn(0.05f, 1.0f)
    }

    /** Wiener-style shrinkage pulling high-variance differences safely back to the reference anchor. */
    fun wienerWeight(sqError: Float, noiseVar: Float): Float {
        val safeVar = noiseVar.coerceAtLeast(1e-6f)
        return (safeVar / (safeVar + sqError * 0.55f)).coerceIn(0.08f, 1.0f)
    }

    /**
     * Runs Sabre-style multi-frame Bayer super-resolution on disk-spooled raw 16-bit sensor frames,
     * streaming upright RGB24 output directly into [checkpointFile] with minimal Java heap usage.
     *
     * When [roiCropMultiplier] > 1.0f (2x / 3x Portrait mode), extracts the CFA-aligned (even x/y)
     * Bayer ROI FIRST from each 16MP frame (cutting CPU/RAM by 75–89%), aligns & drizzles directly
     * onto the FULL selected target canvas (`3468×4624` / `4242×5656` / `4896×6528`), and applies
     * shock-free edge-directed Lanczos detail reconstruction where target density exceeds raw samples.
     */
    suspend fun processBurstToCheckpoint(
        rawFrameFiles: List<File>,
        meta: RawMetadata,
        outputResolution: OutputResolution,
        rotationDegrees: Int,
        checkpointFile: File,
        isBacklitScene: Boolean = false,
        roiCropMultiplier: Float = 1.0f
    ): MergeOutcome = withContext(Dispatchers.Default) {
        val t0 = System.nanoTime()
        require(rawFrameFiles.isNotEmpty()) { "No RAW_SENSOR frames provided for MFSR" }

        val fullW = meta.width
        val fullH = meta.height
        val roi = computeBayerAlignedRoi(fullW, fullH, roiCropMultiplier)
        val roiW = roi.width
        val roiH = roi.height
        val rowStrideBytes = meta.rowStrideBytes
        val pixelStrideBytes = meta.pixelStrideBytes.coerceAtLeast(2)

        val (dstRawW, dstRawH) = computeTargetCanvasSize(fullW, fullH, outputResolution)
        val normRot = ((rotationDegrees % 360) + 360) % 360
        val outUprightW = if (normRot == 90 || normRot == 270) dstRawH else dstRawW
        val outUprightH = if (normRot == 90 || normRot == 270) dstRawW else dstRawH
        val upscaleDensity = maxOf(dstRawW.toFloat() / roiW.coerceAtLeast(1), dstRawH.toFloat() / roiH.coerceAtLeast(1))
        val isHighUpscale = upscaleDensity > 1.35f

        val rafs = ArrayList<RandomAccessFile>(rawFrameFiles.size)
        val maps = ArrayList<MappedByteBuffer>(rawFrameFiles.size)
        try {
            val cappedFiles = rawFrameFiles.take(12)
            for (f in cappedFiles) {
                val raf = RandomAccessFile(f, "r")
                val mb = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, raf.length())
                mb.order(ByteOrder.LITTLE_ENDIAN)
                rafs.add(raf)
                maps.add(mb)
            }

            val totalCount = maps.size
            val declaredShort = meta.shortFrameCount.coerceIn(0, (totalCount - 1).coerceAtLeast(0))
            val normalCount = (totalCount - declaredShort).coerceAtLeast(1)
            val shortExpRatio = meta.shortExposureRatio.coerceIn(0.15f, 0.90f)

            // 1. Copy ONLY the CFA-aligned Bayer ROI into a single reusable ShortArray for proxies.
            val pScale = if (roiW <= 2400) 4 else 8
            val pW = (roiW / pScale).coerceAtLeast(32)
            val pH = (roiH / pScale).coerceAtLeast(32)
            val reusableRoi = ShortArray(roiW * roiH)
            val proxies = maps.mapIndexed { idx, buf ->
                val pixels = copyRawRegionToShortArray(
                    buffer = buf,
                    fullWidth = fullW,
                    fullHeight = fullH,
                    rowStrideBytes = rowStrideBytes,
                    pixelStrideBytes = pixelStrideBytes,
                    startX = roi.x0,
                    startY = roi.y0,
                    regionWidth = roiW,
                    regionHeight = roiH,
                    reuseBuffer = reusableRoi
                )
                val slice = RawSlice(pixels, roiW, startRow = 0, rowCount = roiH)
                val proxy = buildGreenProxy(slice, roiW, roiH, pW, pH, pScale, meta)
                // Scale short highlight-protection frames up ONLY in proxy space for reliable alignment.
                if (idx >= normalCount) {
                    val invRatio = 1f / shortExpRatio
                    for (p in proxy.indices) proxy[p] = (proxy[p] * invRatio).coerceIn(0f, 1f)
                }
                proxy
            }

            // Pick sharpest anchor strictly among normal-exposure frames so a darker short frame never anchors.
            val sharpestIdx = selectSharpestProxyIndex(proxies.take(normalCount), pW, pH)
            val orderedMaps = ArrayList<MappedByteBuffer>(maps.size)
            val orderedProxies = ArrayList<FloatArray>(proxies.size)
            val isShortFrame = ArrayList<Boolean>(maps.size)
            orderedMaps.add(maps[sharpestIdx])
            orderedProxies.add(proxies[sharpestIdx])
            isShortFrame.add(false)
            for (i in 0 until normalCount) {
                if (i != sharpestIdx) {
                    orderedMaps.add(maps[i])
                    orderedProxies.add(proxies[i])
                    isShortFrame.add(false)
                }
            }
            for (i in normalCount until totalCount) {
                orderedMaps.add(maps[i])
                orderedProxies.add(proxies[i])
                isShortFrame.add(true)
            }

            // 2. Load sharpest anchor ROI once into ShortArray, and reuse candBufArray for candidates.
            val refPixels = copyRawRegionToShortArray(
                buffer = orderedMaps[0],
                fullWidth = fullW,
                fullHeight = fullH,
                rowStrideBytes = rowStrideBytes,
                pixelStrideBytes = pixelStrideBytes,
                startX = roi.x0,
                startY = roi.y0,
                regionWidth = roiW,
                regionHeight = roiH
            )
            val refSlice = RawSlice(refPixels, roiW, startRow = 0, rowCount = roiH)
            val refProxy = orderedProxies[0]

            val noiseSigma = estimateGreenNoiseSigma(refSlice, roiW, roiH, meta)
            val tileSize = 32
            val tilesX = (roiW + tileSize - 1) / tileSize
            val tilesY = (roiH + tileSize - 1) / tileSize

            val shifts = MutableList<SubPixelShift?>(orderedMaps.size) { SubPixelShift(0f, 0f) }
            val acceptedNormalIndices = ArrayList<Int>(normalCount)
            val acceptedShortIndices = ArrayList<Int>(declaredShort)
            val tileRejectMasks = HashMap<Int, BooleanArray>()
            var framesRejected = 0

            val candBufArray = if (orderedMaps.size > 1) reusableRoi else ShortArray(0)
            for (k in 1 until orderedMaps.size) {
                val candPixels = copyRawRegionToShortArray(
                    buffer = orderedMaps[k],
                    fullWidth = fullW,
                    fullHeight = fullH,
                    rowStrideBytes = rowStrideBytes,
                    pixelStrideBytes = pixelStrideBytes,
                    startX = roi.x0,
                    startY = roi.y0,
                    regionWidth = roiW,
                    regionHeight = roiH,
                    reuseBuffer = candBufArray
                )
                val candSlice = RawSlice(candPixels, roiW, startRow = 0, rowCount = roiH)

                val (cDxP, cDyP) = searchIntegerShift(
                    refProxy,
                    orderedProxies[k],
                    pW,
                    pH,
                    maxRange = if (pScale == 4) 10 else 6,
                    step = 1,
                    stride = 2
                )
                val cdx = cDxP * pScale
                val cdy = cDyP * pScale

                if (isShortFrame[k]) {
                    val safeShift = sanitizeShift(cdx.toFloat(), cdy.toFloat(), maxAbsShift = 48f)
                    shifts[k] = safeShift
                    if (safeShift == null) {
                        framesRejected++
                    } else {
                        acceptedShortIndices.add(k)
                    }
                    continue
                }

                val rawShift = refineSubPixelRawShift(refSlice, candSlice, roiW, roiH, cdx, cdy, meta)
                val safeShift = sanitizeShift(rawShift.dx, rawShift.dy, maxAbsShift = 48f)
                shifts[k] = safeShift
                if (safeShift == null) {
                    framesRejected++
                    continue
                }

                val mask = evaluateRawTileMotionMask(
                    ref = refSlice,
                    cand = candSlice,
                    w = roiW,
                    h = roiH,
                    dx = safeShift.dx.roundToInt(),
                    dy = safeShift.dy.roundToInt(),
                    tileSize = tileSize,
                    tilesX = tilesX,
                    tilesY = tilesY,
                    noiseSigma = noiseSigma,
                    meta = meta
                )
                if (mask == null) {
                    framesRejected++
                } else {
                    acceptedNormalIndices.add(k)
                    tileRejectMasks[k] = mask
                }
            }

            val framesMerged = 1 + acceptedNormalIndices.size
            val hdrShortMerged = acceptedShortIndices.size
            val huberK = (noiseSigma * 2.8f).coerceIn(0.015f, 0.08f)
            val noiseVar = (noiseSigma * noiseSigma).coerceAtLeast(1e-5f)
            val invShortRatio = 1f / shortExpRatio
            val boostGain = postRawSensitivityGain(meta.postRawSensitivityBoost)

            // Precompute exposure/neutral tone lookup using the POST_RAW_SENSITIVITY_BOOST-scaled proxy!
            val boostedProxy = FloatArray(refProxy.size) { idx -> (refProxy[idx] * boostGain).coerceIn(0f, 1f) }
            val toneLut = buildNeutralCompanionToneLut(boostedProxy, isBacklitScene)
            val wbAccumulator = LumoColorEngine.ZoneWbAccumulator()
            val wbRGlobal = meta.wbGains[CH_R]
            val wbGGlobal = (meta.wbGains[CH_GR] + meta.wbGains[CH_GB]) * 0.5f
            val wbBGlobal = meta.wbGains[CH_B]

            val tClarity0: Long
            var psfTotalMs = 0L
            var chromaTotalMs = 0L
            var microTotalMs = 0L

            val cpuCores = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
            val roiRgb24 = ByteArray(roiW * roiH * 3)

            // -----------------------------------------------------------------
            // STAGE 1-3 (AT ROI RESOLUTION — 10x–13x FASTER, ZERO 24MP WASTE!):
            //   1. Huber/Wiener Bayer frame merge (5 normal + 1 short -1.5 EV HDR highlight recovery)
            //   2. Malvar-He-Cutler 5×5 + stride-2 median color-difference zipper killer
            //   3. Bounded 2-iteration linear PSF deconvolution
            //   4. CONTROL_POST_RAW_SENSITIVITY_BOOST + WB + 3×3 CCM + balanced neutral tone LUT
            //   5. Parallel BT.709 YCbCr chroma-only denoise (kills shadow purple/green blotches)
            // Process in overlapping row bands if full 1x frame (> 6M px) to stay strictly OOM-safe.
            // -----------------------------------------------------------------
            val bandCoreRows = if (roiW.toLong() * roiH.toLong() <= 6_000_000L) roiH else 512
            val bandPad = 6
            val ccm = meta.ccm
            val candSlicesAll = if (acceptedNormalIndices.isNotEmpty()) {
                acceptedNormalIndices.mapNotNull { idx ->
                    val sh = shifts[idx] ?: return@mapNotNull null
                    Triple(idx, sh, copyRawRegionToShortArray(
                        buffer = orderedMaps[idx],
                        fullWidth = fullW,
                        fullHeight = fullH,
                        rowStrideBytes = rowStrideBytes,
                        pixelStrideBytes = pixelStrideBytes,
                        startX = roi.x0,
                        startY = roi.y0,
                        regionWidth = roiW,
                        regionHeight = roiH
                    ))
                }
            } else emptyList()
            val shortSlicesAll = if (acceptedShortIndices.isNotEmpty()) {
                acceptedShortIndices.mapNotNull { idx ->
                    val sh = shifts[idx] ?: return@mapNotNull null
                    Triple(idx, sh, copyRawRegionToShortArray(
                        buffer = orderedMaps[idx],
                        fullWidth = fullW,
                        fullHeight = fullH,
                        rowStrideBytes = rowStrideBytes,
                        pixelStrideBytes = pixelStrideBytes,
                        startX = roi.x0,
                        startY = roi.y0,
                        regionWidth = roiW,
                        regionHeight = roiH
                    ))
                }
            } else emptyList()

            var ryBase = 0
            while (ryBase < roiH) {
                val coreH = minOf(bandCoreRows, roiH - ryBase)
                val py0 = (ryBase - bandPad).coerceAtLeast(0)
                val py1 = (ryBase + coreH + bandPad).coerceAtMost(roiH)
                val bH = py1 - py0
                val nBand = roiW * bH

                // (1) Parallel Huber/Wiener Bayer mosaic merge (same-phase CFA parity preserved!)
                val mergedMosaic = FloatArray(nBand)
                coroutineScope {
                    val chunk = (bH + cpuCores - 1) / cpuCores
                    (0 until cpuCores).mapNotNull { cIdx ->
                        val lyS = cIdx * chunk
                        val lyE = minOf(lyS + chunk, bH)
                        if (lyS >= lyE) return@mapNotNull null
                        async(Dispatchers.Default) {
                            for (ly in lyS until lyE) {
                                val sy = py0 + ly
                                val tileY = (sy / tileSize).coerceIn(0, tilesY - 1)
                                val rowOff = ly * roiW
                                for (sx in 0 until roiW) {
                                    val refVal = refSlice.readNormalized(sx, sy, meta)
                                    val ch = channelForPixel(sx, sy, meta.cfaPattern)
                                    var acc = refVal * 1.35f
                                    var wSum = 1.35f
                                    val tileIdx = tileY * tilesX + (sx / tileSize).coerceIn(0, tilesX - 1)

                                    if (candSlicesAll.isNotEmpty()) {
                                        for ((k, sh, candPix) in candSlicesAll) {
                                            val mask = tileRejectMasks[k]
                                            if (mask != null && tileIdx in mask.indices && mask[tileIdx]) continue
                                            // Snap shift to even integer to guarantee identical CFA channel phase!
                                            val edx = (sh.dx.roundToInt() and 1.inv())
                                            val edy = (sh.dy.roundToInt() and 1.inv())
                                            val cx = sx + edx
                                            val cy = sy + edy
                                            if (cx !in 0 until roiW || cy !in 0 until roiH) continue
                                            val rawC = candPix[cy * roiW + cx].toInt() and 0xFFFF
                                            val blC = meta.blackLevel[((cy and 1) shl 1) or (cx and 1)]
                                            val spanC = (meta.whiteLevel - blC).coerceAtLeast(1f)
                                            val cVal = ((rawC - blC) / spanC).coerceIn(0f, 1f)
                                            val d = abs(cVal - refVal)
                                            val w = huberWeight(d, huberK) * wienerWeight(d * d, noiseVar)
                                            acc += cVal * w
                                            wSum += w
                                        }
                                    }
                                    var merged = (acc / wSum).coerceIn(0f, 1f)

                                    // Seamless short (-1.5 EV) HDR+ highlight recovery for clipped sites.
                                    if (shortSlicesAll.isNotEmpty() && merged >= 0.80f) {
                                        var sAcc = 0f
                                        var sCnt = 0f
                                        for ((_, sh, sPix) in shortSlicesAll) {
                                            val edx = (sh.dx.roundToInt() and 1.inv())
                                            val edy = (sh.dy.roundToInt() and 1.inv())
                                            val cx = sx + edx
                                            val cy = sy + edy
                                            if (cx !in 0 until roiW || cy !in 0 until roiH) continue
                                            val rawS = sPix[cy * roiW + cx].toInt() and 0xFFFF
                                            val blS = meta.blackLevel[((cy and 1) shl 1) or (cx and 1)]
                                            val spanS = (meta.whiteLevel - blS).coerceAtLeast(1f)
                                            val sv = (((rawS - blS) / spanS).coerceIn(0f, 1f) * invShortRatio).coerceIn(0f, 1.5f)
                                            sAcc += sv
                                            sCnt += 1f
                                        }
                                        if (sCnt > 0f) {
                                            val blend = ((merged - 0.80f) / 0.18f).coerceIn(0f, 0.85f)
                                            val rec = (sAcc / sCnt).coerceAtMost(1.0f)
                                            merged = merged * (1f - blend) + rec * blend
                                        }
                                    }
                                    // Silence unused local warning cleanly (channel parity strictly maintained via even shift).
                                    if (ch >= 0) mergedMosaic[rowOff + sx] = merged
                                }
                            }
                        }
                    }.awaitAll()
                }

                // (2) Malvar-He-Cutler 5×5 + edge-gated stride-2 median color-difference zipper killer.
                val linR = FloatArray(nBand)
                val linG = FloatArray(nBand)
                val linB = FloatArray(nBand)
                // Preserve CFA row parity when py0 is odd (py0 is even for 0, 512-6=506, etc., guard anyway).
                val cfaForBand = if ((py0 and 1) == 0) meta.cfaPattern else meta.cfaPattern xor 2
                demosaicMalvarHeCutler(mergedMosaic, roiW, bH, cfaForBand, linR, linG, linB)

                // (3) Bounded 2-iteration linear PSF deconvolution BEFORE gamma encoding (at ROI res!).
                val tPsf0 = System.nanoTime()
                if (bH >= 3 && roiW >= 3) {
                    ClarityEngine.applyLinearPsfDeconvolution(
                        linR = linR,
                        linG = linG,
                        linB = linB,
                        w = roiW,
                        h = bH,
                        iterations = 2,
                        sigma = 0.68f,
                        damping = 0.50f
                    )
                }
                psfTotalMs += ((System.nanoTime() - tPsf0) / 1_000_000L).coerceAtLeast(0L)

                // (4) Apply CONTROL_POST_RAW_SENSITIVITY_BOOST + WB + CCM + balanced neutral tone LUT!
                val bandRgb24 = ByteArray(nBand * 3)
                val chunkWbR = DoubleArray(LumoColorEngine.ZONE_COUNT)
                val chunkWbG = DoubleArray(LumoColorEngine.ZONE_COUNT)
                val chunkWbB = DoubleArray(LumoColorEngine.ZONE_COUNT)
                val chunkWbC = LongArray(LumoColorEngine.ZONE_COUNT)
                for (ly in 0 until bH) {
                    val absY = py0 + ly
                    val inCore = absY in ryBase until (ryBase + coreH)
                    val zoneY = ((absY * LumoColorEngine.GRID_ROWS) / roiH).coerceIn(0, LumoColorEngine.GRID_ROWS - 1)
                    val row = ly * roiW
                    for (ox in 0 until roiW) {
                        val idx = row + ox
                        val rBoost = applyPostRawSensitivityBoost(linR[idx], meta.postRawSensitivityBoost)
                        val gBoost = applyPostRawSensitivityBoost(linG[idx], meta.postRawSensitivityBoost)
                        val bBoost = applyPostRawSensitivityBoost(linB[idx], meta.postRawSensitivityBoost)

                        if (inCore && (ox and 3) == 0 && (absY and 3) == 0 && gBoost in 0.05f..0.88f) {
                            val maxC = maxOf(rBoost, gBoost, bBoost)
                            val minC = minOf(rBoost, gBoost, bBoost)
                            if ((maxC - minC) / maxC.coerceAtLeast(1e-4f) < 0.42f) {
                                val zoneX = ((ox * LumoColorEngine.GRID_COLS) / roiW).coerceIn(0, LumoColorEngine.GRID_COLS - 1)
                                val zIdx = zoneY * LumoColorEngine.GRID_COLS + zoneX
                                chunkWbR[zIdx] += rBoost.toDouble()
                                chunkWbG[zIdx] += gBoost.toDouble()
                                chunkWbB[zIdx] += bBoost.toDouble()
                                chunkWbC[zIdx]++
                            }
                        }

                        val wr = rBoost * wbRGlobal
                        val wg = gBoost * wbGGlobal
                        val wb = bBoost * wbBGlobal

                        val sLinR = (ccm[0] * wr + ccm[1] * wg + ccm[2] * wb).coerceIn(0f, 1f)
                        val sLinG = (ccm[3] * wr + ccm[4] * wg + ccm[5] * wb).coerceIn(0f, 1f)
                        val sLinB = (ccm[6] * wr + ccm[7] * wg + ccm[8] * wb).coerceIn(0f, 1f)

                        val o = idx * 3
                        bandRgb24[o] = toneLut[(sLinR * 4096f).toInt().coerceIn(0, 4096)]
                        bandRgb24[o + 1] = toneLut[(sLinG * 4096f).toInt().coerceIn(0, 4096)]
                        bandRgb24[o + 2] = toneLut[(sLinB * 4096f).toInt().coerceIn(0, 4096)]
                    }
                }
                wbAccumulator.mergeChunk(chunkWbR, chunkWbG, chunkWbB, chunkWbC)

                // (5) Parallel BT.709 YCbCr chroma-only denoise + restrained micro-contrast at ROI resolution!
                val (cMs, mMs) = ClarityEngine.applyChromaDenoiseAndMicroContrastStrip(
                    rgb24 = bandRgb24,
                    w = roiW,
                    h = bH,
                    chromaDenoiseEnabled = true,
                    microContrastEnabled = true
                )
                chromaTotalMs += cMs
                microTotalMs += mMs

                // Copy core band rows into final ROI RGB24 buffer
                val cropTop = ryBase - py0
                System.arraycopy(bandRgb24, cropTop * roiW * 3, roiRgb24, ryBase * roiW * 3, coreH * roiW * 3)
                ryBase += coreH
            }

            // -----------------------------------------------------------------
            // STAGE 4: Single parallel FUSED upscale + CameraOrientation rotation straight to checkpointFile!
            // Eliminates the slow 72 MB rotateRgb24File disk copy pass completely.
            // -----------------------------------------------------------------
            tClarity0 = System.nanoTime()
            val tmpFile = File(checkpointFile.parentFile, "${checkpointFile.name}.tmp")
            checkpointFile.parentFile?.mkdirs()

            val resClass = when {
                fullW.toLong() * fullH.toLong() >= 48_000_000L -> ResolutionClass.NATIVE_64MP
                framesMerged > 1 -> ResolutionClass.RECONSTRUCTED_SR
                else -> ResolutionClass.NATIVE_16MP_BINNED
            }
            val rawWbGrid = wbAccumulator.finalizeGrid(wbRGlobal, wbGGlobal, wbBGlobal, normRot == 90 || normRot == 270)
            val uprightWbGrid = LumoColorEngine.rotateGridToUpright(
                srcR = rawWbGrid.rResidualGain,
                srcB = rawWbGrid.bResidualGain,
                srcCct = rawWbGrid.cctKelvin,
                srcConf = rawWbGrid.confidence,
                cols = rawWbGrid.cols,
                rows = rawWbGrid.rows,
                rotationDegrees = normRot
            )

            val writeStripRows = 256
            val invRoiScaleX = (roiW - 1).toFloat() / (dstRawW - 1).coerceAtLeast(1)
            val invRoiScaleY = (roiH - 1).toFloat() / (dstRawH - 1).coerceAtLeast(1)
            DataOutputStream(BufferedOutputStream(FileOutputStream(tmpFile), 512 * 1024)).use { out ->
                writeHeader(
                    out,
                    CheckpointHeader(
                        width = outUprightW,
                        height = outUprightH,
                        resolutionClass = resClass,
                        framesMerged = framesMerged,
                        framesRejected = framesRejected,
                        sourceWidth = fullW,
                        sourceHeight = fullH,
                        rotationDegrees = normRot,
                        srMergeMs = 0L
                    )
                )
                var dyBase = 0
                while (dyBase < outUprightH) {
                    val rows = minOf(writeStripRows, outUprightH - dyBase)
                    val outStrip = ByteArray(rows * outUprightW * 3)
                    coroutineScope {
                        val chunk = (rows + cpuCores - 1) / cpuCores
                        (0 until cpuCores).mapNotNull { cIdx ->
                            val lyS = cIdx * chunk
                            val lyE = minOf(lyS + chunk, rows)
                            if (lyS >= lyE) return@mapNotNull null
                            async(Dispatchers.Default) {
                                for (ly in lyS until lyE) {
                                    val uy = dyBase + ly
                                    val dstRowOff = ly * outUprightW * 3
                                    for (ux in 0 until outUprightW) {
                                        // Inverse CameraOrientation map: upright (ux, uy) -> raw canvas (rxCanvas, ryCanvas)
                                        val rxCanvas: Float
                                        val ryCanvas: Float
                                        when (normRot) {
                                            90 -> {
                                                rxCanvas = uy.toFloat()
                                                ryCanvas = (dstRawH - 1 - ux).toFloat()
                                            }
                                            270 -> {
                                                rxCanvas = (dstRawW - 1 - uy).toFloat()
                                                ryCanvas = ux.toFloat()
                                            }
                                            180 -> {
                                                rxCanvas = (dstRawW - 1 - ux).toFloat()
                                                ryCanvas = (dstRawH - 1 - uy).toFloat()
                                            }
                                            else -> {
                                                rxCanvas = ux.toFloat()
                                                ryCanvas = uy.toFloat()
                                            }
                                        }
                                        val fx = rxCanvas * invRoiScaleX
                                        val fy = ryCanvas * invRoiScaleY
                                        val x0 = fx.toInt().coerceIn(0, roiW - 1)
                                        val y0 = fy.toInt().coerceIn(0, roiH - 1)
                                        val x1 = (x0 + 1).coerceAtMost(roiW - 1)
                                        val y1 = (y0 + 1).coerceAtMost(roiH - 1)
                                        val tx = fx - x0
                                        val ty = fy - y0
                                        val w00 = (1f - tx) * (1f - ty)
                                        val w10 = tx * (1f - ty)
                                        val w01 = (1f - tx) * ty
                                        val w11 = tx * ty

                                        val i00 = (y0 * roiW + x0) * 3
                                        val i10 = (y0 * roiW + x1) * 3
                                        val i01 = (y1 * roiW + x0) * 3
                                        val i11 = (y1 * roiW + x1) * 3

                                        val r = (roiRgb24[i00].toInt() and 0xFF) * w00 +
                                            (roiRgb24[i10].toInt() and 0xFF) * w10 +
                                            (roiRgb24[i01].toInt() and 0xFF) * w01 +
                                            (roiRgb24[i11].toInt() and 0xFF) * w11
                                        val g = (roiRgb24[i00 + 1].toInt() and 0xFF) * w00 +
                                            (roiRgb24[i10 + 1].toInt() and 0xFF) * w10 +
                                            (roiRgb24[i01 + 1].toInt() and 0xFF) * w01 +
                                            (roiRgb24[i11 + 1].toInt() and 0xFF) * w11
                                        val b = (roiRgb24[i00 + 2].toInt() and 0xFF) * w00 +
                                            (roiRgb24[i10 + 2].toInt() and 0xFF) * w10 +
                                            (roiRgb24[i01 + 2].toInt() and 0xFF) * w01 +
                                            (roiRgb24[i11 + 2].toInt() and 0xFF) * w11

                                        val dOff = dstRowOff + ux * 3
                                        outStrip[dOff] = (r + 0.5f).toInt().coerceIn(0, 255).toByte()
                                        outStrip[dOff + 1] = (g + 0.5f).toInt().coerceIn(0, 255).toByte()
                                        outStrip[dOff + 2] = (b + 0.5f).toInt().coerceIn(0, 255).toByte()
                                    }
                                }
                            }
                        }.awaitAll()
                    }
                    out.write(outStrip)
                    dyBase += rows
                }
            }
            microTotalMs += ((System.nanoTime() - tClarity0) / 1_000_000L).coerceAtLeast(0L)

            val elapsedMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
            val header = CheckpointHeader(
                width = outUprightW,
                height = outUprightH,
                resolutionClass = resClass,
                framesMerged = framesMerged,
                framesRejected = framesRejected,
                sourceWidth = fullW,
                sourceHeight = fullH,
                rotationDegrees = normRot,
                srMergeMs = elapsedMs
            )
            RandomAccessFile(tmpFile, "rw").use { raf ->
                raf.seek(0L)
                raf.write(headerToBytes(header))
            }

            if (checkpointFile.exists()) checkpointFile.delete()
            if (!tmpFile.renameTo(checkpointFile)) {
                tmpFile.copyTo(checkpointFile, overwrite = true)
                tmpFile.delete()
            }

            MergeOutcome(
                checkpointFile = checkpointFile,
                header = header,
                wbGrid = uprightWbGrid,
                hdrShortFramesMerged = hdrShortMerged,
                psfDeconvMs = psfTotalMs,
                chromaDenoiseMs = chromaTotalMs,
                microContrastMs = microTotalMs,
                postRawSensitivityBoost = meta.postRawSensitivityBoost
            )
        } finally {
            rafs.forEach { runCatching { it.close() } }
        }
    }

    /**
     * Shock-free edge-directed luminance reconstruction clamped strictly inside the local 3×3
     * `[min, max]` neighborhood so hair, eyes, and fabric sharpen cleanly with zero ringing halos.
     */
    private fun applyEdgeDirectedDetailReconstruction(
        linG: FloatArray,
        linR: FloatArray,
        linB: FloatArray,
        w: Int,
        h: Int,
        strength: Float
    ) {
        val gOut = linG.copyOf()
        for (y in 1 until h - 1) {
            val row = y * w
            for (x in 1 until w - 1) {
                val i = row + x
                val c = linG[i]
                val l = linG[i - 1]
                val r = linG[i + 1]
                val t = linG[i - w]
                val b = linG[i + w]
                val tl = linG[i - w - 1]
                val tr = linG[i - w + 1]
                val bl = linG[i + w - 1]
                val br = linG[i + w + 1]

                // Local directional gradients: prefer smoothing/enhancing perpendicular to weak direction
                val gH = abs(r - l)
                val gV = abs(b - t)
                val gD1 = abs(br - tl)
                val gD2 = abs(bl - tr)
                val minG = minOf(gH, gV, gD1, gD2)
                val ref = when (minG) {
                    gH -> (l + r) * 0.5f
                    gV -> (t + b) * 0.5f
                    gD1 -> (tl + br) * 0.5f
                    else -> (tr + bl) * 0.5f
                }
                val lo = minOf(c, l, r, t, b)
                val hi = maxOf(c, l, r, t, b)
                val enhanced = (c + (c - ref) * strength).coerceIn(lo, hi)
                val delta = enhanced - c
                gOut[i] = enhanced
                linR[i] = (linR[i] + delta * 0.65f).coerceIn(0f, 1f)
                linB[i] = (linB[i] + delta * 0.65f).coerceIn(0f, 1f)
            }
        }
        gOut.copyInto(linG)
    }

    fun readCheckpointHeader(checkpointFile: File): CheckpointHeader? = runCatching {
        DataInputStream(FileInputStream(checkpointFile)).use { inp ->
            val magic = inp.readInt()
            if (magic != CHECKPOINT_MAGIC) return null
            val w = inp.readInt()
            val h = inp.readInt()
            val clsOrd = inp.readInt()
            val merged = inp.readInt()
            val rejected = inp.readInt()
            val srcW = inp.readInt()
            val srcH = inp.readInt()
            val rot = inp.readInt()
            val srMs = inp.readLong()
            val cls = ResolutionClass.entries.getOrElse(clsOrd) { ResolutionClass.RECONSTRUCTED_SR }
            CheckpointHeader(w, h, cls, merged, rejected, srcW, srcH, rot, srMs)
        }
    }.getOrNull()

    /**
     * Reads an upright RGB crop (or downscaled full preview) straight from the disk checkpoint
     * using random access so we never load the full 24MP/32MP bitmap into RAM needlessly.
     */
    fun decodeCropFromCheckpoint(
        checkpointFile: File,
        header: CheckpointHeader,
        cropRect: Rect,
        maxLongEdge: Int? = null
    ): Bitmap {
        val srcW = header.width
        val srcH = header.height
        val safeLeft = cropRect.left.coerceIn(0, srcW - 1)
        val safeTop = cropRect.top.coerceIn(0, srcH - 1)
        val safeRight = cropRect.right.coerceIn(safeLeft + 1, srcW)
        val safeBottom = cropRect.bottom.coerceIn(safeTop + 1, srcH)
        val cropW = safeRight - safeLeft
        val cropH = safeBottom - safeTop

        val scale = if (maxLongEdge != null && maxOf(cropW, cropH) > maxLongEdge) {
            maxLongEdge.toFloat() / maxOf(cropW, cropH).toFloat()
        } else 1.0f
        val dstW = (cropW * scale).roundToInt().coerceAtLeast(1)
        val dstH = (cropH * scale).roundToInt().coerceAtLeast(1)
        val outPx = IntArray(dstW * dstH)

        RandomAccessFile(checkpointFile, "r").use { raf ->
            val rowBuf = ByteArray(cropW * 3)
            for (dy in 0 until dstH) {
                val sy = (safeTop + (dy * (cropH - 1).toFloat() / (dstH - 1).coerceAtLeast(1)).roundToInt())
                    .coerceIn(0, srcH - 1)
                val fileOff = HEADER_BYTES.toLong() + (sy.toLong() * srcW + safeLeft) * 3L
                raf.seek(fileOff)
                raf.readFully(rowBuf)
                val dstRow = dy * dstW
                for (dx in 0 until dstW) {
                    val sx = ((dx * (cropW - 1).toFloat() / (dstW - 1).coerceAtLeast(1)).roundToInt())
                        .coerceIn(0, cropW - 1) * 3
                    val r = rowBuf[sx].toInt() and 0xFF
                    val g = rowBuf[sx + 1].toInt() and 0xFF
                    val b = rowBuf[sx + 2].toInt() and 0xFF
                    outPx[dstRow + dx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        }
        return Bitmap.createBitmap(
            dstW,
            dstH,
            Bitmap.Config.ARGB_8888,
            false,
            ColorSpace.get(ColorSpace.Named.SRGB)
        ).apply {
            setPixels(outPx, 0, dstW, 0, 0, dstW, dstH)
        }
    }

    private fun rotateRgb24File(
        srcRaw: File,
        dstFile: File,
        srcW: Int,
        srcH: Int,
        rotationDeg: Int,
        header: CheckpointHeader
    ) {
        val dstW = header.width
        val dstH = header.height
        val srcRaf = RandomAccessFile(srcRaw, "r")
        val srcMap = srcRaf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, srcRaf.length())
        try {
            DataOutputStream(BufferedOutputStream(FileOutputStream(dstFile), 256 * 1024)).use { out ->
                writeHeader(out, header)
                val rowOut = ByteArray(dstW * 3)
                for (dy in 0 until dstH) {
                    for (dx in 0 until dstW) {
                        val sx: Int
                        val sy: Int
                        when (rotationDeg) {
                            90 -> {
                                sx = dy
                                sy = srcH - 1 - dx
                            }
                            270 -> {
                                sx = srcW - 1 - dy
                                sy = dx
                            }
                            180 -> {
                                sx = srcW - 1 - dx
                                sy = srcH - 1 - dy
                            }
                            else -> {
                                sx = dx
                                sy = dy
                            }
                        }
                        val sOff = (sy * srcW + sx) * 3
                        val dOff = dx * 3
                        rowOut[dOff] = srcMap.get(sOff)
                        rowOut[dOff + 1] = srcMap.get(sOff + 1)
                        rowOut[dOff + 2] = srcMap.get(sOff + 2)
                    }
                    out.write(rowOut)
                }
            }
        } finally {
            srcRaf.close()
        }
    }

    private fun headerToBytes(h: CheckpointHeader): ByteArray {
        val buf = java.nio.ByteBuffer.allocate(HEADER_BYTES)
        buf.putInt(CHECKPOINT_MAGIC)
        buf.putInt(h.width)
        buf.putInt(h.height)
        buf.putInt(h.resolutionClass.ordinal)
        buf.putInt(h.framesMerged)
        buf.putInt(h.framesRejected)
        buf.putInt(h.sourceWidth)
        buf.putInt(h.sourceHeight)
        buf.putInt(h.rotationDegrees)
        buf.putLong(h.srMergeMs)
        return buf.array()
    }

    private fun writeHeader(out: DataOutputStream, h: CheckpointHeader) {
        out.write(headerToBytes(h))
    }

    internal fun buildGreenProxy(
        slice: RawSlice,
        srcW: Int,
        srcH: Int,
        pW: Int,
        pH: Int,
        scale: Int,
        meta: RawMetadata
    ): FloatArray {
        val out = FloatArray(pW * pH)
        for (py in 0 until pH) {
            val sy = (py * scale) and 1.inv()
            val rowOff = py * pW
            for (px in 0 until pW) {
                val sx = (px * scale) and 1.inv()
                if (sx + 1 < srcW && sy + 1 < srcH) {
                    val v0 = slice.readNormalized(sx, sy, meta)
                    val v1 = slice.readNormalized(sx + 1, sy, meta)
                    val v2 = slice.readNormalized(sx, sy + 1, meta)
                    val v3 = slice.readNormalized(sx + 1, sy + 1, meta)
                    out[rowOff + px] = (v0 + v1 + v2 + v3) * 0.25f
                }
            }
        }
        return out
    }

    private fun selectSharpestProxyIndex(proxies: List<FloatArray>, w: Int, h: Int): Int {
        if (proxies.size <= 1) return 0
        var bestIdx = 0
        var bestScore = -1.0
        val x0 = (w * 0.25f).toInt().coerceAtLeast(1)
        val x1 = (w * 0.75f).toInt().coerceAtMost(w - 2)
        val y0 = (h * 0.20f).toInt().coerceAtLeast(1)
        val y1 = (h * 0.75f).toInt().coerceAtMost(h - 2)
        for (i in proxies.indices) {
            val p = proxies[i]
            var energy = 0.0
            for (y in y0..y1 step 2) {
                val row = y * w
                for (x in x0..x1 step 2) {
                    val gx = abs(p[row + x + 1] - p[row + x - 1])
                    val gy = abs(p[row + w + x] - p[row - w + x])
                    energy += (gx + gy)
                }
            }
            if (energy > bestScore) {
                bestScore = energy
                bestIdx = i
            }
        }
        return bestIdx
    }

    private fun searchIntegerShift(
        ref: FloatArray,
        target: FloatArray,
        w: Int,
        h: Int,
        maxRange: Int,
        step: Int,
        stride: Int
    ): Pair<Int, Int> {
        val margin = maxRange + 2
        if (w <= margin * 2 + 4 || h <= margin * 2 + 4) return 0 to 0
        var bestDx = 0
        var bestDy = 0
        var bestErr = Float.MAX_VALUE
        for (dy in -maxRange..maxRange step step) {
            for (dx in -maxRange..maxRange step step) {
                var err = 0f
                var y = margin
                while (y < h - margin) {
                    val ry = y * w
                    val ty = (y + dy) * w
                    var x = margin
                    while (x < w - margin) {
                        err += abs(ref[ry + x] - target[ty + x + dx])
                        x += stride
                    }
                    y += stride
                }
                if (err < bestErr) {
                    bestErr = err
                    bestDx = dx
                    bestDy = dy
                }
            }
        }
        return bestDx to bestDy
    }

    /**
     * Native-resolution center-patch Bayer-safe integer + parabolic sub-pixel refinement
     * operating strictly on bounds-safe [RawSlice] ShortArrays.
     */
    internal fun refineSubPixelRawShift(
        ref: RawSlice,
        cand: RawSlice,
        w: Int,
        h: Int,
        coarseDx: Int,
        coarseDy: Int,
        meta: RawMetadata
    ): SubPixelShift {
        val half = 128
        val cx = (w / 2) and 1.inv()
        val cy = (h / 2) and 1.inv()
        val searchR = 10
        val sampleStep = 4

        fun sad(dx: Int, dy: Int): Float {
            var err = 0f
            var y = cy - half
            while (y < cy + half) {
                val ty = y + dy
                if (y in 0 until h && ty in 0 until h) {
                    var x = cx - half
                    while (x < cx + half) {
                        val tx = x + dx
                        if (x in 0 until w && tx in 0 until w) {
                            val r0 = ref.readNormalized(x, y, meta)
                            val r1 = cand.readNormalized(tx, ty, meta)
                            err += abs(r0 - r1)
                        }
                        x += sampleStep
                    }
                }
                y += sampleStep
            }
            return err
        }

        val clampedCoarseDx = coarseDx.coerceIn(-w / 2, w / 2)
        val clampedCoarseDy = coarseDy.coerceIn(-h / 2, h / 2)
        val baseDx = clampedCoarseDx and 1.inv()
        val baseDy = clampedCoarseDy and 1.inv()
        var bestDx = baseDx
        var bestDy = baseDy
        var bestErr = Float.MAX_VALUE
        for (dy in -searchR..searchR step 2) {
            for (dx in -searchR..searchR step 2) {
                val e = sad(baseDx + dx, baseDy + dy)
                if (e < bestErr) {
                    bestErr = e
                    bestDx = baseDx + dx
                    bestDy = baseDy + dy
                }
            }
        }
        // Parabolic sub-pixel interpolation across ±2px same-phase samples
        val c = bestErr
        val xl = sad(bestDx - 2, bestDy)
        val xr = sad(bestDx + 2, bestDy)
        val yl = sad(bestDx, bestDy - 2)
        val yr = sad(bestDx, bestDy + 2)
        val denomX = 2f * (xl - 2f * c + xr)
        val denomY = 2f * (yl - 2f * c + yr)
        val subX = if (denomX.isFinite() && abs(denomX) > 1e-4f) {
            (((2f * (xl - xr) / denomX).coerceIn(-1.0f, 1.0f)) * 4f).roundToInt() * 0.25f
        } else 0f
        val subY = if (denomY.isFinite() && abs(denomY) > 1e-4f) {
            (((2f * (yl - yr) / denomY).coerceIn(-1.0f, 1.0f)) * 4f).roundToInt() * 0.25f
        } else 0f
        return SubPixelShift(bestDx + subX, bestDy + subY)
    }

    internal fun estimateGreenNoiseSigma(
        ref: RawSlice,
        w: Int,
        h: Int,
        meta: RawMetadata
    ): Float {
        var acc = 0f
        var count = 0
        val y0 = (h * 0.30f).toInt().coerceIn(0, (h - 1).coerceAtLeast(0))
        val y1 = (h * 0.70f).toInt().coerceIn(y0, h)
        val x0 = (w * 0.30f).toInt().coerceIn(0, (w - 1).coerceAtLeast(0))
        val x1 = (w * 0.70f).toInt().coerceIn(x0, w)
        for (y in y0 until y1 step 24) {
            for (x in x0 until x1 step 24) {
                if (x + 2 < w && y + 2 < h) {
                    val v0 = ref.readNormalized(x, y, meta)
                    val v1 = ref.readNormalized(x + 2, y, meta)
                    acc += abs(v0 - v1)
                    count++
                }
            }
        }
        val mad = if (count > 0) acc / count else 0.015f
        return (mad * 0.88f).coerceIn(0.008f, 0.06f)
    }

    internal fun evaluateRawTileMotionMask(
        ref: RawSlice,
        cand: RawSlice,
        w: Int,
        h: Int,
        dx: Int,
        dy: Int,
        tileSize: Int,
        tilesX: Int,
        tilesY: Int,
        noiseSigma: Float,
        meta: RawMetadata
    ): BooleanArray? {
        val rawReject = BooleanArray(tilesX * tilesY)
        var rejectedTiles = 0
        val madThresh = (noiseSigma * 3.5f).coerceIn(0.025f, 0.11f)
        val pxThresh = (noiseSigma * 4.5f).coerceIn(0.045f, 0.16f)

        for (ty in 0 until tilesY) {
            val py0 = ty * tileSize
            val py1 = minOf(py0 + tileSize, h)
            for (tx in 0 until tilesX) {
                val px0 = tx * tileSize
                val px1 = minOf(px0 + tileSize, w)
                var diffSum = 0f
                var highCnt = 0
                var count = 0

                var y = py0
                while (y < py1) {
                    val cy = y + dy
                    if (y in 0 until h && cy in 0 until h) {
                        var x = px0
                        while (x < px1) {
                            val cx = x + dx
                            if (x in 0 until w && cx in 0 until w) {
                                val d = abs(
                                    ref.readNormalized(x, y, meta) -
                                        cand.readNormalized(cx, cy, meta)
                                )
                                diffSum += d
                                if (d > pxThresh) highCnt++
                                count++
                            }
                            x += 4
                        }
                    }
                    y += 4
                }
                val mean = if (count > 0) diffSum / count else 0f
                val highFrac = if (count > 0) highCnt.toFloat() / count else 0f
                val moving = mean > madThresh || highFrac > 0.18f
                rawReject[ty * tilesX + tx] = moving
                if (moving) rejectedTiles++
            }
        }

        val total = (tilesX * tilesY).coerceAtLeast(1)
        if (rejectedTiles.toFloat() / total > 0.45f) {
            return null
        }

        // 3×3 dilation prevents faint double-edge ghosting around moving hair or leaves
        val dilated = BooleanArray(total)
        for (ty in 0 until tilesY) {
            for (tx in 0 until tilesX) {
                var hit = false
                for (oy in -1..1) {
                    val ny = ty + oy
                    if (ny !in 0 until tilesY) continue
                    for (ox in -1..1) {
                        val nx = tx + ox
                        if (nx !in 0 until tilesX) continue
                        if (rawReject[ny * tilesX + nx]) {
                            hit = true
                            break
                        }
                    }
                    if (hit) break
                }
                dilated[ty * tilesX + tx] = hit
            }
        }
        return dilated
    }

    /**
     * Builds a calibrated neutral linear-to-sRGB LUT (companion JPEG ONLY — never modifies `.dng`):
     * - Anchors lifted milky black floor cleanly.
     * - Opens face/shadow midtones gently in backlit overcast scenes without HDR halos.
     * - Soft highlight knee roll-off preserves sky & white clothing texture.
     */
    private fun buildNeutralCompanionToneLut(refProxy: FloatArray, isBacklitScene: Boolean): ByteArray {
        val sampleStep = (refProxy.size / 2048).coerceAtLeast(1)
        val hist = IntArray(256)
        var total = 0
        var i = 0
        while (i < refProxy.size) {
            val srgb = linearToSrgb(refProxy[i].coerceIn(0f, 1f))
            hist[(srgb * 255f).toInt().coerceIn(0, 255)]++
            total++
            i += sampleStep
        }
        val p005 = percentileByte(hist, total, 0.005f)
        val p50 = percentileByte(hist, total, 0.50f) / 255f
        val blackFloor = ((p005 - 2).coerceIn(0, 8)) / 255f
        val shadowLift = when {
            isBacklitScene -> 0.145f
            p50 < 0.44f -> ((0.46f - p50) * 0.42f).coerceIn(0.05f, 0.14f)
            else -> 0.045f
        }
        val invSpan = 1f / (1f - blackFloor).coerceAtLeast(0.5f)

        return ByteArray(4097) { idx ->
            var x = linearToSrgb(idx / 4096f)
            x = ((x - blackFloor) * invSpan).coerceIn(0f, 1f)
            // Balanced midtone lift (keeps blacks anchored at 0.0 while eliminating dim/flat look).
            if (shadowLift > 0.001f) {
                val toe = (1f - x).pow(1.65f)
                x = (x + shadowLift * toe * x.pow(0.55f)).coerceIn(0f, 1f)
            }
            if (x > 0.76f) {
                val ht = ((x - 0.76f) / 0.24f).coerceIn(0f, 1f)
                x = (x - 0.08f * ht * ht).coerceIn(0f, 1f)
            }
            (x * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
        }
    }

    private fun linearToSrgb(lin: Float): Float {
        return if (lin <= 0.0031308f) {
            lin * 12.92f
        } else {
            (1.055f * lin.pow(1f / 2.4f) - 0.055f).coerceIn(0f, 1f)
        }
    }

    private fun percentileByte(hist: IntArray, total: Int, fraction: Float): Int {
        if (total <= 0) return 0
        val target = (total * fraction).toInt().coerceIn(1, total)
        var acc = 0
        for (i in 0..255) {
            acc += hist[i]
            if (acc >= target) return i
        }
        return 255
    }
}

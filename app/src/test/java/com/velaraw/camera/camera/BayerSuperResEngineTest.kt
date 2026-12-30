package com.velaraw.camera.camera

import android.hardware.camera2.CameraCharacteristics
import com.velaraw.camera.data.OutputResolution
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class BayerSuperResEngineTest {

    @Test
    fun channelForPixel_matchesAllFourBayerPatterns() {
        // RGGB
        val rggb = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(0, 0, rggb))
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(1, 0, rggb))
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(0, 1, rggb))
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(1, 1, rggb))

        // GRBG
        val grbg = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(0, 0, grbg))
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(1, 0, grbg))
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(0, 1, grbg))
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(1, 1, grbg))

        // GBRG
        val gbrg = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(0, 0, gbrg))
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(1, 0, gbrg))
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(0, 1, gbrg))
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(1, 1, gbrg))

        // BGGR
        val bggr = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR
        assertEquals(BayerSuperResEngine.CH_B, BayerSuperResEngine.channelForPixel(0, 0, bggr))
        assertEquals(BayerSuperResEngine.CH_GB, BayerSuperResEngine.channelForPixel(1, 0, bggr))
        assertEquals(BayerSuperResEngine.CH_GR, BayerSuperResEngine.channelForPixel(0, 1, bggr))
        assertEquals(BayerSuperResEngine.CH_R, BayerSuperResEngine.channelForPixel(1, 1, bggr))
    }

    @Test
    fun computeTargetCanvasSize_honorsOrientationAndNative64MpPassThrough() {
        assertEquals(4624 to 3468, BayerSuperResEngine.computeTargetCanvasSize(4624, 3468, OutputResolution.NATIVE_16MP))
        assertEquals(5656 to 4242, BayerSuperResEngine.computeTargetCanvasSize(4624, 3468, OutputResolution.SUPER_RES_24MP))
        assertEquals(6528 to 4896, BayerSuperResEngine.computeTargetCanvasSize(4624, 3468, OutputResolution.ULTRA_SR_32MP))
        // Portrait raw dimensions keep portrait canvas order and even alignment
        assertEquals(4242 to 5656, BayerSuperResEngine.computeTargetCanvasSize(3468, 4624, OutputResolution.SUPER_RES_24MP))
        // Native 64MP sensor is passed through untouched
        assertEquals(9248 to 6936, BayerSuperResEngine.computeTargetCanvasSize(9248, 6936, OutputResolution.SUPER_RES_24MP))
    }

    @Test
    fun huberAndWienerWeights_suppressOutliersMonotonically() {
        assertEquals(1.0f, BayerSuperResEngine.huberWeight(0.01f, 0.05f), 1e-5f)
        val mid = BayerSuperResEngine.huberWeight(0.10f, 0.05f)
        val large = BayerSuperResEngine.huberWeight(0.50f, 0.05f)
        assertEquals(0.50f, mid, 1e-5f)
        assertEquals(0.10f, large, 1e-5f)
        assertTrue(BayerSuperResEngine.huberWeight(100f, 0.05f) >= 0.05f)

        assertEquals(1.0f, BayerSuperResEngine.wienerWeight(0f, 0.01f), 1e-5f)
        val wSmall = BayerSuperResEngine.wienerWeight(0.005f, 0.01f)
        val wLarge = BayerSuperResEngine.wienerWeight(0.5f, 0.01f)
        assertTrue(wSmall > wLarge)
        assertTrue(wLarge >= 0.08f)
    }

    @Test
    fun raw16MpPlane_4624x3468_packedAndPaddedStrides_andEdgeShifts_neverOverflowOrThrow() {
        val w = 4624
        val h = 3468
        val packedStride = w * 2
        val packedSize = w * h * 2
        assertEquals(32_072_064, packedSize)

        // Verify 64-bit byte offset avoids Int overflow at large strides/rows.
        assertEquals(32_072_062L, BayerSuperResEngine.computeRawByteOffset(w - 1, h - 1, packedStride, 2))
        assertTrue(BayerSuperResEngine.computeRawByteOffset(0, 1_000_000, 9_248, 2) > Int.MAX_VALUE.toLong())

        // Verify non-finite and oversized shifts are rejected safely.
        assertNull(BayerSuperResEngine.sanitizeShift(Float.NaN, 0f))
        assertNull(BayerSuperResEngine.sanitizeShift(0f, Float.POSITIVE_INFINITY))
        assertNull(BayerSuperResEngine.sanitizeShift(60f, 0f, maxAbsShift = 48f))
        assertNotNull(BayerSuperResEngine.sanitizeShift(-12.5f, 8.25f, maxAbsShift = 48f))

        // 1. Packed 4624x3468 (32,072,064-byte) RAW_SENSOR plane
        val packedBuf = ByteBuffer.allocateDirect(packedSize).order(ByteOrder.LITTLE_ENDIAN)
        fun putSample(buf: ByteBuffer, stride: Int, x: Int, y: Int, value: Int) {
            buf.putShort((y.toLong() * stride + x.toLong() * 2L).toInt(), value.toShort())
        }
        putSample(packedBuf, packedStride, 0, 0, 123)
        putSample(packedBuf, packedStride, 2312, 1040, 456)
        putSample(packedBuf, packedStride, 2312, 1734, 789)
        putSample(packedBuf, packedStride, w - 1, h - 1, 1001)

        val meta = BayerSuperResEngine.RawMetadata(
            width = w,
            height = h,
            rowStrideBytes = packedStride,
            cfaPattern = CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB,
            blackLevel = floatArrayOf(64f, 64f, 64f, 64f),
            whiteLevel = 1023f,
            wbGains = floatArrayOf(1.8f, 1.0f, 1.0f, 1.5f),
            ccm = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f),
            pixelStrideBytes = 2
        )

        val packedShorts = BayerSuperResEngine.copyRawPlaneToShortArray(
            buffer = packedBuf,
            width = w,
            height = h,
            rowStrideBytes = packedStride,
            pixelStrideBytes = 2
        )
        assertEquals(w * h, packedShorts.size)
        assertEquals(123, packedShorts[0].toInt() and 0xFFFF)
        assertEquals(456, packedShorts[1040 * w + 2312].toInt() and 0xFFFF)
        assertEquals(789, packedShorts[1734 * w + 2312].toInt() and 0xFFFF)
        assertEquals(1001, packedShorts[(h - 1) * w + (w - 1)].toInt() and 0xFFFF)

        val slice = BayerSuperResEngine.RawSlice(packedShorts, w, startRow = 0, rowCount = h)
        // Exercise the exact rows & routines that crashed with Int overflow (-1917024880)
        val proxy = BayerSuperResEngine.buildGreenProxy(slice, w, h, w / 8, h / 8, 8, meta)
        assertEquals((w / 8) * (h / 8), proxy.size)
        val sigma = BayerSuperResEngine.estimateGreenNoiseSigma(slice, w, h, meta)
        assertTrue(sigma.isFinite() && sigma > 0f)

        val shift = BayerSuperResEngine.refineSubPixelRawShift(slice, slice, w, h, -3000, 3000, meta)
        assertTrue(shift.dx.isFinite() && shift.dy.isFinite())

        val tileSize = 32
        val tilesX = (w + tileSize - 1) / tileSize
        val tilesY = (h + tileSize - 1) / tileSize
        val maskEdge = BayerSuperResEngine.evaluateRawTileMotionMask(
            ref = slice,
            cand = slice,
            w = w,
            h = h,
            dx = -64,
            dy = 64,
            tileSize = tileSize,
            tilesX = tilesX,
            tilesY = tilesY,
            noiseSigma = sigma,
            meta = meta
        )
        val maskExtreme = BayerSuperResEngine.evaluateRawTileMotionMask(
            ref = slice,
            cand = slice,
            w = w,
            h = h,
            dx = w,
            dy = -h,
            tileSize = tileSize,
            tilesX = tilesX,
            tilesY = tilesY,
            noiseSigma = sigma,
            meta = meta
        )
        assertNotNull(maskEdge)
        assertNotNull(maskExtreme)

        // Out-of-bounds reads clamp safely
        assertTrue(slice.readNormalized(-100, -50, meta).isFinite())
        assertTrue(slice.readNormalized(w + 500, h + 500, meta).isFinite())

        // 2. Padded rowStride (64 bytes extra per row)
        val paddedStride = packedStride + 64
        val paddedBuf = ByteBuffer.allocateDirect(paddedStride * h).order(ByteOrder.LITTLE_ENDIAN)
        putSample(paddedBuf, paddedStride, 0, 0, 211)
        putSample(paddedBuf, paddedStride, w - 1, 0, 311)
        putSample(paddedBuf, paddedStride, 0, 1734, 411)
        putSample(paddedBuf, paddedStride, w - 1, h - 1, 911)

        val paddedSlice = BayerSuperResEngine.copyRawPlaneToShortArray(
            buffer = paddedBuf,
            width = w,
            height = h,
            rowStrideBytes = paddedStride,
            pixelStrideBytes = 2,
            startRow = 1734,
            rowCount = h - 1734
        )
        assertEquals(411, paddedSlice[0].toInt() and 0xFFFF)
        assertEquals(911, paddedSlice[(h - 1734 - 1) * w + (w - 1)].toInt() and 0xFFFF)
    }

    @Test
    fun portraitRoiFirst_preservesCfaAlignment_andProducesFullTargetResolution() {
        val srcW = 4624
        val srcH = 3468

        // 1x stays full frame
        val roi1x = BayerSuperResEngine.computeBayerAlignedRoi(srcW, srcH, 1.0f)
        assertEquals(BayerSuperResEngine.BayerRoi(0, 0, srcW, srcH), roi1x)

        // 2x and 3x ROIs have strictly even x0, y0, width, height to preserve 2×2 CFA phase
        val roi2x = BayerSuperResEngine.computeBayerAlignedRoi(srcW, srcH, 2.0f)
        assertEquals(0, roi2x.x0 and 1)
        assertEquals(0, roi2x.y0 and 1)
        assertEquals(0, roi2x.width and 1)
        assertEquals(0, roi2x.height and 1)
        assertEquals(2312, roi2x.width)
        assertEquals(1734, roi2x.height)

        val roi3x = BayerSuperResEngine.computeBayerAlignedRoi(srcW, srcH, 3.0f)
        assertEquals(0, roi3x.x0 and 1)
        assertEquals(0, roi3x.y0 and 1)
        assertEquals(0, roi3x.width and 1)
        assertEquals(0, roi3x.height and 1)
        assertEquals(1540, roi3x.width)
        assertEquals(1156, roi3x.height)

        // Verify expected upright portrait output sizes (NEVER cropped down to 1414 x 1885!)
        assertEquals(3468 to 4624, BayerSuperResEngine.computeExpectedOutputSize(srcW, srcH, OutputResolution.NATIVE_16MP, 90))
        assertEquals(4242 to 5656, BayerSuperResEngine.computeExpectedOutputSize(srcW, srcH, OutputResolution.SUPER_RES_24MP, 90))
        assertEquals(4896 to 6528, BayerSuperResEngine.computeExpectedOutputSize(srcW, srcH, OutputResolution.ULTRA_SR_32MP, 90))

        // Verify Lanczos-2 positive kernel stays non-negative (zero ringing lobes)
        assertEquals(1.0f, BayerSuperResEngine.lanczos2PositiveWeight(0f), 1e-5f)
        assertEquals(0.0f, BayerSuperResEngine.lanczos2PositiveWeight(2.0f), 1e-5f)
        for (step in 0..25) {
            val d = step * 0.1f
            assertTrue(BayerSuperResEngine.lanczos2PositiveWeight(d) >= 0f)
        }

        // Verify copyRawRegionToShortArray reads exact 3x ROI pixels from a padded 4624x3468 plane
        val paddedStride = srcW * 2 + 32
        val buf = ByteBuffer.allocateDirect(paddedStride * srcH).order(ByteOrder.LITTLE_ENDIAN)
        buf.putShort((roi3x.y0.toLong() * paddedStride + roi3x.x0.toLong() * 2L).toInt(), 555.toShort())
        val endX = roi3x.x0 + roi3x.width - 1
        val endY = roi3x.y0 + roi3x.height - 1
        buf.putShort((endY.toLong() * paddedStride + endX.toLong() * 2L).toInt(), 777.toShort())

        val roiPixels = BayerSuperResEngine.copyRawRegionToShortArray(
            buffer = buf,
            fullWidth = srcW,
            fullHeight = srcH,
            rowStrideBytes = paddedStride,
            pixelStrideBytes = 2,
            startX = roi3x.x0,
            startY = roi3x.y0,
            regionWidth = roi3x.width,
            regionHeight = roi3x.height
        )
        assertEquals(roi3x.width * roi3x.height, roiPixels.size)
        assertEquals(555, roiPixels[0].toInt() and 0xFFFF)
        assertEquals(777, roiPixels[roiPixels.size - 1].toInt() and 0xFFFF)
    }
}

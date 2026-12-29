package com.velaraw.camera.portrait

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.ColorSpace
import android.graphics.Matrix
import android.graphics.Rect
import androidx.exifinterface.media.ExifInterface
import com.velaraw.camera.camera.NeutralToneProcessor
import com.velaraw.camera.data.FocalPreset
import com.velaraw.camera.data.ResolutionClass
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Memory-safe, honesty-first 3x Portrait reconstruction engine.
 *
 * - Native 64MP HAL path: Reads exact 4:3 / 3x ROI via BitmapRegionDecoder -> [ResolutionClass.NATIVE_64MP].
 * - 16MP HAL path (e.g. OnePlus CPH2381): Registers a 4-frame burst with coarse-to-fine native-patch
 *   sub-pixel alignment + 32×32 dilated tile motion rejection, merges onto a 2x SR grid (honest
 *   ~7.1MP `2312×3082` instead of blindly stretching 1.78MP to 256MB 64MP), and verifies Laplacian
 *   sharpness against the sharpest single Catmull-Rom frame before accepting SR.
 * - Handles all 4 gravity-locked orientations cleanly without double rotation or unintended mirroring.
 */
object PortraitSuperResEngine {

    const val TARGET_LONG_EDGE_64MP = 9248
    const val TARGET_SHORT_EDGE_64MP = 6936

    data class SubPixelShift(val dx: Float, val dy: Float)

    data class PortraitGeometry(
        val rawWidth: Int,
        val rawHeight: Int,
        val exifOrientation: Int,
        val rotationDegrees: Int,
        val isPortrait: Boolean,
        val targetWidth: Int,
        val targetHeight: Int,
        val roiLeft: Float,
        val roiTop: Float,
        val roiWidth: Float,
        val roiHeight: Float
    )

    data class SuperResResult(
        val srRoiBitmap: Bitmap,
        val geometry: PortraitGeometry,
        val framesMerged: Int,
        val usedNative64Mp: Boolean,
        val resolutionClass: ResolutionClass,
        val sourceResolutionLabel: String,
        val srMergeMs: Long,
        val fallbackReason: String? = null
    )

    /**
     * Reads true pixel dimensions & EXIF orientation strictly for the Portrait JPEG pipeline,
     * synchronized with the capture-time locked gravity rotation without double-rotating.
     */
    fun inspectGeometry(
        jpegBytes: ByteArray,
        expectedCaptureRotationDegrees: Int,
        focalPreset: FocalPreset,
        alreadyAppliedZoom: Float
    ): PortraitGeometry {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size, bounds)
        val rawW = bounds.outWidth.coerceAtLeast(1)
        val rawH = bounds.outHeight.coerceAtLeast(1)

        val exifOrientation = runCatching {
            ExifInterface(ByteArrayInputStream(jpegBytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_UNDEFINED
            )
        }.getOrDefault(ExifInterface.ORIENTATION_UNDEFINED)

        val normExpected = ((expectedCaptureRotationDegrees % 360) + 360) % 360
        val rotationDegrees = when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90, ExifInterface.ORIENTATION_TRANSPOSE -> 90
            ExifInterface.ORIENTATION_ROTATE_180 -> 180
            ExifInterface.ORIENTATION_ROTATE_270, ExifInterface.ORIENTATION_TRANSVERSE -> 270
            ExifInterface.ORIENTATION_UNDEFINED -> {
                // Only rotate if HAL left raw landscape pixels without EXIF tag for a 90/270 capture.
                if (rawW > rawH && (normExpected == 90 || normExpected == 270)) normExpected else 0
            }
            else -> 0 // ORIENTATION_NORMAL: HAL already rotated pixels physically.
        }

        val orientedW = if (rotationDegrees == 90 || rotationDegrees == 270) rawH else rawW
        val orientedH = if (rotationDegrees == 90 || rotationDegrees == 270) rawW else rawH
        val isPortrait = orientedH >= orientedW

        // First enforce strict 4:3 / 3:4 aspect ratio inside raw sensor frame so sides are never distorted.
        val rawLong = maxOf(rawW, rawH).toFloat()
        val rawShort = minOf(rawW, rawH).toFloat()
        val rawIsLandscape = rawW >= rawH
        val desiredRatio = 4f / 3f

        val baseW: Float
        val baseH: Float
        if (rawLong / rawShort > desiredRatio + 0.01f) {
            baseH = rawShort
            baseW = rawShort * desiredRatio
        } else if (rawLong / rawShort < desiredRatio - 0.01f) {
            baseW = rawLong
            baseH = rawLong / desiredRatio
        } else {
            baseW = rawLong
            baseH = rawShort
        }

        val fourThreeW = if (rawIsLandscape) baseW else baseH
        val fourThreeH = if (rawIsLandscape) baseH else baseW

        // Apply exact focal crop factor (e.g. 3x center crop from uncropped 1x sensor burst).
        val cropFactor = (focalPreset.multiplier / alreadyAppliedZoom.coerceAtLeast(1f)).coerceAtLeast(1f)
        val roiW = (fourThreeW / cropFactor).coerceIn(64f, rawW.toFloat())
        val roiH = (fourThreeH / cropFactor).coerceIn(64f, rawH.toFloat())
        val roiLeft = ((rawW - roiW) * 0.5f).coerceAtLeast(0f)
        val roiTop = ((rawH - roiH) * 0.5f).coerceAtLeast(0f)

        val isNative64 = rawW.toLong() * rawH.toLong() >= 48_000_000L
        val rawRoiOrientedW = if (rotationDegrees == 90 || rotationDegrees == 270) roiH else roiW
        val rawRoiOrientedH = if (rotationDegrees == 90 || rotationDegrees == 270) roiW else roiH
        val scale = if (isNative64) 1.0f else 2.0f
        var targetW = (rawRoiOrientedW * scale).roundToInt().coerceIn(256, 3082)
        var targetH = (rawRoiOrientedH * scale).roundToInt().coerceIn(256, 3082)
        if (isPortrait) {
            targetW = ((targetH * 3f) / 4f).roundToInt().coerceAtLeast(192)
        } else {
            targetH = ((targetW * 3f) / 4f).roundToInt().coerceAtLeast(192)
        }

        return PortraitGeometry(
            rawWidth = rawW,
            rawHeight = rawH,
            exifOrientation = exifOrientation,
            rotationDegrees = rotationDegrees,
            isPortrait = isPortrait,
            targetWidth = targetW,
            targetHeight = targetH,
            roiLeft = roiLeft,
            roiTop = roiTop,
            roiWidth = roiW,
            roiHeight = roiH
        )
    }

    /**
     * Rapidly extracts an upright ~960px preview ROI directly from frame 0 for 2–4s progressive
     * gallery delivery without touching the full burst or waiting on SR registration.
     */
    suspend fun extractFastPreviewBitmap(
        jpegBytes: ByteArray,
        expectedCaptureRotationDegrees: Int,
        focalPreset: FocalPreset,
        alreadyAppliedZoom: Float,
        maxLongEdge: Int = 960
    ): Pair<Bitmap, PortraitGeometry>? = withContext(Dispatchers.Default) {
        val geom = inspectGeometry(jpegBytes, expectedCaptureRotationDegrees, focalPreset, alreadyAppliedZoom)
        val cropRect = Rect(
            floor(geom.roiLeft).toInt().coerceIn(0, geom.rawWidth - 1),
            floor(geom.roiTop).toInt().coerceIn(0, geom.rawHeight - 1),
            (floor(geom.roiLeft + geom.roiWidth).toInt() + 1).coerceIn(1, geom.rawWidth),
            (floor(geom.roiTop + geom.roiHeight).toInt() + 1).coerceIn(1, geom.rawHeight)
        )
        val sample = computePatchSampleSize(cropRect.width(), cropRect.height(), maxLongEdge)
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)
            inSampleSize = sample
        }
        val decoder = runCatching { BitmapRegionDecoder.newInstance(jpegBytes, 0, jpegBytes.size) }.getOrNull()
        val decoded = if (decoder != null) {
            try {
                decoder.decodeRegion(cropRect, opts)
            } catch (_: Throwable) {
                null
            } finally {
                decoder.recycle()
            }
        } else {
            null
        } ?: return@withContext null

        val upright = applyExifOrientationTransform(decoded, geom.exifOrientation, geom.rotationDegrees)
        val longEdge = maxOf(upright.width, upright.height)
        val finalPreview = if (longEdge > maxLongEdge) {
            val scale = maxLongEdge.toFloat() / longEdge.toFloat()
            val pw = (upright.width * scale).roundToInt().coerceAtLeast(128)
            val ph = (upright.height * scale).roundToInt().coerceAtLeast(128)
            Bitmap.createScaledBitmap(upright, pw, ph, true).also {
                if (it !== upright && !upright.isRecycled) upright.recycle()
            }
        } else {
            upright
        }
        val mutable = if (finalPreview.isMutable) finalPreview else {
            finalPreview.copy(Bitmap.Config.ARGB_8888, true).also {
                if (!finalPreview.isRecycled) finalPreview.recycle()
            }
        }
        NeutralToneProcessor.analyzeAndCalibrate(mutable, applyMicroContrast = false)
        mutable to geom
    }

    /**
     * Reconstructs a crisp, oriented, quality-verified ROI bitmap from 1–4 JPEG burst frames.
     * Compares SR Laplacian sharpness against the sharpest single Catmull-Rom frame and falls
     * back cleanly whenever merging would reduce real visible detail.
     */
    suspend fun buildSuperResRoi(
        jpegFrames: List<ByteArray>,
        expectedCaptureRotationDegrees: Int,
        focalPreset: FocalPreset,
        alreadyAppliedZoom: Float,
        maxIntermediateLongEdge: Int = 3082
    ): SuperResResult = withContext(Dispatchers.Default) {
        val t0 = System.nanoTime()
        val refBytes = jpegFrames.first()
        val geom = inspectGeometry(refBytes, expectedCaptureRotationDegrees, focalPreset, alreadyAppliedZoom)
        val isNative64 = geom.rawWidth.toLong() * geom.rawHeight.toLong() >= 48_000_000L
        val srcMpLabel = String.format(
            java.util.Locale.US,
            "%d×%d (%.1fMP)",
            geom.rawWidth,
            geom.rawHeight,
            (geom.rawWidth.toLong() * geom.rawHeight.toLong()) / 1_000_000.0
        )

        var srW = geom.targetWidth.coerceAtMost(maxIntermediateLongEdge)
        var srH = geom.targetHeight.coerceAtMost(maxIntermediateLongEdge)
        if (geom.isPortrait) {
            srW = ((srH * 3f) / 4f).roundToInt().coerceAtLeast(192)
        } else {
            srH = ((srW * 3f) / 4f).roundToInt().coerceAtLeast(192)
        }

        val rawFrames = jpegFrames.take(4)
        val activeFrames = if (rawFrames.size > 1) {
            selectSharpestFirst(rawFrames, geom)
        } else {
            rawFrames
        }
        val shifts = if (activeFrames.size > 1) {
            estimateSubPixelShifts(activeFrames, geom)
        } else {
            listOf(SubPixelShift(0f, 0f))
        }

        // Compute padded region bounding box needed across all shifted burst frames (tight ROI slice).
        val maxAbsDx = shifts.maxOfOrNull { abs(it.dx) }?.toInt()?.plus(4) ?: 4
        val maxAbsDy = shifts.maxOfOrNull { abs(it.dy) }?.toInt()?.plus(4) ?: 4

        val cropRect = Rect(
            (floor(geom.roiLeft).toInt() - maxAbsDx).coerceIn(0, geom.rawWidth - 1),
            (floor(geom.roiTop).toInt() - maxAbsDy).coerceIn(0, geom.rawHeight - 1),
            (floor(geom.roiLeft + geom.roiWidth).toInt() + maxAbsDx + 2).coerceIn(1, geom.rawWidth),
            (floor(geom.roiTop + geom.roiHeight).toInt() + maxAbsDy + 2).coerceIn(1, geom.rawHeight)
        )

        val patchW = cropRect.width().coerceAtLeast(1)
        val patchH = cropRect.height().coerceAtLeast(1)
        val patchDownSample = computePatchSampleSize(patchW, patchH, maxPatchEdge = 2400)
        val patchOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)
            inSampleSize = patchDownSample
        }

        val decodedPatches = ArrayList<IntArray>(activeFrames.size)
        val decodedShifts = ArrayList<SubPixelShift>(activeFrames.size)
        var actualPatchW = 0
        var actualPatchH = 0
        for (i in activeFrames.indices) {
            val bytes = activeFrames[i]
            val decoder = runCatching {
                BitmapRegionDecoder.newInstance(bytes, 0, bytes.size)
            }.getOrNull() ?: continue
            val bmp = try {
                decoder.decodeRegion(cropRect, patchOpts)
            } catch (_: Throwable) {
                null
            } finally {
                decoder.recycle()
            }
            if (bmp != null) {
                if (actualPatchW == 0) {
                    actualPatchW = bmp.width
                    actualPatchH = bmp.height
                }
                if (bmp.width == actualPatchW && bmp.height == actualPatchH) {
                    val px = IntArray(actualPatchW * actualPatchH)
                    bmp.getPixels(px, 0, actualPatchW, 0, 0, actualPatchW, actualPatchH)
                    decodedPatches.add(px)
                    decodedShifts.add(shifts[i])
                }
                bmp.recycle()
            }
        }

        if (decodedPatches.isEmpty()) {
            val fallbackOpts = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)
                inSampleSize = computePatchSampleSize(geom.rawWidth, geom.rawHeight, 2400)
            }
            val rawBmp = BitmapFactory.decodeByteArray(activeFrames.first(), 0, activeFrames.first().size, fallbackOpts)
                ?: throw IllegalStateException("Unable to decode portrait JPEG frame")
            val oriented = applyExifOrientationTransform(rawBmp, geom.exifOrientation, geom.rotationDegrees)
            val scaled = Bitmap.createScaledBitmap(oriented, srW, srH, true).also {
                if (it !== oriented && !oriented.isRecycled) oriented.recycle()
            }
            val mutable = if (scaled.isMutable) scaled else scaled.copy(Bitmap.Config.ARGB_8888, true).also {
                if (!scaled.isRecycled) scaled.recycle()
            }
            NeutralToneProcessor.analyzeAndCalibrate(mutable, applyMicroContrast = true)
            val elapsedMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
            return@withContext SuperResResult(
                srRoiBitmap = mutable,
                geometry = geom,
                framesMerged = 1,
                usedNative64Mp = isNative64,
                resolutionClass = if (isNative64) ResolutionClass.NATIVE_64MP else ResolutionClass.UPSCALED_FROM_16MP,
                sourceResolutionLabel = srcMpLabel,
                srMergeMs = elapsedMs,
                fallbackReason = "Region decode fallback"
            )
        }

        val scaleXToPatch = actualPatchW.toFloat() / patchW.toFloat()
        val scaleYToPatch = actualPatchH.toFloat() / patchH.toFloat()
        val refPatch = decodedPatches[0]

        // Strict block/tile motion rejection + whole-frame fallback to eliminate double-edge ghosting.
        val tileSize = 32
        val tilesX = (actualPatchW + tileSize - 1) / tileSize
        val tilesY = (actualPatchH + tileSize - 1) / tileSize
        val acceptedFrameIndices = ArrayList<Int>(decodedPatches.size)
        val tileRejectMasks = HashMap<Int, BooleanArray>()

        for (k in 1 until decodedPatches.size) {
            val sh = decodedShifts[k]
            val shiftMag = sqrt(sh.dx * sh.dx + sh.dy * sh.dy)
            if (shiftMag > 22f) {
                // Excessive handheld shake or fast subject motion: reject entire frame.
                continue
            }
            val dxPatch = (sh.dx * scaleXToPatch).roundToInt()
            val dyPatch = (sh.dy * scaleYToPatch).roundToInt()
            val rejectMask = evaluateTileMotionMask(
                ref = refPatch,
                target = decodedPatches[k],
                w = actualPatchW,
                h = actualPatchH,
                dx = dxPatch,
                dy = dyPatch,
                tileSize = tileSize,
                tilesX = tilesX,
                tilesY = tilesY
            )
            if (rejectMask != null) {
                acceptedFrameIndices.add(k)
                tileRejectMasks[k] = rejectMask
            }
        }

        val framesMergedCount = 1 + acceptedFrameIndices.size
        val outPixels = IntArray(srW * srH)

        // Fuse sharpest reference + strictly vetted static tiles across Kryo cores.
        val stripCount = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
        val rowsPerStrip = (srH + stripCount - 1) / stripCount
        val ghostFull = 11
        val ghostSoft = 22

        coroutineScope {
            (0 until stripCount).map { sIdx ->
                val yStart = sIdx * rowsPerStrip
                val yEnd = minOf(yStart + rowsPerStrip, srH)
                if (yStart >= yEnd) return@map null
                async(Dispatchers.Default) {
                    val invSrWm1 = 1f / (srW - 1).coerceAtLeast(1)
                    val invSrHm1 = 1f / (srH - 1).coerceAtLeast(1)

                    for (oy in yStart until yEnd) {
                        val v = oy * invSrHm1
                        val outRow = oy * srW
                        for (ox in 0 until srW) {
                            val u = ox * invSrWm1

                            // Map oriented UV (u, v) cleanly into unrotated raw ROI coordinates.
                            val rawU: Float
                            val rawV: Float
                            when (geom.rotationDegrees) {
                                90 -> {
                                    rawU = v
                                    rawV = 1f - u
                                }
                                270 -> {
                                    rawU = 1f - v
                                    rawV = u
                                }
                                180 -> {
                                    rawU = 1f - u
                                    rawV = 1f - v
                                }
                                else -> {
                                    rawU = u
                                    rawV = v
                                }
                            }

                            val baseRawX = geom.roiLeft + rawU * (geom.roiWidth - 1f)
                            val baseRawY = geom.roiTop + rawV * (geom.roiHeight - 1f)
                            val refPx = (baseRawX - cropRect.left) * scaleXToPatch
                            val refPy = (baseRawY - cropRect.top) * scaleYToPatch

                            // Reference frame sampled with crisp Catmull-Rom bicubic interpolation.
                            val refRgb = sampleCatmullRom(refPatch, actualPatchW, actualPatchH, refPx, refPy)
                            val r0 = (refRgb shr 16) and 0xFF
                            val g0 = (refRgb shr 8) and 0xFF
                            val b0 = refRgb and 0xFF

                            if (acceptedFrameIndices.isEmpty()) {
                                outPixels[outRow + ox] = refRgb
                                continue
                            }

                            var accR = r0 * 2.2f
                            var accG = g0 * 2.2f
                            var accB = b0 * 2.2f
                            var wSum = 2.2f

                            val tileX = (refPx.toInt() / tileSize).coerceIn(0, tilesX - 1)
                            val tileY = (refPy.toInt() / tileSize).coerceIn(0, tilesY - 1)
                            val tileIdx = tileY * tilesX + tileX

                            for (k in acceptedFrameIndices) {
                                val rejectMask = tileRejectMasks[k]
                                if (rejectMask != null && rejectMask[tileIdx]) continue

                                val sh = decodedShifts[k]
                                val kPx = (baseRawX + sh.dx - cropRect.left) * scaleXToPatch
                                val kPy = (baseRawY + sh.dy - cropRect.top) * scaleYToPatch

                                val kRgb = sampleBilinear(decodedPatches[k], actualPatchW, actualPatchH, kPx, kPy)
                                val rk = (kRgb shr 16) and 0xFF
                                val gk = (kRgb shr 8) and 0xFF
                                val bk = kRgb and 0xFF

                                val lumaDiff = (abs(rk - r0) + abs(gk - g0) * 2 + abs(bk - b0)) shr 2
                                if (lumaDiff > ghostSoft) continue

                                val fx = kPx - kPx.roundToInt()
                                val fy = kPy - kPy.roundToInt()
                                val drizzleW = exp(-3.0f * (fx * fx + fy * fy))
                                val motionW = if (lumaDiff <= ghostFull) 1.0f else {
                                    1.0f - (lumaDiff - ghostFull).toFloat() / (ghostSoft - ghostFull).toFloat()
                                }
                                val w = (0.55f + 1.25f * drizzleW) * motionW

                                accR += rk * w
                                accG += gk * w
                                accB += bk * w
                                wSum += w
                            }

                            val invW = 1f / wSum
                            val r = (accR * invW + 0.5f).toInt().coerceIn(0, 255)
                            val g = (accG * invW + 0.5f).toInt().coerceIn(0, 255)
                            val b = (accB * invW + 0.5f).toInt().coerceIn(0, 255)
                            outPixels[outRow + ox] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                        }
                    }
                }
            }.filterNotNull().awaitAll()
        }

        decodedPatches.clear()

        val srBitmap = Bitmap.createBitmap(
            srW,
            srH,
            Bitmap.Config.ARGB_8888,
            false,
            ColorSpace.get(ColorSpace.Named.SRGB)
        )
        srBitmap.setPixels(outPixels, 0, srW, 0, 0, srW, srH)

        // Quality-aware comparison: if multi-frame SR reduced real high-frequency detail vs the
        // sharpest single Catmull-Rom frame, retain the sharpest single frame cleanly.
        var finalBitmap = srBitmap
        var finalFramesMerged = framesMergedCount
        var fallbackReason: String? = if (framesMergedCount == 1 && rawFrames.size > 1) {
            "Motion/shake rejected burst"
        } else null

        if (framesMergedCount > 1) {
            val singlePixels = IntArray(srW * srH)
            val invSrWm1 = 1f / (srW - 1).coerceAtLeast(1)
            val invSrHm1 = 1f / (srH - 1).coerceAtLeast(1)
            val refOnly = refPatch
            for (oy in 0 until srH) {
                val v = oy * invSrHm1
                val outRow = oy * srW
                for (ox in 0 until srW) {
                    val u = ox * invSrWm1
                    val rawU: Float
                    val rawV: Float
                    when (geom.rotationDegrees) {
                        90 -> { rawU = v; rawV = 1f - u }
                        270 -> { rawU = 1f - v; rawV = u }
                        180 -> { rawU = 1f - u; rawV = 1f - v }
                        else -> { rawU = u; rawV = v }
                    }
                    val refPx = ((geom.roiLeft + rawU * (geom.roiWidth - 1f)) - cropRect.left) * scaleXToPatch
                    val refPy = ((geom.roiTop + rawV * (geom.roiHeight - 1f)) - cropRect.top) * scaleYToPatch
                    singlePixels[outRow + ox] = sampleCatmullRom(refOnly, actualPatchW, actualPatchH, refPx, refPy)
                }
            }
            val srSharp = computeLaplacianSharpness(outPixels, srW, srH)
            val singleSharp = computeLaplacianSharpness(singlePixels, srW, srH)
            if (srSharp < singleSharp * 0.96) {
                srBitmap.setPixels(singlePixels, 0, srW, 0, 0, srW, srH)
                finalFramesMerged = 1
                fallbackReason = "Single frame sharper than SR"
            }
        }

        // Apply horizontal/vertical flip strictly if HAL wrote mirrored EXIF flags.
        val orientedFinal = when (geom.exifOrientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL,
            ExifInterface.ORIENTATION_TRANSPOSE,
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                val m = Matrix().apply { postScale(-1f, 1f) }
                Bitmap.createBitmap(finalBitmap, 0, 0, finalBitmap.width, finalBitmap.height, m, false).also {
                    if (it !== finalBitmap && !finalBitmap.isRecycled) finalBitmap.recycle()
                }
            }
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
                val m = Matrix().apply { postScale(1f, -1f) }
                Bitmap.createBitmap(finalBitmap, 0, 0, finalBitmap.width, finalBitmap.height, m, false).also {
                    if (it !== finalBitmap && !finalBitmap.isRecycled) finalBitmap.recycle()
                }
            }
            else -> finalBitmap
        }

        val mutableForTone = if (orientedFinal.isMutable) orientedFinal else {
            orientedFinal.copy(Bitmap.Config.ARGB_8888, true).also {
                if (!orientedFinal.isRecycled) orientedFinal.recycle()
            }
        }
        // Calibrate companion portrait render ONLY (never modifies untouched linear .dng RAW).
        NeutralToneProcessor.analyzeAndCalibrate(mutableForTone, applyMicroContrast = true)

        val resClass = when {
            isNative64 -> ResolutionClass.NATIVE_64MP
            finalFramesMerged > 1 -> ResolutionClass.RECONSTRUCTED_SR
            else -> ResolutionClass.UPSCALED_FROM_16MP
        }
        val elapsedMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)

        SuperResResult(
            srRoiBitmap = mutableForTone,
            geometry = geom,
            framesMerged = finalFramesMerged,
            usedNative64Mp = isNative64,
            resolutionClass = resClass,
            sourceResolutionLabel = srcMpLabel,
            srMergeMs = elapsedMs,
            fallbackReason = fallbackReason
        )
    }

    private fun computeLaplacianSharpness(pixels: IntArray, w: Int, h: Int): Double {
        if (w < 8 || h < 8) return 0.0
        val x0 = (w * 0.25f).toInt().coerceAtLeast(1)
        val x1 = (w * 0.75f).toInt().coerceAtMost(w - 2)
        val y0 = (h * 0.20f).toInt().coerceAtLeast(1)
        val y1 = (h * 0.75f).toInt().coerceAtMost(h - 2)
        var energy = 0.0
        var count = 0
        var y = y0
        while (y <= y1) {
            val row = y * w
            var x = x0
            while (x <= x1) {
                val c = pixels[row + x]
                val lC = (((c shr 16) and 0xFF) * 77 + ((c shr 8) and 0xFF) * 150 + (c and 0xFF) * 29) shr 8
                val lL = (((pixels[row + x - 1] shr 16) and 0xFF) * 77 + ((pixels[row + x - 1] shr 8) and 0xFF) * 150 + (pixels[row + x - 1] and 0xFF) * 29) shr 8
                val lR = (((pixels[row + x + 1] shr 16) and 0xFF) * 77 + ((pixels[row + x + 1] shr 8) and 0xFF) * 150 + (pixels[row + x + 1] and 0xFF) * 29) shr 8
                val lU = (((pixels[row - w + x] shr 16) and 0xFF) * 77 + ((pixels[row - w + x] shr 8) and 0xFF) * 150 + (pixels[row - w + x] and 0xFF) * 29) shr 8
                val lD = (((pixels[row + w + x] shr 16) and 0xFF) * 77 + ((pixels[row + w + x] shr 8) and 0xFF) * 150 + (pixels[row + w + x] and 0xFF) * 29) shr 8
                val lap = 4 * lC - lL - lR - lU - lD
                energy += (lap * lap).toDouble()
                count++
                x += 2
            }
            y += 2
        }
        return if (count > 0) energy / count else 0.0
    }

    private fun applyExifOrientationTransform(bmp: Bitmap, exifOrientation: Int, fallbackRotationDeg: Int): Bitmap {
        val m = Matrix()
        var needsTransform = true
        when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
            else -> if (fallbackRotationDeg != 0) m.postRotate(fallbackRotationDeg.toFloat()) else needsTransform = false
        }
        if (!needsTransform) return bmp
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true).also {
            if (it !== bmp && !bmp.isRecycled) bmp.recycle()
        }
    }

    /**
     * Scores center-ROI gradient sharpness on lightweight ~384px proxy thumbnails and moves the
     * sharpest frame into slot 0 so single-frame fallback or anchor weighting always uses the crispiest shot.
     */
    private fun selectSharpestFirst(frames: List<ByteArray>, geom: PortraitGeometry): List<ByteArray> {
        val sample = computePatchSampleSize(geom.rawWidth, geom.rawHeight, maxPatchEdge = 384)
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inSampleSize = sample
        }
        var bestIdx = 0
        var bestScore = -1.0
        for (i in frames.indices) {
            val bmp = BitmapFactory.decodeByteArray(frames[i], 0, frames[i].size, opts) ?: continue
            val w = bmp.width
            val h = bmp.height
            val luma = bitmapToLuma(bmp)
            bmp.recycle()
            val x0 = (w * 0.25f).toInt().coerceAtLeast(1)
            val x1 = (w * 0.75f).toInt().coerceAtMost(w - 2)
            val y0 = (h * 0.25f).toInt().coerceAtLeast(1)
            val y1 = (h * 0.75f).toInt().coerceAtMost(h - 2)
            var score = 0.0
            var y = y0
            while (y <= y1) {
                val row = y * w
                var x = x0
                while (x <= x1) {
                    val gx = abs(luma[row + x + 1] - luma[row + x - 1])
                    val gy = abs(luma[row + w + x] - luma[row - w + x])
                    score += (gx + gy)
                    x += 2
                }
                y += 2
            }
            if (score > bestScore) {
                bestScore = score
                bestIdx = i
            }
        }
        if (bestIdx == 0) return frames
        val reordered = ArrayList<ByteArray>(frames.size)
        reordered.add(frames[bestIdx])
        for (i in frames.indices) {
            if (i != bestIdx) reordered.add(frames[i])
        }
        return reordered
    }

    /**
     * Evaluates per-tile (32×32) aligned luminance differences between reference and candidate
     * burst frame, dilates rejected tiles by 3×3 so moving edges never bleed across block borders,
     * and returns null to reject the entire frame if too much of the frame or center ROI moved.
     */
    private fun evaluateTileMotionMask(
        ref: IntArray,
        target: IntArray,
        w: Int,
        h: Int,
        dx: Int,
        dy: Int,
        tileSize: Int,
        tilesX: Int,
        tilesY: Int
    ): BooleanArray? {
        val rawReject = BooleanArray(tilesX * tilesY)
        var rejectedCount = 0
        var centerTotal = 0
        var centerRejected = 0

        val cx0 = tilesX / 4
        val cx1 = (tilesX * 3) / 4
        val cy0 = tilesY / 4
        val cy1 = (tilesY * 3) / 4

        for (ty in 0 until tilesY) {
            val py0 = ty * tileSize
            val py1 = minOf(py0 + tileSize, h)
            for (tx in 0 until tilesX) {
                val px0 = tx * tileSize
                val px1 = minOf(px0 + tileSize, w)

                var diffSum = 0L
                var highErr = 0
                var count = 0

                var y = py0
                while (y < py1) {
                    val ry = y * w
                    val tyCoord = (y + dy)
                    if (tyCoord in 0 until h) {
                        val tRow = tyCoord * w
                        var x = px0
                        while (x < px1) {
                            val txCoord = x + dx
                            if (txCoord in 0 until w) {
                                val p0 = ref[ry + x]
                                val p1 = target[tRow + txCoord]
                                val l0 = (((p0 shr 16) and 0xFF) * 77 + ((p0 shr 8) and 0xFF) * 150 + (p0 and 0xFF) * 29) shr 8
                                val l1 = (((p1 shr 16) and 0xFF) * 77 + ((p1 shr 8) and 0xFF) * 150 + (p1 and 0xFF) * 29) shr 8
                                val d = abs(l0 - l1)
                                diffSum += d
                                if (d > 18) highErr++
                                count++
                            }
                            x += 2
                        }
                    }
                    y += 2
                }

                val meanDiff = if (count > 0) diffSum.toFloat() / count else 0f
                val highFrac = if (count > 0) highErr.toFloat() / count else 0f
                val moving = meanDiff > 9.0f || highFrac > 0.12f
                rawReject[ty * tilesX + tx] = moving
                if (moving) rejectedCount++

                if (tx in cx0..cx1 && ty in cy0..cy1) {
                    centerTotal++
                    if (moving) centerRejected++
                }
            }
        }

        val totalTiles = (tilesX * tilesY).coerceAtLeast(1)
        val totalRejectFrac = rejectedCount.toFloat() / totalTiles
        val centerRejectFrac = if (centerTotal > 0) centerRejected.toFloat() / centerTotal else 0f

        if (totalRejectFrac > 0.35f || centerRejectFrac > 0.45f) {
            return null
        }

        // 3×3 dilation around moving tiles so blurred motion borders never cause faint double-edges.
        val dilated = BooleanArray(totalTiles)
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
     * Estimates sub-pixel translational offsets (dx, dy) in raw unrotated sensor coordinates
     * using:
     * 1. Fast coarse search on ~512px proxy thumbnails (~1MB RAM).
     * 2. Native-resolution 384×384 center-face patch integer refinement + parabolic sub-pixel fit.
     */
    private fun estimateSubPixelShifts(
        frames: List<ByteArray>,
        geom: PortraitGeometry
    ): List<SubPixelShift> {
        val result = MutableList(frames.size) { SubPixelShift(0f, 0f) }
        if (frames.size <= 1) return result

        // Stage 1: Coarse proxy alignment
        val proxySample = computePatchSampleSize(geom.rawWidth, geom.rawHeight, maxPatchEdge = 512)
        val proxyOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inSampleSize = proxySample
        }
        val refProxyBmp = BitmapFactory.decodeByteArray(frames[0], 0, frames[0].size, proxyOpts)
            ?: return result
        val pW = refProxyBmp.width
        val pH = refProxyBmp.height
        val refProxyLuma = bitmapToLuma(refProxyBmp)
        refProxyBmp.recycle()

        val coarseScaleX = geom.rawWidth.toFloat() / pW.toFloat()
        val coarseScaleY = geom.rawHeight.toFloat() / pH.toFloat()

        val coarseShifts = Array(frames.size) { 0 to 0 }
        for (k in 1 until frames.size) {
            val kBmp = BitmapFactory.decodeByteArray(frames[k], 0, frames[k].size, proxyOpts) ?: continue
            if (kBmp.width == pW && kBmp.height == pH) {
                val kLuma = bitmapToLuma(kBmp)
                val (dxP, dyP) = searchIntegerShift(refProxyLuma, kLuma, pW, pH, maxRange = 14, step = 2, stride = 3)
                coarseShifts[k] = (dxP * coarseScaleX).roundToInt() to (dyP * coarseScaleY).roundToInt()
            }
            kBmp.recycle()
        }

        // Stage 2: Native center-patch fine integer + parabolic sub-pixel refinement (384×384 = <1MB per frame)
        val patchHalf = 192
        val cx = (geom.roiLeft + geom.roiWidth * 0.5f).roundToInt()
        val cy = (geom.roiTop + geom.roiHeight * 0.5f).roundToInt()
        val refPatchRect = Rect(
            (cx - patchHalf).coerceIn(0, (geom.rawWidth - 128).coerceAtLeast(0)),
            (cy - patchHalf).coerceIn(0, (geom.rawHeight - 128).coerceAtLeast(0)),
            (cx + patchHalf).coerceIn(128.coerceAtMost(geom.rawWidth), geom.rawWidth),
            (cy + patchHalf).coerceIn(128.coerceAtMost(geom.rawHeight), geom.rawHeight)
        )
        val nW = refPatchRect.width()
        val nH = refPatchRect.height()

        val patchOpts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val refDecoder = runCatching { BitmapRegionDecoder.newInstance(frames[0], 0, frames[0].size) }.getOrNull()
            ?: return result
        val refNativeBmp = runCatching { refDecoder.decodeRegion(refPatchRect, patchOpts) }.getOrNull()
        refDecoder.recycle()
        if (refNativeBmp == null) return result
        val refNativeLuma = bitmapToLuma(refNativeBmp)
        refNativeBmp.recycle()

        for (k in 1 until frames.size) {
            val (cdx, cdy) = coarseShifts[k]
            val targetRect = Rect(
                (refPatchRect.left + cdx).coerceIn(0, (geom.rawWidth - nW).coerceAtLeast(0)),
                (refPatchRect.top + cdy).coerceIn(0, (geom.rawHeight - nH).coerceAtLeast(0)),
                ((refPatchRect.left + cdx).coerceIn(0, (geom.rawWidth - nW).coerceAtLeast(0)) + nW).coerceAtMost(geom.rawWidth),
                ((refPatchRect.top + cdy).coerceIn(0, (geom.rawHeight - nH).coerceAtLeast(0)) + nH).coerceAtMost(geom.rawHeight)
            )
            val actualCdx = targetRect.left - refPatchRect.left
            val actualCdy = targetRect.top - refPatchRect.top

            val kDec = runCatching { BitmapRegionDecoder.newInstance(frames[k], 0, frames[k].size) }.getOrNull()
                ?: continue
            val kBmp = runCatching { kDec.decodeRegion(targetRect, patchOpts) }.getOrNull()
            kDec.recycle()
            if (kBmp == null || kBmp.width != nW || kBmp.height != nH) {
                kBmp?.recycle()
                continue
            }
            val kLuma = bitmapToLuma(kBmp)
            kBmp.recycle()

            val (ix, iy) = searchIntegerShift(refNativeLuma, kLuma, nW, nH, maxRange = 10, step = 1, stride = 3)
            val subX = parabolicSubPixel(refNativeLuma, kLuma, nW, nH, ix, iy, isX = true)
            val subY = parabolicSubPixel(refNativeLuma, kLuma, nW, nH, ix, iy, isX = false)

            result[k] = SubPixelShift(
                dx = (actualCdx + ix + subX).coerceIn(-64f, 64f),
                dy = (actualCdy + iy + subY).coerceIn(-64f, 64f)
            )
        }

        return result
    }

    private fun searchIntegerShift(
        ref: IntArray,
        target: IntArray,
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
        var bestErr = Long.MAX_VALUE

        var dy = -maxRange
        while (dy <= maxRange) {
            var dx = -maxRange
            while (dx <= maxRange) {
                var err = 0L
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
                dx += step
            }
            dy += step
        }
        return bestDx to bestDy
    }

    private fun parabolicSubPixel(
        ref: IntArray,
        target: IntArray,
        w: Int,
        h: Int,
        bx: Int,
        by: Int,
        isX: Boolean
    ): Float {
        val margin = 14
        if (w <= margin * 2 + 4 || h <= margin * 2 + 4) return 0f

        fun sad(dx: Int, dy: Int): Float {
            var err = 0L
            var y = margin
            while (y < h - margin) {
                val ry = y * w
                val ty = (y + dy).coerceIn(0, h - 1) * w
                var x = margin
                while (x < w - margin) {
                    val tx = (x + dx).coerceIn(0, w - 1)
                    err += abs(ref[ry + x] - target[ty + tx])
                    x += 3
                }
                y += 3
            }
            return err.toFloat()
        }

        val c = sad(bx, by)
        val l = if (isX) sad(bx - 1, by) else sad(bx, by - 1)
        val r = if (isX) sad(bx + 1, by) else sad(bx, by + 1)
        val denom = 2f * (l - 2f * c + r)
        return if (abs(denom) > 1e-3f) {
            ((l - r) / denom).coerceIn(-0.5f, 0.5f)
        } else {
            0f
        }
    }

    private fun bitmapToLuma(bmp: Bitmap): IntArray {
        val n = bmp.width * bmp.height
        val px = IntArray(n)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        for (i in 0 until n) {
            val c = px[i]
            px[i] = (((c shr 16) and 0xFF) * 77 + ((c shr 8) and 0xFF) * 150 + (c and 0xFF) * 29) shr 8
        }
        return px
    }

    private fun computePatchSampleSize(w: Int, h: Int, maxPatchEdge: Int): Int {
        var sample = 1
        val maxDim = maxOf(w, h)
        while (maxDim / sample > maxPatchEdge * 1.4f) {
            sample *= 2
        }
        return sample
    }

    private fun sampleBilinear(src: IntArray, w: Int, h: Int, x: Float, y: Float): Int {
        val cx = x.coerceIn(0f, (w - 1).toFloat())
        val cy = y.coerceIn(0f, (h - 1).toFloat())
        val x0 = cx.toInt()
        val y0 = cy.toInt()
        val x1 = (x0 + 1).coerceAtMost(w - 1)
        val y1 = (y0 + 1).coerceAtMost(h - 1)
        val fx = cx - x0
        val fy = cy - y0

        val c00 = src[y0 * w + x0]
        val c10 = src[y0 * w + x1]
        val c01 = src[y1 * w + x0]
        val c11 = src[y1 * w + x1]

        val w00 = (1f - fx) * (1f - fy)
        val w10 = fx * (1f - fy)
        val w01 = (1f - fx) * fy
        val w11 = fx * fy

        val r = (((c00 shr 16) and 0xFF) * w00 + ((c10 shr 16) and 0xFF) * w10 +
            ((c01 shr 16) and 0xFF) * w01 + ((c11 shr 16) and 0xFF) * w11 + 0.5f).toInt().coerceIn(0, 255)
        val g = (((c00 shr 8) and 0xFF) * w00 + ((c10 shr 8) and 0xFF) * w10 +
            ((c01 shr 8) and 0xFF) * w01 + ((c11 shr 8) and 0xFF) * w11 + 0.5f).toInt().coerceIn(0, 255)
        val b = ((c00 and 0xFF) * w00 + (c10 and 0xFF) * w10 +
            (c01 and 0xFF) * w01 + (c11 and 0xFF) * w11 + 0.5f).toInt().coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun sampleCatmullRom(src: IntArray, w: Int, h: Int, x: Float, y: Float): Int {
        val ix = floor(x).toInt()
        val iy = floor(y).toInt()
        val fx = x - ix
        val fy = y - iy

        val wx0 = catmullWeight(fx + 1f)
        val wx1 = catmullWeight(fx)
        val wx2 = catmullWeight(fx - 1f)
        val wx3 = catmullWeight(fx - 2f)

        val wy0 = catmullWeight(fy + 1f)
        val wy1 = catmullWeight(fy)
        val wy2 = catmullWeight(fy - 1f)
        val wy3 = catmullWeight(fy - 2f)

        var rSum = 0f
        var gSum = 0f
        var bSum = 0f

        for (m in -1..2) {
            val sy = (iy + m).coerceIn(0, h - 1) * w
            val wy = when (m) { -1 -> wy0; 0 -> wy1; 1 -> wy2; else -> wy3 }
            var rowR = 0f
            var rowG = 0f
            var rowB = 0f
            for (n in -1..2) {
                val sx = (ix + n).coerceIn(0, w - 1)
                val wx = when (n) { -1 -> wx0; 0 -> wx1; 1 -> wx2; else -> wx3 }
                val c = src[sy + sx]
                rowR += ((c shr 16) and 0xFF) * wx
                rowG += ((c shr 8) and 0xFF) * wx
                rowB += (c and 0xFF) * wx
            }
            rSum += rowR * wy
            gSum += rowG * wy
            bSum += rowB * wy
        }

        val r = (rSum + 0.5f).toInt().coerceIn(0, 255)
        val g = (gSum + 0.5f).toInt().coerceIn(0, 255)
        val b = (bSum + 0.5f).toInt().coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun catmullWeight(t: Float): Float {
        val x = abs(t)
        return when {
            x <= 1f -> (1.5f * x - 2.5f) * x * x + 1f
            x < 2f -> ((-0.5f * x + 2.5f) * x - 4f) * x + 2f
            else -> 0f
        }
    }
}

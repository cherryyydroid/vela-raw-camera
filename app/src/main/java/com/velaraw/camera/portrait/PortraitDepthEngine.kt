package com.velaraw.camera.portrait

import android.content.Context
import android.graphics.Bitmap
import android.graphics.PointF
import android.media.FaceDetector
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Hybrid focal-plane depth allocation engine combining:
 * 1. Offline quantized Depth Anything V2 Small (ONNX Runtime) for continuous relative depth D(x, y) in [0..1]
 * 2. ML Kit Subject Segmentation refined with 3-channel RGB Fast Guided Filter for crisp hair/shoulder matte M(x, y)
 * 3. Physical focal-plane Circle-of-Confusion (CoC) computation anchored at `z_focus` (user tap-to-focus,
 *    detected face median depth, subject median depth, or center ROI median depth for non-human subjects)
 * 4. Fused CoC + subject matte locking confident human pixels to CoC = 0 while preserving sharp same-plane
 *    objects (e.g., tree trunk beside/behind the subject) and creamy progressive blur on far backgrounds.
 */
class PortraitDepthEngine(context: Context? = null) {

    data class DepthResult(
        val depthMap: FloatArray,
        val width: Int,
        val height: Int,
        val usedMlKit: Boolean,
        val cocMap: FloatArray = FloatArray(0),
        val focalDepth: Float = 0.94f,
        val usedMonocularModel: Boolean = false,
        val subjectMatte: FloatArray? = null
    ) {
        /**
         * Exports a smooth continuous 8-bit grayscale focus-plane proximity map where
         * 255 = on focal plane / sharp subject and 0 = farthest out-of-focus background,
         * enabling live AGSL refocusing with true progressive distance falloff.
         */
        fun toGrayscaleBitmap(): Bitmap {
            val useMap = if (cocMap.size == width * height) cocMap else null
            val pixels = IntArray(width * height) { i ->
                val proximity = if (useMap != null) {
                    (1f - useMap[i]).coerceIn(0f, 1f)
                } else {
                    depthMap[i].coerceIn(0f, 1f)
                }
                val v = (proximity * 255f).toInt().coerceIn(0, 255)
                (0xFF shl 24) or (v shl 16) or (v shl 8) or v
            }
            return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        }
    }

    private val monocularEstimator: MonocularDepthEstimator? = context?.let { MonocularDepthEstimator(it.applicationContext) }

    private val segmenter by lazy {
        val options = SubjectSegmenterOptions.Builder()
            .enableForegroundConfidenceMask()
            .build()
        SubjectSegmentation.getClient(options)
    }

    suspend fun computeDepthMap(
        source: Bitmap,
        edgeRefinementStrength: Float,
        maxWorkEdge: Int = 1280,
        fStop: Float = 2.0f,
        tapFocusNorm: Pair<Float, Float>? = null
    ): DepthResult = withContext(Dispatchers.Default) {
        val safeEdge = maxWorkEdge.coerceIn(320, 1440)
        val scale = (safeEdge.toFloat() / maxOf(source.width, source.height)).coerceAtMost(1f)
        val w = (source.width * scale).toInt().coerceAtLeast(64)
        val h = (source.height * scale).toInt().coerceAtLeast(64)
        val workBitmap = if (scale < 0.99f) {
            Bitmap.createScaledBitmap(source, w, h, true)
        } else {
            source
        }

        // (a) Continuous relative depth map D(x, y) in [0..1] (1.0 = near, 0.0 = far) from offline Depth Anything V2
        val monoDepth = monocularEstimator?.estimateDepth(workBitmap, w, h)
        val usedMono = monoDepth != null

        // (b) ML Kit human/subject confidence mask refined with 3-channel RGB Fast Guided Filter
        var usedMlKit = false
        val rawSegMask: FloatArray? = runCatching {
            val input = InputImage.fromBitmap(workBitmap, 0)
            val result = segmenter.process(input).await()
            val maskBuf = result.foregroundConfidenceMask ?: return@runCatching null
            maskBuf.rewind()
            val arr = FloatArray(w * h)
            val limit = minOf(arr.size, maskBuf.remaining())
            var sum = 0f
            for (i in 0 until limit) {
                val v = maskBuf.get().coerceIn(0f, 1f)
                arr[i] = v
                sum += v
            }
            val mean = sum / arr.size.coerceAtLeast(1)
            if (mean in 0.025f..0.94f) {
                usedMlKit = true
                arr
            } else {
                null
            }
        }.getOrNull()

        val hasHumanMatte = usedMlKit && rawSegMask != null
        val refinedMatte: FloatArray? = if (hasHumanMatte) {
            GuidedFilterRefiner.refine(
                guideBitmap = workBitmap,
                rawMask = rawSegMask!!,
                width = w,
                height = h,
                strength = edgeRefinementStrength
            )
        } else {
            null
        }

        // If the offline monocular model somehow failed, fall back cleanly to matte or face/focus gradient depth.
        val relativeDepth: FloatArray = when {
            monoDepth != null -> monoDepth.values
            refinedMatte != null -> synthesizeFallbackFromMatte(refinedMatte, w, h)
            else -> estimateFallbackDepth(workBitmap, w, h)
        }

        // Lightly refine the relative depth map edge alignment with the RGB guide so object boundaries
        // (tree trunks, shoulders, ears) don't bleed across depth discontinuities.
        val guidedDepth = if (usedMono) {
            GuidedFilterRefiner.refine(
                guideBitmap = workBitmap,
                rawMask = relativeDepth,
                width = w,
                height = h,
                strength = (edgeRefinementStrength * 0.55f).coerceIn(0.20f, 0.70f)
            )
        } else {
            relativeDepth
        }

        // Determine focal plane depth z_focus: tap-to-focus -> face center median -> subject median -> center ROI median.
        val zFocus = resolveFocalDepth(
            guideBitmap = workBitmap,
            depth = guidedDepth,
            matte = refinedMatte,
            w = w,
            h = h,
            tapFocusNorm = tapFocusNorm
        )

        // Compute physical Circle-of-Confusion (CoC) map with tuned dofDeadZone so objects on the
        // same focal plane (e.g., tree trunk beside/behind a person) remain sharp.
        val dofDeadZone = BokehRenderer.dofDeadZoneForAperture(fStop)
        val apertureGain = BokehRenderer.cocApertureGain(fStop)
        val n = w * h
        val fusedCoc = FloatArray(n)
        val normalizedDepthOut = FloatArray(n)

        for (i in 0 until n) {
            val d = guidedDepth[i]
            val delta = abs(d - zFocus)
            val rawCoc = ((delta - dofDeadZone) * apertureGain).coerceIn(0f, 1f)
            // Smooth cubic Hermite roll-off for gentle optical mid-ground transition.
            val monoCoc = rawCoc * rawCoc * (3f - 2f * rawCoc)

            val coc = if (refinedMatte != null) {
                val m = refinedMatte[i]
                // Lock confident foreground subject pixels to CoC = 0 and smoothly blend stray curly
                // hair transitions via the RGB-guided matte so hair never gets chewed or haloed.
                when {
                    m >= 0.90f -> 0f
                    m <= 0.08f -> monoCoc
                    else -> {
                        val subjectLock = ((m - 0.08f) / 0.82f).coerceIn(0f, 1f)
                        val smoothLock = subjectLock * subjectLock * (3f - 2f * subjectLock)
                        monoCoc * (1f - smoothLock)
                    }
                }
            } else {
                // Non-human subjects (plants, architecture, objects) receive pure monocular depth CoC.
                monoCoc
            }

            fusedCoc[i] = coc.coerceIn(0f, 1f)
            // Store relative focal-plane proximity anchored so z_focus ≈ 0.94..1.0 for clean live AGSL refocus.
            val distFromPlane = abs(d - zFocus).coerceIn(0f, 1f)
            val planeProximity = if (refinedMatte != null && refinedMatte[i] >= 0.88f) {
                0.96f
            } else {
                (1f - distFromPlane * 1.15f).coerceIn(0f, 0.96f)
            }
            normalizedDepthOut[i] = planeProximity
        }

        if (workBitmap !== source && !workBitmap.isRecycled) {
            workBitmap.recycle()
        }

        DepthResult(
            depthMap = normalizedDepthOut,
            width = w,
            height = h,
            usedMlKit = usedMlKit,
            cocMap = fusedCoc,
            focalDepth = zFocus,
            usedMonocularModel = usedMono,
            subjectMatte = refinedMatte
        )
    }

    private fun resolveFocalDepth(
        guideBitmap: Bitmap,
        depth: FloatArray,
        matte: FloatArray?,
        w: Int,
        h: Int,
        tapFocusNorm: Pair<Float, Float>?
    ): Float {
        // Priority 1: User tap-to-focus coordinates.
        if (tapFocusNorm != null) {
            val tx = (tapFocusNorm.first.coerceIn(0.05f, 0.95f) * (w - 1)).toInt()
            val ty = (tapFocusNorm.second.coerceIn(0.05f, 0.95f) * (h - 1)).toInt()
            val r = (minOf(w, h) * 0.045f).toInt().coerceIn(6, 48)
            val samples = collectPatchSamples(depth, w, h, tx - r, ty - r, tx + r, ty + r)
            if (samples.isNotEmpty()) return medianOf(samples)
        }

        // Priority 2: Median depth across detected face box (keeps eyes/face tack sharp on portraits).
        val faceBounds = findPrimaryFaceBounds(guideBitmap, w, h)
        if (faceBounds != null) {
            val (x0, y0, x1, y1) = faceBounds
            val samples = collectPatchSamples(depth, w, h, x0, y0, x1, y1)
            if (samples.isNotEmpty()) return medianOf(samples)
        }

        // Priority 3: Median depth across upper-center confident human/subject matte pixels.
        if (matte != null) {
            val list = ArrayList<Float>(1024)
            val step = (minOf(w, h) / 64).coerceAtLeast(1)
            var y = (h * 0.12f).toInt()
            val yEnd = (h * 0.78f).toInt()
            while (y < yEnd) {
                val row = y * w
                var x = (w * 0.15f).toInt()
                val xEnd = (w * 0.85f).toInt()
                while (x < xEnd) {
                    if (matte[row + x] >= 0.85f) {
                        list.add(depth[row + x])
                    }
                    x += step
                }
                y += step
            }
            if (list.size >= 24) {
                return medianOf(list.toFloatArray())
            }
        }

        // Priority 4: Center ROI median (ideal for non-human subjects: plants, food, objects).
        val samples = collectPatchSamples(
            depth, w, h,
            (w * 0.36f).toInt(), (h * 0.30f).toInt(),
            (w * 0.64f).toInt(), (h * 0.60f).toInt()
        )
        return if (samples.isNotEmpty()) medianOf(samples) else 0.72f
    }

    private fun findPrimaryFaceBounds(bitmap: Bitmap, w: Int, h: Int): IntArray? {
        // Run Android FaceDetector on a tiny 320px RGB_565 copy for speed & zero RAM spike.
        val scale = (320f / maxOf(w, h)).coerceAtMost(1f)
        val fw = (w * scale).toInt().coerceAtLeast(32)
        val fh = (h * scale).toInt().coerceAtLeast(32)
        val small = if (scale < 0.99f) Bitmap.createScaledBitmap(bitmap, fw, fh, true) else bitmap
        val rgb565 = small.copy(Bitmap.Config.RGB_565, false)
        if (small !== bitmap && !small.isRecycled) small.recycle()
        if (rgb565 == null) return null

        return try {
            val faces = arrayOfNulls<FaceDetector.Face>(2)
            val detector = FaceDetector(rgb565.width, rgb565.height, 2)
            val count = runCatching { detector.findFaces(rgb565, faces) }.getOrDefault(0)
            if (count <= 0) return null
            val face = faces[0] ?: return null
            val mid = PointF()
            face.getMidPoint(mid)
            val eyeDist = face.eyesDistance().coerceAtLeast(fw * 0.05f)
            val inv = 1f / scale
            val cx = mid.x * inv
            val cy = mid.y * inv
            val halfW = eyeDist * 1.15f * inv
            val halfH = eyeDist * 1.35f * inv
            intArrayOf(
                (cx - halfW).toInt().coerceIn(0, w - 1),
                (cy - halfH).toInt().coerceIn(0, h - 1),
                (cx + halfW).toInt().coerceIn(0, w - 1),
                (cy + halfH).toInt().coerceIn(0, h - 1)
            )
        } finally {
            rgb565.recycle()
        }
    }

    private fun collectPatchSamples(
        src: FloatArray,
        w: Int,
        h: Int,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int
    ): FloatArray {
        val sx0 = x0.coerceIn(0, w - 1)
        val sy0 = y0.coerceIn(0, h - 1)
        val sx1 = x1.coerceIn(sx0, w - 1)
        val sy1 = y1.coerceIn(sy0, h - 1)
        val pw = (sx1 - sx0 + 1)
        val ph = (sy1 - sy0 + 1)
        val step = (maxOf(pw, ph) / 28).coerceAtLeast(1)
        val out = ArrayList<Float>(1024)
        var y = sy0
        while (y <= sy1) {
            val row = y * w
            var x = sx0
            while (x <= sx1) {
                out.add(src[row + x])
                x += step
            }
            y += step
        }
        return out.toFloatArray()
    }

    private fun medianOf(arr: FloatArray): Float {
        if (arr.isEmpty()) return 0.72f
        arr.sort()
        return arr[arr.size / 2]
    }

    private fun synthesizeFallbackFromMatte(matte: FloatArray, w: Int, h: Int): FloatArray {
        val out = FloatArray(w * h)
        for (y in 0 until h) {
            val ny = y.toFloat() / (h - 1).coerceAtLeast(1)
            val verticalNearness = (ny * ny) * 0.24f
            val row = y * w
            for (x in 0 until w) {
                val c = matte[row + x]
                out[row + x] = when {
                    c >= 0.85f -> 0.88f + (c - 0.85f) * 0.8f
                    c >= 0.15f -> 0.20f + ((c - 0.15f) / 0.70f) * 0.68f
                    else -> (verticalNearness * 0.75f + c * 1.1f).coerceIn(0f, 0.22f)
                }.coerceIn(0f, 1f)
            }
        }
        return out
    }

    private fun estimateFallbackDepth(bitmap: Bitmap, w: Int, h: Int): FloatArray {
        val faceBounds = findPrimaryFaceBounds(bitmap, w, h)
        val cx = if (faceBounds != null) (faceBounds[0] + faceBounds[2]) * 0.5f else w * 0.5f
        val cy = if (faceBounds != null) (faceBounds[1] + faceBounds[3]) * 0.65f else h * 0.42f
        val rx = if (faceBounds != null) ((faceBounds[2] - faceBounds[0]) * 1.6f).coerceAtLeast(w * 0.16f) else w * 0.30f
        val ry = if (faceBounds != null) ((faceBounds[3] - faceBounds[1]) * 2.2f).coerceAtLeast(h * 0.24f) else h * 0.40f

        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val luma = FloatArray(w * h) { i ->
            val p = pixels[i]
            (((p shr 16) and 0xFF) * 0.299f + ((p shr 8) and 0xFF) * 0.587f + (p and 0xFF) * 0.114f) / 255f
        }

        val out = FloatArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dx = (x - cx) / rx
                val dy = (y - cy) / ry
                val gaussian = exp(-0.5f * (dx * dx + dy * dy))
                val grad = if (x in 1 until w - 1 && y in 1 until h - 1) {
                    val gx = abs(luma[y * w + x + 1] - luma[y * w + x - 1])
                    val gy = abs(luma[(y + 1) * w + x] - luma[(y - 1) * w + x])
                    sqrt(gx * gx + gy * gy).coerceIn(0f, 0.4f)
                } else 0f
                out[y * w + x] = (gaussian * 0.85f + grad * 0.35f).coerceIn(0f, 1f)
            }
        }
        return out
    }

    fun close() {
        runCatching { segmenter.close() }
        monocularEstimator?.close()
    }
}

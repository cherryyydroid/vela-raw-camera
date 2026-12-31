package com.velaraw.camera.portrait

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp

/**
 * 100% offline **EdgeSAM 3x** (ONNX Runtime) universal tap-to-focus any-subject segmentation engine.
 *
 * - Encoder: `assets/models/edge_sam_3x_encoder.onnx` (`image: [1,3,1024,1024]` -> `image_embeddings: [1,256,64,64]`)
 * - Decoder: `assets/models/edge_sam_3x_decoder.onnx` (`image_embeddings`, `point_coords: [1,N,2]`, `point_labels: [1,N]` -> `scores`, `masks: [1,M,256,256]`)
 * - Feeds user tap point as positive prompt (`label=1`) paired automatically with 3 spatially spread
 *   negative background prompts (`label=0`) sampled from farther Depth Anything V2 regions to stop leakage.
 * - Falls back gracefully to ML Kit Subject Segmentation only if EdgeSAM cannot initialize or run.
 */
class EdgeSamSegmenter(private val context: Context) {

    data class EngineStatus(
        val isActive: Boolean = false,
        val detail: String = "Checking EdgeSAM assets...",
        val backendLabel: String = "CPU"
    ) {
        fun formatTelemetry(): String =
            if (isActive) "EdgeSAM 3x (ONNX) · $detail" else "Fallback (ML Kit) · $detail"
    }

    data class SegmentationOutput(
        val probabilityMask: FloatArray,
        val width: Int,
        val height: Int,
        val inferenceMs: Long,
        val positivePromptNorm: Pair<Float, Float>,
        val negativePromptsNorm: List<Pair<Float, Float>>,
        val bestScore: Float,
        val backendLabel: String
    )

    private val lock = Any()
    private var ortEnv: OrtEnvironment? = null
    private var encoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    @Volatile private var backendLabel: String = "CPU"
    private var initFailed: Boolean = false

    private val _status = MutableStateFlow(EngineStatus())
    val status: StateFlow<EngineStatus> = _status.asStateFlow()

    suspend fun warmupAndReportStatus(): EngineStatus = withContext(Dispatchers.IO) {
        ensureSessions()
        _status.value
    }

    private fun ensureSessions(): Pair<OrtSession, OrtSession>? = synchronized(lock) {
        val enc = encoderSession
        val dec = decoderSession
        if (enc != null && dec != null) return enc to dec
        if (initFailed) return null

        val encFile = ensureAssetOnDisk(ENCODER_ASSET, MIN_ENCODER_BYTES)
        val decFile = ensureAssetOnDisk(DECODER_ASSET, MIN_DECODER_BYTES)
        if (encFile == null || decFile == null) {
            initFailed = true
            _status.value = EngineStatus(false, "Missing EdgeSAM model asset")
            return null
        }

        val env = runCatching { OrtEnvironment.getEnvironment() }.getOrElse { err ->
            initFailed = true
            _status.value = EngineStatus(false, "ORT error: ${err.javaClass.simpleName}")
            return null
        }

        fun createPair(useXnnpack: Boolean): Result<Pair<OrtSession, OrtSession>> = runCatching {
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(
                    if (useXnnpack) OrtSession.SessionOptions.OptLevel.ALL_OPT
                    else OrtSession.SessionOptions.OptLevel.BASIC_OPT
                )
                setIntraOpNumThreads(4)
                setInterOpNumThreads(1)
                if (useXnnpack) addXnnpack(emptyMap())
            }
            val e = env.createSession(encFile.absolutePath, opts)
            val d = env.createSession(decFile.absolutePath, opts)
            e to d
        }

        val pair = createPair(useXnnpack = true).onSuccess {
            backendLabel = "XNNPACK"
        }.getOrElse {
            createPair(useXnnpack = false).onSuccess {
                backendLabel = "CPU"
            }.getOrElse { err ->
                initFailed = true
                _status.value = EngineStatus(false, "Init failed: ${err.message?.take(42) ?: err.javaClass.simpleName}")
                return null
            }
        }

        ortEnv = env
        encoderSession = pair.first
        decoderSession = pair.second
        val totalMb = (encFile.length() + decFile.length()) / (1024.0 * 1024.0)
        _status.value = EngineStatus(
            isActive = true,
            detail = String.format(java.util.Locale.US, "Loaded (%.1f MB, %s)", totalMb, backendLabel),
            backendLabel = backendLabel
        )
        return pair
    }

    private fun ensureAssetOnDisk(assetPath: String, minBytes: Long): File? {
        val target = File(context.noBackupFilesDir, assetPath)
        if (target.exists() && target.length() >= minBytes) return target
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, "${target.name}.tmp")
        return runCatching {
            context.assets.open(assetPath).use { inp ->
                tmp.outputStream().buffered(64 * 1024).use { out -> inp.copyTo(out) }
            }
            if (tmp.length() < minBytes) {
                tmp.delete()
                return null
            }
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            target
        }.getOrNull()
    }

    /**
     * Runs encoder once on [uprightBitmap] resized with aspect preserved into `1024×1024` zero-padded
     * input, then runs decoder with [positivePromptNorm] (`label=1`) and up to 3 Depth-Anything-V2
     * background negative prompts (`label=0`).
     */
    suspend fun segmentWithPrompt(
        uprightBitmap: Bitmap,
        positivePromptNorm: Pair<Float, Float>,
        depthMap: FloatArray?,
        depthW: Int,
        depthH: Int,
        targetW: Int,
        targetH: Int
    ): SegmentationOutput? = withContext(Dispatchers.Default) {
        val (enc, dec) = ensureSessions() ?: return@withContext null
        val env = ortEnv ?: return@withContext null

        val t0 = System.nanoTime()
        val srcW = uprightBitmap.width.coerceAtLeast(1)
        val srcH = uprightBitmap.height.coerceAtLeast(1)
        val scale = INPUT_SIZE.toFloat() / maxOf(srcW, srcH).toFloat()
        val resizedW = (srcW * scale).toInt().coerceIn(1, INPUT_SIZE)
        val resizedH = (srcH * scale).toInt().coerceIn(1, INPUT_SIZE)

        val scaled = Bitmap.createScaledBitmap(uprightBitmap, resizedW, resizedH, true)
        val px = IntArray(resizedW * resizedH)
        scaled.getPixels(px, 0, resizedW, 0, 0, resizedW, resizedH)
        if (scaled !== uprightBitmap && !scaled.isRecycled) scaled.recycle()

        // NCHW 1×3×1024×1024 RGB ImageNet normalization, right/bottom zero-padded.
        val planeSize = INPUT_SIZE * INPUT_SIZE
        val inputArray = FloatArray(3 * planeSize)
        val invStdR = 1f / 58.395f
        val invStdG = 1f / 57.12f
        val invStdB = 1f / 57.375f

        for (y in 0 until resizedH) {
            val sRow = y * resizedW
            val dRow = y * INPUT_SIZE
            for (x in 0 until resizedW) {
                val c = px[sRow + x]
                val r = ((c shr 16) and 0xFF).toFloat()
                val g = ((c shr 8) and 0xFF).toFloat()
                val b = (c and 0xFF).toFloat()
                val di = dRow + x
                inputArray[di] = (r - 123.675f) * invStdR
                inputArray[planeSize + di] = (g - 116.28f) * invStdG
                inputArray[planeSize * 2 + di] = (b - 103.53f) * invStdB
            }
        }

        val negPrompts = if (depthMap != null && depthW > 0 && depthH > 0 && depthMap.size >= depthW * depthH) {
            sampleNegativeBackgroundPoints(depthMap, depthW, depthH, positivePromptNorm, maxPoints = 3)
        } else {
            emptyList()
        }

        val numPts = 1 + negPrompts.size
        val coordsArray = FloatArray(numPts * 2)
        val labelsArray = FloatArray(numPts)
        coordsArray[0] = (positivePromptNorm.first.coerceIn(0.02f, 0.98f) * resizedW)
        coordsArray[1] = (positivePromptNorm.second.coerceIn(0.02f, 0.98f) * resizedH)
        labelsArray[0] = 1.0f
        negPrompts.forEachIndexed { i, (nx, ny) ->
            coordsArray[(i + 1) * 2] = nx.coerceIn(0.02f, 0.98f) * resizedW
            coordsArray[(i + 1) * 2 + 1] = ny.coerceIn(0.02f, 0.98f) * resizedH
            labelsArray[i + 1] = 0.0f
        }

        synchronized(lock) {
            runCatching {
                OnnxTensor.createTensor(env, FloatBuffer.wrap(inputArray), longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())).use { imgTensor ->
                    enc.run(mapOf("image" to imgTensor)).use { encOut ->
                        val embTensor = encOut.get(0) as? OnnxTensor ?: return@use null
                        val embBuf = embTensor.floatBuffer.duplicate().apply { rewind() }
                        val embArr = FloatArray(embBuf.remaining())
                        embBuf.get(embArr)
                        val embShape = embTensor.info.shape

                        OnnxTensor.createTensor(env, FloatBuffer.wrap(embArr), embShape).use { embIn ->
                            OnnxTensor.createTensor(env, FloatBuffer.wrap(coordsArray), longArrayOf(1, numPts.toLong(), 2)).use { coordT ->
                                OnnxTensor.createTensor(env, FloatBuffer.wrap(labelsArray), longArrayOf(1, numPts.toLong())).use { labelT ->
                                    dec.run(
                                        mapOf(
                                            "image_embeddings" to embIn,
                                            "point_coords" to coordT,
                                            "point_labels" to labelT
                                        )
                                    ).use { decOut ->
                                        val scoreT = decOut.get(0) as? OnnxTensor ?: return@use null
                                        val maskT = decOut.get(1) as? OnnxTensor ?: return@use null

                                        val scoreBuf = scoreT.floatBuffer.duplicate().apply { rewind() }
                                        val scoreCount = scoreBuf.remaining().coerceAtLeast(1)
                                        var bestIdx = 0
                                        var bestScore = Float.NEGATIVE_INFINITY
                                        for (i in 0 until scoreCount) {
                                            val sv = scoreBuf.get()
                                            if (sv.isFinite() && sv > bestScore) {
                                                bestScore = sv
                                                bestIdx = i
                                            }
                                        }

                                        val mShape = maskT.info.shape
                                        val mH = mShape[mShape.size - 2].toInt().coerceAtLeast(1)
                                        val mW = mShape[mShape.size - 1].toInt().coerceAtLeast(1)
                                        val maskCount = mShape.getOrNull(1)?.toInt() ?: 1
                                        val chosen = bestIdx.coerceIn(0, maskCount - 1)

                                        val mBuf = maskT.floatBuffer.duplicate().apply { rewind() }
                                        val plane = mW * mH
                                        val offset = chosen * plane
                                        if (mBuf.remaining() < offset + plane) return@use null
                                        val rawLogits = FloatArray(plane)
                                        mBuf.position(offset)
                                        mBuf.get(rawLogits, 0, plane)

                                        // Crop valid resized region inside the 256×256 padded mask logits and sigmoid.
                                        val validW = (resizedW.toFloat() / INPUT_SIZE * mW).toInt().coerceIn(1, mW)
                                        val validH = (resizedH.toFloat() / INPUT_SIZE * mH).toInt().coerceIn(1, mH)
                                        val validProb = FloatArray(validW * validH)
                                        for (my in 0 until validH) {
                                            val sRow = my * mW
                                            val dRow = my * validW
                                            for (mx in 0 until validW) {
                                                val z = rawLogits[sRow + mx].coerceIn(-16f, 16f)
                                                validProb[dRow + mx] = 1f / (1f + exp(-z))
                                            }
                                        }

                                        val outMask = upsampleBilinear(validProb, validW, validH, targetW, targetH)
                                        val infMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
                                        _status.value = EngineStatus(
                                            isActive = true,
                                            detail = "Active ($backendLabel, ${infMs}ms · score ${String.format(java.util.Locale.US, "%.2f", bestScore)})",
                                            backendLabel = backendLabel
                                        )
                                        SegmentationOutput(
                                            probabilityMask = outMask,
                                            width = targetW,
                                            height = targetH,
                                            inferenceMs = infMs,
                                            positivePromptNorm = positivePromptNorm,
                                            negativePromptsNorm = negPrompts,
                                            bestScore = bestScore,
                                            backendLabel = backendLabel
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }.getOrNull()
        }
    }

    fun close() {
        synchronized(lock) {
            runCatching { encoderSession?.close() }
            runCatching { decoderSession?.close() }
            encoderSession = null
            decoderSession = null
        }
    }

    companion object {
        const val ENCODER_ASSET = "models/edge_sam_3x_encoder.onnx"
        const val DECODER_ASSET = "models/edge_sam_3x_decoder.onnx"
        private const val MIN_ENCODER_BYTES = 18_000_000L
        private const val MIN_DECODER_BYTES = 12_000_000L
        private const val INPUT_SIZE = 1024

        /**
         * Selects up to [maxPoints] spatially spread negative background prompts (`label=0`) from
         * Depth Anything V2 pixels significantly farther than the tapped prompt's depth.
         */
        fun sampleNegativeBackgroundPoints(
            depth: FloatArray,
            w: Int,
            h: Int,
            positiveNorm: Pair<Float, Float>,
            maxPoints: Int = 3
        ): List<Pair<Float, Float>> {
            val px = (positiveNorm.first.coerceIn(0.05f, 0.95f) * (w - 1)).toInt()
            val py = (positiveNorm.second.coerceIn(0.05f, 0.95f) * (h - 1)).toInt()
            val zPos = depth[py * w + px]
            val farThresh = (zPos - 0.14f).coerceAtLeast(0.02f)

            val regions = listOf(
                0.08f to 0.30f to (0.08f to 0.30f), // top-left
                0.70f to 0.92f to (0.08f to 0.30f), // top-right
                0.08f to 0.25f to (0.42f to 0.68f), // mid-left
                0.75f to 0.92f to (0.42f to 0.68f)  // mid-right
            )

            val chosen = ArrayList<Pair<Float, Float>>(maxPoints)
            for ((xRange, yRange) in regions) {
                if (chosen.size >= maxPoints) break
                val x0 = (xRange.first * w).toInt().coerceIn(0, w - 1)
                val x1 = (xRange.second * w).toInt().coerceIn(x0, w - 1)
                val y0 = (yRange.first * h).toInt().coerceIn(0, h - 1)
                val y1 = (yRange.second * h).toInt().coerceIn(y0, h - 1)

                var minD = Float.MAX_VALUE
                var bestX = -1
                var bestY = -1
                val step = (minOf(w, h) / 64).coerceAtLeast(1)
                var y = y0
                while (y <= y1) {
                    val row = y * w
                    var x = x0
                    while (x <= x1) {
                        val d = depth[row + x]
                        val dist2 = (x.toFloat() / w - positiveNorm.first).let { it * it } +
                            (y.toFloat() / h - positiveNorm.second).let { it * it }
                        if (d < minD && d <= farThresh && dist2 > 0.04f) {
                            minD = d
                            bestX = x
                            bestY = y
                        }
                        x += step
                    }
                    y += step
                }
                if (bestX >= 0 && bestY >= 0) {
                    chosen.add((bestX.toFloat() / (w - 1).coerceAtLeast(1)) to (bestY.toFloat() / (h - 1).coerceAtLeast(1)))
                }
            }
            return chosen
        }

        /**
         * Auto-selects the primary subject prompt point when the user did not explicitly tap:
         * prefers detected face center, else the Depth Anything V2 foreground saliency peak in the central region.
         */
        fun selectAutoPromptPoint(
            faceBounds: IntArray?,
            depth: FloatArray?,
            w: Int,
            h: Int
        ): Pair<Float, Float> {
            if (faceBounds != null && faceBounds.size == 4) {
                val cx = (faceBounds[0] + faceBounds[2]) * 0.5f / (w - 1).coerceAtLeast(1)
                val cy = (faceBounds[1] + faceBounds[3]) * 0.5f / (h - 1).coerceAtLeast(1)
                return cx.coerceIn(0.08f, 0.92f) to cy.coerceIn(0.08f, 0.92f)
            }
            if (depth != null && depth.size >= w * h) {
                var bestD = -1f
                var bx = w / 2
                var by = (h * 0.45f).toInt()
                val step = (minOf(w, h) / 48).coerceAtLeast(1)
                var y = (h * 0.18f).toInt()
                val yEnd = (h * 0.78f).toInt()
                while (y <= yEnd) {
                    val row = y * w
                    var x = (w * 0.20f).toInt()
                    val xEnd = (w * 0.80f).toInt()
                    while (x <= xEnd) {
                        val d = depth[row + x]
                        if (d > bestD) {
                            bestD = d
                            bx = x
                            by = y
                        }
                        x += step
                    }
                    y += step
                }
                return (bx.toFloat() / (w - 1).coerceAtLeast(1)) to (by.toFloat() / (h - 1).coerceAtLeast(1))
            }
            return 0.50f to 0.44f
        }

        private fun upsampleBilinear(src: FloatArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): FloatArray {
            val out = FloatArray(dstW * dstH)
            val sxScale = (srcW - 1).toFloat() / (dstW - 1).coerceAtLeast(1)
            val syScale = (srcH - 1).toFloat() / (dstH - 1).coerceAtLeast(1)
            for (y in 0 until dstH) {
                val fy = y * syScale
                val y0 = fy.toInt().coerceIn(0, srcH - 1)
                val y1 = (y0 + 1).coerceAtMost(srcH - 1)
                val ty = fy - y0
                val row0 = y0 * srcW
                val row1 = y1 * srcW
                val dstRow = y * dstW
                for (x in 0 until dstW) {
                    val fx = x * sxScale
                    val x0 = fx.toInt().coerceIn(0, srcW - 1)
                    val x1 = (x0 + 1).coerceAtMost(srcW - 1)
                    val tx = fx - x0
                    val top = src[row0 + x0] + (src[row0 + x1] - src[row0 + x0]) * tx
                    val bot = src[row1 + x0] + (src[row1 + x1] - src[row1 + x0]) * tx
                    out[dstRow + x] = (top + (bot - top) * ty).coerceIn(0f, 1f)
                }
            }
            return out
        }
    }
}

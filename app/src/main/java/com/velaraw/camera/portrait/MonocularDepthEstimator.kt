package com.velaraw.camera.portrait

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.os.StatFs
import com.velaraw.camera.ml.OnnxModelStore
import com.velaraw.camera.ml.OrtSessionFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer

/**
 * Default 2–3s Depth Engine: **Depth Anything V2 Small INT8** (`27.3 MB`, XNNPACK 4T warm session).
 *
 * - Asset: `app/src/main/assets/models/depth_anything_v2_small_int8.onnx`
 *   (SHA-256 `01aa7a23de3f4a0ee1a2bb9997e6918104c85a9f95dea46d27b9b3fb0c6b9001`).
 * - Exact Tensor Contract (dynamic name lookup):
 *   * IN  `pixel_values`: `float32` `[1, 3, H, W]` (`[1, 3, 336, 252]` for 3:4 portrait,
 *     `[1, 3, 252, 336]` for 4:3 landscape — exact multiples of 14 and exact 3:4 aspect),
 *     ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
 *   * OUT `predicted_depth`: `float32` `[1, H, W]` (higher = nearer).
 * - Keeps ONE warm reusable `OrtSession` (~120 MB RAM) to eliminate cold-load overhead on every shot;
 *   closed only when switching to optional `Apple Depth Pro 2-S` or when app releases resources.
 */
class MonocularDepthEstimator(private val context: Context) {

    data class RelativeDepthMap(
        val values: FloatArray,
        val width: Int,
        val height: Int,
        val inferenceMs: Long,
        val preprocessMs: Long = 0L,
        val postprocessMs: Long = 0L,
        val backendLabel: String = "CPU",
        val inputWidth: Int = 252,
        val inputHeight: Int = 336
    )

    data class EngineStatus(
        val isNeuralActive: Boolean = false,
        val modelName: String = MODEL_DISPLAY_NAME,
        val detail: String = "Checking asset...",
        val backendLabel: String = "CPU"
    ) {
        fun formatTelemetry(): String =
            if (isNeuralActive) "Neural ($modelName) · $detail"
            else "Fallback (Depth/ML Kit) · $detail"
    }

    private val lock = Any()
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var inputName: String = "pixel_values"
    private var outputName: String = "predicted_depth"
    @Volatile private var backendLabel: String = "XNNPACK-4T"
    private var initFailed: Boolean = false

    private val _status = MutableStateFlow(EngineStatus())
    val status: StateFlow<EngineStatus> = _status.asStateFlow()

    val currentBackendLabel: String
        get() = backendLabel

    suspend fun warmupAndReportStatus(): EngineStatus = withContext(Dispatchers.IO) {
        ensureSession()
        _status.value
    }

    private fun modelDir(): File = File(context.filesDir, "models").apply { mkdirs() }

    private fun queryAssetLength(assetPath: String): Long {
        return runCatching {
            context.assets.openFd(assetPath).use { it.length }
        }.getOrElse {
            runCatching {
                context.assets.open(assetPath).use { inp ->
                    val buf = ByteArray(64 * 1024)
                    var total = 0L
                    while (true) {
                        val n = inp.read(buf)
                        if (n <= 0) break
                        total += n
                    }
                    total
                }
            }.getOrDefault(0L)
        }
    }

    private fun getAvailableFilesDirBytes(): Long = runCatching {
        val stat = StatFs(context.filesDir.absolutePath)
        stat.availableBytes
    }.getOrDefault(Long.MAX_VALUE)

    private fun ensureModelFileOnDisk(): File? {
        val target = File(modelDir(), MODEL_FILENAME)
        if (target.exists() && target.length() > MIN_MODEL_BYTES) {
            return target
        }
        val expectedLen = queryAssetLength(MODEL_ASSET_NAME)
        val freeBytes = getAvailableFilesDirBytes()
        val effectiveFree = if (freeBytes >= MIN_FREE_STORAGE_BYTES) {
            maxOf(freeBytes, OnnxModelStore.MIN_FREE_STORAGE_BYTES)
        } else freeBytes
        return when (
            val res = OnnxModelStore.extractStreamAtomically(
                targetFile = target,
                expectedBytes = expectedLen,
                minValidBytes = MIN_MODEL_BYTES,
                availableFreeBytes = effectiveFree
            ) {
                context.assets.open(MODEL_ASSET_NAME)
            }
        ) {
            is OnnxModelStore.ExtractResult.Ready -> res.file
            is OnnxModelStore.ExtractResult.Failed -> {
                _status.value = EngineStatus(false, detail = res.reason)
                null
            }
        }
    }

    private fun ensureSession(): OrtSession? = synchronized(lock) {
        if (ortSession != null) return ortSession
        if (initFailed) return null

        val modelFile = ensureModelFileOnDisk()
        if (modelFile == null) {
            initFailed = true
            if (_status.value.detail == "Checking asset...") {
                _status.value = EngineStatus(false, detail = "Asset missing ($MODEL_ASSET_NAME)")
            }
            return null
        }

        val sizeMb = String.format("%.1f MB", modelFile.length() / (1024.0 * 1024.0))
        val env = runCatching { OrtEnvironment.getEnvironment() }.getOrElse { err ->
            initFailed = true
            _status.value = EngineStatus(false, detail = "ORT env error: ${err.javaClass.simpleName}")
            return null
        }

        val createdSession = runCatching {
            val created = OrtSessionFactory.createAcceleratedOptions(intraOpThreads = 4, preferXnnpack = true)
            created.options.use { opts ->
                val session = env.createSession(modelFile.absolutePath, opts)
                backendLabel = created.backendLabel
                session
            }
        }.getOrElse {
            runCatching {
                val created = OrtSessionFactory.createCpuOnlyOptions(intraOpThreads = 4)
                created.options.use { opts ->
                    val session = env.createSession(modelFile.absolutePath, opts)
                    backendLabel = created.backendLabel
                    session
                }
            }.getOrElse { err ->
                initFailed = true
                val msg = err.message?.take(48) ?: err.javaClass.simpleName
                _status.value = EngineStatus(false, detail = "Init failed: $msg")
                return null
            }
        }

        inputName = createdSession.inputNames.firstOrNull { it.contains("pixel") }
            ?: createdSession.inputNames.firstOrNull()
            ?: "pixel_values"
        outputName = createdSession.outputNames.firstOrNull { it.contains("depth") }
            ?: createdSession.outputNames.firstOrNull()
            ?: "predicted_depth"
        ortEnv = env
        ortSession = createdSession
        _status.value = EngineStatus(
            isNeuralActive = true,
            detail = "Warm ($sizeMb, $backendLabel)",
            backendLabel = backendLabel
        )
        return createdSession
    }

    /**
     * Runs warm reusable Depth Anything V2 Small INT8 inference on an ALREADY upright RGB bitmap
     * at exact multiples of 14 (`252×336` for 3:4 portrait, `336×252` for 4:3 landscape).
     */
    suspend fun estimateDepth(
        uprightSource: Bitmap,
        targetW: Int,
        targetH: Int,
        longEdgeInput: Int = DEFAULT_LONG_EDGE
    ): RelativeDepthMap? = withContext(Dispatchers.Default) {
        val tPre0 = System.nanoTime()
        val (inW, inH) = computeInputSize(uprightSource.width, uprightSource.height, longEdgeInput)

        val scaled = if (uprightSource.width == inW && uprightSource.height == inH) {
            uprightSource
        } else {
            Bitmap.createScaledBitmap(uprightSource, inW, inH, true)
        }
        val pixels = IntArray(inW * inH)
        scaled.getPixels(pixels, 0, inW, 0, 0, inW, inH)
        if (scaled !== uprightSource && !scaled.isRecycled) scaled.recycle()

        val inputArray = packRgbImageNetChw(pixels, inW, inH)
        val preprocessMs = ((System.nanoTime() - tPre0) / 1_000_000L).coerceAtLeast(0L)
        val shape = longArrayOf(1L, 3L, inH.toLong(), inW.toLong())
        val tInf0 = System.nanoTime()

        // Keep session warm across shots (synchronized solely around ORT session access).
        synchronized(lock) {
            val session = ensureSession() ?: return@withContext null
            val env = ortEnv ?: return@withContext null
            try {
                OnnxTensor.createTensor(env, FloatBuffer.wrap(inputArray), shape).use { inputTensor ->
                    session.run(mapOf(inputName to inputTensor)).use { results ->
                        val inferMs = ((System.nanoTime() - tInf0) / 1_000_000L).coerceAtLeast(1L)
                        val tPost0 = System.nanoTime()

                        val outTensor = (results.get(outputName).orElse(results[0])) as? OnnxTensor
                            ?: return@use null
                        val outShape = outTensor.info.shape
                        val outH = if (outShape.size >= 2) outShape[outShape.size - 2].toInt().coerceAtLeast(1) else inH
                        val outW = if (outShape.size >= 1) outShape[outShape.size - 1].toInt().coerceAtLeast(1) else inW

                        val fb = outTensor.floatBuffer.duplicate().apply { rewind() }
                        val rawCount = outW * outH
                        if (fb.remaining() < rawCount) return@use null
                        val rawDepth = FloatArray(rawCount)
                        fb.get(rawDepth, 0, rawCount)

                        val normalized = normalizePercentile2To98(rawDepth)
                        val resized = if (outW == targetW && outH == targetH) {
                            normalized
                        } else {
                            upsampleBilinear(normalized, outW, outH, targetW, targetH)
                        }
                        val postMs = ((System.nanoTime() - tPost0) / 1_000_000L).coerceAtLeast(0L)
                        _status.value = EngineStatus(
                            isNeuralActive = true,
                            detail = "Warm (${inW}×${inH}, $backendLabel, ${inferMs}ms)",
                            backendLabel = backendLabel
                        )
                        return@withContext RelativeDepthMap(
                            values = resized,
                            width = targetW,
                            height = targetH,
                            inferenceMs = inferMs,
                            preprocessMs = preprocessMs,
                            postprocessMs = postMs,
                            backendLabel = backendLabel,
                            inputWidth = inW,
                            inputHeight = inH
                        )
                    }
                }
            } catch (t: Throwable) {
                val msg = t.message?.take(48) ?: t.javaClass.simpleName
                _status.value = EngineStatus(
                    isNeuralActive = false,
                    detail = "Inference error: $msg",
                    backendLabel = backendLabel
                )
            }
        }
        null
    }

    fun close() = synchronized(lock) {
        runCatching { ortSession?.close() }
        ortSession = null
        ortEnv = null
    }

    companion object {
        const val MODEL_ASSET_NAME = "models/depth_anything_v2_small_int8.onnx"
        const val MODEL_FILENAME = "depth_anything_v2_small_int8.onnx"
        const val MODEL_DISPLAY_NAME = "DA-V2 Small INT8"
        const val DEFAULT_LONG_EDGE = 336
        private const val MIN_MODEL_BYTES = 20_000_000L
        private const val MIN_FREE_STORAGE_BYTES = 100L * 1024L * 1024L

        /**
         * Exact multiple-of-14 aspect-preserving input size:
         * - `3:4` portrait -> `(252, 336)` -> tensor shape `[1, 3, 336, 252]`
         * - `4:3` landscape -> `(336, 252)` -> tensor shape `[1, 3, 252, 336]`
         */
        fun computeInputSize(srcW: Int, srcH: Int, targetLongEdge: Int = DEFAULT_LONG_EDGE): Pair<Int, Int> {
            val safeLong = ((targetLongEdge.coerceIn(224, 518) + 7) / 14) * 14
            val w = srcW.coerceAtLeast(1)
            val h = srcH.coerceAtLeast(1)
            return if (h >= w) {
                val aspect = w.toFloat() / h.toFloat()
                val inW = (((safeLong * aspect).toInt() + 7) / 14 * 14).coerceIn(140, safeLong)
                inW to safeLong
            } else {
                val aspect = h.toFloat() / w.toFloat()
                val inH = (((safeLong * aspect).toInt() + 7) / 14 * 14).coerceIn(140, safeLong)
                safeLong to inH
            }
        }

        /**
         * Packs ARGB pixels into RGB NCHW `FloatArray` with ImageNet normalization
         * (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
         */
        fun packRgbImageNetChw(pixels: IntArray, width: Int, height: Int): FloatArray {
            val planeSize = width * height
            val out = FloatArray(3 * planeSize)
            val inv255 = 1f / 255f
            val invStdR = 1f / 0.229f
            val invStdG = 1f / 0.224f
            val invStdB = 1f / 0.225f
            for (i in 0 until planeSize) {
                val c = pixels[i]
                val r = ((c ushr 16) and 0xFF) * inv255
                val g = ((c ushr 8) and 0xFF) * inv255
                val b = (c and 0xFF) * inv255
                out[i] = (r - 0.485f) * invStdR
                out[planeSize + i] = (g - 0.456f) * invStdG
                out[planeSize * 2 + i] = (b - 0.406f) * invStdB
            }
            return out
        }

        internal fun normalizePercentile2To98(raw: FloatArray): FloatArray {
            if (raw.isEmpty()) return FloatArray(0)
            val sampleStep = (raw.size / 4096).coerceAtLeast(1)
            val sampleCount = (raw.size + sampleStep - 1) / sampleStep
            val samples = FloatArray(sampleCount)
            var sIdx = 0
            var i = 0
            while (i < raw.size && sIdx < sampleCount) {
                val v = raw[i]
                samples[sIdx++] = if (v.isFinite()) v else 0f
                i += sampleStep
            }
            samples.sort(0, sIdx)
            val pLow = samples[(sIdx * 0.02f).toInt().coerceIn(0, (sIdx - 1).coerceAtLeast(0))]
            val pHigh = samples[(sIdx * 0.98f).toInt().coerceIn(0, (sIdx - 1).coerceAtLeast(0))]
            val span = (pHigh - pLow).coerceAtLeast(1e-4f)
            val invSpan = 1f / span
            return FloatArray(raw.size) { j ->
                val v = raw[j]
                if (v.isFinite()) ((v - pLow) * invSpan).coerceIn(0f, 1f) else 0f
            }
        }

        internal fun upsampleBilinear(src: FloatArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): FloatArray {
            val out = FloatArray(dstW * dstH)
            val xRatio = (srcW - 1).toFloat() / (dstW - 1).coerceAtLeast(1)
            val yRatio = (srcH - 1).toFloat() / (dstH - 1).coerceAtLeast(1)
            for (y in 0 until dstH) {
                val gy = y * yRatio
                val y0 = gy.toInt()
                val y1 = (y0 + 1).coerceAtMost(srcH - 1)
                val fy = gy - y0
                val dRow = y * dstW
                val s0 = y0 * srcW
                val s1 = y1 * srcW
                for (x in 0 until dstW) {
                    val gx = x * xRatio
                    val x0 = gx.toInt()
                    val x1 = (x0 + 1).coerceAtMost(srcW - 1)
                    val fx = gx - x0
                    val top = src[s0 + x0] + (src[s0 + x1] - src[s0 + x0]) * fx
                    val bot = src[s1 + x0] + (src[s1 + x1] - src[s1 + x0]) * fx
                    out[dRow + x] = top + (bot - top) * fy
                }
            }
            return out
        }
    }
}

package com.velaraw.camera.portrait

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import com.velaraw.camera.ml.OnnxModelStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer

/**
 * 100% offline quantized Depth Anything V2 Small (ONNX Runtime INT8 dynamic quantization).
 *
 * - Model bundled in `app/src/main/assets/depth_anything_v2_small_q8.onnx` (26 MB, Apache 2.0).
 * - Copies once to `noBackupFilesDir` so ORT memory-maps the graph without duplicating 26MB on heap.
 * - Tries XNNPACK first; if the device/ORT graph rejects XNNPACK, cleanly retries standard ARM64 CPU.
 * - Exposes live diagnostic status for Settings -> SENSOR TELEMETRY.
 * - Normalizes raw disparity with robust 2nd–98th percentile clamping (1.0 = near, 0.0 = far).
 */
class MonocularDepthEstimator(private val context: Context) {

    data class RelativeDepthMap(
        val values: FloatArray,
        val width: Int,
        val height: Int,
        val inferenceMs: Long,
        val preprocessMs: Long = 0L,
        val postprocessMs: Long = 0L,
        val backendLabel: String = "CPU"
    )

    data class EngineStatus(
        val isNeuralActive: Boolean = false,
        val modelName: String = MODEL_DISPLAY_NAME,
        val detail: String = "Checking asset...",
        val backendLabel: String = "CPU"
    ) {
        fun formatTelemetry(): String {
            return if (isNeuralActive) {
                "Neural ($modelName) · $detail"
            } else {
                "Fallback (ML Kit) · $detail"
            }
        }
    }

    private val lock = Any()
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var inputName: String = "pixel_values"
    @Volatile private var backendLabel: String = "CPU"
    private var initFailed: Boolean = false

    private val _status = MutableStateFlow(EngineStatus())
    val status: StateFlow<EngineStatus> = _status.asStateFlow()

    val currentBackendLabel: String
        get() = backendLabel

    /**
     * Verifies asset existence and initializes the ONNX Runtime session on a background thread
     * so Settings -> SENSOR TELEMETRY reports verified neural status immediately.
     */
    suspend fun warmupAndReportStatus(): EngineStatus = withContext(Dispatchers.IO) {
        ensureSession()
        _status.value
    }

    private fun ensureSession(): OrtSession? = synchronized(lock) {
        if (ortSession != null) return ortSession
        if (initFailed) return null

        val modelFile = ensureModelFileOnDisk()
        if (modelFile == null) {
            initFailed = true
            _status.value = EngineStatus(
                isNeuralActive = false,
                detail = "Asset missing or invalid ($MODEL_ASSET_NAME)"
            )
            return null
        }

        val sizeMb = String.format("%.1f MB", modelFile.length() / (1024.0 * 1024.0))
        val env = runCatching { OrtEnvironment.getEnvironment() }.getOrElse { err ->
            initFailed = true
            _status.value = EngineStatus(
                isNeuralActive = false,
                detail = "ORT env error: ${err.javaClass.simpleName}"
            )
            return null
        }

        // Attempt 1: XNNPACK + ALL_OPT (fast on Snapdragon 695 ARM64 NEON when ops are supported).
        val xnnAttempt = runCatching {
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
                setInterOpNumThreads(1)
                addXnnpack(emptyMap())
            }
            val session = env.createSession(modelFile.absolutePath, opts)
            backendLabel = "XNNPACK"
            session
        }

        val createdSession = xnnAttempt.getOrElse {
            // Attempt 2: Standard CPU ORT backend (handles DynamicQuantizeLinear graphs cleanly on all HALs).
            val cpuAttempt = runCatching {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                    setIntraOpNumThreads(4)
                    setInterOpNumThreads(1)
                }
                val session = env.createSession(modelFile.absolutePath, opts)
                backendLabel = "CPU"
                session
            }
            cpuAttempt.getOrElse { err ->
                initFailed = true
                val msg = err.message?.take(48) ?: err.javaClass.simpleName
                _status.value = EngineStatus(
                    isNeuralActive = false,
                    detail = "Init failed: $msg"
                )
                return null
            }
        }

        inputName = createdSession.inputNames.firstOrNull() ?: "pixel_values"
        ortEnv = env
        ortSession = createdSession
        _status.value = EngineStatus(
            isNeuralActive = true,
            detail = "Loaded ($sizeMb, $backendLabel)",
            backendLabel = backendLabel
        )
        return createdSession
    }

    private fun ensureModelFileOnDisk(): File? {
        val target = File(context.noBackupFilesDir, MODEL_ASSET_NAME)
        if (target.exists() && target.length() > MIN_MODEL_BYTES) {
            return target
        }
        val tmp = File(context.noBackupFilesDir, "$MODEL_ASSET_NAME.tmp")
        return runCatching {
            context.assets.open(MODEL_ASSET_NAME).use { input ->
                tmp.outputStream().buffered(64 * 1024).use { output ->
                    input.copyTo(output)
                }
            }
            if (tmp.length() <= MIN_MODEL_BYTES) {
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
     * Runs on-device Depth Anything V2 inference on an ALREADY upright RGB bitmap,
     * preserving true aspect ratio rounded to ViT patch-14 multiples, using verified RGB NCHW
     * ImageNet normalization, and bilinearly resizing D(x, y) to exact `(targetW, targetH)`.
     */
    suspend fun estimateDepth(
        uprightSource: Bitmap,
        targetW: Int,
        targetH: Int,
        longEdgeInput: Int = 350
    ): RelativeDepthMap? = withContext(Dispatchers.Default) {
        val tPre0 = System.nanoTime()
        val srcW = uprightSource.width.coerceAtLeast(1)
        val srcH = uprightSource.height.coerceAtLeast(1)
        val safeLong = ((longEdgeInput.coerceIn(224, 392) + 7) / 14) * 14
        val scale = safeLong.toFloat() / maxOf(srcW, srcH).toFloat()
        val inW = (((srcW * scale).toInt().coerceAtLeast(140) + 7) / 14) * 14
        val inH = (((srcH * scale).toInt().coerceAtLeast(140) + 7) / 14) * 14

        val scaled = Bitmap.createScaledBitmap(uprightSource, inW, inH, true)
        val pixels = IntArray(inW * inH)
        scaled.getPixels(pixels, 0, inW, 0, 0, inW, inH)
        if (scaled !== uprightSource && !scaled.isRecycled) scaled.recycle()

        // Explicit RGB NCHW ImageNet normalization (mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]).
        val planeSize = inW * inH
        val inputArray = FloatArray(3 * planeSize)
        val inv255 = 1f / 255f
        val invStdR = 1f / 0.229f
        val invStdG = 1f / 0.224f
        val invStdB = 1f / 0.225f

        for (i in 0 until planeSize) {
            val c = pixels[i]
            val r = ((c shr 16) and 0xFF) * inv255
            val g = ((c shr 8) and 0xFF) * inv255
            val b = (c and 0xFF) * inv255
            inputArray[i] = (r - 0.485f) * invStdR
            inputArray[planeSize + i] = (g - 0.456f) * invStdG
            inputArray[planeSize * 2 + i] = (b - 0.406f) * invStdB
        }
        val preprocessMs = ((System.nanoTime() - tPre0) / 1_000_000L).coerceAtLeast(0L)

        val shape = longArrayOf(1L, 3L, inH.toLong(), inW.toLong())
        val tInf0 = System.nanoTime()

        OnnxModelStore.globalCoordinator.runExclusiveSession {
            val session = ensureSession() ?: return@runExclusiveSession null
            val env = ortEnv ?: return@runExclusiveSession null
            try {
                val result = runCatching {
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(inputArray), shape).use { inputTensor ->
                        session.run(mapOf(inputName to inputTensor)).use { results ->
                            val inferMs = ((System.nanoTime() - tInf0) / 1_000_000L).coerceAtLeast(1L)
                            val tPost0 = System.nanoTime()

                            val outTensor = results.get(0) as? OnnxTensor ?: return@use null
                            val outShape = outTensor.info.shape
                            val outH = if (outShape.size >= 2) outShape[outShape.size - 2].toInt().coerceAtLeast(1) else inH
                            val outW = if (outShape.size >= 1) outShape[outShape.size - 1].toInt().coerceAtLeast(1) else inW

                            val fb = outTensor.floatBuffer
                            fb.rewind()
                            val rawCount = outW * outH
                            if (fb.remaining() < rawCount) return@use null
                            val rawDepth = FloatArray(rawCount)
                            fb.get(rawDepth, 0, rawCount)

                            // Depth Anything V2 outputs inverse depth / disparity (higher = closer).
                            val normalized = normalizePercentile2To98(rawDepth)
                            val resized = if (outW == targetW && outH == targetH) {
                                normalized
                            } else {
                                upsampleBilinear(normalized, outW, outH, targetW, targetH)
                            }
                            val postMs = ((System.nanoTime() - tPost0) / 1_000_000L).coerceAtLeast(0L)
                            val totalMs = preprocessMs + inferMs + postMs
                            _status.value = EngineStatus(
                                isNeuralActive = true,
                                detail = "Active ($backendLabel, ${inferMs}ms inf / ${totalMs}ms tot)",
                                backendLabel = backendLabel
                            )
                            RelativeDepthMap(
                                values = resized,
                                width = targetW,
                                height = targetH,
                                inferenceMs = inferMs,
                                preprocessMs = preprocessMs,
                                postprocessMs = postMs,
                                backendLabel = backendLabel
                            )
                        }
                    }
                }
                result.getOrElse { err ->
                    val msg = err.message?.take(48) ?: err.javaClass.simpleName
                    _status.value = EngineStatus(
                        isNeuralActive = false,
                        detail = "Inference error: $msg",
                        backendLabel = backendLabel
                    )
                    null
                }
            } finally {
                // Close immediately so at most 1 ONNX session is ever live across the whole app.
                close()
            }
        }
    }

    /**
     * Robust 2nd–98th percentile normalization mapping relative disparity to [0..1]
     * (1.0 = nearest foreground, 0.0 = farthest background) to prevent outlier squashing.
     */
    private fun normalizePercentile2To98(raw: FloatArray): FloatArray {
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

        val out = FloatArray(raw.size)
        for (j in raw.indices) {
            val v = raw[j]
            out[j] = if (v.isFinite()) ((v - pLow) * invSpan).coerceIn(0f, 1f) else 0f
        }
        return out
    }

    private fun upsampleBilinear(src: FloatArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): FloatArray {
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

    fun close() = synchronized(lock) {
        runCatching { ortSession?.close() }
        ortSession = null
        ortEnv = null
    }

    companion object {
        const val MODEL_ASSET_NAME = "depth_anything_v2_small_q8.onnx"
        const val MODEL_DISPLAY_NAME = "Depth Anything V2 Small Q8"
        private const val MIN_MODEL_BYTES = 10_000_000L
    }
}

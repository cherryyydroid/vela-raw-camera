package com.velaraw.camera.portrait

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer

/**
 * 100% offline quantized Depth Anything V2 Small (ONNX Runtime INT8 dynamic quantization).
 *
 * - Model bundled in `app/src/main/assets/depth_anything_v2_small_q8.onnx` (26 MB, Apache 2.0).
 * - Copies once to `noBackupFilesDir` so ORT memory-maps the graph without duplicating 26MB on heap.
 * - Runs on dynamic 3:4 / 4:3 patch-aligned resolution (`266×350` / `350×266`, multiples of 14)
 *   using XNNPACK/ARM64 CPU threads tuned for Snapdragon 695.
 * - Returns a smooth normalized relative depth map D(x, y) in [0f..1f] where 1.0 = closest,
 *   0.0 = farthest (using robust 1st–99th percentile normalization).
 */
class MonocularDepthEstimator(private val context: Context) {

    data class RelativeDepthMap(
        val values: FloatArray,
        val width: Int,
        val height: Int
    )

    private val lock = Any()
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var inputName: String = "pixel_values"
    private var initFailed: Boolean = false

    private fun ensureSession(): OrtSession? = synchronized(lock) {
        if (ortSession != null) return ortSession
        if (initFailed) return null

        return runCatching {
            val modelFile = ensureModelFileOnDisk() ?: return null
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
                setInterOpNumThreads(1)
                // Enable XNNPACK for fast ARM64 NEON execution; safely skip NNAPI on DynamicQuantizeLinear ops.
                runCatching { addXnnpack(emptyMap()) }
            }
            val session = env.createSession(modelFile.absolutePath, opts)
            inputName = session.inputNames.firstOrNull() ?: "pixel_values"
            ortEnv = env
            ortSession = session
            session
        }.getOrElse {
            initFailed = true
            null
        }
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
     * Runs on-device Depth Anything V2 inference and bilinearly resizes D(x, y) to `(targetW, targetH)`.
     */
    suspend fun estimateDepth(
        source: Bitmap,
        targetW: Int,
        targetH: Int
    ): RelativeDepthMap? = withContext(Dispatchers.Default) {
        val session = ensureSession() ?: return@withContext null
        val env = ortEnv ?: return@withContext null

        // Patch-aligned 3:4 / 4:3 input dimensions (multiples of 14 inside 256..384 sweet spot).
        val isPortrait = source.height >= source.width
        val inW = if (isPortrait) 266 else 350
        val inH = if (isPortrait) 350 else 266

        val scaled = Bitmap.createScaledBitmap(source, inW, inH, true)
        val pixels = IntArray(inW * inH)
        scaled.getPixels(pixels, 0, inW, 0, 0, inW, inH)
        if (scaled !== source && !scaled.isRecycled) scaled.recycle()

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

        val shape = longArrayOf(1L, 3L, inH.toLong(), inW.toLong())

        synchronized(lock) {
            runCatching {
                OnnxTensor.createTensor(env, FloatBuffer.wrap(inputArray), shape).use { inputTensor ->
                    session.run(mapOf(inputName to inputTensor)).use { results ->
                        val outTensor = results.get(0) as? OnnxTensor ?: return@use null
                        val outInfo = outTensor.info.shape
                        val outH: Int
                        val outW: Int
                        if (outInfo.size >= 3) {
                            outH = outInfo[outInfo.size - 2].toInt().coerceAtLeast(1)
                            outW = outInfo[outInfo.size - 1].toInt().coerceAtLeast(1)
                        } else {
                            outH = inH
                            outW = inW
                        }

                        val fb = outTensor.floatBuffer
                        fb.rewind()
                        val rawCount = outW * outH
                        if (fb.remaining() < rawCount) return@use null
                        val rawDepth = FloatArray(rawCount)
                        fb.get(rawDepth, 0, rawCount)

                        val normalized = normalizeRobust(rawDepth)
                        val resized = if (outW == targetW && outH == targetH) {
                            normalized
                        } else {
                            upsampleBilinear(normalized, outW, outH, targetW, targetH)
                        }
                        RelativeDepthMap(resized, targetW, targetH)
                    }
                }
            }.getOrNull()
        }
    }

    /**
     * Robust 1st–99th percentile normalization mapping relative disparity to [0..1]
     * (1.0 = nearest foreground, 0.0 = farthest background) without outlier squashing.
     */
    private fun normalizeRobust(raw: FloatArray): FloatArray {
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
        val pLow = samples[(sIdx * 0.01f).toInt().coerceIn(0, (sIdx - 1).coerceAtLeast(0))]
        val pHigh = samples[(sIdx * 0.99f).toInt().coerceIn(0, (sIdx - 1).coerceAtLeast(0))]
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
        // OrtEnvironment is a process-wide singleton; keep it alive safely.
        ortEnv = null
    }

    companion object {
        const val MODEL_ASSET_NAME = "depth_anything_v2_small_q8.onnx"
        private const val MIN_MODEL_BYTES = 10_000_000L
    }
}

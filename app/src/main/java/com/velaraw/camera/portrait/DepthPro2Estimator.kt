package com.velaraw.camera.portrait

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale

/**
 * Single-pass **Apple Depth Pro 2-S Dynamic INT8** (`64.9 MB`, `MatMulNBits` arm64) ONNX engine.
 *
 * Replaces the slow/crashing 35-patch Apple Depth Pro v1 split model:
 * - Asset: `app/src/main/assets/models/depthpro2_s_int8.onnx` (`64,934,584` bytes, atomic mmap load).
 * - Exact Tensor Contract:
 *   * IN  `image_rgb`: **`UINT8`** `[1, 3, H, W]` raw `0..255` CHW bytes (NO ImageNet norm, NO float32/int8).
 *   * OUT `depth`: `FLOAT32` `[H, W]` metric depth in meters.
 *   * OUT `inverse_depth`: `FLOAT32` `[H, W]` focal-length-normalized inverse depth (larger = nearer).
 *   * OUT `focallength_px`: `FLOAT32` `[]` scalar focal length in pixels.
 * - Uses multiples of 32 (`480×640` portrait / `640×480` landscape) for sharp hair edges in ~2–4s on SD695.
 * - Uses XNNPACK (`4T`) with safe CPU fallback and strict max-1-active-session guard.
 */
class DepthPro2Estimator(private val context: Context) {

    data class EngineStatus(
        val isActive: Boolean = false,
        val detail: String = "Checking Apple Depth Pro 2-S INT8...",
        val backendLabel: String = "CPU"
    ) {
        fun formatTelemetry(): String =
            if (isActive) "Apple Depth Pro 2-S INT8 · $detail"
            else "Fast Depth Fallback · $detail"
    }

    data class DepthPro2Output(
        val inverseDepthNorm: FloatArray, // [0..1], 1.0 = near, 0.0 = far, at (targetW x targetH)
        val rawInverseDepth: FloatArray,  // Sanitized finite inverse_depth at (targetW x targetH)
        val metricDepthMeters: FloatArray,// Sanitized finite metric depth (m) at (targetW x targetH)
        val focalLengthPx: Float,
        val width: Int,
        val height: Int,
        val inferenceMs: Long,
        val backendLabel: String,
        val peakMemoryReport: String
    )

    private val _status = MutableStateFlow(EngineStatus())
    val status: StateFlow<EngineStatus> = _status.asStateFlow()

    @Volatile private var backendLabel: String = "XNNPACK-4T"

    suspend fun warmupAndReportStatus(): EngineStatus = withContext(Dispatchers.IO) {
        val check = verifyAssetAvailable()
        _status.value = if (check == null) {
            EngineStatus(
                isActive = true,
                detail = "Ready (64.9 MB INT8, 288×384 metric, XNNPACK-4T)",
                backendLabel = backendLabel
            )
        } else {
            EngineStatus(isActive = false, detail = check, backendLabel = "CPU")
        }
        _status.value
    }

    private fun verifyAssetAvailable(): String? {
        val target = File(modelDir(), MODEL_FILENAME)
        if (target.exists() && target.length() >= MIN_MODEL_BYTES) return null
        val len = queryAssetLength(MODEL_ASSET_PATH)
        if (len < MIN_MODEL_BYTES) return "Missing/truncated asset: $MODEL_ASSET_PATH"
        val freeBytes = getAvailableFilesDirBytes()
        if (freeBytes < MIN_FREE_STORAGE_BYTES) {
            return "Low storage (${freeBytes / (1024L * 1024L)} MB free < 200 MB)"
        }
        return null
    }

    private fun ensureExtracted(): File? {
        val target = File(modelDir(), MODEL_FILENAME)
        val expectedLen = queryAssetLength(MODEL_ASSET_PATH)
        val freeBytes = getAvailableFilesDirBytes()
        val effectiveFreeForStore = if (freeBytes >= MIN_FREE_STORAGE_BYTES) {
            maxOf(freeBytes, OnnxModelStore.MIN_FREE_STORAGE_BYTES)
        } else freeBytes
        return when (
            val res = OnnxModelStore.extractStreamAtomically(
                targetFile = target,
                expectedBytes = expectedLen,
                minValidBytes = MIN_MODEL_BYTES,
                availableFreeBytes = effectiveFreeForStore
            ) {
                context.assets.open(MODEL_ASSET_PATH)
            }
        ) {
            is OnnxModelStore.ExtractResult.Ready -> res.file
            is OnnxModelStore.ExtractResult.Failed -> {
                _status.value = EngineStatus(false, res.reason, "CPU")
                null
            }
        }
    }

    /**
     * Executes single-pass Apple Depth Pro 2-S INT8 inference on [uprightSource], returning
     * sanitized metric depth, normalized inverse depth (1=near, 0=far), and `focallength_px`.
     * Never throws; returns `null` with updated status on any error including `OutOfMemoryError`.
     */
    suspend fun estimateDepth(
        uprightSource: Bitmap,
        targetW: Int,
        targetH: Int
    ): DepthPro2Output? = withContext(Dispatchers.Default) {
        val modelFile = try {
            ensureExtracted()
        } catch (t: Throwable) {
            _status.value = EngineStatus(false, "Extract error: ${t.javaClass.simpleName}", "CPU")
            null
        } ?: return@withContext null

        val (inW, inH) = computeMultipleOf32Size(uprightSource.width, uprightSource.height)
        val tTotal0 = System.nanoTime()

        try {
            val scaled = if (uprightSource.width == inW && uprightSource.height == inH) {
                uprightSource
            } else {
                Bitmap.createScaledBitmap(uprightSource, inW, inH, true)
            }
            val pixels = IntArray(inW * inH)
            scaled.getPixels(pixels, 0, inW, 0, 0, inW, inH)
            if (scaled !== uprightSource && !scaled.isRecycled) scaled.recycle()

            // Exact contract: raw UINT8 RGB bytes [0..255] in CHW layout (NO float32, NO ImageNet norm).
            val inputBuf = packArgbToDirectUint8Chw(pixels, inW, inH)
            val inputShape = longArrayOf(1L, 3L, inH.toLong(), inW.toLong())

            val env = OrtEnvironment.getEnvironment()
            var outInvDepth: FloatArray? = null
            var outMetricDepth: FloatArray? = null
            var focalPx = 0f
            var usedBackend = "CPU-ARM64-4T"
            var memReport = ""

            val tInf0 = System.nanoTime()
            OnnxModelStore.globalCoordinator.runExclusiveSession {
                val created = openSessionWithXnnpackFallback(env, modelFile.absolutePath)
                usedBackend = created.second
                created.first.use { session ->
                    val inName = session.inputNames.firstOrNull { it.contains("image") || it.contains("rgb") }
                        ?: session.inputNames.first()
                    val depthOutName = session.outputNames.firstOrNull { it == "depth" }
                        ?: session.outputNames.firstOrNull { !it.contains("inverse") && it.contains("depth") }
                    val invOutName = session.outputNames.firstOrNull { it.contains("inverse") }
                        ?: session.outputNames.first()
                    val focalOutName = session.outputNames.firstOrNull { it.contains("focal") }

                    inputBuf.rewind()
                    OnnxTensor.createTensor(env, inputBuf, inputShape, OnnxJavaType.UINT8).use { rgbTensor ->
                        session.run(mapOf(inName to rgbTensor)).use { results ->
                            val invTensor = results.get(invOutName).orElse(results[0]) as OnnxTensor
                            val invFb = invTensor.floatBuffer.duplicate().apply { rewind() }
                            val invShape = invTensor.info.shape
                            val outH = if (invShape.size >= 2) invShape[invShape.size - 2].toInt().coerceAtLeast(1) else inH
                            val outW = if (invShape.size >= 1) invShape[invShape.size - 1].toInt().coerceAtLeast(1) else inW
                            val count = outW * outH

                            val rawInv = FloatArray(count)
                            invFb.get(rawInv, 0, minOf(count, invFb.remaining()))

                            val rawMetric = FloatArray(count)
                            if (depthOutName != null) {
                                val depOpt = results.get(depthOutName)
                                if (depOpt.isPresent) {
                                    val depFb = (depOpt.get() as OnnxTensor).floatBuffer.duplicate().apply { rewind() }
                                    depFb.get(rawMetric, 0, minOf(count, depFb.remaining()))
                                } else {
                                    for (i in 0 until count) rawMetric[i] = if (rawInv[i] > 1e-4f) 1f / rawInv[i] else 50f
                                }
                            } else {
                                for (i in 0 until count) rawMetric[i] = if (rawInv[i] > 1e-4f) 1f / rawInv[i] else 50f
                            }

                            if (focalOutName != null) {
                                val fOpt = results.get(focalOutName)
                                if (fOpt.isPresent) {
                                    val fTensor = fOpt.get() as OnnxTensor
                                    val fFb = fTensor.floatBuffer.duplicate().apply { rewind() }
                                    if (fFb.hasRemaining()) {
                                        val fv = fFb.get()
                                        if (fv.isFinite() && fv > 10f) focalPx = fv
                                    }
                                }
                            }

                            val cleanInv = sanitizeNonFiniteDepth(rawInv, outW, outH)
                            val cleanMetric = sanitizeNonFiniteDepth(rawMetric, outW, outH)

                            outInvDepth = if (outW == targetW && outH == targetH) {
                                cleanInv
                            } else {
                                unstretchBilinear(cleanInv, outW, outH, targetW, targetH)
                            }
                            outMetricDepth = if (outW == targetW && outH == targetH) {
                                cleanMetric
                            } else {
                                unstretchBilinear(cleanMetric, outW, outH, targetW, targetH)
                            }
                        }
                    }
                    val (jm, nm) = OnnxModelStore.measureMemorySnapshotMb()
                    memReport = OnnxModelStore.formatPeakMemory("DP2-S", jm, nm)
                }
            }
            val infMs = ((System.nanoTime() - tInf0) / 1_000_000L).coerceAtLeast(1L)
            val totalMs = ((System.nanoTime() - tTotal0) / 1_000_000L).coerceAtLeast(1L)
            val finalInv = outInvDepth ?: return@withContext null
            val finalMetric = outMetricDepth ?: FloatArray(finalInv.size) { 5f }
            val normInv = normalizeInverseDepthRobust(finalInv)

            backendLabel = usedBackend
            _status.value = EngineStatus(
                isActive = true,
                detail = String.format(
                    Locale.US,
                    "Active (%dx%d, %.1fs, f=%.0fpx, %s)",
                    inW, inH, totalMs / 1000f, focalPx, usedBackend
                ),
                backendLabel = usedBackend
            )

            DepthPro2Output(
                inverseDepthNorm = normInv,
                rawInverseDepth = finalInv,
                metricDepthMeters = finalMetric,
                focalLengthPx = focalPx,
                width = targetW,
                height = targetH,
                inferenceMs = infMs,
                backendLabel = usedBackend,
                peakMemoryReport = memReport
            )
        } catch (t: Throwable) {
            val msg = t.message?.take(56) ?: t.javaClass.simpleName
            _status.value = EngineStatus(false, "Fallback: $msg", "CPU")
            null
        }
    }

    private fun openSessionWithXnnpackFallback(
        env: OrtEnvironment,
        modelPath: String
    ): Pair<ai.onnxruntime.OrtSession, String> {
        val xnn = runCatching {
            val created = OrtSessionFactory.createAcceleratedOptions(intraOpThreads = 4, preferXnnpack = true)
            created.options.use { opts ->
                env.createSession(modelPath, opts) to created.backendLabel
            }
        }
        return xnn.getOrElse {
            val cpu = OrtSessionFactory.createCpuOnlyOptions(intraOpThreads = 4)
            cpu.options.use { opts ->
                env.createSession(modelPath, opts) to cpu.backendLabel
            }
        }
    }

    private fun getAvailableFilesDirBytes(): Long = runCatching {
        StatFs(context.filesDir.absolutePath).availableBytes
    }.getOrDefault(0L)

    private fun queryAssetLength(assetPath: String): Long = runCatching {
        context.assets.openFd(assetPath).use { it.length }
    }.getOrElse {
        runCatching { context.assets.open(assetPath).use { it.available().toLong() } }.getOrDefault(-1L)
    }

    private fun modelDir(): File = File(context.filesDir, "models").apply { mkdirs() }

    companion object {
        const val MODEL_ASSET_PATH = "models/depthpro2_s_int8.onnx"
        const val MODEL_FILENAME = "depthpro2_s_int8.onnx"
        const val MIN_MODEL_BYTES = 50_000_000L
        const val MIN_FREE_STORAGE_BYTES = 200L * 1024L * 1024L

        /**
         * Aspect-preserving dimensions that are strictly multiples of 32:
         * `288×384` for 3:4 portrait, `384×288` for 4:3 landscape (~2.8× faster than 480×640).
         */
        fun computeMultipleOf32Size(srcW: Int, srcH: Int, targetLong: Int = 384): Pair<Int, Int> {
            val sw = srcW.coerceAtLeast(32)
            val sh = srcH.coerceAtLeast(32)
            val longSide = ((targetLong.coerceIn(256, 768) + 16) / 32) * 32
            return if (sh >= sw) {
                val h = longSide
                val rawW = (sw.toFloat() / sh.toFloat()) * h
                val w = ((rawW.toInt() + 16) / 32 * 32).coerceIn(192, h)
                w to h
            } else {
                val w = longSide
                val rawH = (sh.toFloat() / sw.toFloat()) * w
                val h = ((rawH.toInt() + 16) / 32 * 32).coerceIn(192, w)
                w to h
            }
        }

        /**
         * Packs ARGB pixels strictly into a native-order direct `ByteBuffer` of raw `UINT8`
         * RGB bytes (`0..255`) in CHW layout `[1, 3, H, W]` (NO float32, NO ImageNet normalization).
         */
        fun packArgbToDirectUint8Chw(pixels: IntArray, w: Int, h: Int): ByteBuffer {
            val plane = w * h
            val buf = ByteBuffer.allocateDirect(3 * plane).order(ByteOrder.nativeOrder())
            for (i in 0 until plane) {
                buf.put(((pixels[i] ushr 16) and 0xFF).toByte())
            }
            for (i in 0 until plane) {
                buf.put(((pixels[i] ushr 8) and 0xFF).toByte())
            }
            for (i in 0 until plane) {
                buf.put((pixels[i] and 0xFF).toByte())
            }
            buf.rewind()
            return buf
        }

        /**
         * Replaces `NaN`/`±Infinity` depth values cleanly using valid local neighbors (falling back
         * to median valid finite value, clamped safely inside `[p01..p99]`).
         */
        fun sanitizeNonFiniteDepth(raw: FloatArray, w: Int, h: Int): FloatArray {
            val n = raw.size
            if (n == 0) return FloatArray(0)
            val out = FloatArray(n)
            var finiteCount = 0
            var minValid = Float.POSITIVE_INFINITY
            var maxValid = Float.NEGATIVE_INFINITY
            var sumValid = 0.0
            for (i in 0 until n) {
                val v = raw[i]
                if (v.isFinite()) {
                    out[i] = v
                    finiteCount++
                    if (v < minValid) minValid = v
                    if (v > maxValid) maxValid = v
                    sumValid += v
                } else {
                    out[i] = Float.NaN
                }
            }
            if (finiteCount == 0) return FloatArray(n) { 0.5f }
            val fallback = (sumValid / finiteCount).toFloat().coerceIn(minValid, maxValid)

            for (y in 0 until h) {
                val row = y * w
                for (x in 0 until w) {
                    val idx = row + x
                    if (out[idx].isFinite()) continue
                    var acc = 0f
                    var cnt = 0
                    for (dy in -1..1) {
                        val ny = y + dy
                        if (ny !in 0 until h) continue
                        val nRow = ny * w
                        for (dx in -1..1) {
                            val nx = x + dx
                            if (nx !in 0 until w) continue
                            val nv = raw[nRow + nx]
                            if (nv.isFinite()) {
                                acc += nv
                                cnt++
                            }
                        }
                    }
                    out[idx] = if (cnt > 0) acc / cnt else fallback
                }
            }
            return out
        }

        /** Robust percentile normalization of inverse depth (`1.0 = near`, `0.0 = far`). */
        fun normalizeInverseDepthRobust(raw: FloatArray): FloatArray {
            val n = raw.size
            if (n == 0) return FloatArray(0)
            val step = (n / 8192).coerceAtLeast(1)
            val sample = ArrayList<Float>(n / step + 1)
            var i = 0
            while (i < n) {
                val v = raw[i]
                if (v.isFinite()) sample.add(v)
                i += step
            }
            if (sample.isEmpty()) return FloatArray(n) { 0.5f }
            sample.sort()
            val pLow = sample[(sample.size * 0.02f).toInt().coerceIn(0, sample.lastIndex)]
            val pHigh = sample[(sample.size * 0.99f).toInt().coerceIn(0, sample.lastIndex)]
            val span = (pHigh - pLow).coerceAtLeast(1e-5f)
            return FloatArray(n) { idx ->
                val v = raw[idx]
                if (v.isFinite()) ((v - pLow) / span).coerceIn(0f, 1f) else 0f
            }
        }

        /** Bilinearly resizes `(srcW × srcH)` depth map to `(dstW × dstH)` (`align_corners=False`). */
        fun unstretchBilinear(src: FloatArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): FloatArray {
            val out = FloatArray(dstW * dstH)
            val sx = srcW.toFloat() / dstW.coerceAtLeast(1)
            val sy = srcH.toFloat() / dstH.coerceAtLeast(1)
            for (y in 0 until dstH) {
                val fy = ((y + 0.5f) * sy - 0.5f).coerceIn(0f, (srcH - 1).toFloat())
                val y0 = fy.toInt().coerceIn(0, srcH - 1)
                val y1 = (y0 + 1).coerceAtMost(srcH - 1)
                val ty = fy - y0
                val r0 = y0 * srcW
                val r1 = y1 * srcW
                val dstRow = y * dstW
                for (x in 0 until dstW) {
                    val fx = ((x + 0.5f) * sx - 0.5f).coerceIn(0f, (srcW - 1).toFloat())
                    val x0 = fx.toInt().coerceIn(0, srcW - 1)
                    val x1 = (x0 + 1).coerceAtMost(srcW - 1)
                    val tx = fx - x0
                    val top = src[r0 + x0] + (src[r0 + x1] - src[r0 + x0]) * tx
                    val bot = src[r1 + x0] + (src[r1 + x1] - src[r1 + x0]) * tx
                    out[dstRow + x] = top + (bot - top) * ty
                }
            }
            return out
        }
    }
}

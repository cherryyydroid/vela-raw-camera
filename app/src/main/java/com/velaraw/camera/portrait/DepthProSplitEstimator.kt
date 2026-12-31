package com.velaraw.camera.portrait

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.os.StatFs
import com.velaraw.camera.ml.Float16Converter
import com.velaraw.camera.ml.OnnxModelStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.LongBuffer
import java.nio.channels.FileChannel
import java.util.Locale

/**
 * **Apple Depth Pro Split Mobile (`1536×1536 q4f16`)** strictly sequential 3-phase ONNX engine.
 *
 * Peak RAM safety on Snapdragon 695:
 * - Atomic streaming asset extraction to `filesDir/models/depth_pro/` (`>= 700 MB` free check).
 * - NEVER holds two ONNX `OrtSession`s open at once (guarded by [OnnxModelStore.globalCoordinator]).
 * - All `FLOAT16` tensors use pure Kotlin [Float16Converter] packed into native-order direct
 *   `ByteBuffer`s with explicit `OnnxJavaType.FLOAT16` (never `ShortBuffer`).
 * - Phase 1: `image.onnx` -> writes `image_hidden.bin` (1.1 MB) -> `close()`.
 * - Phase 2: `patch.onnx` (batch `K = 2`, auto-step down to `K = 1` on low memory) across indices
 *   `0..34` -> streams directly into pre-allocated `last.bin` (39.4 MB), `inter_a.bin` (28.2 MB),
 *   `inter_b.bin` (28.2 MB) -> `close()`.
 * - Phase 3: `decoder.onnx` reads all 4 bins via zero-copy `FileChannel.map(READ_ONLY)` direct
 *   buffers -> un-stretches `1536×1536` `inverse_depth` -> deletes temp `.bin` files -> `close()`.
 */
class DepthProSplitEstimator(private val context: Context) {

    data class EngineStatus(
        val isActive: Boolean = false,
        val detail: String = "Checking Depth Pro assets...",
        val backendLabel: String = "CPU"
    ) {
        fun formatTelemetry(): String =
            if (isActive) "Apple Depth Pro 1536px q4f16 · $detail"
            else "Fast Depth Fallback · $detail"
    }

    data class PhaseTimings(
        val imageEncoderMs: Long = 0L,
        val patchEncoderMs: Long = 0L,
        val decoderMs: Long = 0L,
        val totalMs: Long = 0L,
        val patchBatchSizeUsed: Int = 2,
        val peakMemoryReport: String = ""
    )

    data class DepthProOutput(
        val values: FloatArray,         // Normalized [0..1] (1.0 = near, 0.0 = far) at (targetW x targetH)
        val rawInverseDepth: FloatArray,// Raw un-clamped canonical inverse depth (larger = nearer) at (targetW x targetH)
        val width: Int,
        val height: Int,
        val timings: PhaseTimings,
        val backendLabel: String
    )

    private val _status = MutableStateFlow(EngineStatus())
    val status: StateFlow<EngineStatus> = _status.asStateFlow()

    @Volatile private var backendLabel: String = "CPU"

    suspend fun warmupAndReportStatus(): EngineStatus = withContext(Dispatchers.IO) {
        val check = verifyAssetsAvailable()
        _status.value = if (check == null) {
            EngineStatus(
                isActive = true,
                detail = "Ready (3 split q4f16 graphs, sequential disk-mmap)",
                backendLabel = backendLabel
            )
        } else {
            EngineStatus(isActive = false, detail = check, backendLabel = "CPU")
        }
        _status.value
    }

    private fun verifyAssetsAvailable(): String? {
        val freeBytes = getAvailableFilesDirBytes()
        for ((asset, targetName, minBytes) in MODEL_SPECS) {
            val target = File(modelDir(), targetName)
            if (target.exists() && target.length() >= minBytes) continue
            val assetLen = queryAssetLength(asset)
            if (assetLen < minBytes) return "Missing/truncated asset: $asset"
            if (freeBytes < OnnxModelStore.MIN_FREE_STORAGE_BYTES) {
                return "Low storage (${freeBytes / (1024L * 1024L)} MB free < 700 MB)"
            }
        }
        return null
    }

    private fun ensureExtracted(): Triple<File, File, File>? {
        val dir = modelDir()
        val files = ArrayList<File>(3)
        for ((asset, targetName, minBytes) in MODEL_SPECS) {
            val expectedLen = queryAssetLength(asset)
            val freeBytes = getAvailableFilesDirBytes()
            val res = OnnxModelStore.extractStreamAtomically(
                targetFile = File(dir, targetName),
                expectedBytes = expectedLen,
                minValidBytes = minBytes,
                availableFreeBytes = freeBytes
            ) {
                context.assets.open(asset)
            }
            when (res) {
                is OnnxModelStore.ExtractResult.Ready -> files.add(res.file)
                is OnnxModelStore.ExtractResult.Failed -> {
                    _status.value = EngineStatus(false, res.reason, "CPU")
                    return null
                }
            }
        }
        return Triple(files[0], files[1], files[2])
    }

    /**
     * Executes full 3-phase split Depth Pro inference on [uprightSource], checkpointing hidden
     * tensors under [workDir] and deleting patch `.bin` files immediately after decoding.
     */
    suspend fun estimateDepth(
        uprightSource: Bitmap,
        targetW: Int,
        targetH: Int,
        workDir: File
    ): DepthProOutput? = withContext(Dispatchers.Default) {
        val tTotal0 = System.nanoTime()
        val models = ensureExtracted() ?: return@withContext null
        val (imageModelFile, patchModelFile, decoderModelFile) = models
        workDir.mkdirs()

        val imageHiddenFile = File(workDir, "dp_image_hidden.bin")
        val lastFile = File(workDir, "dp_last.bin")
        val interAFile = File(workDir, "dp_inter_a.bin")
        val interBFile = File(workDir, "dp_inter_b.bin")

        var pixelBuf: ByteBuffer? = null
        val memNotes = ArrayList<String>(4)
        try {
            val env = OrtEnvironment.getEnvironment()
            // Preprocess once: stretch working RGB -> 1536x1536 CHW, (x/255 - 0.5) / 0.5, direct FLOAT16 ByteBuffer.
            val activePixelBuf = preprocessToDirectHalfChw(uprightSource)
            pixelBuf = activePixelBuf
            val pixelShape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())

            // -----------------------------------------------------------------
            // PHASE 1: image.onnx -> image_hidden.bin (1.1 MB) -> close()
            // -----------------------------------------------------------------
            val tImg0 = System.nanoTime()
            var imageHiddenBytes = IMAGE_HIDDEN_BYTES
            OnnxModelStore.globalCoordinator.runExclusiveSession {
                createOrtOptions().use { opts ->
                    env.createSession(imageModelFile.absolutePath, opts).use { session ->
                        val inName = session.inputNames.firstOrNull { it.contains("pixel") }
                            ?: session.inputNames.first()
                        val outName = session.outputNames.firstOrNull { it.contains("hidden") }
                            ?: session.outputNames.first()
                        activePixelBuf.rewind()
                        OnnxTensor.createTensor(env, activePixelBuf, pixelShape, OnnxJavaType.FLOAT16).use { pTensor ->
                            session.run(mapOf(inName to pTensor)).use { results ->
                                val outTensor = results.get(outName).orElse(results[0]) as OnnxTensor
                                val outBytes = outTensor.byteBuffer.duplicate().apply { rewind() }
                                imageHiddenBytes = outBytes.remaining().toLong()
                                writeBufferToFile(imageHiddenFile, outBytes)
                            }
                        }
                        val (jm, nm) = OnnxModelStore.measureMemorySnapshotMb()
                        memNotes.add(OnnxModelStore.formatPeakMemory("DP-Img", jm, nm))
                    }
                }
            }
            val imageMs = ((System.nanoTime() - tImg0) / 1_000_000L).coerceAtLeast(1L)

            // -----------------------------------------------------------------
            // PHASE 2: patch.onnx (K=2 or K=1 on low RAM) -> last/inter_a/inter_b -> close()
            // -----------------------------------------------------------------
            val tPatch0 = System.nanoTime()
            var batchK = if (isMemoryConstrained()) 1 else 2
            OnnxModelStore.globalCoordinator.runExclusiveSession {
                createOrtOptions().use { opts ->
                    env.createSession(patchModelFile.absolutePath, opts).use { session ->
                        val pixelName = session.inputNames.firstOrNull { it.contains("pixel") }
                            ?: session.inputNames.elementAt(0)
                        val indexName = session.inputNames.firstOrNull { it.contains("index") }
                            ?: session.inputNames.elementAt(1)
                        val lastName = session.outputNames.firstOrNull { it.contains("last") }
                            ?: session.outputNames.elementAt(0)
                        val interAName = session.outputNames.firstOrNull { it.contains("inter_a") }
                            ?: session.outputNames.elementAt(1)
                        val interBName = session.outputNames.firstOrNull { it.contains("inter_b") }
                            ?: session.outputNames.elementAt(2)

                        RandomAccessFile(lastFile, "rw").use { lastRaf ->
                            RandomAccessFile(interAFile, "rw").use { interARaf ->
                                RandomAccessFile(interBFile, "rw").use { interBRaf ->
                                    lastRaf.setLength(TOTAL_PATCHES.toLong() * PATCH_BYTES)
                                    interARaf.setLength(HIGH_RES_PATCHES.toLong() * PATCH_BYTES)
                                    interBRaf.setLength(HIGH_RES_PATCHES.toLong() * PATCH_BYTES)

                                    val lastCh = lastRaf.channel
                                    val interACh = interARaf.channel
                                    val interBCh = interBRaf.channel

                                    val idxQueue = ArrayDeque<Int>(List(TOTAL_PATCHES) { it })
                                    while (idxQueue.isNotEmpty()) {
                                        if (batchK > 1 && isMemoryConstrained()) batchK = 1
                                        val takeCount = minOf(batchK, idxQueue.size)
                                        val patchIndices = LongArray(takeCount) { idxQueue.removeFirst().toLong() }

                                        activePixelBuf.rewind()
                                        OnnxTensor.createTensor(env, activePixelBuf, pixelShape, OnnxJavaType.FLOAT16).use { pTensor ->
                                            OnnxTensor.createTensor(env, LongBuffer.wrap(patchIndices), longArrayOf(takeCount.toLong())).use { iTensor ->
                                                session.run(mapOf(pixelName to pTensor, indexName to iTensor)).use { results ->
                                                    val lastOut = (results.get(lastName).orElse(results[0]) as OnnxTensor).byteBuffer.duplicate().apply { rewind() }
                                                    val aOut = (results.get(interAName).orElse(results[1]) as OnnxTensor).byteBuffer.duplicate().apply { rewind() }
                                                    val bOut = (results.get(interBName).orElse(results[2]) as OnnxTensor).byteBuffer.duplicate().apply { rewind() }

                                                    for (b in 0 until takeCount) {
                                                        val pIdx = patchIndices[b].toInt()
                                                        val sliceStart = b * PATCH_BYTES.toInt()
                                                        writeSlice(lastCh, pIdx.toLong() * PATCH_BYTES, lastOut, sliceStart, PATCH_BYTES.toInt())
                                                        if (pIdx < HIGH_RES_PATCHES) {
                                                            writeSlice(interACh, pIdx.toLong() * PATCH_BYTES, aOut, sliceStart, PATCH_BYTES.toInt())
                                                            writeSlice(interBCh, pIdx.toLong() * PATCH_BYTES, bOut, sliceStart, PATCH_BYTES.toInt())
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        val (jm, nm) = OnnxModelStore.measureMemorySnapshotMb()
                        memNotes.add(OnnxModelStore.formatPeakMemory("DP-Patch(K=$batchK)", jm, nm))
                    }
                }
            }
            val patchMs = ((System.nanoTime() - tPatch0) / 1_000_000L).coerceAtLeast(1L)

            // Release 13.5 MB pixel input buffer before decoding to minimize peak native memory.
            pixelBuf.clear()
            pixelBuf = null

            // -----------------------------------------------------------------
            // PHASE 3: decoder.onnx (FileChannel.map zero-heap-copy) -> 1536x1536 inverse_depth -> close()
            // -----------------------------------------------------------------
            val tDec0 = System.nanoTime()
            val invDepth1536 = FloatArray(INPUT_SIZE * INPUT_SIZE)
            OnnxModelStore.globalCoordinator.runExclusiveSession {
                createOrtOptions().use { opts ->
                    env.createSession(decoderModelFile.absolutePath, opts).use { session ->
                        val lastIn = session.inputNames.firstOrNull { it.contains("last") } ?: "last"
                        val interAIn = session.inputNames.firstOrNull { it.contains("inter_a") } ?: "inter_a"
                        val interBIn = session.inputNames.firstOrNull { it.contains("inter_b") } ?: "inter_b"
                        val hidIn = session.inputNames.firstOrNull { it.contains("hidden") } ?: "image_hidden"
                        val outName = session.outputNames.firstOrNull { it.contains("depth") }
                            ?: session.outputNames.first()

                        RandomAccessFile(lastFile, "r").use { lRaf ->
                            RandomAccessFile(interAFile, "r").use { aRaf ->
                                RandomAccessFile(interBFile, "r").use { bRaf ->
                                    RandomAccessFile(imageHiddenFile, "r").use { hRaf ->
                                        val lMap = lRaf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, lRaf.length()).order(ByteOrder.nativeOrder())
                                        val aMap = aRaf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, aRaf.length()).order(ByteOrder.nativeOrder())
                                        val bMap = bRaf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, bRaf.length()).order(ByteOrder.nativeOrder())
                                        val hMap = hRaf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, hRaf.length()).order(ByteOrder.nativeOrder())
                                        val tokens = (imageHiddenBytes / (1024L * 2L)).coerceAtLeast(1L)

                                        OnnxTensor.createTensor(env, lMap, longArrayOf(TOTAL_PATCHES.toLong(), tokens, 1024L), OnnxJavaType.FLOAT16).use { tLast ->
                                            OnnxTensor.createTensor(env, aMap, longArrayOf(HIGH_RES_PATCHES.toLong(), tokens, 1024L), OnnxJavaType.FLOAT16).use { tA ->
                                                OnnxTensor.createTensor(env, bMap, longArrayOf(HIGH_RES_PATCHES.toLong(), tokens, 1024L), OnnxJavaType.FLOAT16).use { tB ->
                                                    OnnxTensor.createTensor(env, hMap, longArrayOf(1L, tokens, 1024L), OnnxJavaType.FLOAT16).use { tH ->
                                                        val feeds = mapOf(
                                                            lastIn to tLast,
                                                            interAIn to tA,
                                                            interBIn to tB,
                                                            hidIn to tH
                                                        )
                                                        session.run(feeds).use { results ->
                                                            val outTensor = results.get(outName).orElse(results[0]) as OnnxTensor
                                                            val outBuf = outTensor.byteBuffer.duplicate().order(ByteOrder.nativeOrder()).apply { rewind() }
                                                            val n = minOf(invDepth1536.size, outBuf.remaining() / 2)
                                                            for (i in 0 until n) {
                                                                val v = Float16Converter.halfBitsToFloat(outBuf.getShort())
                                                                invDepth1536[i] = if (v.isFinite()) v else 0f
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        val (jm, nm) = OnnxModelStore.measureMemorySnapshotMb()
                        memNotes.add(OnnxModelStore.formatPeakMemory("DP-Dec", jm, nm))
                    }
                }
            }
            val decMs = ((System.nanoTime() - tDec0) / 1_000_000L).coerceAtLeast(1L)

            // Immediately delete ~97 MB patch checkpoints before SAM 2.1 loads.
            lastFile.delete()
            interAFile.delete()
            interBFile.delete()
            imageHiddenFile.delete()

            // Un-stretch inverse_depth back to portrait working dimensions with sky-spike-safe percentile clamp.
            val rawUnstretched = unstretchBilinear(invDepth1536, INPUT_SIZE, INPUT_SIZE, targetW, targetH)
            val normDepth = normalizeInverseDepthRobust(rawUnstretched)
            val totalMs = ((System.nanoTime() - tTotal0) / 1_000_000L).coerceAtLeast(1L)

            _status.value = EngineStatus(
                isActive = true,
                detail = String.format(Locale.US, "Active (K=%d, %.1fs total, %s)", batchK, totalMs / 1000f, backendLabel),
                backendLabel = backendLabel
            )

            DepthProOutput(
                values = normDepth,
                rawInverseDepth = rawUnstretched,
                width = targetW,
                height = targetH,
                timings = PhaseTimings(
                    imageEncoderMs = imageMs,
                    patchEncoderMs = patchMs,
                    decoderMs = decMs,
                    totalMs = totalMs,
                    patchBatchSizeUsed = batchK,
                    peakMemoryReport = memNotes.joinToString(" | ")
                ),
                backendLabel = backendLabel
            )
        } catch (t: Throwable) {
            lastFile.delete(); interAFile.delete(); interBFile.delete(); imageHiddenFile.delete()
            _status.value = EngineStatus(false, "Runtime fallback: ${t.message?.take(48) ?: t.javaClass.simpleName}", "CPU")
            null
        } finally {
            pixelBuf = null
            lastFile.delete(); interAFile.delete(); interBFile.delete(); imageHiddenFile.delete()
        }
    }

    private fun createOrtOptions(): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(4)
            setInterOpNumThreads(1)
            backendLabel = "CPU-ARM64"
        }
    }

    private fun preprocessToDirectHalfChw(src: Bitmap): ByteBuffer {
        val scaled = if (src.width == INPUT_SIZE && src.height == INPUT_SIZE) {
            src
        } else {
            Bitmap.createScaledBitmap(src, INPUT_SIZE, INPUT_SIZE, true)
        }
        val plane = INPUT_SIZE * INPUT_SIZE
        val buf = Float16Converter.allocateDirectHalfBuffer(3 * plane)
        val rowPx = IntArray(INPUT_SIZE)
        val scale = 2f / 255f

        // Pack channel-by-channel using a single 1536-px row buffer (~6KB heap, zero 9MB IntArray).
        for (c in 0..2) {
            val shift = when (c) {
                0 -> 16
                1 -> 8
                else -> 0
            }
            for (y in 0 until INPUT_SIZE) {
                scaled.getPixels(rowPx, 0, INPUT_SIZE, 0, y, INPUT_SIZE, 1)
                for (x in 0 until INPUT_SIZE) {
                    val v = ((rowPx[x] ushr shift) and 0xFF) * scale - 1.0f
                    buf.putShort(Float16Converter.floatToClampedHalfBits(v))
                }
            }
        }
        if (scaled !== src && !scaled.isRecycled) scaled.recycle()
        buf.rewind()
        return buf
    }

    private fun isMemoryConstrained(): Boolean {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return false
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val availMb = mi.availMem / (1024L * 1024L)
        return mi.lowMemory || availMb in 1..900
    }

    private fun getAvailableFilesDirBytes(): Long = runCatching {
        StatFs(context.filesDir.absolutePath).availableBytes
    }.getOrDefault(0L)

    private fun queryAssetLength(assetPath: String): Long = runCatching {
        context.assets.openFd(assetPath).use { it.length }
    }.getOrElse {
        runCatching {
            context.assets.open(assetPath).use { it.available().toLong() }
        }.getOrDefault(-1L)
    }

    private fun modelDir(): File = File(context.filesDir, "models/depth_pro").apply { mkdirs() }

    private fun writeBufferToFile(file: File, src: ByteBuffer) {
        val dup = src.duplicate()
        RandomAccessFile(file, "rw").use { raf ->
            raf.setLength(dup.remaining().toLong())
            val ch = raf.channel
            while (dup.hasRemaining()) {
                ch.write(dup)
            }
        }
    }

    private fun writeSlice(ch: FileChannel, dstPos: Long, src: ByteBuffer, srcOffset: Int, len: Int) {
        val dup = src.duplicate()
        dup.position(srcOffset)
        dup.limit(srcOffset + len)
        ch.position(dstPos)
        while (dup.hasRemaining()) {
            ch.write(dup)
        }
    }

    companion object {
        const val INPUT_SIZE = 1536
        const val TOTAL_PATCHES = 35
        const val HIGH_RES_PATCHES = 25
        private const val PATCH_TOKENS = 577
        private const val HIDDEN_DIM = 1024
        private const val PATCH_BYTES = PATCH_TOKENS.toLong() * HIDDEN_DIM.toLong() * 2L
        private const val IMAGE_HIDDEN_BYTES = PATCH_BYTES

        private val MODEL_SPECS = listOf(
            Triple("models/depth_pro/image.onnx", "image.onnx", 150_000_000L),
            Triple("models/depth_pro/patch.onnx", "patch.onnx", 150_000_000L),
            Triple("models/depth_pro/decoder.onnx", "decoder.onnx", 60_000_000L)
        )

        /** Generates contiguous patch index batches covering `0 until totalPatches` for batch size `K`. */
        fun buildPatchBatches(totalPatches: Int = TOTAL_PATCHES, batchSize: Int = 2): List<LongArray> {
            val k = batchSize.coerceIn(1, 4)
            val out = ArrayList<LongArray>((totalPatches + k - 1) / k)
            var i = 0
            while (i < totalPatches) {
                val n = minOf(k, totalPatches - i)
                out.add(LongArray(n) { (i + it).toLong() })
                i += n
            }
            return out
        }

        /** Bilinearly un-stretches `1536×1536` depth map to `(dstW × dstH)` (`align_corners=False`). */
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

        /**
         * Robustly normalizes canonical inverse depth (larger = nearer) to `[0..1]`, guarding against
         * sky spikes (1st percentile) while preserving close foreground occluders (99.6th percentile).
         */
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
            if (sample.isEmpty()) return FloatArray(n)
            sample.sort()
            val pLow = sample[(sample.size * 0.015f).toInt().coerceIn(0, sample.lastIndex)]
            val pHigh = sample[(sample.size * 0.996f).toInt().coerceIn(0, sample.lastIndex)]
            val span = (pHigh - pLow).coerceAtLeast(1e-5f)
            return FloatArray(n) { idx ->
                val v = raw[idx]
                if (v.isFinite()) ((v - pLow) / span).coerceIn(0f, 1f) else 0f
            }
        }
    }
}

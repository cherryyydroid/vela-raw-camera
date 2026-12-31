package com.velaraw.camera.portrait

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.os.StatFs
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
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import java.util.Locale
import kotlin.math.exp

/**
 * **Meta SAM 2.1 Hiera-Small (FP32, If-nodes pre-simplified)** universal tap-to-focus segmenter.
 *
 * Strictly sequential 2-phase lifecycle (Snapdragon 695 RAM safe):
 * - Atomic streaming extraction to `filesDir/models/sam2.1_small/` (`>= 700 MB` free check).
 * - Phase 1: `encoder.onnx` (138 MB) on stretched `1024×1024` ImageNet-normalized RGB -> writes
 *   `image_embed` (4 MB), `high_res_feats_0` (8 MB), `high_res_feats_1` (4 MB) to disk -> `close()`.
 * - Phase 2: `decoder.onnx` (16.5 MB) with stretched tap prompt `(u*1024, v*1024)` (`label=1`) +
 *   3 negative background prompts (`label=0`) from farther Apple Depth Pro `inverse_depth` ->
 *   picks highest-IoU candidate (with stability check) among the 3 `256×256` masks -> bilinearly
 *   un-stretches (`align_corners=False`) back to working portrait aspect ratio -> `close()` + delete bins.
 */
class Sam2SmallSegmenter(private val context: Context) {

    data class EngineStatus(
        val isActive: Boolean = false,
        val detail: String = "Checking SAM 2.1 Small assets...",
        val backendLabel: String = "CPU"
    ) {
        fun formatTelemetry(): String =
            if (isActive) "SAM 2.1 Hiera-Small · $detail" else "Fallback (ML Kit) · $detail"
    }

    data class SegmentationOutput(
        val probabilityMask: FloatArray,
        val width: Int,
        val height: Int,
        val encoderMs: Long,
        val decoderMs: Long,
        val positivePromptNorm: Pair<Float, Float>,
        val negativePromptsNorm: List<Pair<Float, Float>>,
        val bestIou: Float,
        val stabilityScore: Float,
        val backendLabel: String,
        val peakMemoryReport: String
    ) {
        val totalMs: Long get() = encoderMs + decoderMs
    }

    private val _status = MutableStateFlow(EngineStatus())
    val status: StateFlow<EngineStatus> = _status.asStateFlow()

    @Volatile private var backendLabel: String = "CPU-ARM64"

    suspend fun warmupAndReportStatus(): EngineStatus = withContext(Dispatchers.IO) {
        val check = verifyAssetsAvailable()
        _status.value = if (check == null) {
            EngineStatus(isActive = true, detail = "Ready (FP32 split, 154.5 MB sequential)", backendLabel = backendLabel)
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
            val len = queryAssetLength(asset)
            if (len < minBytes) return "Missing/truncated asset: $asset"
            if (freeBytes < OnnxModelStore.MIN_FREE_STORAGE_BYTES) {
                return "Low storage (${freeBytes / (1024L * 1024L)} MB free < 700 MB)"
            }
        }
        return null
    }

    private fun ensureExtracted(): Pair<File, File>? {
        val dir = modelDir()
        val files = ArrayList<File>(2)
        for ((asset, targetName, minBytes) in MODEL_SPECS) {
            val res = OnnxModelStore.extractStreamAtomically(
                targetFile = File(dir, targetName),
                expectedBytes = queryAssetLength(asset),
                minValidBytes = minBytes,
                availableFreeBytes = getAvailableFilesDirBytes()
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
        return files[0] to files[1]
    }

    suspend fun segmentWithPrompt(
        uprightSource: Bitmap,
        positiveNorm: Pair<Float, Float>,
        negativeNorms: List<Pair<Float, Float>>,
        targetW: Int,
        targetH: Int,
        workDir: File
    ): SegmentationOutput? = withContext(Dispatchers.Default) {
        val (encFile, decFile) = ensureExtracted() ?: return@withContext null
        workDir.mkdirs()

        val embFile = File(workDir, "sam2_embed.bin")
        val f0File = File(workDir, "sam2_hr0.bin")
        val f1File = File(workDir, "sam2_hr1.bin")
        val memNotes = ArrayList<String>(2)

        try {
            val env = OrtEnvironment.getEnvironment()
            // 1. Stretch RGB directly to 1024x1024 (NO letterboxing) with ImageNet normalization.
            val imgBuf = preprocessStretchedImageNet(uprightSource)
            val imgShape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())

            // -----------------------------------------------------------------
            // PHASE 1: encoder.onnx -> disk embeddings (16 MB total) -> close()
            // -----------------------------------------------------------------
            val tEnc0 = System.nanoTime()
            var embShape = longArrayOf(1L, 256L, 64L, 64L)
            var f0Shape = longArrayOf(1L, 32L, 256L, 256L)
            var f1Shape = longArrayOf(1L, 64L, 128L, 128L)

            OnnxModelStore.globalCoordinator.runExclusiveSession {
                val (session, usedEp) = openSessionWithXnnpackFallback(env, encFile.absolutePath)
                backendLabel = usedEp
                session.use { s ->
                    val inName = s.inputNames.firstOrNull { it.contains("image") }
                        ?: s.inputNames.first()
                    val embOutName = s.outputNames.firstOrNull { it.contains("embed") } ?: "image_embed"
                    val f0OutName = s.outputNames.firstOrNull { it.contains("0") } ?: "high_res_feats_0"
                    val f1OutName = s.outputNames.firstOrNull { it.contains("1") } ?: "high_res_feats_1"

                    imgBuf.rewind()
                    OnnxTensor.createTensor(env, imgBuf, imgShape).use { imgTensor ->
                        s.run(mapOf(inName to imgTensor)).use { results ->
                            val tEmb = results.get(embOutName).orElse(results[2]) as OnnxTensor
                            val tF0 = results.get(f0OutName).orElse(results[0]) as OnnxTensor
                            val tF1 = results.get(f1OutName).orElse(results[1]) as OnnxTensor
                            embShape = tEmb.info.shape
                            f0Shape = tF0.info.shape
                            f1Shape = tF1.info.shape
                            writeFloatBytes(embFile, tEmb.byteBuffer)
                            writeFloatBytes(f0File, tF0.byteBuffer)
                            writeFloatBytes(f1File, tF1.byteBuffer)
                        }
                    }
                    val (jm, nm) = OnnxModelStore.measureMemorySnapshotMb()
                    memNotes.add(OnnxModelStore.formatPeakMemory("SAM2-Enc($usedEp)", jm, nm))
                }
            }
            val encMs = ((System.nanoTime() - tEnc0) / 1_000_000L).coerceAtLeast(1L)

            // -----------------------------------------------------------------
            // PHASE 2: decoder.onnx -> 3×256×256 logits + IoU -> pick best + un-stretch -> close()
            // -----------------------------------------------------------------
            val tDec0 = System.nanoTime()
            val allPoints = listOf(positiveNorm) + negativeNorms.take(3)
            val numPts = allPoints.size
            val coordsBuf = ByteBuffer.allocateDirect(numPts * 2 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            val labelsBuf = ByteBuffer.allocateDirect(numPts * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            for ((idx, pt) in allPoints.withIndex()) {
                val (sx, sy) = mapNormToStretched1024(pt.first, pt.second)
                coordsBuf.put(sx)
                coordsBuf.put(sy)
                labelsBuf.put(if (idx == 0) 1.0f else 0.0f)
            }
            coordsBuf.rewind()
            labelsBuf.rewind()

            val zeroMaskBuf = ByteBuffer.allocateDirect(MASK_RES * MASK_RES * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            val hasMaskBuf = FloatBuffer.wrap(floatArrayOf(0.0f))

            val chosenMask256 = FloatArray(MASK_RES * MASK_RES)
            var bestIou = 0f
            var bestStability = 0f

            OnnxModelStore.globalCoordinator.runExclusiveSession {
                val (session, usedEp) = openSessionWithXnnpackFallback(env, decFile.absolutePath)
                backendLabel = usedEp
                session.use { session ->
                        val embIn = session.inputNames.firstOrNull { it.contains("embed") } ?: "image_embed"
                        val f0In = session.inputNames.firstOrNull { it.contains("0") } ?: "high_res_feats_0"
                        val f1In = session.inputNames.firstOrNull { it.contains("1") } ?: "high_res_feats_1"
                        val ptsIn = session.inputNames.firstOrNull { it.contains("coord") } ?: "point_coords"
                        val lblIn = session.inputNames.firstOrNull { it.contains("label") } ?: "point_labels"
                        val mskIn = session.inputNames.firstOrNull { it.contains("mask_input") } ?: "mask_input"
                        val hasMskIn = session.inputNames.firstOrNull { it.contains("has_mask") } ?: "has_mask_input"
                        val masksOutName = session.outputNames.firstOrNull { it.contains("mask") } ?: "masks"
                        val iouOutName = session.outputNames.firstOrNull { it.contains("iou") } ?: "iou_predictions"

                        RandomAccessFile(embFile, "r").use { eRaf ->
                            RandomAccessFile(f0File, "r").use { f0Raf ->
                                RandomAccessFile(f1File, "r").use { f1Raf ->
                                    val eBuf = eRaf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, eRaf.length()).order(ByteOrder.nativeOrder()).asFloatBuffer()
                                    val f0Buf = f0Raf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, f0Raf.length()).order(ByteOrder.nativeOrder()).asFloatBuffer()
                                    val f1Buf = f1Raf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, f1Raf.length()).order(ByteOrder.nativeOrder()).asFloatBuffer()

                                    OnnxTensor.createTensor(env, eBuf, embShape).use { tEmb ->
                                        OnnxTensor.createTensor(env, f0Buf, f0Shape).use { tF0 ->
                                            OnnxTensor.createTensor(env, f1Buf, f1Shape).use { tF1 ->
                                                OnnxTensor.createTensor(env, coordsBuf, longArrayOf(1L, numPts.toLong(), 2L)).use { tCoords ->
                                                    OnnxTensor.createTensor(env, labelsBuf, longArrayOf(1L, numPts.toLong())).use { tLabels ->
                                                        OnnxTensor.createTensor(env, zeroMaskBuf, longArrayOf(1L, 1L, MASK_RES.toLong(), MASK_RES.toLong())).use { tMask ->
                                                            OnnxTensor.createTensor(env, hasMaskBuf, longArrayOf(1L)).use { tHasMask ->
                                                                val feeds = mapOf(
                                                                    embIn to tEmb,
                                                                    f0In to tF0,
                                                                    f1In to tF1,
                                                                    ptsIn to tCoords,
                                                                    lblIn to tLabels,
                                                                    mskIn to tMask,
                                                                    hasMskIn to tHasMask
                                                                )
                                                                session.run(feeds).use { results ->
                                                                    val masksTensor = results.get(masksOutName).orElse(results[0]) as OnnxTensor
                                                                    val iouTensor = results.get(iouOutName).orElse(results[1]) as OnnxTensor
                                                                    val mBuf = masksTensor.floatBuffer.duplicate().apply { rewind() }
                                                                    val iBuf = iouTensor.floatBuffer.duplicate().apply { rewind() }
                                                                    val numCandidates = iouTensor.info.shape.lastOrNull()?.toInt()?.coerceIn(1, 4) ?: 3
                                                                    val planeSize = MASK_RES * MASK_RES
                                                                    val allMasks = FloatArray(numCandidates * planeSize)
                                                                    mBuf.get(allMasks, 0, minOf(allMasks.size, mBuf.remaining()))
                                                                    val ious = FloatArray(numCandidates) { idx ->
                                                                        if (idx < iBuf.remaining()) iBuf.get(idx) else 0f
                                                                    }

                                                                    val pick = selectBestMaskCandidate(allMasks, ious, numCandidates, planeSize)
                                                                    bestIou = ious[pick.first]
                                                                    bestStability = pick.second
                                                                    val base = pick.first * planeSize
                                                                    for (p in 0 until planeSize) {
                                                                        val logit = allMasks[base + p]
                                                                        chosenMask256[p] = (1f / (1f + exp(-logit.coerceIn(-16f, 16f)))).coerceIn(0f, 1f)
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
                            }
                        }
                        val (jm, nm) = OnnxModelStore.measureMemorySnapshotMb()
                        memNotes.add(OnnxModelStore.formatPeakMemory("SAM2-Dec($usedEp)", jm, nm))
                }
            }
            val decMs = ((System.nanoTime() - tDec0) / 1_000_000L).coerceAtLeast(1L)

            embFile.delete(); f0File.delete(); f1File.delete()

            // Un-stretch 256×256 continuous probability map back to exact working portrait aspect ratio.
            val unstretched = unstretchMaskAlignCornersFalse(chosenMask256, MASK_RES, MASK_RES, targetW, targetH)
            val totalMs = encMs + decMs
            _status.value = EngineStatus(
                isActive = true,
                detail = String.format(Locale.US, "Active (IoU %.2f, %.1fs, %s)", bestIou, totalMs / 1000f, backendLabel),
                backendLabel = backendLabel
            )

            SegmentationOutput(
                probabilityMask = unstretched,
                width = targetW,
                height = targetH,
                encoderMs = encMs,
                decoderMs = decMs,
                positivePromptNorm = positiveNorm,
                negativePromptsNorm = negativeNorms.take(3),
                bestIou = bestIou,
                stabilityScore = bestStability,
                backendLabel = backendLabel,
                peakMemoryReport = memNotes.joinToString(" | ")
            )
        } catch (t: Throwable) {
            embFile.delete(); f0File.delete(); f1File.delete()
            _status.value = EngineStatus(false, "Runtime fallback: ${t.message?.take(48) ?: t.javaClass.simpleName}", "CPU")
            null
        } finally {
            embFile.delete(); f0File.delete(); f1File.delete()
        }
    }

    private fun openSessionWithXnnpackFallback(
        env: OrtEnvironment,
        modelPath: String
    ): Pair<OrtSession, String> {
        val xnn = runCatching {
            val created = com.velaraw.camera.ml.OrtSessionFactory.createAcceleratedOptions(intraOpThreads = 4, preferXnnpack = true)
            created.options.use { opts ->
                env.createSession(modelPath, opts) to created.backendLabel
            }
        }
        return xnn.getOrElse {
            val cpu = com.velaraw.camera.ml.OrtSessionFactory.createCpuOnlyOptions(intraOpThreads = 4)
            cpu.options.use { opts ->
                env.createSession(modelPath, opts) to cpu.backendLabel
            }
        }
    }

    /** Stretches [src] directly to `1024×1024` CHW normalized by ImageNet mean/std (no letterboxing). */
    private fun preprocessStretchedImageNet(src: Bitmap): FloatBuffer {
        val scaled = if (src.width == INPUT_SIZE && src.height == INPUT_SIZE) {
            src
        } else {
            Bitmap.createScaledBitmap(src, INPUT_SIZE, INPUT_SIZE, true)
        }
        val plane = INPUT_SIZE * INPUT_SIZE
        val buf = ByteBuffer.allocateDirect(3 * plane * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val rowPx = IntArray(INPUT_SIZE)
        val means = floatArrayOf(0.485f, 0.456f, 0.406f)
        val invStds = floatArrayOf(1f / 0.229f, 1f / 0.224f, 1f / 0.225f)
        val inv255 = 1f / 255f

        for (c in 0..2) {
            val shift = when (c) { 0 -> 16; 1 -> 8; else -> 0 }
            val m = means[c]
            val invS = invStds[c]
            for (y in 0 until INPUT_SIZE) {
                scaled.getPixels(rowPx, 0, INPUT_SIZE, 0, y, INPUT_SIZE, 1)
                for (x in 0 until INPUT_SIZE) {
                    val v = (((rowPx[x] ushr shift) and 0xFF) * inv255 - m) * invS
                    buf.put(v)
                }
            }
        }
        if (scaled !== src && !scaled.isRecycled) scaled.recycle()
        buf.rewind()
        return buf
    }

    private fun writeFloatBytes(file: File, src: ByteBuffer) {
        val dup = src.duplicate().apply { rewind() }
        RandomAccessFile(file, "rw").use { raf ->
            raf.setLength(dup.remaining().toLong())
            val ch = raf.channel
            while (dup.hasRemaining()) {
                ch.write(dup)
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

    private fun modelDir(): File = File(context.filesDir, "models/sam2.1_small").apply { mkdirs() }

    companion object {
        const val INPUT_SIZE = 1024
        const val MASK_RES = 256
        private val MODEL_SPECS = listOf(
            Triple("models/sam2.1_small/encoder.onnx", "encoder.onnx", 120_000_000L),
            Triple("models/sam2.1_small/decoder.onnx", "decoder.onnx", 12_000_000L)
        )

        /** Maps normalized working-frame `(u, v)` directly to stretched `1024×1024` prompt coords. */
        fun mapNormToStretched1024(normX: Float, normY: Float): Pair<Float, Float> =
            (normX.coerceIn(0.01f, 0.99f) * INPUT_SIZE.toFloat()) to
                (normY.coerceIn(0.01f, 0.99f) * INPUT_SIZE.toFloat())

        /**
         * Bilinearly un-stretches `256×256` continuous mask map back to portrait aspect ratio
         * using exact PyTorch `align_corners=False` pixel-center mapping.
         */
        fun unstretchMaskAlignCornersFalse(
            src: FloatArray,
            srcW: Int,
            srcH: Int,
            dstW: Int,
            dstH: Int
        ): FloatArray {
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
                    out[dstRow + x] = (top + (bot - top) * ty).coerceIn(0f, 1f)
                }
            }
            return out
        }

        /**
         * Selects the best SAM 2.1 mask candidate by predicted IoU weighted with SAM 2 mask stability
         * (`area(logit > +1.0) / area(logit > -1.0)`).
         */
        fun selectBestMaskCandidate(
            allMasks: FloatArray,
            ious: FloatArray,
            numCandidates: Int,
            planeSize: Int
        ): Pair<Int, Float> {
            var bestIdx = 0
            var bestScore = -1f
            var bestStab = 0f
            for (c in 0 until numCandidates) {
                val base = c * planeSize
                var hi = 0
                var lo = 0
                for (p in 0 until planeSize step 4) {
                    val logit = allMasks[base + p]
                    if (logit > -1.0f) lo++
                    if (logit > 1.0f) hi++
                }
                val stab = if (lo > 8) hi.toFloat() / lo.toFloat() else 0.0f
                val iou = ious.getOrElse(c) { 0f }.coerceIn(0f, 1f)
                // Primary rank = predicted IoU; subtle stability tie-breaker favors crisp non-bleeding edges.
                val combined = iou * 0.85f + stab * 0.15f
                if (combined > bestScore) {
                    bestScore = combined
                    bestIdx = c
                    bestStab = stab
                }
            }
            return bestIdx to bestStab
        }

        /**
         * Selects up to [maxPoints] spatially spread negative background prompts (`label=0`) from
         * Apple Depth Pro / DA-V2 pixels significantly farther than the tapped prompt's depth.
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
            val farThresh = (zPos - 0.15f).coerceAtLeast(0.02f)

            val regions = listOf(
                (0.08f to 0.30f) to (0.08f to 0.30f),
                (0.70f to 0.92f) to (0.08f to 0.30f),
                (0.08f to 0.25f) to (0.42f to 0.68f),
                (0.75f to 0.92f) to (0.42f to 0.68f)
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
                        val dx = x.toFloat() / w - positiveNorm.first
                        val dy = y.toFloat() / h - positiveNorm.second
                        if (d < minD && d <= farThresh && dx * dx + dy * dy > 0.04f) {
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

        /** Auto-selects the primary subject prompt when no user tap occurred (face center or nearest salient peak). */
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
    }
}

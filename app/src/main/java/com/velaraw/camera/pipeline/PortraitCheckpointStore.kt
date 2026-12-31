package com.velaraw.camera.pipeline

import android.content.Context
import com.velaraw.camera.color.LumoColorEngine
import com.velaraw.camera.portrait.PortraitDepthEngine
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream

/**
 * Manages internal cache disk checkpoints keyed by `jobId` so Android 14 WorkManager restarts
 * resume immediately without repeating Sabre Bayer MFSR, ONNX depth, or EdgeSAM segmentation.
 * Automatically purged on job completion or cancellation.
 */
object PortraitCheckpointStore {

    private const val DEPTH_MAGIC = 0x56445033 // "VDP3" v5 (Parallel ML Kit + DA-V2 INT8 / DP2-S 288x384)
    private const val MATTE_MAGIC = 0x564D4154 // "VMAT"
    private const val WB_MAGIC = 0x56574238    // "VWB8" (48-zone 6x8 spatial WB grid)

    fun jobDir(context: Context, jobId: String): File =
        File(File(context.cacheDir, "vela_checkpoints"), jobId).also { it.mkdirs() }

    fun mergedRgbFile(context: Context, jobId: String): File =
        File(jobDir(context, jobId), "merged_rgb.bin")

    fun depthFile(context: Context, jobId: String): File =
        File(jobDir(context, jobId), "depth_map.bin")

    fun matteFile(context: Context, jobId: String): File =
        File(jobDir(context, jobId), "alpha_matte.bin")

    fun wbZonesFile(context: Context, jobId: String): File =
        File(jobDir(context, jobId), "wb_48zone.bin")

    fun clearJob(context: Context, jobId: String) {
        runCatching {
            File(File(context.cacheDir, "vela_checkpoints"), jobId).deleteRecursively()
        }
    }

    fun saveWbGrid(context: Context, jobId: String, grid: LumoColorEngine.SpatialWbGrid) {
        runCatching {
            val f = wbZonesFile(context, jobId)
            val tmp = File(f.parentFile, "${f.name}.tmp")
            DataOutputStream(BufferedOutputStream(FileOutputStream(tmp), 4096)).use { out ->
                out.writeInt(WB_MAGIC)
                out.writeInt(grid.cols)
                out.writeInt(grid.rows)
                out.writeInt(grid.minCctK)
                out.writeInt(grid.maxCctK)
                out.writeBoolean(grid.isMixedLighting)
                writeFloatArray(out, grid.rResidualGain)
                writeFloatArray(out, grid.bResidualGain)
                writeFloatArray(out, grid.cctKelvin)
                writeFloatArray(out, grid.confidence)
            }
            if (!tmp.renameTo(f)) {
                tmp.copyTo(f, overwrite = true)
                tmp.delete()
            }
        }
    }

    fun loadWbGrid(context: Context, jobId: String): LumoColorEngine.SpatialWbGrid? = runCatching {
        val f = wbZonesFile(context, jobId)
        if (!f.exists()) return null
        DataInputStream(BufferedInputStream(FileInputStream(f), 4096)).use { inp ->
            if (inp.readInt() != WB_MAGIC) return null
            val cols = inp.readInt()
            val rows = inp.readInt()
            val minK = inp.readInt()
            val maxK = inp.readInt()
            val mixed = inp.readBoolean()
            val rGain = readFloatArray(inp)
            val bGain = readFloatArray(inp)
            val cct = readFloatArray(inp)
            val conf = readFloatArray(inp)
            LumoColorEngine.SpatialWbGrid(cols, rows, rGain, bGain, cct, conf, minK, maxK, mixed)
        }
    }.getOrNull()

    fun saveDepthAndMatte(
        context: Context,
        jobId: String,
        result: PortraitDepthEngine.DepthResult
    ) {
        runCatching {
            val df = depthFile(context, jobId)
            val dTmp = File(df.parentFile, "${df.name}.tmp")
            DataOutputStream(BufferedOutputStream(FileOutputStream(dTmp), 64 * 1024)).use { out ->
                out.writeInt(DEPTH_MAGIC)
                out.writeInt(result.width)
                out.writeInt(result.height)
                out.writeBoolean(result.usedMonocularModel)
                out.writeBoolean(result.usedDepthPro)
                out.writeFloat(result.depthPro2FocalPx)
                out.writeFloat(result.sam2MaskCoveragePct)
                out.writeUTF(result.fallbackErrorNote ?: "")
                out.writeLong(result.parallelAiWallMs)
                out.writeUTF(result.maskEngineName)
                out.writeLong(result.depthProImageMs)
                out.writeLong(result.depthProPatchMs)
                out.writeLong(result.depthProDecoderMs)
                out.writeInt(result.depthProBatchK)
                out.writeBoolean(result.usedMlKit)
                out.writeBoolean(result.usedEdgeSam)
                out.writeLong(result.edgeSamMs)
                out.writeLong(result.sam2EncoderMs)
                out.writeLong(result.sam2DecoderMs)
                out.writeUTF(result.edgeSamTelemetry)
                out.writeUTF(result.peakMemoryReport)
                val pos = result.positivePromptNorm
                out.writeBoolean(pos != null)
                if (pos != null) {
                    out.writeFloat(pos.first)
                    out.writeFloat(pos.second)
                }
                out.writeInt(result.negativePromptsNorm.size)
                for ((nx, ny) in result.negativePromptsNorm) {
                    out.writeFloat(nx)
                    out.writeFloat(ny)
                }
                out.writeFloat(result.focalDepth)
                out.writeFloat(result.recommendedAperture)
                out.writeLong(result.depthInferenceMs)
                out.writeLong(result.segmentationMs)
                out.writeLong(result.guidedFilterMs)
                out.writeLong(result.cocMs)
                out.writeUTF(result.backendLabel)
                out.writeUTF(result.engineTelemetry)
                writeFloatArray(out, result.depthMap)
                writeFloatArray(out, result.cocMap)
                writeNullableFloatArray(out, result.rawDepth)
                writeNullableFloatArray(out, result.refinedDepth)
                writeNullableFloatArray(out, result.depthConfidence)
            }
            if (!dTmp.renameTo(df)) {
                dTmp.copyTo(df, overwrite = true)
                dTmp.delete()
            }

            val mf = matteFile(context, jobId)
            val mTmp = File(mf.parentFile, "${mf.name}.tmp")
            DataOutputStream(BufferedOutputStream(FileOutputStream(mTmp), 64 * 1024)).use { out ->
                out.writeInt(MATTE_MAGIC)
                out.writeInt(result.width)
                out.writeInt(result.height)
                writeNullableFloatArray(out, result.rawSubjectConf)
                writeNullableFloatArray(out, result.subjectMatte)
            }
            if (!mTmp.renameTo(mf)) {
                mTmp.copyTo(mf, overwrite = true)
                mTmp.delete()
            }
        }
    }

    fun loadDepthAndMatte(
        context: Context,
        jobId: String
    ): PortraitDepthEngine.DepthResult? = runCatching {
        val df = depthFile(context, jobId)
        val mf = matteFile(context, jobId)
        if (!df.exists() || !mf.exists()) return null

        DataInputStream(BufferedInputStream(FileInputStream(df), 64 * 1024)).use { dIn ->
            if (dIn.readInt() != DEPTH_MAGIC) return null
            val w = dIn.readInt()
            val h = dIn.readInt()
            val usedMono = dIn.readBoolean()
            val usedDepthPro = dIn.readBoolean()
            val focalPx = dIn.readFloat()
            val covPct = dIn.readFloat()
            val fbNote = dIn.readUTF().takeIf { it.isNotBlank() }
            val parallelAiMs = dIn.readLong()
            val maskEngName = dIn.readUTF()
            val dpImgMs = dIn.readLong()
            val dpPatchMs = dIn.readLong()
            val dpDecMs = dIn.readLong()
            val dpBatchK = dIn.readInt()
            val usedMlKit = dIn.readBoolean()
            val usedSam2 = dIn.readBoolean()
            val edgeSamMs = dIn.readLong()
            val sam2EncMs = dIn.readLong()
            val sam2DecMs = dIn.readLong()
            val edgeSamTel = dIn.readUTF()
            val peakMem = dIn.readUTF()
            val hasPos = dIn.readBoolean()
            val pos = if (hasPos) dIn.readFloat() to dIn.readFloat() else null
            val negCount = dIn.readInt().coerceIn(0, 8)
            val negs = List(negCount) { dIn.readFloat() to dIn.readFloat() }
            val focalDepth = dIn.readFloat()
            val recAperture = dIn.readFloat()
            val depthInfMs = dIn.readLong()
            val segMs = dIn.readLong()
            val guidedMs = dIn.readLong()
            val cocMs = dIn.readLong()
            val backend = dIn.readUTF()
            val telemetry = dIn.readUTF()
            val depthMap = readFloatArray(dIn)
            val cocMap = readFloatArray(dIn)
            val rawDepth = readNullableFloatArray(dIn)
            val refinedDepth = readNullableFloatArray(dIn)
            val depthConf = readNullableFloatArray(dIn)

            var rawSubject: FloatArray? = null
            var refinedMatte: FloatArray? = null
            DataInputStream(BufferedInputStream(FileInputStream(mf), 64 * 1024)).use { mIn ->
                if (mIn.readInt() == MATTE_MAGIC) {
                    mIn.readInt() // w
                    mIn.readInt() // h
                    rawSubject = readNullableFloatArray(mIn)
                    refinedMatte = readNullableFloatArray(mIn)
                }
            }

            PortraitDepthEngine.DepthResult(
                depthMap = depthMap,
                width = w,
                height = h,
                usedMlKit = usedMlKit,
                cocMap = cocMap,
                focalDepth = focalDepth,
                usedMonocularModel = usedMono,
                subjectMatte = refinedMatte,
                engineTelemetry = telemetry,
                rawDepth = rawDepth,
                refinedDepth = refinedDepth,
                rawSubjectConf = rawSubject,
                depthConfidence = depthConf,
                recommendedAperture = recAperture,
                depthInferenceMs = depthInfMs,
                segmentationMs = segMs,
                guidedFilterMs = guidedMs,
                cocMs = cocMs,
                backendLabel = backend,
                usedEdgeSam = usedSam2,
                edgeSamMs = edgeSamMs,
                edgeSamTelemetry = edgeSamTel,
                positivePromptNorm = pos,
                negativePromptsNorm = negs,
                usedDepthPro = usedDepthPro,
                depthProImageMs = dpImgMs,
                depthProPatchMs = dpPatchMs,
                depthProDecoderMs = dpDecMs,
                depthProBatchK = dpBatchK,
                sam2EncoderMs = sam2EncMs,
                sam2DecoderMs = sam2DecMs,
                peakMemoryReport = peakMem,
                depthPro2FocalPx = focalPx,
                sam2MaskCoveragePct = covPct,
                fallbackErrorNote = fbNote,
                parallelAiWallMs = parallelAiMs,
                maskEngineName = maskEngName
            )
        }
    }.getOrNull()

    private fun writeFloatArray(out: DataOutputStream, arr: FloatArray) {
        out.writeInt(arr.size)
        for (v in arr) out.writeFloat(v)
    }

    private fun readFloatArray(inp: DataInputStream): FloatArray {
        val len = inp.readInt().coerceAtLeast(0)
        return FloatArray(len) { inp.readFloat() }
    }

    private fun writeNullableFloatArray(out: DataOutputStream, arr: FloatArray?) {
        if (arr == null) {
            out.writeInt(-1)
        } else {
            writeFloatArray(out, arr)
        }
    }

    private fun readNullableFloatArray(inp: DataInputStream): FloatArray? {
        val len = inp.readInt()
        if (len < 0) return null
        return FloatArray(len) { inp.readFloat() }
    }
}

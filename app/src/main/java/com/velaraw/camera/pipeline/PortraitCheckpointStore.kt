package com.velaraw.camera.pipeline

import android.content.Context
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
 * resume immediately without repeating Sabre Bayer MFSR, ONNX depth, or ML Kit segmentation.
 * Automatically purged on job completion or cancellation.
 */
object PortraitCheckpointStore {

    private const val DEPTH_MAGIC = 0x56445054 // "VDPT"
    private const val MATTE_MAGIC = 0x564D4154 // "VMAT"

    fun jobDir(context: Context, jobId: String): File =
        File(File(context.cacheDir, "vela_checkpoints"), jobId).also { it.mkdirs() }

    fun mergedRgbFile(context: Context, jobId: String): File =
        File(jobDir(context, jobId), "merged_rgb.bin")

    fun depthFile(context: Context, jobId: String): File =
        File(jobDir(context, jobId), "depth_map.bin")

    fun matteFile(context: Context, jobId: String): File =
        File(jobDir(context, jobId), "alpha_matte.bin")

    fun clearJob(context: Context, jobId: String) {
        runCatching {
            File(File(context.cacheDir, "vela_checkpoints"), jobId).deleteRecursively()
        }
    }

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
                out.writeBoolean(result.usedMlKit)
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
            val usedMlKit = dIn.readBoolean()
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
                backendLabel = backend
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

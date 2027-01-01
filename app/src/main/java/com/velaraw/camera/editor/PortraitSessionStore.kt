package com.velaraw.camera.editor

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs

/**
 * Non-destructive sidecar session storage under `context.filesDir/portrait_sessions/<sessionId>/`:
 * - `base.jpg` (clean upright sharp ISP source, `Q96`)
 * - `depth_rg.png` (lossless 16-bit normalized continuous depth packed in R+G channels)
 * - `subject_matte.png` (lossless Guided-Filter alpha matte)
 * - `subject_ids.png` (lossless 8-bit multi-subject ID map `0..250`)
 * - `brush_mask.png` (created lazily on brush edit; `128` default, `255` Keep Sharp, `0` Blur)
 * - `state.json` (editable state & latest MediaStore URIs)
 */
object PortraitSessionStore {

    const val SESSIONS_DIR_NAME = "portrait_sessions"
    const val BASE_JPG = "base.jpg"
    const val DEPTH_RG_PNG = "depth_rg.png"
    const val MATTE_PNG = "subject_matte.png"
    const val SUBJECT_IDS_PNG = "subject_ids.png"
    const val BRUSH_MASK_PNG = "brush_mask.png"
    const val STATE_JSON = "state.json"

    data class PortraitEditState(
        val sessionId: String,
        val createdAtMs: Long,
        val sourceMode: String = EditorTapAndDepthLogic.SourceMode.SESSION.serialized,
        val lensLabel: String = "2x (50mm)",
        val width: Int = 0,
        val height: Int = 0,
        val focusX: Float = 0.5f,
        val focusY: Float = 0.45f,
        val selectedSubjectId: Int = -1,
        val focalDepth: Float = 0.72f,
        val sharpBand: Float = 0.08f,
        val falloffGamma: Float = EditorTapAndDepthLogic.DEFAULT_FALLOFF_GAMMA,
        val apertureFStop: Float = 2.0f,
        val blurIntensity: Float = EditorTapAndDepthLogic.DEFAULT_BLUR_INTENSITY,
        val lutIntensity: Float = 1.0f,
        val hasBrushEdits: Boolean = false,
        val latestRawUri: String? = null,
        val latestLumoUri: String? = null,
        val iso: Int = 100,
        val exposureTimeNs: Long = 16_666_667L,
        val focalEquivMm: Int = 50
    ) {
        fun toJson(): String {
            fun esc(s: String): String = buildString(s.length + 4) {
                append('"')
                for (ch in s) {
                    when (ch) {
                        '"' -> append("\\\"")
                        '\\' -> append("\\\\")
                        '\n' -> append("\\n")
                        '\r' -> append("\\r")
                        '\t' -> append("\\t")
                        else -> if (ch.code < 0x20) append(' ') else append(ch)
                    }
                }
                append('"')
            }
            fun safeF(v: Float, def: Float): Float = if (v.isFinite()) v else def
            return buildString(512) {
                append('{')
                append("\"sessionId\":").append(esc(sessionId)).append(',')
                append("\"createdAtMs\":").append(createdAtMs).append(',')
                append("\"sourceMode\":").append(esc(sourceMode)).append(',')
                append("\"lensLabel\":").append(esc(lensLabel)).append(',')
                append("\"width\":").append(width).append(',')
                append("\"height\":").append(height).append(',')
                append("\"focusX\":").append(safeF(focusX, 0.5f)).append(',')
                append("\"focusY\":").append(safeF(focusY, 0.45f)).append(',')
                append("\"selectedSubjectId\":").append(selectedSubjectId).append(',')
                append("\"focalDepth\":").append(safeF(focalDepth, 0.72f)).append(',')
                append("\"sharpBand\":").append(safeF(sharpBand, 0.08f)).append(',')
                append("\"falloffGamma\":").append(safeF(falloffGamma, 1.0f)).append(',')
                append("\"apertureFStop\":").append(safeF(apertureFStop, 2.0f)).append(',')
                append("\"blurIntensity\":").append(safeF(blurIntensity, 1.0f)).append(',')
                append("\"lutIntensity\":").append(safeF(lutIntensity, 1.0f)).append(',')
                append("\"hasBrushEdits\":").append(hasBrushEdits).append(',')
                append("\"latestRawUri\":").append(esc(latestRawUri ?: "")).append(',')
                append("\"latestLumoUri\":").append(esc(latestLumoUri ?: "")).append(',')
                append("\"iso\":").append(iso).append(',')
                append("\"exposureTimeNs\":").append(exposureTimeNs).append(',')
                append("\"focalEquivMm\":").append(focalEquivMm)
                append('}')
            }
        }

        companion object {
            fun fromJson(text: String): PortraitEditState? = runCatching {
                val m = parseFlatJson(text)
                val id = m["sessionId"]?.takeIf { it.isNotBlank() } ?: return null
                val fStop = EditorTapAndDepthLogic.clampApertureFStop(
                    (m["apertureFStop"] ?: m["fStop"])?.toFloatOrNull() ?: 2.0f
                )
                PortraitEditState(
                    sessionId = id,
                    createdAtMs = m["createdAtMs"]?.toLongOrNull() ?: 0L,
                    sourceMode = EditorTapAndDepthLogic.SourceMode.fromString(m["sourceMode"]).serialized,
                    lensLabel = m["lensLabel"] ?: "2x (50mm)",
                    width = m["width"]?.toIntOrNull() ?: 0,
                    height = m["height"]?.toIntOrNull() ?: 0,
                    focusX = (m["focusX"]?.toFloatOrNull() ?: 0.5f).coerceIn(0f, 1f),
                    focusY = (m["focusY"]?.toFloatOrNull() ?: 0.45f).coerceIn(0f, 1f),
                    selectedSubjectId = m["selectedSubjectId"]?.toIntOrNull() ?: -1,
                    focalDepth = EditorTapAndDepthLogic.clampFocusPlane(m["focalDepth"]?.toFloatOrNull() ?: 0.72f),
                    sharpBand = EditorTapAndDepthLogic.clampSharpBand(
                        m["sharpBand"]?.toFloatOrNull() ?: EditorTapAndDepthLogic.defaultSharpBandFor(fStop)
                    ),
                    falloffGamma = EditorTapAndDepthLogic.clampFalloffGamma(
                        m["falloffGamma"]?.toFloatOrNull() ?: EditorTapAndDepthLogic.DEFAULT_FALLOFF_GAMMA
                    ),
                    apertureFStop = fStop,
                    blurIntensity = EditorTapAndDepthLogic.clampBlurIntensity(
                        m["blurIntensity"]?.toFloatOrNull() ?: EditorTapAndDepthLogic.DEFAULT_BLUR_INTENSITY
                    ),
                    lutIntensity = (m["lutIntensity"]?.toFloatOrNull() ?: 1.0f).coerceIn(0f, 1f),
                    hasBrushEdits = m["hasBrushEdits"]?.equals("true", ignoreCase = true) == true,
                    latestRawUri = m["latestRawUri"]?.takeIf { it.isNotBlank() },
                    latestLumoUri = m["latestLumoUri"]?.takeIf { it.isNotBlank() },
                    iso = m["iso"]?.toIntOrNull() ?: 100,
                    exposureTimeNs = m["exposureTimeNs"]?.toLongOrNull() ?: 16_666_667L,
                    focalEquivMm = m["focalEquivMm"]?.toIntOrNull() ?: 50
                )
            }.getOrNull()

            private fun parseFlatJson(text: String): Map<String, String> {
                val map = LinkedHashMap<String, String>()
                val n = text.length
                var i = 0
                fun skipWs() { while (i < n && text[i].isWhitespace()) i++ }
                fun readQuoted(): String {
                    val sb = StringBuilder()
                    if (i < n && text[i] == '"') i++
                    while (i < n) {
                        val c = text[i++]
                        if (c == '"') break
                        if (c == '\\' && i < n) {
                            val e = text[i++]
                            sb.append(
                                when (e) {
                                    '"' -> '"'
                                    '\\' -> '\\'
                                    'n' -> '\n'
                                    'r' -> '\r'
                                    't' -> '\t'
                                    else -> e
                                }
                            )
                        } else sb.append(c)
                    }
                    return sb.toString()
                }
                skipWs()
                if (i >= n || text[i] != '{') return map
                i++
                while (i < n) {
                    skipWs()
                    if (i >= n || text[i] == '}') break
                    if (text[i] == ',') { i++; continue }
                    if (text[i] != '"') break
                    val key = readQuoted()
                    skipWs()
                    if (i >= n || text[i] != ':') break
                    i++
                    skipWs()
                    val valStr = if (i < n && text[i] == '"') {
                        readQuoted()
                    } else {
                        val start = i
                        while (i < n && text[i] != ',' && text[i] != '}' && !text[i].isWhitespace()) i++
                        text.substring(start, i)
                    }
                    map[key] = valStr
                }
                return map
            }
        }
    }

    data class LoadedSession(
        val state: PortraitEditState,
        val baseFile: File,
        val previewBitmap: Bitmap,
        val dmW: Int,
        val dmH: Int,
        val depthRgArgb: IntArray,
        val depthFloat: FloatArray,
        val matteBytes: ByteArray,
        val subjectIds: ByteArray,
        val brushMask: ByteArray
    )

    // ------------------------------------------------------------------
    // Pure-Kotlin 16-bit RG depth packing & pruning (100% JVM-testable!)
    // ------------------------------------------------------------------
    fun packDepth16Rg(depth: FloatArray, width: Int, height: Int): IntArray {
        val n = width * height
        val out = IntArray(n)
        val count = minOf(n, depth.size)
        for (i in 0 until count) {
            val d = if (depth[i].isFinite()) depth[i].coerceIn(0f, 1f) else 0f
            val q = (d * 65535f + 0.5f).toInt().coerceIn(0, 65535)
            val hi = (q ushr 8) and 0xFF
            val lo = q and 0xFF
            out[i] = (0xFF shl 24) or (hi shl 16) or (lo shl 8)
        }
        for (i in count until n) {
            out[i] = 0xFF shl 24
        }
        return out
    }

    fun unpackDepth16Rg(argb: IntArray): FloatArray {
        val out = FloatArray(argb.size)
        val inv = 1f / 65535f
        for (i in argb.indices) {
            val px = argb[i]
            val hi = (px ushr 16) and 0xFF
            val lo = (px ushr 8) and 0xFF
            out[i] = ((hi shl 8) or lo) * inv
        }
        return out
    }

    /**
     * Deletes oldest session folders beyond [maxSessions] (by `createdAtMs` inside `state.json`,
     * falling back to directory `lastModified`). Returns number of pruned folders.
     */
    fun pruneOldSessions(rootDir: File, maxSessions: Int): Int {
        if (!rootDir.exists() || !rootDir.isDirectory) return 0
        val cap = maxSessions.coerceAtLeast(1)
        val dirs = rootDir.listFiles { f -> f.isDirectory } ?: return 0
        if (dirs.size <= cap) return 0

        val sorted = dirs.sortedByDescending { d ->
            val st = File(d, STATE_JSON).takeIf { it.exists() }?.let {
                runCatching { PortraitEditState.fromJson(it.readText()) }.getOrNull()
            }
            st?.createdAtMs ?: d.lastModified()
        }
        var deleted = 0
        for (idx in cap until sorted.size) {
            if (sorted[idx].deleteRecursively()) deleted++
        }
        return deleted
    }

    fun computeDirectoryBytes(dir: File): Long {
        if (!dir.exists()) return 0L
        var total = 0L
        dir.walkTopDown().forEach { f ->
            if (f.isFile) total += f.length()
        }
        return total
    }

    // ------------------------------------------------------------------
    // Android Disk Persistence
    // ------------------------------------------------------------------
    fun sessionsRootDir(context: Context): File =
        File(context.filesDir, SESSIONS_DIR_NAME).apply { mkdirs() }

    fun sessionDir(context: Context, sessionId: String): File =
        File(sessionsRootDir(context), sessionId)

    fun baseImageFile(context: Context, sessionId: String): File =
        File(sessionDir(context, sessionId), BASE_JPG)

    suspend fun saveNewSession(
        context: Context,
        state: PortraitEditState,
        sharpSource: Bitmap,
        depthNorm: FloatArray,
        subjectMatte: FloatArray,
        subjectIds: ByteArray?,
        dmW: Int,
        dmH: Int,
        maxSessionsCap: Int
    ): File = withContext(Dispatchers.IO) {
        val dir = sessionDir(context, state.sessionId).apply { mkdirs() }

        // 1. Save clean upright sharp ISP image at Q100
        writeAtomic(File(dir, BASE_JPG)) { out ->
            sharpSource.compress(Bitmap.CompressFormat.JPEG, 100, out)
        }

        // 2. Save lossless 16-bit RG continuous depth PNG (zero 8-bit banding)
        val depthRgArgb = packDepth16Rg(depthNorm, dmW, dmH)
        writeArgbPng(File(dir, DEPTH_RG_PNG), depthRgArgb, dmW, dmH)

        // 3. Save lossless Guided-Filter subject matte PNG
        val matteArgb = IntArray(dmW * dmH) { i ->
            val v = if (i < subjectMatte.size) (subjectMatte[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255) else 0
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        writeArgbPng(File(dir, MATTE_PNG), matteArgb, dmW, dmH)

        // 4. Save lossless 8-bit multi-subject ID map PNG (0=bg, 1..N=distinct subjects)
        val idArgb = IntArray(dmW * dmH) { i ->
            val v = if (subjectIds != null && i < subjectIds.size) (subjectIds[i].toInt() and 0xFF) else 0
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        writeArgbPng(File(dir, SUBJECT_IDS_PNG), idArgb, dmW, dmH)

        // 5. Save state.json
        val updatedState = state.copy(width = sharpSource.width, height = sharpSource.height)
        writeAtomic(File(dir, STATE_JSON)) { out ->
            out.write(updatedState.toJson().toByteArray(Charsets.UTF_8))
        }

        // 6. Enforce rolling cap
        pruneOldSessions(sessionsRootDir(context), maxSessionsCap)
        dir
    }

    suspend fun listSessions(context: Context): List<PortraitEditState> = withContext(Dispatchers.IO) {
        val root = sessionsRootDir(context)
        val dirs = root.listFiles { f -> f.isDirectory } ?: return@withContext emptyList()
        dirs.mapNotNull { d ->
            val sf = File(d, STATE_JSON)
            val bf = File(d, BASE_JPG)
            if (!sf.exists() || !bf.exists()) return@mapNotNull null
            runCatching { PortraitEditState.fromJson(sf.readText()) }.getOrNull()
        }.sortedByDescending { it.createdAtMs }
    }

    suspend fun loadSessionBundle(
        context: Context,
        sessionId: String,
        previewMaxEdge: Int = 1080
    ): LoadedSession? = withContext(Dispatchers.IO) {
        val dir = sessionDir(context, sessionId)
        val stateFile = File(dir, STATE_JSON)
        val baseFile = File(dir, BASE_JPG)
        val depthFile = File(dir, DEPTH_RG_PNG)
        val matteFile = File(dir, MATTE_PNG)
        val idsFile = File(dir, SUBJECT_IDS_PNG)
        if (!stateFile.exists() || !baseFile.exists() || !depthFile.exists() || !matteFile.exists()) {
            return@withContext null
        }
        val state = runCatching { PortraitEditState.fromJson(stateFile.readText()) }.getOrNull() ?: return@withContext null

        val previewBmp = decodeSampledBitmap(baseFile, previewMaxEdge) ?: return@withContext null
        val pngOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPremultiplied = false
        }
        val depthBmp = BitmapFactory.decodeFile(depthFile.absolutePath, pngOpts) ?: run {
            previewBmp.recycle()
            return@withContext null
        }
        val dmW = depthBmp.width
        val dmH = depthBmp.height
        val depthRgArgb = IntArray(dmW * dmH)
        depthBmp.getPixels(depthRgArgb, 0, dmW, 0, 0, dmW, dmH)
        depthBmp.recycle()
        val depthFloat = unpackDepth16Rg(depthRgArgb)

        val matteBytes = decodeGrayscaleBytes(matteFile, dmW, dmH, defaultVal = 0)
        val idBytes = if (idsFile.exists()) decodeGrayscaleBytes(idsFile, dmW, dmH, defaultVal = 0) else ByteArray(dmW * dmH)
        val brushFile = File(dir, BRUSH_MASK_PNG)
        val brushBytes = if (brushFile.exists()) {
            decodeGrayscaleBytes(brushFile, dmW, dmH, defaultVal = RefineBrushEngine.DEFAULT_VALUE)
        } else {
            ByteArray(dmW * dmH) { RefineBrushEngine.DEFAULT_VALUE.toByte() }
        }

        LoadedSession(
            state = state,
            baseFile = baseFile,
            previewBitmap = previewBmp,
            dmW = dmW,
            dmH = dmH,
            depthRgArgb = depthRgArgb,
            depthFloat = depthFloat,
            matteBytes = matteBytes,
            subjectIds = idBytes,
            brushMask = brushBytes
        )
    }

    suspend fun saveSessionEdits(
        context: Context,
        state: PortraitEditState,
        brushMask: ByteArray?,
        dmW: Int,
        dmH: Int
    ) = withContext(Dispatchers.IO) {
        val dir = sessionDir(context, state.sessionId)
        if (!dir.exists()) return@withContext
        val brushModified = brushMask != null && brushMask.any { (it.toInt() and 0xFF) != RefineBrushEngine.DEFAULT_VALUE }
        if (brushModified && brushMask!!.size == dmW * dmH) {
            val argb = IntArray(dmW * dmH) { i ->
                val v = brushMask[i].toInt() and 0xFF
                (0xFF shl 24) or (v shl 16) or (v shl 8) or v
            }
            writeArgbPng(File(dir, BRUSH_MASK_PNG), argb, dmW, dmH)
        } else if (!brushModified) {
            runCatching { File(dir, BRUSH_MASK_PNG).delete() }
        }
        val persisted = state.copy(hasBrushEdits = brushModified)
        writeAtomic(File(dir, STATE_JSON)) { out ->
            out.write(persisted.toJson().toByteArray(Charsets.UTF_8))
        }
    }

    suspend fun getTotalStorageBytes(context: Context): Long = withContext(Dispatchers.IO) {
        computeDirectoryBytes(sessionsRootDir(context))
    }

    suspend fun clearAllSessions(context: Context): Long = withContext(Dispatchers.IO) {
        val root = sessionsRootDir(context)
        val freed = computeDirectoryBytes(root)
        root.listFiles()?.forEach { runCatching { it.deleteRecursively() } }
        freed
    }

    suspend fun findSessionIdByLatestUri(context: Context, uriString: String): String? = withContext(Dispatchers.IO) {
        if (uriString.isBlank()) return@withContext null
        listSessions(context).firstOrNull {
            it.latestLumoUri == uriString || it.latestRawUri == uriString
        }?.sessionId
    }

    private fun writeArgbPng(target: File, argb: IntArray, w: Int, h: Int) {
        val bmp = Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888)
        try {
            writeAtomic(target) { out ->
                bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
        } finally {
            bmp.recycle()
        }
    }

    private fun writeAtomic(target: File, write: (FileOutputStream) -> Unit) {
        val tmp = File(target.parentFile, "${target.name}.tmp")
        FileOutputStream(tmp).use { fos ->
            write(fos)
            fos.fd.sync()
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
    }

    private fun decodeSampledBitmap(file: File, maxEdge: Int): Bitmap? = runCatching {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        val maxDim = maxOf(bounds.outWidth, bounds.outHeight)
        if (maxDim <= 0) return null
        var sample = 1
        while (maxDim / (sample * 2) >= maxEdge) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = BitmapFactory.decodeFile(file.absolutePath, opts) ?: return null
        val curMax = maxOf(decoded.width, decoded.height)
        if (curMax > maxEdge) {
            val scale = maxEdge.toFloat() / curMax.toFloat()
            val tw = (decoded.width * scale).toInt().coerceAtLeast(64)
            val th = (decoded.height * scale).toInt().coerceAtLeast(64)
            val scaled = Bitmap.createScaledBitmap(decoded, tw, th, true)
            if (scaled !== decoded) decoded.recycle()
            scaled
        } else {
            decoded
        }
    }.getOrNull()

    private fun decodeGrayscaleBytes(file: File, expectedW: Int, expectedH: Int, defaultVal: Int): ByteArray {
        val n = expectedW * expectedH
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPremultiplied = false
        }
        val bmp = BitmapFactory.decodeFile(file.absolutePath, opts)
            ?: return ByteArray(n) { defaultVal.toByte() }
        return try {
            val scaled = if (bmp.width != expectedW || bmp.height != expectedH) {
                Bitmap.createScaledBitmap(bmp, expectedW, expectedH, false)
            } else bmp
            val px = IntArray(n)
            scaled.getPixels(px, 0, expectedW, 0, 0, expectedW, expectedH)
            if (scaled !== bmp) scaled.recycle()
            ByteArray(n) { i -> ((px[i] ushr 16) and 0xFF).toByte() }
        } finally {
            bmp.recycle()
        }
    }

    /** Utility check for unit tests confirming depth round-trip precision */
    fun maxRoundTripError(input: FloatArray, unpacked: FloatArray): Float {
        var maxErr = 0f
        for (i in 0 until minOf(input.size, unpacked.size)) {
            val e = abs(input[i].coerceIn(0f, 1f) - unpacked[i])
            if (e > maxErr) maxErr = e
        }
        return maxErr
    }
}

package com.velaraw.camera.diagnostic

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import com.velaraw.camera.data.RenderStageTimings
import com.velaraw.camera.data.ResolutionClass
import com.velaraw.camera.portrait.BokehRenderer
import com.velaraw.camera.portrait.PortraitDepthEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs

/**
 * Developer-only Portrait Diagnostic Lab state holder with **durable disk persistence**
 * (`context.filesDir/last_portrait_diag.json` + compact preview PNGs under `filesDir/last_diag/`).
 *
 * Updates at every Stage B checkpoint so `PortraitDiagnosticLabScreen` NEVER shows
 * `"No Portrait Capture Yet"` after any portrait attempt, even after a process restart or fallback.
 */
object PortraitDiagnosticLab {

    const val DIAG_JSON_FILENAME = "last_portrait_diag.json"
    private const val DIAG_THUMBS_DIR = "last_diag"

    enum class LayerView(val shortLabel: String, val description: String) {
        ORIGINAL("Original", "Upright calibrated source frame (no blur)"),
        RESOLUTION("Res Audit", "Native source vs output resolution honesty report"),
        RAW_DEPTH("Raw Depth", "DA-V2 Small INT8 / Apple Depth Pro 2-S disparity"),
        REFINED_DEPTH("Refined Depth", "RGB-guided depth map (flat walls stay uniform)"),
        SUBJECT_CONF("Subject Conf", "ML Kit full/multi subject or depth-connected mask"),
        ALPHA_MATTE("Alpha Matte", "RGB-guided hair/shoulder alpha matte"),
        FOCAL_PLANE("Focal Plane", "Green band marks sharp z_focus ± sharpBand"),
        COC_MAP("CoC Map", "Continuous physical Circle-of-Confusion heatmap"),
        FINAL_BOKEH("Final Bokeh", "Mipmapped creamy GLES 3.0 bokeh + MRT Dual LUT")
    }

    /**
     * Computes TRUE end-to-end wall-clock time from shutter press (`SystemClock.elapsedRealtime()`)
     * to final MediaStore `IS_PENDING = 0` commit, strictly `>=` the sum of sequential phases.
     */
    fun computeTrueTotalWallMs(
        shutterElapsedMs: Long,
        commitElapsedMs: Long,
        minPhaseSumMs: Long
    ): Long {
        val wall = if (shutterElapsedMs > 0L && commitElapsedMs >= shutterElapsedMs) {
            commitElapsedMs - shutterElapsedMs
        } else 0L
        return maxOf(wall, minPhaseSumMs).coerceAtLeast(1L)
    }

    data class PersistedTelemetry(
        val jobId: String = "",
        val displayName: String = "",
        val stage: String = "CAPTURE_START",
        val timestampMs: Long = 0L,
        val captureModeLabel: String = "Spectra ISP 16MP",
        val lensLabel: String = "2x (50mm)",
        val sourceResolutionLabel: String = "",
        val outputResolutionLabel: String = "",
        val framesMerged: Int = 0,
        val framesRejected: Int = 0,
        val hdrShortFramesMerged: Int = 0,
        val postRawSensitivityBoost: Int = 100,
        val burstMergeMs: Long = 0L,
        val depthEngineName: String = "DA-V2 Small INT8 252×336",
        val depthInferenceMs: Long = 0L,
        val depthPro2FocalPx: Float = 0f,
        val sam2EngineName: String = "ML Kit Subject Seg",
        val sam2Ms: Long = 0L,
        val sam2MaskCoveragePct: Float = 0f,
        val parallelAiWallMs: Long = 0L,
        val bokehBackend: String = "GLES30-MRT",
        val bokehMs: Long = 0L,
        val lutBackend: String = "GLES30-MRT",
        val lutMs: Long = 0L,
        val fusedGpuMs: Long = 0L,
        val saveMs: Long = 0L,
        val rawVsLumoMeanRgbDelta: Float = 0f,
        val subjectLutName: String = "",
        val backgroundLutName: String = "",
        val rawOutputInfo: String = "",
        val lumoOutputInfo: String = "",
        val totalRenderMs: Long = 0L,
        val thermalStatusLabel: String = "Nominal",
        val wbGridTelemetry: String = "48-zone (6×8) · Neutral",
        val orientationSummary: String = "",
        val focalDepth: Float = 0.72f,
        val appliedAperture: Float = 2.4f,
        val peakMemoryReport: String = "",
        val errorsAndFallbacks: String = ""
    ) {
        fun toJson(): String {
            fun esc(s: String): String = buildString(s.length + 8) {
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
            return buildString(640) {
                append('{')
                append("\"jobId\":").append(esc(jobId)).append(',')
                append("\"displayName\":").append(esc(displayName)).append(',')
                append("\"stage\":").append(esc(stage)).append(',')
                append("\"timestampMs\":").append(timestampMs).append(',')
                append("\"captureModeLabel\":").append(esc(captureModeLabel)).append(',')
                append("\"lensLabel\":").append(esc(lensLabel)).append(',')
                append("\"sourceResolutionLabel\":").append(esc(sourceResolutionLabel)).append(',')
                append("\"outputResolutionLabel\":").append(esc(outputResolutionLabel)).append(',')
                append("\"framesMerged\":").append(framesMerged).append(',')
                append("\"framesRejected\":").append(framesRejected).append(',')
                append("\"hdrShortFramesMerged\":").append(hdrShortFramesMerged).append(',')
                append("\"postRawSensitivityBoost\":").append(postRawSensitivityBoost).append(',')
                append("\"burstMergeMs\":").append(burstMergeMs).append(',')
                append("\"depthEngineName\":").append(esc(depthEngineName)).append(',')
                append("\"depthInferenceMs\":").append(depthInferenceMs).append(',')
                append("\"depthPro2FocalPx\":").append(if (depthPro2FocalPx.isFinite()) depthPro2FocalPx else 0f).append(',')
                append("\"sam2EngineName\":").append(esc(sam2EngineName)).append(',')
                append("\"sam2Ms\":").append(sam2Ms).append(',')
                append("\"sam2MaskCoveragePct\":").append(if (sam2MaskCoveragePct.isFinite()) sam2MaskCoveragePct else 0f).append(',')
                append("\"parallelAiWallMs\":").append(parallelAiWallMs).append(',')
                append("\"bokehBackend\":").append(esc(bokehBackend)).append(',')
                append("\"bokehMs\":").append(bokehMs).append(',')
                append("\"lutBackend\":").append(esc(lutBackend)).append(',')
                append("\"lutMs\":").append(lutMs).append(',')
                append("\"fusedGpuMs\":").append(fusedGpuMs).append(',')
                append("\"saveMs\":").append(saveMs).append(',')
                append("\"rawVsLumoMeanRgbDelta\":").append(if (rawVsLumoMeanRgbDelta.isFinite()) rawVsLumoMeanRgbDelta else 0f).append(',')
                append("\"subjectLutName\":").append(esc(subjectLutName)).append(',')
                append("\"backgroundLutName\":").append(esc(backgroundLutName)).append(',')
                append("\"rawOutputInfo\":").append(esc(rawOutputInfo)).append(',')
                append("\"lumoOutputInfo\":").append(esc(lumoOutputInfo)).append(',')
                append("\"totalRenderMs\":").append(totalRenderMs).append(',')
                append("\"thermalStatusLabel\":").append(esc(thermalStatusLabel)).append(',')
                append("\"wbGridTelemetry\":").append(esc(wbGridTelemetry)).append(',')
                append("\"orientationSummary\":").append(esc(orientationSummary)).append(',')
                append("\"focalDepth\":").append(if (focalDepth.isFinite()) focalDepth else 0.72f).append(',')
                append("\"appliedAperture\":").append(if (appliedAperture.isFinite()) appliedAperture else 2.4f).append(',')
                append("\"peakMemoryReport\":").append(esc(peakMemoryReport)).append(',')
                append("\"errorsAndFallbacks\":").append(esc(errorsAndFallbacks))
                append('}')
            }
        }

        companion object {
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

            fun fromJson(jsonText: String): PersistedTelemetry? = runCatching {
                val m = parseFlatJson(jsonText)
                if (m.isEmpty()) return null
                PersistedTelemetry(
                    jobId = m["jobId"] ?: "",
                    displayName = m["displayName"] ?: "",
                    stage = m["stage"] ?: "UNKNOWN",
                    timestampMs = m["timestampMs"]?.toLongOrNull() ?: 0L,
                    captureModeLabel = m["captureModeLabel"] ?: "Spectra ISP 16MP",
                    lensLabel = m["lensLabel"] ?: "2x (50mm)",
                    sourceResolutionLabel = m["sourceResolutionLabel"] ?: "",
                    outputResolutionLabel = m["outputResolutionLabel"] ?: "",
                    framesMerged = m["framesMerged"]?.toIntOrNull() ?: 0,
                    framesRejected = m["framesRejected"]?.toIntOrNull() ?: 0,
                    hdrShortFramesMerged = m["hdrShortFramesMerged"]?.toIntOrNull() ?: 0,
                    postRawSensitivityBoost = m["postRawSensitivityBoost"]?.toIntOrNull() ?: 100,
                    burstMergeMs = m["burstMergeMs"]?.toLongOrNull() ?: 0L,
                    depthEngineName = m["depthEngineName"] ?: "DA-V2 Small INT8",
                    depthInferenceMs = m["depthInferenceMs"]?.toLongOrNull() ?: 0L,
                    depthPro2FocalPx = m["depthPro2FocalPx"]?.toFloatOrNull() ?: 0f,
                    sam2EngineName = m["sam2EngineName"] ?: "ML Kit Subject Seg",
                    sam2Ms = m["sam2Ms"]?.toLongOrNull() ?: 0L,
                    sam2MaskCoveragePct = m["sam2MaskCoveragePct"]?.toFloatOrNull() ?: 0f,
                    parallelAiWallMs = m["parallelAiWallMs"]?.toLongOrNull() ?: 0L,
                    bokehBackend = m["bokehBackend"] ?: "GLES30-MRT",
                    bokehMs = m["bokehMs"]?.toLongOrNull() ?: 0L,
                    lutBackend = m["lutBackend"] ?: "GLES30-MRT",
                    lutMs = m["lutMs"]?.toLongOrNull() ?: 0L,
                    fusedGpuMs = m["fusedGpuMs"]?.toLongOrNull() ?: 0L,
                    saveMs = m["saveMs"]?.toLongOrNull() ?: 0L,
                    rawVsLumoMeanRgbDelta = m["rawVsLumoMeanRgbDelta"]?.toFloatOrNull() ?: 0f,
                    subjectLutName = m["subjectLutName"] ?: "",
                    backgroundLutName = m["backgroundLutName"] ?: "",
                    rawOutputInfo = m["rawOutputInfo"] ?: "",
                    lumoOutputInfo = m["lumoOutputInfo"] ?: "",
                    totalRenderMs = m["totalRenderMs"]?.toLongOrNull() ?: 0L,
                    thermalStatusLabel = m["thermalStatusLabel"] ?: "Nominal",
                    wbGridTelemetry = m["wbGridTelemetry"] ?: "48-zone (6×8) · Neutral",
                    orientationSummary = m["orientationSummary"] ?: "",
                    focalDepth = m["focalDepth"]?.toFloatOrNull() ?: 0.72f,
                    appliedAperture = m["appliedAperture"]?.toFloatOrNull() ?: 2.4f,
                    peakMemoryReport = m["peakMemoryReport"] ?: "",
                    errorsAndFallbacks = m["errorsAndFallbacks"] ?: ""
                )
            }.getOrNull()
        }
    }

    data class Snapshot(
        val jobId: String,
        val displayName: String,
        val resolutionClass: ResolutionClass,
        val sourceResolutionLabel: String,
        val outputResolutionLabel: String,
        val framesMerged: Int,
        val fallbackReason: String?,
        val focalDepth: Float,
        val appliedAperture: Float,
        val recommendedAperture: Float,
        val orientationSummary: String,
        val depthEngineTelemetry: String,
        val timings: RenderStageTimings,
        val originalThumb: Bitmap,
        val finalBokehThumb: Bitmap,
        val legacyAbThumb: Bitmap?,
        val rawDepthBmp: Bitmap?,
        val refinedDepthBmp: Bitmap?,
        val subjectConfBmp: Bitmap?,
        val alphaMatteBmp: Bitmap?,
        val focalPlaneBmp: Bitmap?,
        val cocBmp: Bitmap?,
        val usedEdgeSam: Boolean = false,
        val edgeSamTelemetry: String = "Fallback (ML Kit)",
        val positivePromptNorm: Pair<Float, Float>? = null,
        val negativePromptsNorm: List<Pair<Float, Float>> = emptyList(),
        val wbGridTelemetry: String = "48-zone (6×8) · Neutral",
        val rawOutputInfo: String? = null,
        val lumoOutputInfo: String? = null,
        val peakMemoryReport: String = "",
        val subjectLutName: String = "",
        val backgroundLutName: String = ""
    )

    private val _latest = MutableStateFlow<Snapshot?>(null)
    val latest: StateFlow<Snapshot?> = _latest.asStateFlow()

    private val _persisted = MutableStateFlow<PersistedTelemetry?>(null)
    val persisted: StateFlow<PersistedTelemetry?> = _persisted.asStateFlow()

    /** Pure-File write helper (directly JVM unit-testable for cold read persistence). */
    fun writeTelemetryToFile(file: File, telemetry: PersistedTelemetry) {
        file.parentFile?.mkdirs()
        val tmp = File(file.parentFile, "${file.name}.tmp")
        tmp.writeText(telemetry.toJson())
        if (!tmp.renameTo(file)) {
            tmp.copyTo(file, overwrite = true)
            tmp.delete()
        }
        _persisted.value = telemetry
    }

    /** Pure-File read helper (directly JVM unit-testable for cold read persistence). */
    fun readTelemetryFromFile(file: File): PersistedTelemetry? {
        if (!file.exists() || file.length() <= 2L) return null
        return PersistedTelemetry.fromJson(file.readText())
    }

    fun persistCheckpoint(context: Context, telemetry: PersistedTelemetry) {
        runCatching {
            writeTelemetryToFile(File(context.filesDir, DIAG_JSON_FILENAME), telemetry)
        }
    }

    fun loadPersisted(context: Context): PersistedTelemetry? {
        val loaded = runCatching {
            readTelemetryFromFile(File(context.filesDir, DIAG_JSON_FILENAME))
        }.getOrNull()
        if (loaded != null) {
            _persisted.value = loaded
            // If in-memory snapshot was lost on cold restart, try restoring compact saved PNG thumbnails.
            if (_latest.value == null) {
                runCatching { restoreThumbsFromDisk(context, loaded) }
            }
        }
        return loaded
    }

    private fun restoreThumbsFromDisk(context: Context, tel: PersistedTelemetry) {
        val dir = File(context.filesDir, DIAG_THUMBS_DIR)
        val orig = File(dir, "orig.png").takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.absolutePath) } ?: return
        val final = File(dir, "final.png").takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.absolutePath) } ?: orig
        val depth = File(dir, "depth.png").takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.absolutePath) }
        val matte = File(dir, "matte.png").takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.absolutePath) }
        _latest.value = Snapshot(
            jobId = tel.jobId,
            displayName = tel.displayName,
            resolutionClass = ResolutionClass.RECONSTRUCTED_SR,
            sourceResolutionLabel = tel.sourceResolutionLabel,
            outputResolutionLabel = tel.outputResolutionLabel,
            framesMerged = tel.framesMerged,
            fallbackReason = tel.errorsAndFallbacks.takeIf { it.isNotBlank() },
            focalDepth = tel.focalDepth,
            appliedAperture = tel.appliedAperture,
            recommendedAperture = tel.appliedAperture,
            orientationSummary = tel.orientationSummary,
            depthEngineTelemetry = tel.depthEngineName,
            timings = RenderStageTimings(
                srMergeMs = tel.burstMergeMs,
                depthInferenceMs = tel.depthInferenceMs,
                bokehRenderMs = tel.bokehMs,
                lumoGradeMs = tel.lutMs,
                encodeAndSaveMs = tel.saveMs,
                totalFinalMs = tel.totalRenderMs,
                thermalStatusLabel = tel.thermalStatusLabel,
                framesMerged = tel.framesMerged,
                framesRejected = tel.framesRejected,
                hdrShortFramesMerged = tel.hdrShortFramesMerged,
                edgeSamMs = tel.sam2Ms,
                peakMemoryReport = tel.peakMemoryReport,
                subjectLutName = tel.subjectLutName,
                backgroundLutName = tel.backgroundLutName,
                depthPro2FocalPx = tel.depthPro2FocalPx,
                bokehBackendLabel = tel.bokehBackend,
                lutBackendLabel = tel.lutBackend,
                rawVsLumoMeanDelta = tel.rawVsLumoMeanRgbDelta,
                postRawSensitivityBoost = tel.postRawSensitivityBoost,
                sam2MaskCoveragePct = tel.sam2MaskCoveragePct,
                captureModeLabel = tel.captureModeLabel,
                lensLabel = tel.lensLabel,
                maskEngineName = tel.sam2EngineName,
                parallelAiWallMs = tel.parallelAiWallMs,
                fusedGpuMs = tel.fusedGpuMs
            ),
            originalThumb = orig,
            finalBokehThumb = final,
            legacyAbThumb = null,
            rawDepthBmp = depth,
            refinedDepthBmp = depth,
            subjectConfBmp = matte,
            alphaMatteBmp = matte,
            focalPlaneBmp = null,
            cocBmp = null,
            usedEdgeSam = tel.sam2Ms > 0L,
            edgeSamTelemetry = tel.sam2EngineName,
            wbGridTelemetry = tel.wbGridTelemetry,
            rawOutputInfo = tel.rawOutputInfo.takeIf { it.isNotBlank() },
            lumoOutputInfo = tel.lumoOutputInfo.takeIf { it.isNotBlank() },
            peakMemoryReport = tel.peakMemoryReport,
            subjectLutName = tel.subjectLutName,
            backgroundLutName = tel.backgroundLutName
        )
    }

    suspend fun recordSnapshot(
        context: Context? = null,
        jobId: String,
        displayName: String,
        sharpSource: Bitmap,
        finalBokeh: Bitmap,
        depth: PortraitDepthEngine.DepthResult,
        resolutionClass: ResolutionClass,
        sourceResolutionLabel: String,
        framesMerged: Int,
        fallbackReason: String?,
        appliedAperture: Float,
        orientationSummary: String,
        timings: RenderStageTimings,
        wbGridTelemetry: String = "48-zone (6×8) · Neutral",
        rawOutputInfo: String? = null,
        lumoOutputInfo: String? = null,
        subjectLutName: String = "",
        backgroundLutName: String = ""
    ) = withContext(Dispatchers.Default) {
        val prev = _latest.value
        val maxDiagEdge = 640
        val origThumb = scaleDownCopy(sharpSource, maxDiagEdge)
        val finalThumb = scaleDownCopy(finalBokeh, maxDiagEdge)
        val dw = depth.width
        val dh = depth.height

        val legacyAb = runCatching {
            BokehRenderer.renderLegacyDiscBokehForAB(
                source = origThumb,
                depth = depth,
                fStop = appliedAperture,
                focalDepth = depth.focalDepth
            )
        }.getOrNull()

        val rawDepthBmp = depth.rawDepth?.let { floatToGrayscaleBitmap(it, dw, dh) }
        val refinedDepthBmp = depth.refinedDepth?.let { floatToGrayscaleBitmap(it, dw, dh) }
        val subjectConfBmp = depth.rawSubjectConf?.let { floatToGrayscaleBitmap(it, dw, dh) }
        val alphaMatteBmp = depth.subjectMatte?.let { floatToGrayscaleBitmap(it, dw, dh) }
        val cocBmp = if (depth.cocMap.size == dw * dh) floatToHeatmapBitmap(depth.cocMap, dw, dh) else null
        val focalPlaneBmp = depth.refinedDepth?.let { refined ->
            renderFocalPlaneOverlay(origThumb, refined, dw, dh, depth.focalDepth, BokehRenderer.dofDeadZoneForAperture(appliedAperture))
        }

        val snap = Snapshot(
            jobId = jobId,
            displayName = displayName,
            resolutionClass = resolutionClass,
            sourceResolutionLabel = sourceResolutionLabel,
            outputResolutionLabel = "${finalBokeh.width}×${finalBokeh.height}",
            framesMerged = framesMerged,
            fallbackReason = fallbackReason,
            focalDepth = depth.focalDepth,
            appliedAperture = appliedAperture,
            recommendedAperture = depth.recommendedAperture,
            orientationSummary = orientationSummary,
            depthEngineTelemetry = depth.engineTelemetry,
            timings = timings,
            originalThumb = origThumb,
            finalBokehThumb = finalThumb,
            legacyAbThumb = legacyAb,
            rawDepthBmp = rawDepthBmp,
            refinedDepthBmp = refinedDepthBmp,
            subjectConfBmp = subjectConfBmp,
            alphaMatteBmp = alphaMatteBmp,
            focalPlaneBmp = focalPlaneBmp,
            cocBmp = cocBmp,
            usedEdgeSam = depth.usedEdgeSam,
            edgeSamTelemetry = depth.edgeSamTelemetry,
            positivePromptNorm = depth.positivePromptNorm,
            negativePromptsNorm = depth.negativePromptsNorm,
            wbGridTelemetry = wbGridTelemetry,
            rawOutputInfo = rawOutputInfo,
            lumoOutputInfo = lumoOutputInfo,
            peakMemoryReport = depth.peakMemoryReport.ifBlank { timings.peakMemoryReport },
            subjectLutName = subjectLutName,
            backgroundLutName = backgroundLutName
        )
        _latest.value = snap

        // Save compact diagnostic thumbnails for instant reload after cold process restart.
        if (context != null) {
            runCatching {
                val dir = File(context.filesDir, DIAG_THUMBS_DIR).apply { mkdirs() }
                savePng(File(dir, "orig.png"), origThumb)
                savePng(File(dir, "final.png"), finalThumb)
                refinedDepthBmp?.let { savePng(File(dir, "depth.png"), it) }
                alphaMatteBmp?.let { savePng(File(dir, "matte.png"), it) }
            }
        }

        if (prev != null) {
            listOfNotNull(
                prev.originalThumb,
                prev.finalBokehThumb,
                prev.legacyAbThumb,
                prev.rawDepthBmp,
                prev.refinedDepthBmp,
                prev.subjectConfBmp,
                prev.alphaMatteBmp,
                prev.focalPlaneBmp,
                prev.cocBmp
            ).forEach { bmp -> if (!bmp.isRecycled) bmp.recycle() }
        }
    }

    private fun savePng(file: File, bmp: Bitmap) {
        val tmp = File(file.parentFile, "${file.name}.tmp")
        FileOutputStream(tmp).use { bmp.compress(Bitmap.CompressFormat.PNG, 90, it) }
        if (!tmp.renameTo(file)) {
            tmp.copyTo(file, overwrite = true)
            tmp.delete()
        }
    }

    fun extractActualZoomCrop(source: Bitmap, zoomFactor: Int, normCx: Float = 0.5f, normCy: Float = 0.38f): Bitmap {
        val safeZoom = zoomFactor.coerceIn(1, 3)
        val cropW = (source.width / safeZoom).coerceIn(64, source.width)
        val cropH = (source.height / safeZoom).coerceIn(64, source.height)
        val cx = (source.width * normCx.coerceIn(0.1f, 0.9f)).toInt()
        val cy = (source.height * normCy.coerceIn(0.1f, 0.9f)).toInt()
        val left = (cx - cropW / 2).coerceIn(0, source.width - cropW)
        val top = (cy - cropH / 2).coerceIn(0, source.height - cropH)
        return Bitmap.createBitmap(source, left, top, cropW, cropH)
    }

    private fun scaleDownCopy(src: Bitmap, maxEdge: Int): Bitmap {
        val longEdge = maxOf(src.width, src.height)
        return if (longEdge > maxEdge) {
            val scale = maxEdge.toFloat() / longEdge.toFloat()
            val w = (src.width * scale).toInt().coerceAtLeast(64)
            val h = (src.height * scale).toInt().coerceAtLeast(64)
            Bitmap.createScaledBitmap(src, w, h, true)
        } else {
            src.copy(Bitmap.Config.ARGB_8888, false)
        }
    }

    private fun floatToGrayscaleBitmap(data: FloatArray, w: Int, h: Int): Bitmap {
        val n = w * h
        val px = IntArray(n) { i ->
            val v = (data[i].coerceIn(0f, 1f) * 255f).toInt()
            (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        return scaleBitmapIfNeeded(Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888), 512)
    }

    private fun floatToHeatmapBitmap(data: FloatArray, w: Int, h: Int): Bitmap {
        val n = w * h
        val px = IntArray(n) { i ->
            val t = data[i].coerceIn(0f, 1f)
            val r = (t * 2.0f).coerceIn(0f, 1f)
            val g = (1f - abs(t - 0.5f) * 2.1f).coerceIn(0f, 1f)
            val b = (1f - t * 1.4f).coerceIn(0f, 1f)
            Color.rgb((r * 255).toInt(), (g * 255).toInt(), (b * 255).toInt())
        }
        return scaleBitmapIfNeeded(Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888), 512)
    }

    private fun renderFocalPlaneOverlay(
        origThumb: Bitmap,
        depth: FloatArray,
        dW: Int,
        dH: Int,
        zFocus: Float,
        deadZone: Float
    ): Bitmap {
        val w = origThumb.width
        val h = origThumb.height
        val px = IntArray(w * h)
        origThumb.getPixels(px, 0, w, 0, 0, w, h)
        val xRatio = (dW - 1).toFloat() / (w - 1).coerceAtLeast(1)
        val yRatio = (dH - 1).toFloat() / (h - 1).coerceAtLeast(1)

        for (y in 0 until h) {
            val dy = (y * yRatio).toInt().coerceIn(0, dH - 1)
            val dRow = dy * dW
            val pRow = y * w
            for (x in 0 until w) {
                val dx = (x * xRatio).toInt().coerceIn(0, dW - 1)
                val d = depth[dRow + dx]
                val delta = abs(d - zFocus)
                val c = px[pRow + x]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF
                px[pRow + x] = if (delta <= deadZone) {
                    Color.rgb((r * 0.65f).toInt(), (g * 0.65f + 255f * 0.35f).toInt().coerceAtMost(255), (b * 0.65f + 120f * 0.35f).toInt().coerceAtMost(255))
                } else {
                    Color.rgb((r * 0.72f).toInt(), (g * 0.72f).toInt(), (b * 0.72f).toInt())
                }
            }
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun scaleBitmapIfNeeded(bmp: Bitmap, maxEdge: Int): Bitmap {
        val longEdge = maxOf(bmp.width, bmp.height)
        return if (longEdge > maxEdge) {
            val s = maxEdge.toFloat() / longEdge.toFloat()
            val out = Bitmap.createScaledBitmap(bmp, (bmp.width * s).toInt().coerceAtLeast(32), (bmp.height * s).toInt().coerceAtLeast(32), true)
            if (out !== bmp && !bmp.isRecycled) bmp.recycle()
            out
        } else bmp
    }
}

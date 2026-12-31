package com.velaraw.camera.diagnostic

import android.graphics.Bitmap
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
import kotlin.math.abs

/**
 * Developer-only Portrait Diagnostic Lab state holder.
 *
 * Retains the latest portrait capture's 9 inspection layers (downscaled safely <= 720px so RAM stays
 * well under ~18MB total), legacy A/B disc-bokeh render, stage timings, and 1:1 pixel crop extractor
 * (100% / 200% / 300%) for zoom-detail benchmarking against GCam.
 */
object PortraitDiagnosticLab {

    enum class LayerView(val shortLabel: String, val description: String) {
        ORIGINAL("Original", "Upright calibrated source ROI (no blur)"),
        RESOLUTION("Res Audit", "Native source vs output resolution honesty report"),
        RAW_DEPTH("Raw Depth", "Depth Anything V2 percentile-normalized disparity"),
        REFINED_DEPTH("Refined Depth", "RGB-guided depth map (flat walls stay uniform)"),
        SUBJECT_CONF("Subject Conf", "ML Kit raw foreground probability map"),
        ALPHA_MATTE("Alpha Matte", "RGB-guided hair/shoulder alpha matte"),
        FOCAL_PLANE("Focal Plane", "Green band marks sharp z_focus ± dead-zone"),
        COC_MAP("CoC Map", "Continuous physical Circle-of-Confusion heatmap"),
        FINAL_BOKEH("Final Bokeh", "6-level linear-light highlight-aware pyramid")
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

    suspend fun recordSnapshot(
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

        // Recycle previous snapshot bitmaps cleanly off-thread so repeated captures never leak RAM.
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

    /**
     * Extracts an actual 1:1 center or normalized crop enlarged via nearest-neighbor for
     * honest 100% / 200% / 300% zoom-detail inspection (zero smoothing).
     */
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
            // Cool deep blue (sharp / CoC=0) -> cyan -> yellow -> magenta/red (far blur / CoC=1)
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
                    // Subtle luminous green tint marking the sharp focal plane band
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

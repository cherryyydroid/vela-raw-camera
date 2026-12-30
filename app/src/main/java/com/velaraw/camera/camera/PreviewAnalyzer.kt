package com.velaraw.camera.camera

import android.graphics.Bitmap
import android.media.Image
import com.velaraw.camera.data.SceneLuminanceStats
import kotlin.math.abs

/**
 * Lightweight live YUV_420_888 viewfinder analyzer generating:
 * - 64-bin luminance histogram
 * - Scene luminance percentiles (p5, p50, p90, p99), specular vs significant highlight clipping
 * - Highlight-clipping zebra overlay mask & Sobel gradient focus-peaking overlay mask
 */
object PreviewAnalyzer {

    data class AnalysisFrame(
        val histogram: FloatArray,
        val clippingFraction: Float,
        val sceneStats: SceneLuminanceStats,
        val overlayBitmap: Bitmap?
    )

    private const val OVERLAY_W = 160
    private const val OVERLAY_H = 120

    fun analyze(
        image: Image,
        sensorOrientation: Int,
        computeHistogram: Boolean,
        showZebra: Boolean,
        showFocusPeaking: Boolean
    ): AnalysisFrame? {
        if (!computeHistogram && !showZebra && !showFocusPeaking) return null
        val yPlane = image.planes.getOrNull(0) ?: return null
        val buf = yPlane.buffer
        val rowStride = yPlane.rowStride
        val pixelStride = yPlane.pixelStride
        val srcW = image.width
        val srcH = image.height

        val bins = IntArray(64)
        val fineHist = IntArray(256)
        val skyHist = IntArray(256)
        val subjectHist = IntArray(256)
        var totalSamples = 0
        var clippedSamples = 0
        var specularSamples = 0
        var nonSkySamples = 0
        var nonSkyClipped = 0
        var skySamples = 0
        var subjectSamples = 0

        if (computeHistogram) {
            val stepX = (srcW / 64).coerceAtLeast(1)
            val stepY = (srcH / 48).coerceAtLeast(1)
            val rot = ((sensorOrientation % 360) + 360) % 360
            var y = 0
            val bufLimit = buf.limit().toLong()
            while (y < srcH) {
                val rowBase = y.toLong() * rowStride.toLong()
                val ny = y.toFloat() / (srcH - 1).coerceAtLeast(1)
                var x = 0
                while (x < srcW) {
                    val idx = rowBase + x.toLong() * pixelStride.toLong()
                    if (idx in 0L until bufLimit) {
                        val luma = buf.get(idx.toInt()).toInt() and 0xFF
                        bins[luma shr 2]++
                        fineHist[luma]++
                        if (luma >= 245) clippedSamples++
                        if (luma >= 253) specularSamples++
                        totalSamples++

                        // Compute upright normalized vertical coordinate (0 = top sky, 1 = bottom ground).
                        val nx = x.toFloat() / (srcW - 1).coerceAtLeast(1)
                        val uprightY = when (rot) {
                            90 -> 1f - nx
                            270 -> nx
                            180 -> 1f - ny
                            else -> ny
                        }
                        val uprightX = when (rot) {
                            90 -> ny
                            270 -> 1f - ny
                            180 -> 1f - nx
                            else -> nx
                        }
                        if (uprightY <= 0.30f) {
                            skyHist[luma]++
                            skySamples++
                        } else {
                            nonSkySamples++
                            if (luma >= 245) nonSkyClipped++
                            if (uprightY in 0.25f..0.78f && uprightX in 0.22f..0.78f) {
                                subjectHist[luma]++
                                subjectSamples++
                            }
                        }
                    }
                    x += stepX
                }
                y += stepY
            }
        }

        val maxBin = bins.maxOrNull()?.coerceAtLeast(1) ?: 1
        val normalizedHist = FloatArray(64) { bins[it].toFloat() / maxBin.toFloat() }
        val clippingFraction = if (totalSamples > 0) clippedSamples.toFloat() / totalSamples else 0f
        val specularFraction = if (totalSamples > 0) specularSamples.toFloat() / totalSamples else 0f
        val nonSkyClipFrac = if (nonSkySamples > 0) nonSkyClipped.toFloat() / nonSkySamples else 0f

        val p05 = percentile(fineHist, totalSamples, 0.05f)
        val p50 = percentile(fineHist, totalSamples, 0.50f)
        val p90 = percentile(fineHist, totalSamples, 0.90f)
        val p99 = percentile(fineHist, totalSamples, 0.99f)
        val skyP90 = if (skySamples > 0) percentile(skyHist, skySamples, 0.90f) else p90
        val subjectP50 = if (subjectSamples > 0) percentile(subjectHist, subjectSamples, 0.50f) else p50
        val stats = SceneLuminanceStats(
            p05 = p05,
            p50 = p50,
            p90 = p90,
            p99 = p99,
            specularFraction = specularFraction,
            clippingFraction = clippingFraction,
            shadowNoiseRisk = p50 < 0.22f && p05 < 0.04f,
            nonSkyClippingFraction = nonSkyClipFrac,
            skyP90 = skyP90,
            subjectMidtoneP50 = subjectP50
        )

        var overlay: Bitmap? = null
        if (showZebra || showFocusPeaking) {
            val rotate90 = sensorOrientation == 90 || sensorOrientation == 270
            val outW = if (rotate90) OVERLAY_H else OVERLAY_W
            val outH = if (rotate90) OVERLAY_W else OVERLAY_H
            val luma = IntArray(outW * outH)
            val bufLimit = buf.limit().toLong()

            for (oy in 0 until outH) {
                val v = oy.toFloat() / (outH - 1).coerceAtLeast(1)
                for (ox in 0 until outW) {
                    val u = ox.toFloat() / (outW - 1).coerceAtLeast(1)
                    val (snx, sny) = CameraOrientation.viewfinderNormToSensorNorm(u, v, sensorOrientation)
                    val sx = (snx * (srcW - 1)).toInt().coerceIn(0, srcW - 1)
                    val sy = (sny * (srcH - 1)).toInt().coerceIn(0, srcH - 1)
                    val idx = sy.toLong() * rowStride.toLong() + sx.toLong() * pixelStride.toLong()
                    luma[oy * outW + ox] = if (idx in 0L until bufLimit) buf.get(idx.toInt()).toInt() and 0xFF else 0
                }
            }

            val pixels = IntArray(outW * outH)
            for (y in 1 until outH - 1) {
                for (x in 1 until outW - 1) {
                    val i = y * outW + x
                    val c = luma[i]

                    var outColor = 0
                    if (showZebra && c >= 245 && ((x + y) and 3) < 2) {
                        outColor = 0xAAFF5A4E.toInt()
                    } else if (showFocusPeaking) {
                        val gx = -luma[(y - 1) * outW + (x - 1)] + luma[(y - 1) * outW + (x + 1)] -
                            2 * luma[y * outW + (x - 1)] + 2 * luma[y * outW + (x + 1)] -
                            luma[(y + 1) * outW + (x - 1)] + luma[(y + 1) * outW + (x + 1)]
                        val gy = -luma[(y - 1) * outW + (x - 1)] - 2 * luma[(y - 1) * outW + x] -
                            luma[(y - 1) * outW + (x + 1)] +
                            luma[(y + 1) * outW + (x - 1)] + 2 * luma[(y + 1) * outW + x] +
                            luma[(y + 1) * outW + (x + 1)]
                        val mag = abs(gx) + abs(gy)
                        if (mag > 145) {
                            outColor = 0xCC4FE8FF.toInt()
                        }
                    }
                    pixels[i] = outColor
                }
            }
            overlay = Bitmap.createBitmap(pixels, outW, outH, Bitmap.Config.ARGB_8888)
        }

        return AnalysisFrame(normalizedHist, clippingFraction, stats, overlay)
    }

    private fun percentile(hist: IntArray, total: Int, fraction: Float): Float {
        if (total <= 0) return 0f
        val target = (total * fraction).toInt().coerceIn(1, total)
        var acc = 0
        for (i in 0..255) {
            acc += hist[i]
            if (acc >= target) return i / 255f
        }
        return 1f
    }
}

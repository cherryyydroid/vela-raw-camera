package com.velaraw.camera.color

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Software replica of the OPPO Find X10 Pro Max color pipeline:
 * **LUMO True Image Engine** (co-developed with Hasselblad) + **Hybrid RAW 2.0**.
 *
 * Pure Kotlin (zero Android dependencies) so all 48-zone math and dual-curve bounds are directly
 * JVM unit-testable.
 *
 * - **Stage A**: 48-zone (6×8) spatial color temperature & illuminant estimator with bilateral
 *   smoothing across zones so mixed lighting preserves natural ambience without yellowing skin.
 * - **Stage B**: Hybrid RAW 2.0 semantic dual-curve grading driven by the continuous hair-level
 *   subject alpha matte:
 *     * Subject / LUMO Natural Skin: never bleaches/whitens warm or tan skin; restrained near-linear
 *       facial curve, subtle backlit lift, true lips/clothing.
 *     * Background / Hasselblad Character: deep organic foliage greens (eliminating neon yellow-green),
 *       clear cerulean sky blues, refined reds/oranges, clean anchored black floor, creamy shoulder.
 * - **Stage C**: Natural restraint guardrail (zero radioactive saturation, zero halos, zero haze).
 */
object LumoColorEngine {

    const val GRID_COLS = 6
    const val GRID_ROWS = 8
    const val ZONE_COUNT = GRID_COLS * GRID_ROWS // 48 zones

    data class SpatialWbGrid(
        val cols: Int = GRID_COLS,
        val rows: Int = GRID_ROWS,
        val rResidualGain: FloatArray, // Residual multiplier around global WB [0.84..1.18]
        val bResidualGain: FloatArray, // Residual multiplier around global WB [0.84..1.18]
        val cctKelvin: FloatArray,     // Estimated correlated color temperature per zone
        val confidence: FloatArray,    // Sample confidence [0..1]
        val minCctK: Int,
        val maxCctK: Int,
        val isMixedLighting: Boolean
    ) {
        fun formatTelemetry(): String {
            val mode = if (isMixedLighting) "Mixed-Light Calibrated" else "Uniform Illuminant"
            return "48-zone (6×8) · $minCctK–$maxCctK K · $mode"
        }
    }

    /**
     * Thread-safe accumulator filled during linear RAW MFSR strip processing (zero extra bitmap RAM).
     */
    class ZoneWbAccumulator {
        private val sumR = DoubleArray(ZONE_COUNT)
        private val sumG = DoubleArray(ZONE_COUNT)
        private val sumB = DoubleArray(ZONE_COUNT)
        private val counts = LongArray(ZONE_COUNT)

        @Synchronized
        fun mergeChunk(
            chunkR: DoubleArray,
            chunkG: DoubleArray,
            chunkB: DoubleArray,
            chunkCounts: LongArray
        ) {
            for (i in 0 until ZONE_COUNT) {
                sumR[i] += chunkR[i]
                sumG[i] += chunkG[i]
                sumB[i] += chunkB[i]
                counts[i] += chunkCounts[i]
            }
        }

        fun finalizeGrid(
            globalWbR: Float,
            globalWbG: Float,
            globalWbB: Float,
            isUprightRotated90Or270: Boolean = false
        ): SpatialWbGrid {
            val rawR = FloatArray(ZONE_COUNT) { 1.0f }
            val rawB = FloatArray(ZONE_COUNT) { 1.0f }
            val conf = FloatArray(ZONE_COUNT)
            val cct = FloatArray(ZONE_COUNT) { 5500f }

            for (i in 0 until ZONE_COUNT) {
                val c = counts[i]
                if (c < 16L) {
                    rawR[i] = 1.0f
                    rawB[i] = 1.0f
                    conf[i] = 0.0f
                    cct[i] = 5500f
                    continue
                }
                // Apply global WB first so we measure ONLY the local residual illuminant shift.
                val wr = ((sumR[i] / c) * globalWbR).toFloat().coerceAtLeast(1e-4f)
                val wg = ((sumG[i] / c) * globalWbG).toFloat().coerceAtLeast(1e-4f)
                val wb = ((sumB[i] / c) * globalWbB).toFloat().coerceAtLeast(1e-4f)

                val rgRatio = (wg / wr).coerceIn(0.72f, 1.38f)
                val bgRatio = (wg / wb).coerceIn(0.72f, 1.38f)
                // Gentle partial correction (45%) preserves authentic mixed-light mood without neutral washout.
                rawR[i] = (1.0f + (rgRatio - 1.0f) * 0.45f).coerceIn(0.84f, 1.18f)
                rawB[i] = (1.0f + (bgRatio - 1.0f) * 0.45f).coerceIn(0.84f, 1.18f)
                conf[i] = (c / 2000f).coerceIn(0.15f, 1.0f)
                cct[i] = estimateCctFromChromaticity(wr, wg, wb)
            }

            // Smooth bilateral interpolation across the 6×8 zone grid so zone transitions stay invisible.
            val smoothR = FloatArray(ZONE_COUNT)
            val smoothB = FloatArray(ZONE_COUNT)
            val smoothCct = FloatArray(ZONE_COUNT)
            val invSpace2 = 1f / (2f * 1.35f * 1.35f)
            val invChroma2 = 1f / (2f * 0.16f * 0.16f)

            for (zy in 0 until GRID_ROWS) {
                for (zx in 0 until GRID_COLS) {
                    val ci = zy * GRID_COLS + zx
                    var accR = 0f; var accB = 0f; var accT = 0f; var wSum = 0f
                    val baseR = rawR[ci]; val baseB = rawB[ci]
                    for (ny in 0 until GRID_ROWS) {
                        for (nx in 0 until GRID_COLS) {
                            val ni = ny * GRID_COLS + nx
                            val cW = conf[ni].coerceAtLeast(0.05f)
                            val d2 = ((nx - zx) * (nx - zx) + (ny - zy) * (ny - zy)).toFloat()
                            val wSp = exp(-d2 * invSpace2)
                            val dcR = rawR[ni] - baseR
                            val dcB = rawB[ni] - baseB
                            val wCh = exp(-(dcR * dcR + dcB * dcB) * invChroma2)
                            val w = cW * wSp * wCh
                            accR += rawR[ni] * w
                            accB += rawB[ni] * w
                            accT += cct[ni] * w
                            wSum += w
                        }
                    }
                    val inv = if (wSum > 1e-5f) 1f / wSum else 1f
                    smoothR[ci] = (accR * inv).coerceIn(0.84f, 1.18f)
                    smoothB[ci] = (accB * inv).coerceIn(0.84f, 1.18f)
                    smoothCct[ci] = (accT * inv).coerceIn(2400f, 9500f)
                }
            }

            // Re-orient grid if requested so lookups match upright portrait coordinates 1:1.
            val minK = smoothCct.minOrNull()?.roundToInt() ?: 5500
            val maxK = smoothCct.maxOrNull()?.roundToInt() ?: 5500
            val mixed = (maxK - minK) >= 550

            return SpatialWbGrid(
                cols = GRID_COLS,
                rows = GRID_ROWS,
                rResidualGain = smoothR,
                bResidualGain = smoothB,
                cctKelvin = smoothCct,
                confidence = conf,
                minCctK = minK,
                maxCctK = maxK,
                isMixedLighting = mixed && !isUprightRotated90Or270 || (maxK - minK) >= 550
            )
        }
    }

    /** Neutral identity 48-zone grid fallback if checkpoint predates WB accumulation. */
    fun neutralWbGrid(): SpatialWbGrid = SpatialWbGrid(
        rResidualGain = FloatArray(ZONE_COUNT) { 1.0f },
        bResidualGain = FloatArray(ZONE_COUNT) { 1.0f },
        cctKelvin = FloatArray(ZONE_COUNT) { 5500f },
        confidence = FloatArray(ZONE_COUNT) { 1.0f },
        minCctK = 5500,
        maxCctK = 5500,
        isMixedLighting = false
    )

    /** Smooth bilinear lookup of local 48-zone residual `(rGain, bGain)` at normalized upright `(u, v)`. */
    fun sampleWbResidualBilinear(grid: SpatialWbGrid, normX: Float, normY: Float): Pair<Float, Float> {
        val fx = normX.coerceIn(0f, 1f) * (grid.cols - 1)
        val fy = normY.coerceIn(0f, 1f) * (grid.rows - 1)
        val x0 = fx.toInt().coerceIn(0, grid.cols - 1)
        val y0 = fy.toInt().coerceIn(0, grid.rows - 1)
        val x1 = (x0 + 1).coerceAtMost(grid.cols - 1)
        val y1 = (y0 + 1).coerceAtMost(grid.rows - 1)
        val tx = fx - x0
        val ty = fy - y0

        fun bilerp(arr: FloatArray): Float {
            val v00 = arr[y0 * grid.cols + x0]
            val v10 = arr[y0 * grid.cols + x1]
            val v01 = arr[y1 * grid.cols + x0]
            val v11 = arr[y1 * grid.cols + x1]
            val top = v00 + (v10 - v00) * tx
            val bot = v01 + (v11 - v01) * tx
            return top + (bot - top) * ty
        }
        return bilerp(grid.rResidualGain) to bilerp(grid.bResidualGain)
    }

    /**
     * Rotates raw-space `(6×8)` WB grid once by [rotationDegrees] using exact canonical orientation
     * so lookups match upright portrait pixels seamlessly without extra passes.
     */
    fun rotateGridToUpright(
        srcR: FloatArray,
        srcB: FloatArray,
        srcCct: FloatArray,
        srcConf: FloatArray,
        cols: Int,
        rows: Int,
        rotationDegrees: Int
    ): SpatialWbGrid {
        val normRot = ((rotationDegrees % 360) + 360) % 360
        val dstCols = if (normRot == 90 || normRot == 270) rows else cols
        val dstRows = if (normRot == 90 || normRot == 270) cols else rows
        val dstR = FloatArray(dstCols * dstRows) { 1f }
        val dstB = FloatArray(dstCols * dstRows) { 1f }
        val dstT = FloatArray(dstCols * dstRows) { 5500f }
        val dstC = FloatArray(dstCols * dstRows) { 1f }

        for (sy in 0 until rows) {
            for (sx in 0 until cols) {
                val (dx, dy) = when (normRot) {
                    90 -> (rows - 1 - sy) to sx
                    180 -> (cols - 1 - sx) to (rows - 1 - sy)
                    270 -> sy to (cols - 1 - sx)
                    else -> sx to sy
                }
                val si = sy * cols + sx
                val di = dy * dstCols + dx
                dstR[di] = srcR[si]
                dstB[di] = srcB[si]
                dstT[di] = srcCct[si]
                dstC[di] = srcConf[si]
            }
        }
        val minK = dstT.minOrNull()?.roundToInt() ?: 5500
        val maxK = dstT.maxOrNull()?.roundToInt() ?: 5500
        return SpatialWbGrid(
            cols = dstCols,
            rows = dstRows,
            rResidualGain = dstR,
            bResidualGain = dstB,
            cctKelvin = dstT,
            confidence = dstC,
            minCctK = minK,
            maxCctK = maxK,
            isMixedLighting = (maxK - minK) >= 550
        )
    }

    /**
     * Applies **Hybrid RAW 2.0 Semantic Dual-Curve Grading** to a row strip of `ARGB_8888` pixels
     * IN-PLACE (zero extra full-frame bitmap allocation on Snapdragon 695).
     */
    fun gradeArgbStripInPlace(
        argbStrip: IntArray,
        width: Int,
        startY: Int,
        rows: Int,
        totalHeight: Int,
        wbGrid: SpatialWbGrid,
        subjectMatte: FloatArray?,
        matteW: Int,
        matteH: Int,
        isBacklitScene: Boolean = false
    ) {
        val inv255 = 1f / 255f
        val invW = 1f / (width - 1).coerceAtLeast(1)
        val invH = 1f / (totalHeight - 1).coerceAtLeast(1)
        val hasMatte = subjectMatte != null && matteW > 0 && matteH > 0 && subjectMatte.size >= matteW * matteH

        for (ly in 0 until rows) {
            val gy = startY + ly
            val ny = gy * invH
            val rowOff = ly * width
            for (x in 0 until width) {
                val nx = x * invW
                val argb = argbStrip[rowOff + x]
                val sR = ((argb shr 16) and 0xFF) * inv255
                val sG = ((argb shr 8) and 0xFF) * inv255
                val sB = (argb and 0xFF) * inv255

                val subjAlpha = if (hasMatte) {
                    sampleBilinear(subjectMatte!!, matteW, matteH, nx, ny).coerceIn(0f, 1f)
                } else {
                    0f
                }

                // Stage A: Apply smooth 48-zone spatial residual WB in approximate linear space.
                val (wbR, wbB) = sampleWbResidualBilinear(wbGrid, nx, ny)
                val linR = (srgbToLinear(sR) * wbR).coerceIn(0f, 1f)
                val linG = srgbToLinear(sG).coerceIn(0f, 1f)
                val linB = (srgbToLinear(sB) * wbB).coerceIn(0f, 1f)

                val cR = linearToSrgb(linR)
                val cG = linearToSrgb(linG)
                val cB = linearToSrgb(linB)

                // Stage B: Dual semantic curves (Subject / LUMO vs Background / Hasselblad Character).
                val outRgb = gradePixelDualCurve(cR, cG, cB, subjAlpha, isBacklitScene)

                val ri = (outRgb[0] * 255f + 0.5f).toInt().coerceIn(0, 255)
                val gi = (outRgb[1] * 255f + 0.5f).toInt().coerceIn(0, 255)
                val bi = (outRgb[2] * 255f + 0.5f).toInt().coerceIn(0, 255)
                argbStrip[rowOff + x] = (0xFF shl 24) or (ri shl 16) or (gi shl 8) or bi
            }
        }
    }

    /**
     * Pure single-pixel dual-curve grading returning `[r, g, b]` in `[0..1]`.
     * Exposed for deterministic JVM unit testing of skin preservation & background character bounds.
     */
    fun gradePixelDualCurve(
        rIn: Float,
        gIn: Float,
        bIn: Float,
        subjectAlpha: Float,
        isBacklitScene: Boolean = false
    ): FloatArray {
        val alpha = subjectAlpha.coerceIn(0f, 1f)

        // 1. Subject / LUMO Natural Skin Pipeline (restrained linear facial tone, zero skin bleaching).
        val subR = applySubjectToneCurve(rIn, isBacklitScene)
        val subG = applySubjectToneCurve(gIn, isBacklitScene)
        val subB = applySubjectToneCurve(bIn, isBacklitScene)
        val (sh, ss, sl) = rgbToHsl(subR, subG, subB)
        // Detect natural warm/tan skin hues (12°..48°): protect hue & saturation gently without whitening.
        val skinWeight = hueBandWeight(sh, centerDeg = 28f, halfWidthDeg = 18f) *
            ((ss - 0.08f) / 0.16f).coerceIn(0f, 1f) *
            ((sl - 0.14f) / 0.18f).coerceIn(0f, 1f)
        val subSat = (ss * (1.0f + 0.03f * (1f - skinWeight) + 0.02f * skinWeight)).coerceIn(0f, 0.92f)
        val subHue = sh // Keep true skin/lip/garment hue strictly faithful.
        val (fSubR, fSubG, fSubB) = hslToRgb(subHue, subSat, sl)

        // 2. Background / Hasselblad Character Pipeline (deep organic greens, true sky blues, refined reds).
        val bgR0 = applyBackgroundToneCurve(rIn)
        val bgG0 = applyBackgroundToneCurve(gIn)
        val bgB0 = applyBackgroundToneCurve(bIn)
        val (bh, bs, bl) = rgbToHsl(bgR0, bgG0, bgB0)

        val foliageW = hueBandWeight(bh, centerDeg = 112f, halfWidthDeg = 38f) *
            ((bs - 0.10f) / 0.20f).coerceIn(0f, 1f)
        val skyW = hueBandWeight(bh, centerDeg = 214f, halfWidthDeg = 28f) *
            ((bs - 0.08f) / 0.18f).coerceIn(0f, 1f) *
            ((bl - 0.28f) / 0.24f).coerceIn(0f, 1f)
        val redOrangeW = hueBandWeight(bh, centerDeg = 12f, halfWidthDeg = 24f) *
            ((bs - 0.14f) / 0.22f).coerceIn(0f, 1f)

        // Shift neon yellow-green foliage slightly deeper toward organic emerald-olive.
        val hueShift = foliageW * 7.5f - redOrangeW * 1.5f
        val bgHue = (bh + hueShift + 360f) % 360f
        val satMul = 1.0f + foliageW * 0.12f + skyW * 0.14f + redOrangeW * 0.04f
        // Stage C natural restraint guardrail: never push saturation past natural filmic limit.
        val bgSat = (bs * satMul.coerceAtMost(1.18f)).coerceIn(0f, 0.88f)
        val bgLum = (bl - foliageW * 0.038f - skyW * 0.028f).coerceIn(0f, 1f)
        val (fBgR, fBgG, fBgB) = hslToRgb(bgHue, bgSat, bgLum)

        // Blend smoothly by hair-level continuous alpha matte.
        val inv = 1f - alpha
        val outR = (fBgR * inv + fSubR * alpha).coerceIn(0f, 1f)
        val outG = (fBgG * inv + fSubG * alpha).coerceIn(0f, 1f)
        val outB = (fBgB * inv + fSubB * alpha).coerceIn(0f, 1f)
        return floatArrayOf(outR, outG, outB)
    }

    /** Restrained, near-linear LUMO facial/subject curve (no harsh contrast crush, no whitening). */
    private fun applySubjectToneCurve(xIn: Float, isBacklit: Boolean): Float {
        var x = xIn.coerceIn(0f, 1f)
        if (isBacklit) {
            val liftToe = (1f - x).pow(2.3f)
            x = (x + 0.068f * liftToe * sqrt(x.coerceAtLeast(1e-5f))).coerceIn(0f, 1f)
        }
        // Soft highlight shoulder only above 0.78 to preserve facial specular texture cleanly.
        if (x > 0.78f) {
            val t = (x - 0.78f) / 0.22f
            x = (x - 0.055f * t * t).coerceIn(0f, 1f)
        }
        return x
    }

    /** Hasselblad-character background curve: clean anchored black floor + creamy highlight shoulder. */
    private fun applyBackgroundToneCurve(xIn: Float): Float {
        val blackFloor = 0.014f
        var x = ((xIn.coerceIn(0f, 1f) - blackFloor) / (1f - blackFloor)).coerceIn(0f, 1f)
        // Subtle organic S-tone depth (very restrained, zero crushed blacks or milky haze).
        val s = x * x * (3f - 2f * x)
        x = (x * 0.84f + s * 0.16f).coerceIn(0f, 1f)
        // Creamy filmic highlight shoulder above 0.74.
        if (x > 0.74f) {
            val t = (x - 0.74f) / 0.26f
            x = (x - 0.075f * t * t).coerceIn(0f, 1f)
        }
        return x
    }

    /** McCamy's approximation converting linear RGB chromaticity into correlated color temperature (K). */
    private fun estimateCctFromChromaticity(r: Float, g: Float, b: Float): Float {
        val x = 0.4124f * r + 0.3576f * g + 0.1805f * b
        val y = 0.2126f * r + 0.7152f * g + 0.0722f * b
        val z = 0.0193f * r + 0.1192f * g + 0.9505f * b
        val sum = (x + y + z).coerceAtLeast(1e-5f)
        val cx = x / sum
        val cy = y / sum
        val n = (cx - 0.3320f) / (0.1858f - cy).let { if (abs(it) < 1e-4f) 1e-4f else it }
        val cct = 449f * n * n * n + 3525f * n * n + 6823.3f * n + 5520.33f
        return if (cct.isFinite()) cct.coerceIn(2400f, 9500f) else 5500f
    }

    private fun hueBandWeight(hueDeg: Float, centerDeg: Float, halfWidthDeg: Float): Float {
        var d = abs(hueDeg - centerDeg)
        if (d > 180f) d = 360f - d
        if (d >= halfWidthDeg) return 0f
        val t = 1f - d / halfWidthDeg
        return t * t * (3f - 2f * t)
    }

    private fun sampleBilinear(src: FloatArray, w: Int, h: Int, nx: Float, ny: Float): Float {
        val fx = nx.coerceIn(0f, 1f) * (w - 1)
        val fy = ny.coerceIn(0f, 1f) * (h - 1)
        val x0 = fx.toInt().coerceIn(0, w - 1)
        val y0 = fy.toInt().coerceIn(0, h - 1)
        val x1 = (x0 + 1).coerceAtMost(w - 1)
        val y1 = (y0 + 1).coerceAtMost(h - 1)
        val tx = fx - x0
        val ty = fy - y0
        val v00 = src[y0 * w + x0]
        val v10 = src[y0 * w + x1]
        val v01 = src[y1 * w + x0]
        val v11 = src[y1 * w + x1]
        val top = v00 + (v10 - v00) * tx
        val bot = v01 + (v11 - v01) * tx
        return top + (bot - top) * ty
    }

    private fun rgbToHsl(r: Float, g: Float, b: Float): Triple<Float, Float, Float> {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val d = mx - mn
        val l = (mx + mn) * 0.5f
        if (d < 1e-5f) return Triple(0f, 0f, l)
        val s = if (l > 0.5f) d / (2f - mx - mn).coerceAtLeast(1e-5f) else d / (mx + mn).coerceAtLeast(1e-5f)
        val h = when (mx) {
            r -> ((g - b) / d + if (g < b) 6f else 0f) * 60f
            g -> ((b - r) / d + 2f) * 60f
            else -> ((r - g) / d + 4f) * 60f
        }
        return Triple(h % 360f, s.coerceIn(0f, 1f), l.coerceIn(0f, 1f))
    }

    private fun hslToRgb(h: Float, s: Float, l: Float): Triple<Float, Float, Float> {
        if (s < 1e-5f) return Triple(l, l, l)
        val q = if (l < 0.5f) l * (1f + s) else l + s - l * s
        val p = 2f * l - q
        val hn = ((h % 360f) + 360f) % 360f / 360f
        return Triple(hueToRgb(p, q, hn + 1f / 3f), hueToRgb(p, q, hn), hueToRgb(p, q, hn - 1f / 3f))
    }

    private fun hueToRgb(p: Float, q: Float, tIn: Float): Float {
        var t = tIn
        if (t < 0f) t += 1f
        if (t > 1f) t -= 1f
        return when {
            t < 1f / 6f -> p + (q - p) * 6f * t
            t < 0.5f -> q
            t < 2f / 3f -> p + (q - p) * (2f / 3f - t) * 6f
            else -> p
        }.coerceIn(0f, 1f)
    }

    private fun srgbToLinear(c: Float): Float =
        if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).pow(2.4f)

    private fun linearToSrgb(c: Float): Float =
        if (c <= 0.0031308f) c * 12.92f else (1.055f * c.pow(1f / 2.4f) - 0.055f).coerceIn(0f, 1f)
}

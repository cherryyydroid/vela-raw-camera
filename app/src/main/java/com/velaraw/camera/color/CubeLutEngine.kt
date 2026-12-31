package com.velaraw.camera.color

import java.io.BufferedReader
import java.io.InputStream
import java.io.InputStreamReader
import kotlin.math.floor

/**
 * Spec-compliant **Adobe `.cube` 3D LUT** parser & **tetrahedral interpolator**.
 *
 * Replaces the formula-based LUMO Stage B/C grading so photos are NEVER double-graded:
 * - Supports `LUT_3D_SIZE` `17`, `33`, and `64` (plus any valid `2..128` grid for synthetic tests).
 * - Honors `TITLE`, `DOMAIN_MIN`, `DOMAIN_MAX`, comments (`#`), and R-fastest Adobe ordering.
 * - Uses 6-simplex tetrahedral interpolation (zero banding on skies, skin, or subtle gradients).
 * - Pure Kotlin (zero Android dependencies) so all parser & interpolation math is JVM unit-testable.
 */
object CubeLutEngine {

    const val DEFAULT_SUBJECT_ASSET = "luts/lumo_subject_hncs.cube"
    const val DEFAULT_BACKGROUND_ASSET = "luts/lumo_background_hasselblad.cube"
    const val DEFAULT_SUBJECT_LABEL = "LUMO Subject HNCS (Built-in)"
    const val DEFAULT_BACKGROUND_LABEL = "Hasselblad Background (Built-in)"

    class CubeLut3D(
        val title: String,
        val size: Int,
        val domainMin: FloatArray, // [rMin, gMin, bMin]
        val domainMax: FloatArray, // [rMax, gMax, bMax]
        val table: FloatArray      // size^3 * 3 packed [r, g, b], R varies fastest (index = (b*N + g)*N + r)
    ) {
        val invSpanR: Float = 1f / (domainMax[0] - domainMin[0]).coerceAtLeast(1e-6f)
        val invSpanG: Float = 1f / (domainMax[1] - domainMin[1]).coerceAtLeast(1e-6f)
        val invSpanB: Float = 1f / (domainMax[2] - domainMin[2]).coerceAtLeast(1e-6f)
        val maxIdx: Float = (size - 1).toFloat()
        val strideG: Int = size * 3
        val strideB: Int = size * size * 3

        /**
         * Exact Adobe/Sakamoto **tetrahedral interpolation** on the 3D LUT cube.
         * Writes finite `[0..1]` clamped RGB into [outRgb].
         */
        fun sampleTetrahedral(rIn: Float, gIn: Float, bIn: Float, outRgb: FloatArray) {
            val rn = if (rIn.isFinite()) ((rIn - domainMin[0]) * invSpanR).coerceIn(0f, 1f) else 0f
            val gn = if (gIn.isFinite()) ((gIn - domainMin[1]) * invSpanG).coerceIn(0f, 1f) else 0f
            val bn = if (bIn.isFinite()) ((bIn - domainMin[2]) * invSpanB).coerceIn(0f, 1f) else 0f

            val fr = rn * maxIdx
            val fg = gn * maxIdx
            val fb = bn * maxIdx

            val r0 = floor(fr).toInt().coerceIn(0, size - 1)
            val g0 = floor(fg).toInt().coerceIn(0, size - 1)
            val b0 = floor(fb).toInt().coerceIn(0, size - 1)
            val r1 = (r0 + 1).coerceAtMost(size - 1)
            val g1 = (g0 + 1).coerceAtMost(size - 1)
            val b1 = (b0 + 1).coerceAtMost(size - 1)

            val dr = fr - r0
            val dg = fg - g0
            val db = fb - b0

            val o000 = b0 * strideB + g0 * strideG + r0 * 3
            val o111 = b1 * strideB + g1 * strideG + r1 * 3

            val oA: Int
            val oB: Int
            val w0: Float
            val w1: Float
            val w2: Float
            val w3: Float

            if (dr >= dg) {
                if (dg >= db) {
                    // dr >= dg >= db : (000 -> 100 -> 110 -> 111)
                    oA = b0 * strideB + g0 * strideG + r1 * 3
                    oB = b0 * strideB + g1 * strideG + r1 * 3
                    w0 = 1f - dr
                    w1 = dr - dg
                    w2 = dg - db
                    w3 = db
                } else if (dr >= db) {
                    // dr >= db > dg : (000 -> 100 -> 101 -> 111)
                    oA = b0 * strideB + g0 * strideG + r1 * 3
                    oB = b1 * strideB + g0 * strideG + r1 * 3
                    w0 = 1f - dr
                    w1 = dr - db
                    w2 = db - dg
                    w3 = dg
                } else {
                    // db > dr >= dg : (000 -> 001 -> 101 -> 111)
                    oA = b1 * strideB + g0 * strideG + r0 * 3
                    oB = b1 * strideB + g0 * strideG + r1 * 3
                    w0 = 1f - db
                    w1 = db - dr
                    w2 = dr - dg
                    w3 = dg
                }
            } else {
                if (db >= dg) {
                    // db >= dg > dr : (000 -> 001 -> 011 -> 111)
                    oA = b1 * strideB + g0 * strideG + r0 * 3
                    oB = b1 * strideB + g1 * strideG + r0 * 3
                    w0 = 1f - db
                    w1 = db - dg
                    w2 = dg - dr
                    w3 = dr
                } else if (db >= dr) {
                    // dg > db >= dr : (000 -> 010 -> 011 -> 111)
                    oA = b0 * strideB + g1 * strideG + r0 * 3
                    oB = b1 * strideB + g1 * strideG + r0 * 3
                    w0 = 1f - dg
                    w1 = dg - db
                    w2 = db - dr
                    w3 = dr
                } else {
                    // dg > dr > db : (000 -> 010 -> 110 -> 111)
                    oA = b0 * strideB + g1 * strideG + r0 * 3
                    oB = b0 * strideB + g1 * strideG + r1 * 3
                    w0 = 1f - dg
                    w1 = dg - dr
                    w2 = dr - db
                    w3 = db
                }
            }

            outRgb[0] = (w0 * table[o000] + w1 * table[oA] + w2 * table[oB] + w3 * table[o111]).coerceIn(0f, 1f)
            outRgb[1] = (w0 * table[o000 + 1] + w1 * table[oA + 1] + w2 * table[oB + 1] + w3 * table[o111 + 1]).coerceIn(0f, 1f)
            outRgb[2] = (w0 * table[o000 + 2] + w1 * table[oA + 2] + w2 * table[oB + 2] + w3 * table[o111 + 2]).coerceIn(0f, 1f)
        }
    }

    /** Generates an exact identity `.cube` LUT of size [size] (e.g. `17`, `33`, `64`). */
    fun createIdentityLut(size: Int = 33, title: String = "Identity"): CubeLut3D {
        require(size in 2..128) { "Invalid LUT size: $size" }
        val table = FloatArray(size * size * size * 3)
        val inv = 1f / (size - 1)
        var ptr = 0
        for (b in 0 until size) {
            val bv = b * inv
            for (g in 0 until size) {
                val gv = g * inv
                for (r in 0 until size) {
                    table[ptr++] = r * inv
                    table[ptr++] = gv
                    table[ptr++] = bv
                }
            }
        }
        return CubeLut3D(title, size, floatArrayOf(0f, 0f, 0f), floatArrayOf(1f, 1f, 1f), table)
    }

    /** Parses an Adobe `.cube` 3D LUT stream cleanly (`17³`, `33³`, `64³`, `DOMAIN_MIN`/`DOMAIN_MAX`). */
    fun parseCube(stream: InputStream, fallbackTitle: String = "Custom LUT"): CubeLut3D {
        BufferedReader(InputStreamReader(stream, Charsets.UTF_8), 32 * 1024).use { reader ->
            var title = fallbackTitle
            var size = 0
            val domMin = floatArrayOf(0f, 0f, 0f)
            val domMax = floatArrayOf(1f, 1f, 1f)
            var table: FloatArray? = null
            var writeIdx = 0

            while (true) {
                val rawLine = reader.readLine() ?: break
                val hashIdx = rawLine.indexOf('#')
                val line = (if (hashIdx >= 0) rawLine.substring(0, hashIdx) else rawLine).trim()
                if (line.isEmpty()) continue

                when {
                    line.startsWith("TITLE", ignoreCase = true) -> {
                        title = line.substring(5).trim().trim('"').ifEmpty { fallbackTitle }
                    }
                    line.startsWith("LUT_3D_SIZE", ignoreCase = true) -> {
                        val tok = line.split(Regex("\\s+")).getOrNull(1)
                            ?: throw IllegalArgumentException("Malformed LUT_3D_SIZE line")
                        size = tok.toInt()
                        if (size !in 2..128) {
                            throw IllegalArgumentException("Unsupported LUT_3D_SIZE: $size (expected 17, 33, or 64)")
                        }
                        val count = size.toLong() * size.toLong() * size.toLong() * 3L
                        require(count <= 64L * 64L * 64L * 3L * 8L) { "LUT exceeds safety limit" }
                        table = FloatArray(count.toInt())
                    }
                    line.startsWith("DOMAIN_MIN", ignoreCase = true) -> {
                        val toks = line.split(Regex("\\s+"))
                        if (toks.size >= 4) {
                            domMin[0] = toks[1].toFloat()
                            domMin[1] = toks[2].toFloat()
                            domMin[2] = toks[3].toFloat()
                        }
                    }
                    line.startsWith("DOMAIN_MAX", ignoreCase = true) -> {
                        val toks = line.split(Regex("\\s+"))
                        if (toks.size >= 4) {
                            domMax[0] = toks[1].toFloat()
                            domMax[1] = toks[2].toFloat()
                            domMax[2] = toks[3].toFloat()
                        }
                    }
                    line.startsWith("LUT_1D_SIZE", ignoreCase = true) -> {
                        throw IllegalArgumentException("1D .cube LUTs are not supported; supply a 3D .cube LUT")
                    }
                    else -> {
                        val dst = table ?: throw IllegalArgumentException("Data appeared before LUT_3D_SIZE")
                        if (writeIdx + 3 > dst.size) continue
                        val parts = line.split(Regex("\\s+"))
                        if (parts.size < 3) continue
                        val rv = parts[0].toFloatOrNull() ?: throw IllegalArgumentException("Invalid float in LUT: $line")
                        val gv = parts[1].toFloatOrNull() ?: throw IllegalArgumentException("Invalid float in LUT: $line")
                        val bv = parts[2].toFloatOrNull() ?: throw IllegalArgumentException("Invalid float in LUT: $line")
                        dst[writeIdx++] = if (rv.isFinite()) rv.coerceIn(0f, 1f) else 0f
                        dst[writeIdx++] = if (gv.isFinite()) gv.coerceIn(0f, 1f) else 0f
                        dst[writeIdx++] = if (bv.isFinite()) bv.coerceIn(0f, 1f) else 0f
                    }
                }
            }

            val finalTable = table ?: throw IllegalArgumentException("Missing LUT_3D_SIZE header")
            if (writeIdx < finalTable.size) {
                throw IllegalArgumentException(
                    "Truncated .cube LUT: got ${writeIdx / 3} entries, expected ${finalTable.size / 3}"
                )
            }
            for (c in 0..2) {
                if (domMax[c] <= domMin[c]) {
                    throw IllegalArgumentException("Invalid DOMAIN bounds on channel $c")
                }
            }
            return CubeLut3D(title, size, domMin, domMax, finalTable)
        }
    }

    /**
     * Applies **Stage A 48-zone residual WB** (optional) followed by **Dual `.cube` 3D LUT** grading
     * IN-PLACE on a 256-row `ARGB_8888` strip — blending [subjectLut] on the SAM 2.1 subject matte
     * and [backgroundLut] on the background across a softly feathered boundary band (`0.18..0.82`).
     *
     * Strictly NO formula-based Stage B/C curves are applied on top of the LUTs!
     */
    fun applyDualLutsArgbStripInPlace(
        argbStrip: IntArray,
        width: Int,
        startY: Int,
        rows: Int,
        totalHeight: Int,
        wbGrid: LumoColorEngine.SpatialWbGrid?,
        subjectMatte: FloatArray?,
        matteW: Int,
        matteH: Int,
        subjectLut: CubeLut3D,
        backgroundLut: CubeLut3D,
        lutIntensity: Float = 1.0f
    ) {
        val intensity = lutIntensity.coerceIn(0f, 1f)
        val inv255 = 1f / 255f
        val invW = 1f / (width - 1).coerceAtLeast(1)
        val invH = 1f / (totalHeight - 1).coerceAtLeast(1)
        val hasMatte = subjectMatte != null && matteW > 0 && matteH > 0 && subjectMatte.size >= matteW * matteH
        val subRgb = FloatArray(3)
        val bgRgb = FloatArray(3)

        for (ly in 0 until rows) {
            val gy = startY + ly
            val ny = gy * invH
            val rowOff = ly * width
            for (x in 0 until width) {
                val nx = x * invW
                val argb = argbStrip[rowOff + x]
                var sR = ((argb shr 16) and 0xFF) * inv255
                var sG = ((argb shr 8) and 0xFF) * inv255
                var sB = (argb and 0xFF) * inv255

                // Optional Stage A 48-zone residual illuminant balance (only if caller didn't already apply it).
                if (wbGrid != null) {
                    val (wbR, wbB) = LumoColorEngine.sampleWbResidualBilinear(wbGrid, nx, ny)
                    sR = linearToSrgb((srgbToLinear(sR) * wbR).coerceIn(0f, 1f))
                    sG = linearToSrgb(srgbToLinear(sG).coerceIn(0f, 1f))
                    sB = linearToSrgb((srgbToLinear(sB) * wbB).coerceIn(0f, 1f))
                }

                if (intensity <= 1e-4f) {
                    val ri = (sR * 255f + 0.5f).toInt().coerceIn(0, 255)
                    val gi = (sG * 255f + 0.5f).toInt().coerceIn(0, 255)
                    val bi = (sB * 255f + 0.5f).toInt().coerceIn(0, 255)
                    argbStrip[rowOff + x] = (0xFF shl 24) or (ri shl 16) or (gi shl 8) or bi
                    continue
                }

                val rawAlpha = if (hasMatte) sampleBilinear(subjectMatte!!, matteW, matteH, nx, ny) else 0f
                // Smooth feathered blend across hair/garment edges so dual LUTs merge invisibly.
                val subjMix = smoothstep(0.18f, 0.82f, rawAlpha)

                val lutR: Float
                val lutG: Float
                val lutB: Float
                when {
                    subjMix >= 0.999f -> {
                        subjectLut.sampleTetrahedral(sR, sG, sB, subRgb)
                        lutR = subRgb[0]; lutG = subRgb[1]; lutB = subRgb[2]
                    }
                    subjMix <= 0.001f -> {
                        backgroundLut.sampleTetrahedral(sR, sG, sB, bgRgb)
                        lutR = bgRgb[0]; lutG = bgRgb[1]; lutB = bgRgb[2]
                    }
                    else -> {
                        subjectLut.sampleTetrahedral(sR, sG, sB, subRgb)
                        backgroundLut.sampleTetrahedral(sR, sG, sB, bgRgb)
                        val bgMix = 1f - subjMix
                        lutR = bgRgb[0] * bgMix + subRgb[0] * subjMix
                        lutG = bgRgb[1] * bgMix + subRgb[1] * subjMix
                        lutB = bgRgb[2] * bgMix + subRgb[2] * subjMix
                    }
                }

                val invI = 1f - intensity
                val outR = (sR * invI + lutR * intensity).coerceIn(0f, 1f)
                val outG = (sG * invI + lutG * intensity).coerceIn(0f, 1f)
                val outB = (sB * invI + lutB * intensity).coerceIn(0f, 1f)

                val ri = (outR * 255f + 0.5f).toInt().coerceIn(0, 255)
                val gi = (outG * 255f + 0.5f).toInt().coerceIn(0, 255)
                val bi = (outB * 255f + 0.5f).toInt().coerceIn(0, 255)
                argbStrip[rowOff + x] = (0xFF shl 24) or (ri shl 16) or (gi shl 8) or bi
            }
        }
    }

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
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
        val top = src[y0 * w + x0] + (src[y0 * w + x1] - src[y0 * w + x0]) * tx
        val bot = src[y1 * w + x0] + (src[y1 * w + x1] - src[y1 * w + x0]) * tx
        return (top + (bot - top) * ty).coerceIn(0f, 1f)
    }

    private fun srgbToLinear(c: Float): Float =
        if (c <= 0.04045f) c / 12.92f else Math.pow(((c + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()

    private fun linearToSrgb(c: Float): Float =
        if (c <= 0.0031308f) c * 12.92f else (1.055f * Math.pow(c.toDouble(), 1.0 / 2.4).toFloat() - 0.055f).coerceIn(0f, 1f)
}

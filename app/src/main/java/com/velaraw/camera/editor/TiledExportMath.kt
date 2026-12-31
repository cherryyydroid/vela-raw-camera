package com.velaraw.camera.editor

import kotlin.math.ceil

/**
 * Pure-Kotlin apron-padded tile geometry calculator for memory-safe full-res GLES 3.0 portrait export.
 * 100% JVM unit-testable — guarantees 100% coverage, zero gaps, zero out-of-bounds, and
 * `apronPx >= ceil(maxBlurRadiusPx) + 12` so tiles blend seamlessly even at `f/1.4`.
 */
object TiledExportMath {

    const val DEFAULT_TILE_INNER = 1024

    data class ExportTile(
        val innerX: Int,
        val innerY: Int,
        val innerW: Int,
        val innerH: Int,
        val paddedX: Int,
        val paddedY: Int,
        val paddedW: Int,
        val paddedH: Int,
        val innerOffsetInPaddedX: Int,
        val innerOffsetInPaddedY: Int
    )

    fun computeApronPx(maxBlurRadiusPx: Float): Int {
        return maxOf(64, ceil(maxBlurRadiusPx.coerceAtLeast(0f)).toInt() + 12)
    }

    fun computeTiles(
        imgW: Int,
        imgH: Int,
        tileInner: Int = DEFAULT_TILE_INNER,
        maxBlurRadiusPx: Float
    ): List<ExportTile> {
        if (imgW <= 0 || imgH <= 0) return emptyList()
        val safeInner = tileInner.coerceAtLeast(128)
        val apron = computeApronPx(maxBlurRadiusPx)
        val tiles = ArrayList<ExportTile>()

        var y = 0
        while (y < imgH) {
            val innerH = minOf(safeInner, imgH - y)
            val padY0 = (y - apron).coerceAtLeast(0)
            val padY1 = (y + innerH + apron).coerceAtMost(imgH)
            var x = 0
            while (x < imgW) {
                val innerW = minOf(safeInner, imgW - x)
                val padX0 = (x - apron).coerceAtLeast(0)
                val padX1 = (x + innerW + apron).coerceAtMost(imgW)
                tiles.add(
                    ExportTile(
                        innerX = x,
                        innerY = y,
                        innerW = innerW,
                        innerH = innerH,
                        paddedX = padX0,
                        paddedY = padY0,
                        paddedW = padX1 - padX0,
                        paddedH = padY1 - padY0,
                        innerOffsetInPaddedX = x - padX0,
                        innerOffsetInPaddedY = y - padY0
                    )
                )
                x += innerW
            }
            y += innerH
        }
        return tiles
    }
}

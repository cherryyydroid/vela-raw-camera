package com.velaraw.camera.editor

import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.PI

/**
 * Pure-Kotlin manual Refine Brush mask engine with **15-step Undo** and cosine feathering.
 *
 * Byte convention:
 * - `128`: AI default (follow subject_ids + depth map)
 * - `255`: Keep Sharp (locks `CoC -> 0` for glasses, curls, ears, shirt edges)
 * - `0`: Force Blur (drops trapped arm gaps, background pockets, or missed objects into bokeh)
 */
class RefineBrushEngine(
    val width: Int,
    val height: Int,
    initialMask: ByteArray? = null
) {
    enum class BrushTool {
        KEEP_SHARP,
        BLUR
    }

    private val size = (width * height).coerceAtLeast(0)
    private var mask: ByteArray = if (initialMask != null && initialMask.size == size) {
        initialMask.copyOf()
    } else {
        ByteArray(size) { DEFAULT_VALUE.toByte() }
    }

    private val undoStack = ArrayDeque<ByteArray>()

    fun snapshotMask(): ByteArray = mask.copyOf()

    fun getMaskRef(): ByteArray = mask

    fun canUndo(): Boolean = undoStack.isNotEmpty()

    fun undoCount(): Int = undoStack.size

    fun isModified(): Boolean {
        for (b in mask) {
            if ((b.toInt() and 0xFF) != DEFAULT_VALUE) return true
        }
        return false
    }

    fun beginStroke() {
        if (size <= 0) return
        if (undoStack.size >= MAX_UNDO_STEPS) {
            undoStack.removeFirst()
        }
        undoStack.addLast(mask.copyOf())
    }

    fun applyLine(
        fromNormX: Float,
        fromNormY: Float,
        toNormX: Float,
        toNormY: Float,
        radiusNorm: Float,
        tool: BrushTool,
        strength: Float = 0.85f
    ) {
        if (size <= 0) return
        val x0 = fromNormX.coerceIn(0f, 1f) * (width - 1).coerceAtLeast(1)
        val y0 = fromNormY.coerceIn(0f, 1f) * (height - 1).coerceAtLeast(1)
        val x1 = toNormX.coerceIn(0f, 1f) * (width - 1).coerceAtLeast(1)
        val y1 = toNormY.coerceIn(0f, 1f) * (height - 1).coerceAtLeast(1)
        val rPx = (radiusNorm.coerceIn(0.01f, 0.20f) * minOf(width, height)).coerceAtLeast(2f)
        val dist = hypot((x1 - x0).toDouble(), (y1 - y0).toDouble()).toFloat()
        val spacing = (rPx * 0.28f).coerceAtLeast(1f)
        val steps = ceil(dist / spacing).toInt().coerceAtLeast(1)
        for (i in 0..steps) {
            val t = i.toFloat() / steps.toFloat()
            val px = x0 + (x1 - x0) * t
            val py = y0 + (y1 - y0) * t
            applyDabPx(px, py, rPx, tool, strength)
        }
    }

    fun applyDab(
        normX: Float,
        normY: Float,
        radiusNorm: Float,
        tool: BrushTool,
        strength: Float = 0.85f
    ) {
        if (size <= 0) return
        val px = normX.coerceIn(0f, 1f) * (width - 1).coerceAtLeast(1)
        val py = normY.coerceIn(0f, 1f) * (height - 1).coerceAtLeast(1)
        val rPx = (radiusNorm.coerceIn(0.01f, 0.20f) * minOf(width, height)).coerceAtLeast(2f)
        applyDabPx(px, py, rPx, tool, strength)
    }

    private fun applyDabPx(cx: Float, cy: Float, radiusPx: Float, tool: BrushTool, strength: Float) {
        val target = if (tool == BrushTool.KEEP_SHARP) KEEP_SHARP_VALUE.toFloat() else FORCE_BLUR_VALUE.toFloat()
        val s = strength.coerceIn(0.05f, 1f)
        val x0 = (cx - radiusPx).toInt().coerceIn(0, width - 1)
        val x1 = (cx + radiusPx).toInt().coerceIn(0, width - 1)
        val y0 = (cy - radiusPx).toInt().coerceIn(0, height - 1)
        val y1 = (cy + radiusPx).toInt().coerceIn(0, height - 1)
        val rSq = radiusPx * radiusPx

        for (y in y0..y1) {
            val dy = y - cy
            val dySq = dy * dy
            val row = y * width
            for (x in x0..x1) {
                val dx = x - cx
                val dSq = dx * dx + dySq
                if (dSq > rSq) continue
                val distNorm = kotlin.math.sqrt(dSq) / radiusPx
                // Smooth cosine feather from solid inner core (<= 0.45) to soft outer edge (1.0)
                val feather = if (distNorm <= 0.45f) {
                    1f
                } else {
                    val u = ((distNorm - 0.45f) / 0.55f).coerceIn(0f, 1f)
                    (0.5f * (1f + cos(u * PI))).toFloat()
                }
                val alpha = (feather * s).coerceIn(0f, 1f)
                val idx = row + x
                val cur = (mask[idx].toInt() and 0xFF).toFloat()
                val next = (cur + (target - cur) * alpha + 0.5f).toInt().coerceIn(0, 255)
                mask[idx] = next.toByte()
            }
        }
    }

    fun undo(): Boolean {
        if (undoStack.isEmpty()) return false
        mask = undoStack.removeLast()
        return true
    }

    fun reset(pushUndo: Boolean = true) {
        if (size <= 0) return
        if (pushUndo && isModified()) beginStroke()
        mask.fill(DEFAULT_VALUE.toByte())
    }

    companion object {
        const val DEFAULT_VALUE = 128
        const val KEEP_SHARP_VALUE = 255
        const val FORCE_BLUR_VALUE = 0
        const val MAX_UNDO_STEPS = 15
    }
}

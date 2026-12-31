package com.velaraw.camera.portrait

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Pure-Kotlin smart full-subject & non-living object selection logic (100% JVM unit-testable).
 *
 * Priority:
 * 1. User tap `(tapX, tapY)` hits (or lies within 6% radius of) an ML Kit segmented `Subject`:
 *    expands that **entire subject's full confidence mask** so people are captured head-to-torso
 *    and non-living objects (mugs, tubes, pets, vehicles) keep their full silhouette.
 * 2. User tap misses all ML Kit subjects (e.g., background/non-salient object):
 *    runs a fast **Depth-Guided Connected Component Mask** (< 15ms) grown from `(tapX, tapY)`
 *    across contiguous pixels within `|depth(p) - depth(tap)| <= tolerance`.
 * 3. No user tap: returns the full `foregroundConfidenceMask` (all primary subjects/objects).
 * 4. Play Services unavailable / degenerate mask: falls back cleanly to a Depth-Guided Foreground
 *    Saliency connected-component mask so no portrait save is ever dropped.
 */
object SubjectSelectionLogic {

    data class SubjectMaskCandidate(
        val startX: Int,
        val startY: Int,
        val width: Int,
        val height: Int,
        val confidenceMask: FloatArray
    )

    data class SelectionResult(
        val mask: FloatArray,
        val engineName: String,
        val coveragePct: Float,
        val usedMlKit: Boolean,
        val positivePromptNorm: Pair<Float, Float>?,
        val subjectIds: ByteArray = ByteArray(0),
        val selectedSubjectId: Int = -1,
        val subjectCount: Int = 0
    )

    data class EditorTapResolution(
        val selectedSubjectId: Int, // >0 = full subject lock, 0 = depth-only background focus
        val focalDepth: Float
    )

    /**
     * Builds an 8-bit working-resolution `subject_ids` map (`0` = background, `1..min(N,250)` = distinct
     * detected subjects using winner-take-all highest confidence >= 0.35f).
     */
    fun buildSubjectIdMap(
        subjects: List<SubjectMaskCandidate>,
        imgW: Int,
        imgH: Int
    ): Pair<ByteArray, Int> {
        val n = imgW * imgH
        if (n <= 0 || subjects.isEmpty()) return ByteArray(n) to 0
        val ids = ByteArray(n)
        val bestConf = FloatArray(n)
        var assignedCount = 0
        for (rawIdx in subjects.indices) {
            if (assignedCount >= 250) break
            val subj = subjects[rawIdx]
            if (subj.width <= 0 || subj.height <= 0 || subj.confidenceMask.size < subj.width * subj.height) continue
            val nextId = assignedCount + 1
            var wroteAny = false
            val xEnd = (subj.startX + subj.width).coerceAtMost(imgW)
            val yEnd = (subj.startY + subj.height).coerceAtMost(imgH)
            for (y in subj.startY.coerceAtLeast(0) until yEnd) {
                val ly = y - subj.startY
                val srcRow = ly * subj.width
                val dstRow = y * imgW
                for (x in subj.startX.coerceAtLeast(0) until xEnd) {
                    val lx = x - subj.startX
                    val c = subj.confidenceMask[srcRow + lx]
                    if (c >= 0.35f && c > bestConf[dstRow + x]) {
                        bestConf[dstRow + x] = c
                        ids[dstRow + x] = nextId.toByte()
                        wroteAny = true
                    }
                }
            }
            if (wroteAny) assignedCount++
        }
        return ids to assignedCount
    }

    /**
     * Instant (0ms) editor tap-to-focus resolver:
     * - Hitting (or tapping within 6% radius of) a detected subject ID locks that ENTIRE subject (`>0`).
     * - Tapping empty background returns `selectedSubjectId = 0` (depth-only focus so foreground blurs naturally).
     */
    fun resolveEditorTapFocus(
        tapNormX: Float,
        tapNormY: Float,
        subjectIds: ByteArray?,
        depthMap: FloatArray,
        imgW: Int,
        imgH: Int
    ): EditorTapResolution {
        val n = imgW * imgH
        if (n <= 0 || depthMap.size < n) return EditorTapResolution(0, 0.72f)
        val tx = (tapNormX.coerceIn(0f, 1f) * (imgW - 1)).toInt()
        val ty = (tapNormY.coerceIn(0f, 1f) * (imgH - 1)).toInt()

        val radiusPx = (minOf(imgW, imgH) * 0.06f).toInt().coerceAtLeast(3)
        var matchedId = 0
        if (subjectIds != null && subjectIds.size >= n) {
            val direct = subjectIds[ty * imgW + tx].toInt() and 0xFF
            if (direct > 0) {
                matchedId = direct
            } else {
                // Search nearest subject ID within 6% circular radius
                var bestDistSq = Int.MAX_VALUE
                val rSq = radiusPx * radiusPx
                val step = (radiusPx / 8).coerceAtLeast(1)
                val y0 = (ty - radiusPx).coerceAtLeast(0)
                val y1 = (ty + radiusPx).coerceAtMost(imgH - 1)
                val x0 = (tx - radiusPx).coerceAtLeast(0)
                val x1 = (tx + radiusPx).coerceAtMost(imgW - 1)
                var y = y0
                while (y <= y1) {
                    val dy = y - ty
                    val row = y * imgW
                    var x = x0
                    while (x <= x1) {
                        val dx = x - tx
                        val dSq = dx * dx + dy * dy
                        if (dSq <= rSq && dSq < bestDistSq) {
                            val sid = subjectIds[row + x].toInt() and 0xFF
                            if (sid > 0) {
                                bestDistSq = dSq
                                matchedId = sid
                            }
                        }
                        x += step
                    }
                    y += step
                }
            }
        }

        val patchR = (minOf(imgW, imgH) * 0.035f).toInt().coerceIn(4, 28)
        val samples = ArrayList<Float>(128)
        val y0 = (ty - patchR).coerceAtLeast(0)
        val y1 = (ty + patchR).coerceAtMost(imgH - 1)
        val x0 = (tx - patchR).coerceAtLeast(0)
        val x1 = (tx + patchR).coerceAtMost(imgW - 1)
        val step = (patchR / 4).coerceAtLeast(1)
        var y = y0
        while (y <= y1) {
            val row = y * imgW
            var x = x0
            while (x <= x1) {
                if (matchedId == 0 || subjectIds == null || (subjectIds[row + x].toInt() and 0xFF) == matchedId) {
                    samples.add(depthMap[row + x])
                }
                x += step
            }
            y += step
        }
        val focalDepth = if (samples.isNotEmpty()) {
            val arr = samples.toFloatArray().also { it.sort() }
            arr[arr.size / 2].coerceIn(0.02f, 0.99f)
        } else {
            depthMap[ty * imgW + tx].coerceIn(0.02f, 0.99f)
        }
        return EditorTapResolution(selectedSubjectId = matchedId, focalDepth = focalDepth)
    }

    fun selectSubjectMask(
        imgW: Int,
        imgH: Int,
        foregroundMask: FloatArray?,
        subjects: List<SubjectMaskCandidate>,
        depthMap: FloatArray?,
        tapNorm: Pair<Float, Float>?,
        depthTolerance: Float = 0.085f
    ): SelectionResult {
        val n = imgW * imgH
        if (n <= 0) {
            return SelectionResult(FloatArray(0), "Empty", 0f, false, tapNorm)
        }
        val (subjectIds, subjectCount) = buildSubjectIdMap(subjects, imgW, imgH)

        // Case 1 & 2: User tapped a specific target.
        if (tapNorm != null) {
            val tx = (tapNorm.first.coerceIn(0f, 1f) * (imgW - 1)).toInt()
            val ty = (tapNorm.second.coerceIn(0f, 1f) * (imgH - 1)).toInt()
            val radiusPx = (minOf(imgW, imgH) * 0.06f).coerceAtLeast(4f)

            val matched = findBestSubjectForTap(subjects, imgW, imgH, tx, ty, radiusPx)
            if (matched != null) {
                val expanded = expandSubjectMask(matched, imgW, imgH)
                val cov = computeCoveragePct(expanded)
                if (cov >= 1.0f) {
                    val directId = subjectIds[ty * imgW + tx].toInt() and 0xFF
                    val matchedId = if (directId > 0) {
                        directId
                    } else {
                        // Resolve dominant non-zero ID inside expanded mask
                        val counts = IntArray(subjectCount + 1)
                        var bestId = -1
                        var bestCount = 0
                        for (i in 0 until n) {
                            val sid = subjectIds[i].toInt() and 0xFF
                            if (sid in 1..subjectCount && expanded[i] >= 0.40f) {
                                val c = ++counts[sid]
                                if (c > bestCount) { bestCount = c; bestId = sid }
                            }
                        }
                        bestId
                    }
                    return SelectionResult(
                        mask = expanded,
                        engineName = "ML Kit Subject Seg (Tap Full)",
                        coveragePct = cov,
                        usedMlKit = true,
                        positivePromptNorm = tapNorm,
                        subjectIds = subjectIds,
                        selectedSubjectId = matchedId,
                        subjectCount = subjectCount
                    )
                }
            }

            // Tap missed all ML Kit subjects -> Depth-Guided Connected Component Mask (< 15ms).
            if (depthMap != null && depthMap.size == n) {
                val conn = buildDepthConnectedMask(depthMap, imgW, imgH, tx, ty, depthTolerance)
                val cov = computeCoveragePct(conn)
                if (cov >= 0.5f) {
                    return SelectionResult(
                        mask = conn,
                        engineName = "Depth-Guided Connected",
                        coveragePct = cov,
                        usedMlKit = false,
                        positivePromptNorm = tapNorm,
                        subjectIds = subjectIds,
                        selectedSubjectId = 0, // Depth-only focus when tapping empty background!
                        subjectCount = subjectCount
                    )
                }
            }
        }

        // Case 3: No tap (or tap fallback) -> full foregroundConfidenceMask.
        if (foregroundMask != null && foregroundMask.size == n) {
            val cov = computeCoveragePct(foregroundMask)
            if (cov in 2.0f..94.0f) {
                return SelectionResult(
                    mask = foregroundMask,
                    engineName = "ML Kit Subject Seg",
                    coveragePct = cov,
                    usedMlKit = true,
                    positivePromptNorm = tapNorm,
                    subjectIds = subjectIds,
                    selectedSubjectId = -1, // Auto lock all primary foreground subjects
                    subjectCount = subjectCount
                )
            }
        }

        // Case 4: Graceful fallback when Play Services module is still downloading -> Depth Saliency.
        if (depthMap != null && depthMap.size == n) {
            val (sx, sy) = findForegroundSaliencySeed(depthMap, imgW, imgH)
            val sal = buildDepthConnectedMask(depthMap, imgW, imgH, sx, sy, depthTolerance * 1.15f)
            val cov = computeCoveragePct(sal)
            return SelectionResult(
                mask = sal,
                engineName = "Depth Saliency Fallback",
                coveragePct = cov,
                usedMlKit = false,
                positivePromptNorm = (sx.toFloat() / (imgW - 1).coerceAtLeast(1)) to (sy.toFloat() / (imgH - 1).coerceAtLeast(1)),
                subjectIds = subjectIds,
                selectedSubjectId = if (subjectCount > 0) -1 else 0,
                subjectCount = subjectCount
            )
        }

        return SelectionResult(
            mask = FloatArray(n),
            engineName = "No Mask Fallback",
            coveragePct = 0f,
            usedMlKit = false,
            positivePromptNorm = tapNorm,
            subjectIds = subjectIds,
            selectedSubjectId = 0,
            subjectCount = subjectCount
        )
    }

    private fun findBestSubjectForTap(
        subjects: List<SubjectMaskCandidate>,
        imgW: Int,
        imgH: Int,
        tx: Int,
        ty: Int,
        radiusPx: Float
    ): SubjectMaskCandidate? {
        if (subjects.isEmpty()) return null
        val pad = radiusPx.toInt().coerceAtLeast(1)
        var best: SubjectMaskCandidate? = null
        var bestScore = -1f
        var bestArea = Int.MAX_VALUE

        for (subj in subjects) {
            if (subj.width <= 0 || subj.height <= 0 || subj.confidenceMask.size < subj.width * subj.height) continue
            val x0 = subj.startX
            val y0 = subj.startY
            val x1 = (x0 + subj.width - 1).coerceAtMost(imgW - 1)
            val y1 = (y0 + subj.height - 1).coerceAtMost(imgH - 1)

            // Quick reject outside bounding box expanded by 6% radius.
            if (tx < x0 - pad || tx > x1 + pad || ty < y0 - pad || ty > y1 + pad) continue

            var score = 0f
            if (tx in x0..x1 && ty in y0..y1) {
                val lx = tx - x0
                val ly = ty - y0
                val direct = subj.confidenceMask[ly * subj.width + lx].coerceIn(0f, 1f)
                if (direct >= 0.25f) {
                    score = direct + 1.0f // Strong preference for direct hit on subject pixels.
                }
            }

            if (score <= 0f) {
                // Search within 6% circular radius around tap for confident subject pixels.
                val sx0 = (tx - pad).coerceAtLeast(x0)
                val sy0 = (ty - pad).coerceAtLeast(y0)
                val sx1 = (tx + pad).coerceAtMost(x1)
                val sy1 = (ty + pad).coerceAtMost(y1)
                var closestDist = Float.MAX_VALUE
                var hitConf = 0f
                val step = (pad / 10).coerceAtLeast(1)
                var y = sy0
                while (y <= sy1) {
                    val ly = y - y0
                    var x = sx0
                    while (x <= sx1) {
                        val d = hypot((x - tx).toDouble(), (y - ty).toDouble()).toFloat()
                        if (d <= radiusPx) {
                            val lx = x - x0
                            val c = subj.confidenceMask[ly * subj.width + lx]
                            if (c >= 0.40f && d < closestDist) {
                                closestDist = d
                                hitConf = c
                            }
                        }
                        x += step
                    }
                    y += step
                }
                if (hitConf >= 0.40f) {
                    score = hitConf * (1f - (closestDist / (radiusPx + 1f)) * 0.5f)
                }
            }

            val area = subj.width * subj.height
            if (score > 0f && (score > bestScore + 0.05f || (abs(score - bestScore) <= 0.05f && area < bestArea))) {
                bestScore = score
                bestArea = area
                best = subj
            }
        }
        return best
    }

    fun expandSubjectMask(subj: SubjectMaskCandidate, imgW: Int, imgH: Int): FloatArray {
        val out = FloatArray(imgW * imgH)
        val xEnd = (subj.startX + subj.width).coerceAtMost(imgW)
        val yEnd = (subj.startY + subj.height).coerceAtMost(imgH)
        for (y in subj.startY.coerceAtLeast(0) until yEnd) {
            val ly = y - subj.startY
            val srcRow = ly * subj.width
            val dstRow = y * imgW
            for (x in subj.startX.coerceAtLeast(0) until xEnd) {
                val lx = x - subj.startX
                out[dstRow + x] = subj.confidenceMask[srcRow + lx].coerceIn(0f, 1f)
            }
        }
        return out
    }

    /**
     * Fast (< 15ms on 768×1024 via 2× internal grid when large) BFS connected-component flood fill
     * around `(seedX, seedY)` over pixels within `|depth(p) - depth(seed)| <= tolerance`.
     */
    fun buildDepthConnectedMask(
        depthMap: FloatArray,
        width: Int,
        height: Int,
        seedX: Int,
        seedY: Int,
        tolerance: Float = 0.085f
    ): FloatArray {
        val n = width * height
        val step = if (maxOf(width, height) > 320) 2 else 1
        val gw = ((width + step - 1) / step).coerceAtLeast(1)
        val gh = ((height + step - 1) / step).coerceAtLeast(1)
        val gn = gw * gh

        val sx = (seedX.coerceIn(0, width - 1) / step).coerceIn(0, gw - 1)
        val sy = (seedY.coerceIn(0, height - 1) / step).coerceIn(0, gh - 1)

        val gDepth = FloatArray(gn)
        for (gy in 0 until gh) {
            val srcY = (gy * step).coerceAtMost(height - 1)
            val srcRow = srcY * width
            val dstRow = gy * gw
            for (gx in 0 until gw) {
                val srcX = (gx * step).coerceAtMost(width - 1)
                gDepth[dstRow + gx] = depthMap[srcRow + srcX]
            }
        }

        val seedIdx = sy * gw + sx
        val seedDepth = gDepth[seedIdx]
        val safeTol = tolerance.coerceIn(0.02f, 0.30f)

        val visited = BooleanArray(gn)
        val gridMask = FloatArray(gn)
        val queue = IntArray(gn)
        var head = 0
        var tail = 0

        visited[seedIdx] = true
        queue[tail++] = seedIdx

        while (head < tail) {
            val cur = queue[head++]
            val diff = abs(gDepth[cur] - seedDepth)
            val softVal = (1f - (diff / (safeTol * 1.15f))).coerceIn(0f, 1f)
            gridMask[cur] = if (diff <= safeTol * 0.72f) 1f else softVal.coerceAtLeast(0.55f)

            val cx = cur % gw
            val cy = cur / gw
            // 4-connected BFS neighbors
            if (cx > 0) {
                val ni = cur - 1
                if (!visited[ni] && abs(gDepth[ni] - seedDepth) <= safeTol) {
                    visited[ni] = true; queue[tail++] = ni
                }
            }
            if (cx + 1 < gw) {
                val ni = cur + 1
                if (!visited[ni] && abs(gDepth[ni] - seedDepth) <= safeTol) {
                    visited[ni] = true; queue[tail++] = ni
                }
            }
            if (cy > 0) {
                val ni = cur - gw
                if (!visited[ni] && abs(gDepth[ni] - seedDepth) <= safeTol) {
                    visited[ni] = true; queue[tail++] = ni
                }
            }
            if (cy + 1 < gh) {
                val ni = cur + gw
                if (!visited[ni] && abs(gDepth[ni] - seedDepth) <= safeTol) {
                    visited[ni] = true; queue[tail++] = ni
                }
            }
        }

        if (step == 1) return gridMask

        // Smooth bilinear expansion back to full working resolution.
        val out = FloatArray(n)
        val xRatio = (gw - 1).toFloat() / (width - 1).coerceAtLeast(1)
        val yRatio = (gh - 1).toFloat() / (height - 1).coerceAtLeast(1)
        for (y in 0 until height) {
            val fy = y * yRatio
            val y0 = fy.toInt().coerceIn(0, gh - 1)
            val y1 = (y0 + 1).coerceAtMost(gh - 1)
            val ty = fy - y0
            val r0 = y0 * gw
            val r1 = y1 * gw
            val dstRow = y * width
            for (x in 0 until width) {
                val fx = x * xRatio
                val x0 = fx.toInt().coerceIn(0, gw - 1)
                val x1 = (x0 + 1).coerceAtMost(gw - 1)
                val tx = fx - x0
                val top = gridMask[r0 + x0] + (gridMask[r0 + x1] - gridMask[r0 + x0]) * tx
                val bot = gridMask[r1 + x0] + (gridMask[r1 + x1] - gridMask[r1 + x0]) * tx
                out[dstRow + x] = (top + (bot - top) * ty).coerceIn(0f, 1f)
            }
        }
        return out
    }

    private fun findForegroundSaliencySeed(depth: FloatArray, width: Int, height: Int): Pair<Int, Int> {
        val x0 = (width * 0.18f).toInt()
        val x1 = (width * 0.82f).toInt()
        val y0 = (height * 0.15f).toInt()
        val y1 = (height * 0.80f).toInt()
        val step = (minOf(width, height) / 48).coerceAtLeast(1)
        var bestX = width / 2
        var bestY = (height * 0.45f).toInt()
        var bestScore = -1f
        var y = y0
        while (y < y1) {
            val row = y * width
            var x = x0
            while (x < x1) {
                val dx = (x.toFloat() / width - 0.5f)
                val dy = (y.toFloat() / height - 0.46f)
                val centerBias = (1f - (dx * dx + dy * dy) * 0.8f).coerceAtLeast(0.4f)
                val sc = depth[row + x] * centerBias
                if (sc > bestScore) {
                    bestScore = sc
                    bestX = x
                    bestY = y
                }
                x += step
            }
            y += step
        }
        return bestX to bestY
    }

    fun computeCoveragePct(mask: FloatArray): Float {
        if (mask.isEmpty()) return 0f
        var count = 0
        for (v in mask) {
            if (v >= 0.40f) count++
        }
        return (count * 100f) / mask.size.toFloat()
    }
}

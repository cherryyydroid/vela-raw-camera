package com.velaraw.camera.editor

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.Rect
import android.net.Uri
import com.velaraw.camera.color.CubeLutEngine
import com.velaraw.camera.data.CompanionFormat
import com.velaraw.camera.data.MediaStoreRepository
import com.velaraw.camera.gpu.HybridPortraitGlEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Memory-safe **Overlapping Tiled Full-Res GLES 3.0 Exporter** for `16MP / 12MP / 8MP` portraits.
 *
 * Uses `BitmapRegionDecoder` to decode ONLY each apron-padded tile (`tileInner = 1024`,
 * `apronPx = max(64, ceil(maxBlurRadiusPx) + 12)`), renders via the **EXACT same GLSL ES 3.00**
 * shader in [HybridPortraitGlEngine], reads back ONLY the inner seam-free region, encodes sRGB
 * JPEG `Q95` with updated `FNumber` EXIF via MediaStore (`IS_PENDING = 1 -> 0`), and persists
 * updated `state.json` + `brush_mask.png`.
 */
object TiledPortraitExporter {

    data class ExportResult(
        val primaryUri: Uri?,
        val rawUri: Uri? = null,
        val lumoUri: Uri? = null,
        val error: String? = null,
        val tileCount: Int = 0,
        val elapsedMs: Long = 0L
    )

    suspend fun exportSession(
        context: Context,
        mediaRepo: MediaStoreRepository,
        session: PortraitSessionStore.LoadedSession,
        state: PortraitSessionStore.PortraitEditState,
        brushMask: ByteArray,
        subjectLut: CubeLutEngine.CubeLut3D?,
        backgroundLut: CubeLutEngine.CubeLut3D?,
        saveDualPair: Boolean,
        onProgress: ((Float) -> Unit)? = null
    ): ExportResult = withContext(Dispatchers.Default) {
        val t0 = System.nanoTime()
        val baseFile = session.baseFile
        if (!baseFile.exists()) {
            return@withContext ExportResult(null, error = "Original portrait source missing")
        }

        // Persist updated non-destructive edits & brush mask immediately.
        PortraitSessionStore.saveSessionEdits(context, state, brushMask, session.dmW, session.dmH)

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(baseFile.absolutePath, bounds)
        val fullW = bounds.outWidth
        val fullH = bounds.outHeight
        if (fullW <= 0 || fullH <= 0) {
            return@withContext ExportResult(null, error = "Invalid base image bounds")
        }

        val maxBlurPx = HybridPortraitGlEngine.computeFullMaxBlurRadiusPx(fullW, fullH, state.fStop)
        val tiles = TiledExportMath.computeTiles(fullW, fullH, TiledExportMath.DEFAULT_TILE_INNER, maxBlurPx)
        val renderParams = HybridPortraitGlEngine.RenderParams(
            focusX = state.focusX,
            focusY = state.focusY,
            focalDepth = state.focalDepth,
            selectedSubjectId = state.selectedSubjectId,
            fStop = state.fStop,
            lutIntensity = state.lutIntensity,
            showBrushOverlay = false,
            showOriginal = false
        )

        var rawOutBmp: Bitmap? = null
        var lumoOutBmp: Bitmap? = null

        val decoder = runCatching {
            BitmapRegionDecoder.newInstance(baseFile.absolutePath)
        }.getOrNull() ?: return@withContext ExportResult(null, error = "Region decoder unavailable")

        val glSession = HybridPortraitGlEngine.TiledExportSession.open(
            fullW = fullW,
            fullH = fullH,
            depthRgArgb = session.depthRgArgb,
            matteBytes = session.matteBytes,
            subjectIds = session.subjectIds,
            brushMask = brushMask,
            dmW = session.dmW,
            dmH = session.dmH,
            subjectLut = subjectLut,
            backgroundLut = backgroundLut
        ) ?: run {
            decoder.recycle()
            return@withContext ExportResult(null, error = "OpenGL ES 3.0 unavailable for export")
        }

        try {
            val decodeOpts = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }

            if (saveDualPair) {
                rawOutBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888)
                lumoOutBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888)
            } else {
                lumoOutBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888)
            }

            val totalSteps = tiles.size * (if (saveDualPair) 2 else 1)
            var doneSteps = 0

            for (tile in tiles) {
                val rect = Rect(tile.paddedX, tile.paddedY, tile.paddedX + tile.paddedW, tile.paddedY + tile.paddedH)
                val paddedBmp = decoder.decodeRegion(rect, decodeOpts)
                    ?: throw IllegalStateException("Failed to decode tile ${tile.innerX},${tile.innerY}")
                try {
                    if (saveDualPair) {
                        val rawPx = glSession.renderTileInner(
                            paddedTileBmp = paddedBmp,
                            paddedX = tile.paddedX,
                            paddedY = tile.paddedY,
                            innerOffX = tile.innerOffsetInPaddedX,
                            innerOffY = tile.innerOffsetInPaddedY,
                            innerW = tile.innerW,
                            innerH = tile.innerH,
                            params = renderParams,
                            lutIntensityOverride = 0f
                        ) ?: throw IllegalStateException("GLES tile render failed (RAW)")
                        rawOutBmp!!.setPixels(rawPx, 0, tile.innerW, tile.innerX, tile.innerY, tile.innerW, tile.innerH)
                        doneSteps++
                        onProgress?.invoke((doneSteps.toFloat() / totalSteps).coerceIn(0f, 0.92f))
                    }

                    val finalPx = glSession.renderTileInner(
                        paddedTileBmp = paddedBmp,
                        paddedX = tile.paddedX,
                        paddedY = tile.paddedY,
                        innerOffX = tile.innerOffsetInPaddedX,
                        innerOffY = tile.innerOffsetInPaddedY,
                        innerW = tile.innerW,
                        innerH = tile.innerH,
                        params = renderParams,
                        lutIntensityOverride = if (saveDualPair) state.lutIntensity.coerceAtLeast(0f) else state.lutIntensity
                    ) ?: throw IllegalStateException("GLES tile render failed")
                    lumoOutBmp!!.setPixels(finalPx, 0, tile.innerW, tile.innerX, tile.innerY, tile.innerW, tile.innerH)
                    doneSteps++
                    onProgress?.invoke((doneSteps.toFloat() / totalSteps).coerceIn(0f, 0.92f))
                } finally {
                    if (!paddedBmp.isRecycled) paddedBmp.recycle()
                }
            }

            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
            var rawUri: Uri? = null
            var lumoUri: Uri? = null

            coroutineScope {
                val rawJob = if (saveDualPair && rawOutBmp != null) {
                    async(Dispatchers.IO) {
                        mediaRepo.saveNeutralBitmapWithResult(
                            baseName = "${MediaStoreRepository.RAW_PORTRAIT_PREFIX}$stamp",
                            bitmap = rawOutBmp!!,
                            format = CompanionFormat.JPEG_100,
                            iso = state.iso,
                            exposureTimeNs = state.exposureTimeNs,
                            aperture = state.fStop,
                            focalEquivMm = state.focalEquivMm,
                            orientationDegrees = 0,
                            jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                        )
                    }
                } else null

                val mainName = if (saveDualPair) {
                    "${MediaStoreRepository.LUMO_PORTRAIT_PREFIX}$stamp"
                } else {
                    "VELA_EDIT_$stamp"
                }
                val lumoJob = async(Dispatchers.IO) {
                    mediaRepo.saveNeutralBitmapWithResult(
                        baseName = mainName,
                        bitmap = lumoOutBmp!!,
                        format = CompanionFormat.JPEG_100,
                        iso = state.iso,
                        exposureTimeNs = state.exposureTimeNs,
                        aperture = state.fStop,
                        focalEquivMm = state.focalEquivMm,
                        orientationDegrees = 0,
                        jpegQuality = MediaStoreRepository.PORTRAIT_JPEG_QUALITY
                    )
                }

                rawJob?.await()?.let { res ->
                    rawUri = res.uri ?: throw IllegalStateException(res.error ?: "RAW save failed")
                }
                lumoJob.await().let { res ->
                    lumoUri = res.uri ?: throw IllegalStateException(res.error ?: "Edit save failed")
                }
            }

            val updatedState = state.copy(
                latestRawUri = rawUri?.toString() ?: state.latestRawUri,
                latestLumoUri = lumoUri?.toString() ?: state.latestLumoUri
            )
            PortraitSessionStore.saveSessionEdits(context, updatedState, brushMask, session.dmW, session.dmH)
            onProgress?.invoke(1f)

            val elapsed = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
            ExportResult(
                primaryUri = lumoUri ?: rawUri,
                rawUri = rawUri,
                lumoUri = lumoUri,
                tileCount = tiles.size,
                elapsedMs = elapsed
            )
        } catch (t: Throwable) {
            ExportResult(null, error = "${t.javaClass.simpleName}: ${t.message?.take(80) ?: "export failed"}")
        } finally {
            glSession.close()
            decoder.recycle()
            rawOutBmp?.let { if (!it.isRecycled) it.recycle() }
            lumoOutBmp?.let { if (!it.isRecycled) it.recycle() }
        }
    }
}

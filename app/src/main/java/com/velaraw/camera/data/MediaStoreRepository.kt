package com.velaraw.camera.data

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Handles scoped MediaStore writes directly into DCIM/VelaRaw/ so Adobe Lightroom Mobile
 * and Lumen Gallery discover every .dng and neutral companion file immediately.
 *
 * Reliability guarantees:
 * - Writes into `IS_PENDING = 1` staging entries.
 * - Verifies byte size > 0 AND image header decodability (for JPEG/PNG) before setting `IS_PENDING = 0`.
 * - Cleans up failed writes immediately and sweeps orphaned stale pending entries on startup.
 * - Surfaces explicit storage/IO error messages via [SaveResult].
 */
class MediaStoreRepository(private val context: Context) {

    data class SaveResult(
        val uri: Uri?,
        val error: String? = null,
        val fileSizeBytes: Long = 0L
    )

    private val relativePath = "${Environment.DIRECTORY_DCIM}/VelaRaw"
    private val fileStampFormat = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US)

    fun createTimestampBaseName(prefix: String = "VELA"): String {
        return "${prefix}_${fileStampFormat.format(Date())}"
    }

    suspend fun saveDng(
        baseName: String,
        writer: (OutputStream) -> Unit
    ): Uri? = saveDngWithResult(baseName, writer).uri

    suspend fun saveDngWithResult(
        baseName: String,
        writer: (OutputStream) -> Unit
    ): SaveResult = withContext(Dispatchers.IO) {
        val displayName = "$baseName.dng"
        insertAndWriteVerified(
            displayName = displayName,
            mimeType = "image/x-adobe-dng",
            verifyImageBounds = false,
            writer = writer
        )
    }

    suspend fun saveNeutralBitmap(
        baseName: String,
        bitmap: Bitmap,
        format: CompanionFormat,
        iso: Int?,
        exposureTimeNs: Long?,
        aperture: Float,
        focalEquivMm: Int,
        orientationDegrees: Int = 0
    ): Uri? = saveNeutralBitmapWithResult(
        baseName = baseName,
        bitmap = bitmap,
        format = format,
        iso = iso,
        exposureTimeNs = exposureTimeNs,
        aperture = aperture,
        focalEquivMm = focalEquivMm,
        orientationDegrees = orientationDegrees
    ).uri

    suspend fun saveNeutralBitmapWithResult(
        baseName: String,
        bitmap: Bitmap,
        format: CompanionFormat,
        iso: Int?,
        exposureTimeNs: Long?,
        aperture: Float,
        focalEquivMm: Int,
        orientationDegrees: Int = 0,
        jpegQuality: Int = 100
    ): SaveResult = withContext(Dispatchers.IO) {
        val displayName = "$baseName.${format.extension}"
        val srgbBitmap = if (bitmap.colorSpace != ColorSpace.get(ColorSpace.Named.SRGB)) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            bitmap
        }

        val res = insertAndWriteVerified(
            displayName = displayName,
            mimeType = format.mimeType,
            verifyImageBounds = true
        ) { out ->
            val compressFormat = when (format) {
                CompanionFormat.JPEG_100 -> Bitmap.CompressFormat.JPEG
                CompanionFormat.LOSSLESS_PNG -> Bitmap.CompressFormat.PNG
            }
            val quality = if (format == CompanionFormat.JPEG_100) jpegQuality.coerceIn(70, 100) else 100
            if (!srgbBitmap.compress(compressFormat, quality, out)) {
                throw IllegalStateException("Failed to compress companion image")
            }
        }

        if (srgbBitmap !== bitmap && !srgbBitmap.isRecycled) {
            srgbBitmap.recycle()
        }

        if (res.uri != null && format == CompanionFormat.JPEG_100) {
            writeExifMetadata(
                uri = res.uri,
                iso = iso,
                exposureTimeNs = exposureTimeNs,
                aperture = aperture,
                focalEquivMm = focalEquivMm,
                orientationDegrees = orientationDegrees
            )
        }

        res
    }

    suspend fun saveFastPreviewJpeg(
        baseName: String,
        bitmap: Bitmap,
        iso: Int?,
        exposureTimeNs: Long?,
        aperture: Float,
        focalEquivMm: Int
    ): SaveResult = saveNeutralBitmapWithResult(
        baseName = "${baseName}_PREVIEW",
        bitmap = bitmap,
        format = CompanionFormat.JPEG_100,
        iso = iso,
        exposureTimeNs = exposureTimeNs,
        aperture = aperture,
        focalEquivMm = focalEquivMm,
        orientationDegrees = 0,
        jpegQuality = 90
    )

    suspend fun saveRawJpegBytes(
        baseName: String,
        bytes: ByteArray,
        iso: Int?,
        exposureTimeNs: Long?,
        aperture: Float,
        focalEquivMm: Int,
        orientationDegrees: Int = 0
    ): Uri? = withContext(Dispatchers.IO) {
        val res = insertAndWriteVerified(
            displayName = "$baseName.jpg",
            mimeType = "image/jpeg",
            verifyImageBounds = true
        ) { out ->
            out.write(bytes)
        }
        if (res.uri != null) {
            writeExifMetadata(
                uri = res.uri,
                iso = iso,
                exposureTimeNs = exposureTimeNs,
                aperture = aperture,
                focalEquivMm = focalEquivMm,
                orientationDegrees = orientationDegrees
            )
        }
        res.uri
    }

    suspend fun saveDepthMapPng(
        baseName: String,
        depthBitmap: Bitmap
    ): Uri? = withContext(Dispatchers.IO) {
        insertAndWriteVerified(
            displayName = "${baseName}_DEPTH.png",
            mimeType = "image/png",
            verifyImageBounds = true
        ) { out ->
            if (!depthBitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                throw IllegalStateException("Failed to compress depth map PNG")
            }
        }.uri
    }

    suspend fun deleteUri(uri: Uri?): Boolean = withContext(Dispatchers.IO) {
        if (uri == null) return@withContext false
        runCatching { context.contentResolver.delete(uri, null, null) > 0 }.getOrDefault(false)
    }

    /**
     * Sweeps orphaned `IS_PENDING = 1` entries in `DCIM/VelaRaw` older than 5 minutes so failed
     * or killed processes never leave permanently pending ghosts in MediaStore.
     */
    suspend fun cleanupStalePendingEntries(activeDisplayNames: Set<String> = emptySet()) =
        withContext(Dispatchers.IO) {
            val collection = MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            val projection = arrayOf(
                MediaStore.Images.Media._ID,
                MediaStore.Images.Media.DISPLAY_NAME,
                MediaStore.Images.Media.DATE_ADDED
            )
            val selection = "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ? AND ${MediaStore.Images.Media.IS_PENDING} = 1"
            val args = arrayOf("$relativePath%")
            val cutoffSec = (System.currentTimeMillis() / 1000L) - 300L

            val toDelete = mutableListOf<Uri>()
            runCatching {
                context.contentResolver.query(collection, projection, selection, args, null)?.use { cursor ->
                    val idCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
                    val nameCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)
                    val dateCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_ADDED)
                    while (cursor.moveToNext()) {
                        val name = cursor.getString(nameCol) ?: continue
                        val dateSec = cursor.getLong(dateCol)
                        if (dateSec < cutoffSec && !activeDisplayNames.contains(name)) {
                            toDelete.add(ContentUris.withAppendedId(collection, cursor.getLong(idCol)))
                        }
                    }
                }
            }
            for (uri in toDelete) {
                runCatching { context.contentResolver.delete(uri, null, null) }
            }
        }

    suspend fun loadLatestPhoto(): CapturedPhoto? = withContext(Dispatchers.IO) {
        val collection = MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        val projection = arrayOf(
            MediaStore.Images.Media._ID,
            MediaStore.Images.Media.DISPLAY_NAME,
            MediaStore.Images.Media.MIME_TYPE,
            MediaStore.Images.Media.WIDTH,
            MediaStore.Images.Media.HEIGHT,
            MediaStore.Images.Media.DATE_ADDED,
            MediaStore.Images.Media.RELATIVE_PATH
        )
        val selection = "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ? AND ${MediaStore.Images.Media.IS_PENDING} = 0"
        val selectionArgs = arrayOf("$relativePath%")
        val sortOrder = "${MediaStore.Images.Media.DATE_ADDED} DESC, ${MediaStore.Images.Media._ID} DESC"

        val entries = mutableListOf<MediaRow>()
        runCatching {
            context.contentResolver.query(collection, projection, selection, selectionArgs, sortOrder)
                ?.use { cursor ->
                    val idCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
                    val nameCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)
                    val mimeCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.MIME_TYPE)
                    val widthCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.WIDTH)
                    val heightCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.HEIGHT)
                    val dateCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_ADDED)

                    var count = 0
                    while (cursor.moveToNext() && count < 24) {
                        val id = cursor.getLong(idCol)
                        val name = cursor.getString(nameCol) ?: continue
                        val mime = cursor.getString(mimeCol) ?: ""
                        val width = cursor.getInt(widthCol)
                        val height = cursor.getInt(heightCol)
                        val dateMs = cursor.getLong(dateCol) * 1000L
                        val uri = ContentUris.withAppendedId(collection, id)
                        entries.add(MediaRow(id, name, mime, width, height, dateMs, uri))
                        count++
                    }
                }
        }

        if (entries.isEmpty()) return@withContext null

        // Prefer a viewable completed LUMO / RAW portrait / neutral render as primary preview, paired cleanly.
        val primary = entries.firstOrNull {
            !it.displayName.endsWith("_DEPTH.png", ignoreCase = true) &&
                !it.displayName.endsWith("_FLAT.jpg", ignoreCase = true) &&
                !it.displayName.endsWith("_FLAT.png", ignoreCase = true) &&
                !it.displayName.endsWith("_PREVIEW.jpg", ignoreCase = true) &&
                !it.mimeType.equals("image/x-adobe-dng", ignoreCase = true)
        } ?: entries.firstOrNull {
            !it.mimeType.equals("image/x-adobe-dng", ignoreCase = true)
        } ?: entries.first()

        val pairKey = extractPairKey(primary.displayName)
        val pairedDng = entries.firstOrNull {
            it.mimeType.equals("image/x-adobe-dng", ignoreCase = true) &&
                extractPairKey(it.displayName) == pairKey
        }
        val pairedLumo = entries.firstOrNull {
            !it.mimeType.equals("image/x-adobe-dng", ignoreCase = true) &&
                it.displayName.startsWith("VELA_LUMO_PORTRAIT_", ignoreCase = true) &&
                extractPairKey(it.displayName) == pairKey
        }
        val pairedRawPortrait = entries.firstOrNull {
            !it.mimeType.equals("image/x-adobe-dng", ignoreCase = true) &&
                it.displayName.startsWith("VELA_RAW_PORTRAIT_", ignoreCase = true) &&
                extractPairKey(it.displayName) == pairKey
        }
        val basePrefix = stripSuffix(primary.displayName)
        val unblurred = entries.firstOrNull {
            it.displayName.startsWith("${basePrefix}_FLAT.")
        }
        val depth = entries.firstOrNull {
            it.displayName.startsWith("${basePrefix}_DEPTH.") ||
                (pairKey.isNotEmpty() && extractPairKey(it.displayName) == pairKey && it.displayName.endsWith("_DEPTH.png", ignoreCase = true))
        }

        val resolvedPreview = pairedLumo ?: pairedRawPortrait ?: primary
        CapturedPhoto(
            id = resolvedPreview.id,
            displayName = resolvedPreview.displayName,
            previewUri = resolvedPreview.uri,
            dngUri = pairedDng?.uri ?: primary.uri.takeIf { primary.mimeType == "image/x-adobe-dng" },
            rawPortraitUri = pairedRawPortrait?.uri,
            lumoUri = pairedLumo?.uri,
            unblurredUri = unblurred?.uri ?: pairedRawPortrait?.uri,
            depthUri = depth?.uri,
            mimeType = resolvedPreview.mimeType,
            width = resolvedPreview.width,
            height = resolvedPreview.height,
            dateTakenMs = resolvedPreview.dateMs,
            isPortrait = resolvedPreview.displayName.contains("PORTRAIT", ignoreCase = true),
            isMaxRes = resolvedPreview.width.toLong() * resolvedPreview.height.toLong() >= 23_000_000L,
            jobState = if (resolvedPreview.displayName.endsWith("_PREVIEW.jpg", ignoreCase = true)) {
                CaptureJobState.PREVIEW_READY
            } else {
                CaptureJobState.COMPLETED
            }
        )
    }

    suspend fun deletePhotoSet(photo: CapturedPhoto): Boolean = withContext(Dispatchers.IO) {
        var deletedAny = false
        val uris = listOfNotNull(
            photo.previewUri,
            photo.dngUri,
            photo.rawPortraitUri,
            photo.lumoUri,
            photo.unblurredUri,
            photo.depthUri
        ).distinct()
        for (uri in uris) {
            runCatching {
                if (context.contentResolver.delete(uri, null, null) > 0) {
                    deletedAny = true
                }
            }
        }
        deletedAny
    }

    suspend fun loadSampledBitmap(uri: Uri, maxEdge: Int = 512): Bitmap? = withContext(Dispatchers.IO) {
        runCatching {
            val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, boundsOpts)
            }
            var sampleSize = 1
            val maxDim = maxOf(boundsOpts.outWidth, boundsOpts.outHeight)
            while (maxDim / sampleSize > maxEdge * 2) {
                sampleSize *= 2
            }
            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, decodeOpts)
            }
        }.getOrNull()
    }

    private fun insertAndWriteVerified(
        displayName: String,
        mimeType: String,
        verifyImageBounds: Boolean,
        writer: (OutputStream) -> Unit
    ): SaveResult {
        val collection = MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        // Avoid duplicates if retrying a previously failed/saved displayName.
        runCatching {
            val dupSel = "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ? AND ${MediaStore.Images.Media.DISPLAY_NAME} = ?"
            context.contentResolver.delete(collection, dupSel, arrayOf("$relativePath%", displayName))
        }

        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, mimeType)
            put(MediaStore.Images.Media.RELATIVE_PATH, relativePath)
            put(MediaStore.Images.Media.IS_PENDING, 1)
            put(MediaStore.Images.Media.DATE_TAKEN, System.currentTimeMillis())
        }

        val uri = runCatching { context.contentResolver.insert(collection, values) }.getOrNull()
            ?: return SaveResult(null, "MediaStore insert failed (check storage space)")

        return try {
            context.contentResolver.openOutputStream(uri)?.use { stream ->
                writer(stream)
                stream.flush()
            } ?: throw IllegalStateException("Unable to open MediaStore output stream")

            // Verify written file is non-empty before finalizing.
            val fileSize = context.contentResolver.openFileDescriptor(uri, "r")?.use { it.statSize } ?: 0L
            if (fileSize <= 0L) {
                throw IllegalStateException("Saved file is empty (0 bytes)")
            }

            // Verify image header is decodable for JPEG/PNG files before exposing in gallery.
            if (verifyImageBounds) {
                val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                context.contentResolver.openInputStream(uri)?.use {
                    BitmapFactory.decodeStream(it, null, opts)
                }
                if (opts.outWidth <= 0 || opts.outHeight <= 0) {
                    throw IllegalStateException("Saved image failed decode verification")
                }
            }

            val publishValues = ContentValues().apply {
                put(MediaStore.Images.Media.IS_PENDING, 0)
            }
            val updated = context.contentResolver.update(uri, publishValues, null, null)
            if (updated <= 0) {
                throw IllegalStateException("Unable to publish MediaStore entry")
            }

            // Re-verify finalized entry size > 0 after IS_PENDING = 0 so gallery visibility is backed by real bytes.
            val finalSize = context.contentResolver.openFileDescriptor(uri, "r")?.use { it.statSize } ?: 0L
            if (finalSize <= 0L) {
                throw IllegalStateException("Published MediaStore file is empty (0 bytes)")
            }
            SaveResult(uri, null, finalSize)
        } catch (t: Throwable) {
            runCatching { context.contentResolver.delete(uri, null, null) }
            val msg = if (t.message?.contains("ENOSPC", ignoreCase = true) == true ||
                t.message?.contains("No space", ignoreCase = true) == true
            ) {
                "Storage full — free space and retry"
            } else {
                t.message ?: t.javaClass.simpleName
            }
            SaveResult(null, msg)
        }
    }

    private fun writeExifMetadata(
        uri: Uri,
        iso: Int?,
        exposureTimeNs: Long?,
        aperture: Float,
        focalEquivMm: Int,
        orientationDegrees: Int
    ) {
        runCatching {
            context.contentResolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                val exif = ExifInterface(pfd.fileDescriptor)
                exif.setAttribute(ExifInterface.TAG_MAKE, "Vela Raw")
                exif.setAttribute(ExifInterface.TAG_SOFTWARE, "Vela Raw Computational Engine")
                exif.setAttribute(ExifInterface.TAG_F_NUMBER, String.format(Locale.US, "%.1f", aperture))
                exif.setAttribute(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, focalEquivMm.toString())
                exif.setAttribute(ExifInterface.TAG_COLOR_SPACE, ExifInterface.COLOR_SPACE_S_RGB.toString())
                if (iso != null) {
                    exif.setAttribute(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, iso.toString())
                }
                if (exposureTimeNs != null && exposureTimeNs > 0L) {
                    val seconds = exposureTimeNs / 1_000_000_000.0
                    exif.setAttribute(ExifInterface.TAG_EXPOSURE_TIME, String.format(Locale.US, "%.8f", seconds))
                }
                val exifOrientation = when (((orientationDegrees % 360) + 360) % 360) {
                    90 -> ExifInterface.ORIENTATION_ROTATE_90
                    180 -> ExifInterface.ORIENTATION_ROTATE_180
                    270 -> ExifInterface.ORIENTATION_ROTATE_270
                    else -> ExifInterface.ORIENTATION_NORMAL
                }
                exif.setAttribute(ExifInterface.TAG_ORIENTATION, exifOrientation.toString())
                exif.saveAttributes()
            }
        }
    }

    private fun stripSuffix(name: String): String {
        val withoutExt = name.substringBeforeLast('.')
        return withoutExt
            .removeSuffix("_PORTRAIT")
            .removeSuffix("_FLAT")
            .removeSuffix("_DEPTH")
            .removeSuffix("_NEUTRAL")
            .removeSuffix("_PREVIEW")
    }

    private fun extractPairKey(name: String): String = extractPairKeyStatic(name)

    companion object {
        const val PORTRAIT_JPEG_QUALITY = 100
        const val RAW_PORTRAIT_PREFIX = "VELA_RAW_PORTRAIT_"
        const val LUMO_PORTRAIT_PREFIX = "VELA_LUMO_PORTRAIT_"

        fun rawPortraitBaseName(baseName: String): String {
            val stamp = extractPairKeyStatic(baseName)
            return if (stamp.isNotEmpty() && baseName.contains("PORTRAIT", ignoreCase = true)) {
                "${RAW_PORTRAIT_PREFIX}$stamp"
            } else {
                "${baseName}_RAW"
            }
        }

        fun lumoPortraitBaseName(baseName: String): String {
            val stamp = extractPairKeyStatic(baseName)
            return if (stamp.isNotEmpty() && baseName.contains("PORTRAIT", ignoreCase = true)) {
                "${LUMO_PORTRAIT_PREFIX}$stamp"
            } else {
                "${baseName}_LUMO"
            }
        }

        fun extractPairKeyStatic(name: String): String {
            val stem = name.substringBeforeLast('.')
                .removeSuffix("_FLAT")
                .removeSuffix("_DEPTH")
                .removeSuffix("_NEUTRAL")
                .removeSuffix("_PREVIEW")
                .removeSuffix("_RAW")
                .removeSuffix("_LUMO")
            return when {
                stem.startsWith(RAW_PORTRAIT_PREFIX, ignoreCase = true) -> stem.substring(RAW_PORTRAIT_PREFIX.length)
                stem.startsWith(LUMO_PORTRAIT_PREFIX, ignoreCase = true) -> stem.substring(LUMO_PORTRAIT_PREFIX.length)
                stem.startsWith("VELA_PORTRAIT_", ignoreCase = true) -> stem.substring("VELA_PORTRAIT_".length)
                stem.startsWith("VELA_", ignoreCase = true) -> stem.substring("VELA_".length)
                else -> stem
            }
        }
    }

    private data class MediaRow(
        val id: Long,
        val displayName: String,
        val mimeType: String,
        val width: Int,
        val height: Int,
        val dateMs: Long,
        val uri: Uri
    )
}

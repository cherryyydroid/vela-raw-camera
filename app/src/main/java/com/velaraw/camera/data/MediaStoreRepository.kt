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
 */
class MediaStoreRepository(private val context: Context) {

    private val relativePath = "${Environment.DIRECTORY_DCIM}/VelaRaw"
    private val fileStampFormat = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US)

    fun createTimestampBaseName(prefix: String = "VELA"): String {
        return "${prefix}_${fileStampFormat.format(Date())}"
    }

    suspend fun saveDng(
        baseName: String,
        writer: (OutputStream) -> Unit
    ): Uri? = withContext(Dispatchers.IO) {
        val displayName = "$baseName.dng"
        insertAndWrite(
            displayName = displayName,
            mimeType = "image/x-adobe-dng",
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
    ): Uri? = withContext(Dispatchers.IO) {
        val displayName = "$baseName.${format.extension}"
        val srgbBitmap = if (bitmap.colorSpace != ColorSpace.get(ColorSpace.Named.SRGB)) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            bitmap
        }

        val uri = insertAndWrite(
            displayName = displayName,
            mimeType = format.mimeType
        ) { out ->
            val compressFormat = when (format) {
                CompanionFormat.JPEG_100 -> Bitmap.CompressFormat.JPEG
                CompanionFormat.LOSSLESS_PNG -> Bitmap.CompressFormat.PNG
            }
            val quality = if (format == CompanionFormat.JPEG_100) 100 else 100
            if (!srgbBitmap.compress(compressFormat, quality, out)) {
                throw IllegalStateException("Failed to compress companion image")
            }
        }

        if (srgbBitmap !== bitmap) {
            srgbBitmap.recycle()
        }

        if (uri != null && format == CompanionFormat.JPEG_100) {
            writeExifMetadata(
                uri = uri,
                iso = iso,
                exposureTimeNs = exposureTimeNs,
                aperture = aperture,
                focalEquivMm = focalEquivMm,
                orientationDegrees = orientationDegrees
            )
        }

        uri
    }

    suspend fun saveRawJpegBytes(
        baseName: String,
        bytes: ByteArray,
        iso: Int?,
        exposureTimeNs: Long?,
        aperture: Float,
        focalEquivMm: Int,
        orientationDegrees: Int = 0
    ): Uri? = withContext(Dispatchers.IO) {
        val uri = insertAndWrite(
            displayName = "$baseName.jpg",
            mimeType = "image/jpeg"
        ) { out ->
            out.write(bytes)
        }
        if (uri != null) {
            writeExifMetadata(
                uri = uri,
                iso = iso,
                exposureTimeNs = exposureTimeNs,
                aperture = aperture,
                focalEquivMm = focalEquivMm,
                orientationDegrees = orientationDegrees
            )
        }
        uri
    }

    suspend fun saveDepthMapPng(
        baseName: String,
        depthBitmap: Bitmap
    ): Uri? = withContext(Dispatchers.IO) {
        insertAndWrite(
            displayName = "${baseName}_DEPTH.png",
            mimeType = "image/png"
        ) { out ->
            if (!depthBitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                throw IllegalStateException("Failed to compress depth map PNG")
            }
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
        val selection = "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ?"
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
                    while (cursor.moveToNext() && count < 20) {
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

        // Prefer a viewable neutral/portrait render as primary preview, paired with matching DNG.
        val primary = entries.firstOrNull {
            !it.displayName.endsWith("_DEPTH.png", ignoreCase = true) &&
                !it.displayName.endsWith("_FLAT.jpg", ignoreCase = true) &&
                !it.displayName.endsWith("_FLAT.png", ignoreCase = true) &&
                !it.mimeType.equals("image/x-adobe-dng", ignoreCase = true)
        } ?: entries.first()

        val basePrefix = stripSuffix(primary.displayName)
        val pairedDng = entries.firstOrNull {
            it.mimeType.equals("image/x-adobe-dng", ignoreCase = true) &&
                stripSuffix(it.displayName) == basePrefix
        } ?: entries.firstOrNull {
            it.mimeType.equals("image/x-adobe-dng", ignoreCase = true)
        }
        val unblurred = entries.firstOrNull {
            it.displayName.startsWith("${basePrefix}_FLAT.")
        }
        val depth = entries.firstOrNull {
            it.displayName.startsWith("${basePrefix}_DEPTH.")
        }

        CapturedPhoto(
            id = primary.id,
            displayName = primary.displayName,
            previewUri = primary.uri,
            dngUri = pairedDng?.uri ?: primary.uri.takeIf { primary.mimeType == "image/x-adobe-dng" },
            unblurredUri = unblurred?.uri,
            depthUri = depth?.uri,
            mimeType = primary.mimeType,
            width = primary.width,
            height = primary.height,
            dateTakenMs = primary.dateMs,
            isPortrait = primary.displayName.contains("PORTRAIT", ignoreCase = true),
            isMaxRes = primary.width * primary.height >= 40_000_000
        )
    }

    suspend fun deletePhotoSet(photo: CapturedPhoto): Boolean = withContext(Dispatchers.IO) {
        var deletedAny = false
        val uris = listOfNotNull(photo.previewUri, photo.dngUri, photo.unblurredUri, photo.depthUri).distinct()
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

    private fun insertAndWrite(
        displayName: String,
        mimeType: String,
        writer: (OutputStream) -> Unit
    ): Uri? {
        val collection = MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, mimeType)
            put(MediaStore.Images.Media.RELATIVE_PATH, relativePath)
            put(MediaStore.Images.Media.IS_PENDING, 1)
            put(MediaStore.Images.Media.DATE_TAKEN, System.currentTimeMillis())
        }

        val uri = context.contentResolver.insert(collection, values) ?: return null
        return try {
            context.contentResolver.openOutputStream(uri)?.use { stream ->
                writer(stream)
                stream.flush()
            } ?: throw IllegalStateException("Unable to open MediaStore output stream")

            val publishValues = ContentValues().apply {
                put(MediaStore.Images.Media.IS_PENDING, 0)
            }
            context.contentResolver.update(uri, publishValues, null, null)
            uri
        } catch (t: Throwable) {
            runCatching { context.contentResolver.delete(uri, null, null) }
            null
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
                exif.setAttribute(ExifInterface.TAG_SOFTWARE, "Vela Raw Cinema-Flat Engine")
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

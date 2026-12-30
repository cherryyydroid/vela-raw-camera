package com.velaraw.camera.pipeline

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ForegroundInfo
import androidx.work.WorkerParameters
import com.velaraw.camera.R
import com.velaraw.camera.VelaRawApp
import kotlinx.coroutines.CancellationException

/**
 * Android 14–compliant foreground WorkManager worker executing Sabre-style Bayer MFSR,
 * depth estimation, alpha matting, progressive preview, and final verified MediaStore delivery.
 *
 * Uses `FOREGROUND_SERVICE_TYPE_DATA_SYNC` with a quiet low-importance notification channel and
 * handles denied `POST_NOTIFICATIONS` gracefully. Cleans disk checkpoints on completion/cancel.
 */
class PortraitProcessingWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val jobId = inputData.getString(KEY_JOB_ID) ?: return Result.failure()
        val app = applicationContext as VelaRawApp
        val jobManager = app.portraitJobManager

        // Enter foreground cleanly for Android 14 execution quota compliance.
        runCatching {
            setForeground(createForegroundInfo("Processing capture..."))
        }

        return try {
            jobManager.executeJobWithCheckpoints(jobId) { statusMsg ->
                runCatching {
                    setForeground(createForegroundInfo(statusMsg))
                }
            }
            PortraitCheckpointStore.clearJob(applicationContext, jobId)
            Result.success()
        } catch (ce: CancellationException) {
            PortraitCheckpointStore.clearJob(applicationContext, jobId)
            throw ce
        } catch (t: Throwable) {
            if (runAttemptCount < 2) {
                Result.retry()
            } else {
                Result.failure()
            }
        }
    }

    private fun createForegroundInfo(contentText: String): ForegroundInfo {
        ensureNotificationChannel()
        val notification = NotificationCompat.Builder(applicationContext, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Vela Raw")
            .setContentText(contentText)
            .setOngoing(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setProgress(0, 0, true)
            .build()

        val notificationId = NOTIF_ID_BASE + (id.hashCode() and 0x0FFF)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ForegroundInfo(
                notificationId,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            )
        } else {
            ForegroundInfo(notificationId, notification)
        }
    }

    private fun ensureNotificationChannel() {
        val nm = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
            ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) == null) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Portrait & RAW Processing",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Quiet progress indicator while Vela Raw renders Bayer MFSR and portrait bokeh"
                setShowBadge(false)
                enableVibration(false)
                setSound(null, null)
            }
            nm.createNotificationChannel(channel)
        }
    }

    companion object {
        const val KEY_JOB_ID = "job_id"
        private const val CHANNEL_ID = "vela_portrait_processing"
        private const val NOTIF_ID_BASE = 4100
    }
}

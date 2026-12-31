package com.velaraw.camera.ml

import java.io.File
import java.io.InputStream
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Shared atomic model asset extractor & strict sequential ONNX session lifecycle guard.
 *
 * Pure Kotlin filesystem/lock primitives are separated cleanly from Android `Context` so atomic
 * extraction verification and single-active-session enforcement are directly JVM unit-testable.
 *
 * Guarantees:
 * - Zero `assets.open().readBytes()` into JVM heap (streams directly via a small 256 KB buffer).
 * - Checks free storage `>= 700 MB` (`MIN_FREE_STORAGE_BYTES`) before first-time extraction.
 * - Writes `<name>.onnx.tmp`, verifies exact byte count == asset length, atomically `renameTo(<name>.onnx)`.
 * - Enforces MAX 1 concurrent ONNX session across the entire app via [SequentialSessionCoordinator].
 */
object OnnxModelStore {

    const val MIN_FREE_STORAGE_BYTES = 700L * 1024L * 1024L // 700 MB
    private const val STREAM_BUFFER_BYTES = 256 * 1024

    sealed class ExtractResult {
        data class Ready(val file: File, val freshlyExtracted: Boolean) : ExtractResult()
        data class Failed(val reason: String) : ExtractResult()
    }

    /**
     * Atomically extracts a model stream to [targetFile] via `<targetFile>.tmp`, verifying the exact
     * byte count matches [expectedBytes] (if > 0) and is strictly above [minValidBytes].
     */
    fun extractStreamAtomically(
        targetFile: File,
        expectedBytes: Long,
        minValidBytes: Long,
        availableFreeBytes: Long,
        openStream: () -> InputStream
    ): ExtractResult {
        // Fast path: already extracted and size-verified on disk.
        if (targetFile.exists() && targetFile.length() >= minValidBytes &&
            (expectedBytes <= 0L || targetFile.length() == expectedBytes)
        ) {
            return ExtractResult.Ready(targetFile, freshlyExtracted = false)
        }

        if (availableFreeBytes < MIN_FREE_STORAGE_BYTES) {
            val freeMb = availableFreeBytes / (1024L * 1024L)
            return ExtractResult.Failed(
                "Insufficient storage for Ultra models (${freeMb} MB free, need >= 700 MB)"
            )
        }

        val parent = targetFile.parentFile ?: return ExtractResult.Failed("Invalid target directory")
        parent.mkdirs()
        val tmpFile = File(parent, "${targetFile.name}.tmp")

        return try {
            if (tmpFile.exists()) tmpFile.delete()
            var totalCopied = 0L
            val buf = ByteArray(STREAM_BUFFER_BYTES)
            openStream().use { inp ->
                tmpFile.outputStream().use { out ->
                    while (true) {
                        val read = inp.read(buf)
                        if (read < 0) break
                        if (read > 0) {
                            out.write(buf, 0, read)
                            totalCopied += read
                        }
                    }
                    out.fd.sync()
                }
            }

            if (totalCopied < minValidBytes) {
                tmpFile.delete()
                return ExtractResult.Failed(
                    "Model asset truncated (${totalCopied / (1024L * 1024L)} MB < ${minValidBytes / (1024L * 1024L)} MB)"
                )
            }
            if (expectedBytes > 0L && totalCopied != expectedBytes) {
                tmpFile.delete()
                return ExtractResult.Failed(
                    "Model byte-count mismatch (copied $totalCopied != expected $expectedBytes)"
                )
            }
            if (targetFile.exists()) targetFile.delete()
            if (!tmpFile.renameTo(targetFile)) {
                tmpFile.delete()
                return ExtractResult.Failed("Atomic rename failed for ${targetFile.name}")
            }
            ExtractResult.Ready(targetFile, freshlyExtracted = true)
        } catch (t: Throwable) {
            runCatching { tmpFile.delete() }
            ExtractResult.Failed("Extract failed: ${t.message ?: t.javaClass.simpleName}")
        }
    }

    /**
     * Global strict mutex ensuring AT MOST 1 ONNX `OrtSession` is open anywhere in the app at once,
     * keeping Snapdragon 695 RAM strictly safe across Depth Pro (`image` -> `patch` -> `decoder`)
     * and SAM 2.1 Small (`encoder` -> `decoder`).
     */
    class SequentialSessionCoordinator {
        private val lock = ReentrantLock()
        val activeSessions = AtomicInteger(0)
        val peakConcurrentSessions = AtomicInteger(0)

        fun <T> runExclusiveSession(block: () -> T): T = lock.withLock {
            val now = activeSessions.incrementAndGet()
            peakConcurrentSessions.updateAndGet { prev -> maxOf(prev, now) }
            try {
                check(now == 1) { "Sequential ONNX violation: $now concurrent sessions active!" }
                block()
            } finally {
                activeSessions.decrementAndGet()
            }
        }
    }

    val globalCoordinator = SequentialSessionCoordinator()

    fun measureMemorySnapshotMb(): Pair<Long, Long> {
        val rt = Runtime.getRuntime()
        val jvmUsedMb = (rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)
        val nativeMb = runCatching {
            val cls = Class.forName("android.os.Debug")
            val m = cls.getMethod("getNativeHeapAllocatedSize")
            ((m.invoke(null) as? Long) ?: 0L) / (1024L * 1024L)
        }.getOrDefault(0L)
        return jvmUsedMb to nativeMb
    }

    fun formatPeakMemory(phase: String, jvmMb: Long, nativeMb: Long): String =
        "$phase: JVM ${jvmMb}MB / Native ${nativeMb}MB"
}

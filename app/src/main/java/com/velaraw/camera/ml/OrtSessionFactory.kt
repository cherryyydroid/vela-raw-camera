package com.velaraw.camera.ml

import ai.onnxruntime.OrtSession

/**
 * Shared ONNX Runtime session options factory tuned for Snapdragon 695 (2+6 Kryo 660 cores).
 *
 * Enables XNNPACK (`intra_op_num_threads = 4`) when supported by the graph/runtime, falling back
 * cleanly to standard ARM64 CPU execution without crashing on unsupported ops.
 */
object OrtSessionFactory {

    data class CreatedOptions(
        val options: OrtSession.SessionOptions,
        val backendLabel: String
    )

    fun createAcceleratedOptions(
        intraOpThreads: Int = 4,
        preferXnnpack: Boolean = true
    ): CreatedOptions {
        val threads = intraOpThreads.coerceIn(1, 6)
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        if (preferXnnpack) {
            val xnnOk = runCatching {
                opts.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                true
            }.getOrDefault(false)
            if (xnnOk) {
                return CreatedOptions(opts, "XNNPACK-${threads}T")
            }
        }
        return CreatedOptions(opts, "CPU-ARM64-${threads}T")
    }

    fun createCpuOnlyOptions(intraOpThreads: Int = 4): CreatedOptions =
        createAcceleratedOptions(intraOpThreads = intraOpThreads, preferXnnpack = false)
}

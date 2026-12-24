package com.warpgrid.android

object WarpGridNative {
    init {
        System.loadLibrary("warpgrid_android")
    }

    fun interface TokenCallback {
        fun onToken(piece: String): Boolean
    }

    interface ExternalDrafterCallback {
        fun draft(contextTokens: IntArray, maxDraftK: Int): IntArray?
        fun onSync(acceptedTokens: IntArray) {}
        fun onReset() {}
    }

    external fun nativeInit(): Int

    external fun nativeLoadModel(
        modelPath: String,
        maxSeq: Int,
        threads: Int,
        useVulkan: Boolean,
        kvQ8: Int
    ): Int

    external fun nativeGenerate(
        prompt: String,
        maxTokens: Int,
        temp: Float,
        callback: TokenCallback?
    ): Int

    external fun nativeCancel()
    external fun nativeUnload()
    external fun nativeIsLoaded(): Boolean
    external fun nativeHwInfoJson(): String
    external fun nativeMetricsJson(): String
    external fun nativeLastError(): String

    external fun nativeServerStart(
        bindHost: String,
        port: Int,
        apiKey: String,
        maxSlots: Int
    ): Int

    external fun nativeServerStop()
    external fun nativeServerIsRunning(): Boolean
    external fun nativeServerStatusJson(): String

    external fun nativeOnMemoryPressure(trimLevel: Int): Int
    external fun nativeClearMemoryPressure()
    external fun nativeSetThermalState(thermalStatus: Int)
    external fun nativeSetMemoryBudgetOverride(budgetBytes: Long)
    external fun nativeProbeLiteRtNpu(runtimeLibPath: String?, dispatchDir: String?): String
    external fun nativeSetKvSpillDir(dirPath: String?, maxGb: Double)

    external fun nativeSetSpecNgram(enabled: Boolean, draftK: Int): Int
    external fun nativeGetSpecNgramEnabled(): Boolean
    external fun nativeGetSpecNgramDraftK(): Int
    external fun nativeSetExternalDrafter(callback: ExternalDrafterCallback?, draftK: Int): Int
    external fun nativeClearExternalDrafter(): Int
    external fun nativeTokenizeDraftText(text: String): IntArray?
    external fun nativeDetokenizeTokens(tokens: IntArray): String?
}

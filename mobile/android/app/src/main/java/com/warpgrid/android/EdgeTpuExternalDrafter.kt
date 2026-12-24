@file:OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
package com.warpgrid.android

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

enum class SpeculativeDraftMode(val extraValue: String, val label: String) {
    AUTO("auto", "Auto (TPU+N-gram)"),
    NGRAM("ngram", "N-gram only"),
    OFF("off", "Off");

    companion object {
        fun fromExtra(raw: String?): SpeculativeDraftMode {
            val normalized = raw?.trim()?.lowercase().orEmpty()
            return entries.firstOrNull { it.extraValue == normalized } ?: AUTO
        }
    }
}

class EdgeTpuExternalDrafter private constructor(
    private val context: Context?,
    val modelPath: String,
    private val timeoutMs: Long,
    private val maxNumTokens: Int,
    private val maxDraftLatencyMs: Long,
    private val maxConsecutiveZeroAccepted: Int,
    private val cooldownSteps: Int,
    private val clockNanos: () -> Long,
    private val draftTextProvider: ((String, Int) -> String?)?,
    private val detokenizer: (IntArray) -> String?,
    private val tokenizer: (String) -> IntArray?,
    private val onResetHook: (() -> Unit)?,
    private val onCloseHook: (() -> Unit)?
) : WarpGridNative.ExternalDrafterCallback, AutoCloseable {

    private data class LiteRtDraftOutcome(val text: String?, val timedOut: Boolean)

    private class PendingDraft(val contextTail: IntArray, val draftedTokens: IntArray)

    constructor(
        context: Context,
        modelPath: String,
        timeoutMs: Long = DEFAULT_TIMEOUT_MS,
        maxNumTokens: Int = DEFAULT_MAX_NUM_TOKENS,
        maxDraftLatencyMs: Long = DEFAULT_MAX_DRAFT_LATENCY_MS,
        maxConsecutiveZeroAccepted: Int = DEFAULT_MAX_CONSECUTIVE_ZERO_ACCEPTED,
        cooldownSteps: Int = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_STEPS
    ) : this(
        context = context.applicationContext,
        modelPath = modelPath,
        timeoutMs = timeoutMs,
        maxNumTokens = maxNumTokens,
        maxDraftLatencyMs = maxDraftLatencyMs,
        maxConsecutiveZeroAccepted = maxConsecutiveZeroAccepted,
        cooldownSteps = cooldownSteps,
        clockNanos = { System.nanoTime() },
        draftTextProvider = null,
        detokenizer = { tokens -> WarpGridNative.nativeDetokenizeTokens(tokens) },
        tokenizer = { text -> WarpGridNative.nativeTokenizeDraftText(text) },
        onResetHook = null,
        onCloseHook = null
    )

    companion object {
        private const val TAG = "WarpGridTpuDrafter"
        const val DEFAULT_NGRAM_DRAFT_K = 5
        const val DEFAULT_TPU_DRAFT_K = 4
        const val DEFAULT_TIMEOUT_MS = 250L
        const val DEFAULT_MAX_NUM_TOKENS = 4096
        const val DEFAULT_MAX_DRAFT_LATENCY_MS = 120L
        const val DEFAULT_MAX_CONSECUTIVE_ZERO_ACCEPTED = 3
        const val DEFAULT_CIRCUIT_BREAKER_COOLDOWN_STEPS = 64

        fun findDrafterModelFile(targetModelPath: String, modelsDir: File?): File? {
            if (targetModelPath.isBlank() || LiteRtLmOpenAiServer.isLiteRtModelPath(targetModelPath)) {
                return null
            }
            val searchDirs = linkedSetOf<File>()
            File(targetModelPath).parentFile?.let { if (it.isDirectory) searchDirs.add(it) }
            modelsDir?.let { if (it.isDirectory) searchDirs.add(it) }

            val candidates = searchDirs
                .flatMap { dir -> (dir.listFiles() ?: emptyArray()).toList() }
                .filter { f -> f.isFile && f.name.endsWith(".litertlm", ignoreCase = true) }
                .distinctBy { it.absolutePath }

            if (candidates.isEmpty()) return null

            return candidates.sortedWith(
                compareByDescending<File> { isTensorOrNpuBundle(it.name) }
                    .thenByDescending { isCompactDrafterName(it.name) }
                    .thenBy { it.length() }
                    .thenBy { it.name }
            ).firstOrNull()
        }

        fun formatDrafterShortName(file: File): String {
            return file.name
                .replace(".litertlm", "", ignoreCase = true)
                .replace("_Google_Tensor_G6", "", ignoreCase = true)
                .replace("_Google_Tensor_G5", "", ignoreCase = true)
                .replace("_w48a16_pb_16k", "", ignoreCase = true)
                .trim()
                .ifEmpty { file.nameWithoutExtension }
        }

        internal fun createForTesting(
            draftTextProvider: (String, Int) -> String?,
            detokenizer: (IntArray) -> String? = { tokens -> tokens.joinToString(" ") { "tok$it" } },
            tokenizer: (String) -> IntArray?,
            onResetHook: (() -> Unit)? = null,
            onCloseHook: (() -> Unit)? = null,
            maxDraftLatencyMs: Long = DEFAULT_MAX_DRAFT_LATENCY_MS,
            maxConsecutiveZeroAccepted: Int = DEFAULT_MAX_CONSECUTIVE_ZERO_ACCEPTED,
            cooldownSteps: Int = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_STEPS,
            clockNanos: () -> Long = { System.nanoTime() }
        ): EdgeTpuExternalDrafter {
            return EdgeTpuExternalDrafter(
                context = null,
                modelPath = "test-drafter.litertlm",
                timeoutMs = DEFAULT_TIMEOUT_MS,
                maxNumTokens = DEFAULT_MAX_NUM_TOKENS,
                maxDraftLatencyMs = maxDraftLatencyMs,
                maxConsecutiveZeroAccepted = maxConsecutiveZeroAccepted,
                cooldownSteps = cooldownSteps,
                clockNanos = clockNanos,
                draftTextProvider = draftTextProvider,
                detokenizer = detokenizer,
                tokenizer = tokenizer,
                onResetHook = onResetHook,
                onCloseHook = onCloseHook
            )
        }

        private fun isTensorOrNpuBundle(name: String): Boolean {
            val low = name.lowercase()
            return low.contains("tensor") || low.contains("npu")
        }

        private fun isCompactDrafterName(name: String): Boolean {
            val low = name.lowercase()
            return low.contains("e2b") || low.contains("1b") || low.contains("2b") || low.contains("draft")
        }

        private const val CONTEXT_TAIL_FINGERPRINT_LEN = 16
        private const val MAX_PENDING_DRAFTS = 32

        private fun extractContextTail(contextTokens: IntArray): IntArray {
            val len = minOf(contextTokens.size, CONTEXT_TAIL_FINGERPRINT_LEN)
            return contextTokens.copyOfRange(contextTokens.size - len, contextTokens.size)
        }

        private fun findContinuationOffset(
            contextTail: IntArray,
            contextTokens: IntArray,
            maxAdvance: Int
        ): Int {
            val tailLen = contextTail.size
            if (tailLen == 0 || contextTokens.size <= tailLen) return -1
            val minEnd = maxOf(tailLen, contextTokens.size - maxAdvance)
            val maxEnd = contextTokens.size - 1
            for (endPos in maxEnd downTo minEnd) {
                val startPos = endPos - tailLen
                var match = true
                for (i in 0 until tailLen) {
                    if (contextTokens[startPos + i] != contextTail[i]) {
                        match = false
                        break
                    }
                }
                if (match) return endPos
            }
            return -1
        }

        private fun countAcceptedPrefix(
            drafted: IntArray,
            observed: IntArray,
            observedOffset: Int = 0
        ): Int {
            val avail = observed.size - observedOffset
            if (avail <= 0 || drafted.isEmpty()) return 0
            val lim = minOf(drafted.size, avail)
            var matched = 0
            while (matched < lim && drafted[matched] == observed[observedOffset + matched]) {
                matched++
            }
            return matched
        }
    }

    private val lifecycleLock = Any()
    private val closed = AtomicBoolean(false)
    private val activeConversation = AtomicReference<Conversation?>(null)
    private var engine: Engine? = null
    private var acceptedTokenCount: Int = 0
    private var consecutiveZeroAccepted: Int = 0
    private var circuitBreakerCooldownSteps: Int = 0
    private var circuitBreakerTripCount: Int = 0
    private val pendingDrafts = ArrayDeque<PendingDraft>(MAX_PENDING_DRAFTS)
    private var lastBypassContextTail: IntArray = IntArray(0)
    private var lastBypassContextLength: Int = 0
    private var lastBypassContextHash: Int = 0

    val activeBackendLabel = AtomicReference("Tensor TPU")
    val modelDisplayName: String = formatDrafterShortName(File(modelPath))
    val isCircuitBreakerOpen: Boolean
        get() = synchronized(lifecycleLock) { circuitBreakerCooldownSteps > 0 }
    val circuitBreakerTrips: Int
        get() = synchronized(lifecycleLock) { circuitBreakerTripCount }

    fun initialize(): Result<String> {
        if (closed.get()) {
            return Result.failure(IllegalStateException("EdgeTpuExternalDrafter is closed"))
        }
        if (draftTextProvider != null) {
            return Result.success("Test Drafter")
        }
        val appContext = context ?: return Result.failure(IllegalStateException("Missing Android context"))
        return synchronized(lifecycleLock) {
            if (closed.get()) {
                return@synchronized Result.failure(IllegalStateException("EdgeTpuExternalDrafter is closed"))
            }
            if (engine != null) {
                return@synchronized Result.success(activeBackendLabel.get())
            }
            val cacheDir = File(appContext.codeCacheDir, "litertlm_drafter_cache").apply { mkdirs() }.absolutePath
            val nativeLibDir = appContext.applicationInfo.nativeLibraryDir
            val fileNameLow = File(modelPath).name.lowercase()
            val isAotNpuBundle = isTensorOrNpuBundle(fileNameLow) ||
                fileNameLow.contains("qualcomm") || fileNameLow.contains("coreai")

            val candidates = if (isAotNpuBundle) {
                listOf(
                    "Tensor TPU" to Backend.NPU(nativeLibDir),
                    "LiteRT GPU" to Backend.GPU(),
                    "LiteRT CPU" to Backend.CPU()
                )
            } else {
                listOf(
                    "LiteRT GPU" to Backend.GPU(),
                    "LiteRT CPU" to Backend.CPU()
                )
            }

            var lastErr: Throwable? = null
            for ((label, backend) in candidates) {
                try {
                    val cfg = EngineConfig(
                        modelPath = modelPath,
                        backend = backend,
                        maxNumTokens = maxNumTokens.coerceAtLeast(1024),
                        cacheDir = cacheDir
                    )
                    val eng = Engine(cfg)
                    eng.initialize()
                    engine = eng
                    activeBackendLabel.set(label)
                    Log.i(TAG, "EdgeTPU drafter initialized on $label ($modelDisplayName)")
                    return@synchronized Result.success(label)
                } catch (e: Throwable) {
                    Log.w(TAG, "EdgeTPU drafter backend $label failed: ${e.message}")
                    lastErr = e
                }
            }
            Result.failure(lastErr ?: IllegalStateException("All EdgeTPU drafter backends failed"))
        }
    }

    override fun draft(contextTokens: IntArray, maxDraftK: Int): IntArray {
        if (closed.get() || maxDraftK <= 0 || contextTokens.isEmpty()) {
            return IntArray(0)
        }
        val currentTail = extractContextTail(contextTokens)
        val currentHash = contextTokens.contentHashCode()
        val shouldBypass = synchronized(lifecycleLock) {
            evaluateMatchingPendingDraftLocked(contextTokens)
            val isDuplicateBypassStep = (lastBypassContextLength > 0 &&
                contextTokens.size == lastBypassContextLength &&
                currentHash == lastBypassContextHash &&
                currentTail.contentEquals(lastBypassContextTail))
            if (isDuplicateBypassStep) {
                true
            } else if (circuitBreakerCooldownSteps > 0) {
                circuitBreakerCooldownSteps--
                lastBypassContextLength = contextTokens.size
                lastBypassContextHash = currentHash
                lastBypassContextTail = currentTail
                true
            } else {
                lastBypassContextLength = 0
                lastBypassContextHash = 0
                lastBypassContextTail = IntArray(0)
                false
            }
        }
        if (shouldBypass) {
            return IntArray(0)
        }
        val cappedK = maxDraftK.coerceIn(1, 7)
        var draftStartNs = -1L
        return try {
            val tailCount = minOf(contextTokens.size, 128)
            val tailTokens = if (tailCount == contextTokens.size) {
                contextTokens
            } else {
                contextTokens.copyOfRange(contextTokens.size - tailCount, contextTokens.size)
            }
            val decodedContext = detokenizer(tailTokens)?.trimEnd('\u0000')
            if (closed.get() || decodedContext.isNullOrBlank()) {
                return IntArray(0)
            }
            draftStartNs = clockNanos()
            val outcome = if (draftTextProvider != null) {
                LiteRtDraftOutcome(draftTextProvider.invoke(decodedContext, cappedK), timedOut = false)
            } else {
                runLiteRtDraft(decodedContext, cappedK)
            }
            val draftMs = (clockNanos() - draftStartNs) / 1_000_000L
            val trippedByLatency = outcome.timedOut || draftMs > maxDraftLatencyMs
            if (trippedByLatency) {
                val reason = if (outcome.timedOut) "timeout (${draftMs}ms)" else "latency ${draftMs}ms > ${maxDraftLatencyMs}ms"
                synchronized(lifecycleLock) {
                    tripCircuitBreakerLocked(reason)
                }
            }
            val draftText = if (outcome.timedOut) null else outcome.text
            if (closed.get() || draftText.isNullOrEmpty()) {
                return IntArray(0)
            }
            val tokenIds = tokenizer(draftText) ?: return IntArray(0)
            val result = if (tokenIds.isEmpty()) {
                IntArray(0)
            } else if (tokenIds.size > cappedK) {
                tokenIds.copyOf(cappedK)
            } else {
                tokenIds
            }
            if (result.isNotEmpty() && !trippedByLatency) {
                synchronized(lifecycleLock) {
                    if (pendingDrafts.size >= MAX_PENDING_DRAFTS) {
                        pendingDrafts.removeFirst()
                    }
                    pendingDrafts.addLast(PendingDraft(currentTail, result.copyOf()))
                }
            }
            result
        } catch (e: Throwable) {
            if (draftStartNs >= 0L) {
                val draftMs = (clockNanos() - draftStartNs) / 1_000_000L
                if (draftMs > maxDraftLatencyMs) {
                    synchronized(lifecycleLock) {
                        tripCircuitBreakerLocked("exception after ${draftMs}ms > ${maxDraftLatencyMs}ms")
                    }
                }
            }
            safeLogWarn("External draft failed; falling back: ${e.message}")
            IntArray(0)
        }
    }

    override fun onSync(acceptedTokens: IntArray) {
        if (closed.get()) return
        synchronized(lifecycleLock) {
            acceptedTokenCount += acceptedTokens.size
            if (pendingDrafts.isNotEmpty()) {
                val entry = pendingDrafts.removeLast()
                val matched = countAcceptedPrefix(entry.draftedTokens, acceptedTokens)
                recordAcceptanceLocked(matched)
            }
        }
    }

    override fun onReset() {
        cancelActiveConversation()
        synchronized(lifecycleLock) {
            acceptedTokenCount = 0
            consecutiveZeroAccepted = 0
            circuitBreakerCooldownSteps = 0
            pendingDrafts.clear()
            lastBypassContextTail = IntArray(0)
            lastBypassContextLength = 0
            lastBypassContextHash = 0
        }
        onResetHook?.invoke()
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) {
            return
        }
        cancelActiveConversation()
        synchronized(lifecycleLock) {
            try {
                engine?.close()
            } catch (_: Throwable) {
            }
            engine = null
            acceptedTokenCount = 0
            consecutiveZeroAccepted = 0
            circuitBreakerCooldownSteps = 0
            pendingDrafts.clear()
            lastBypassContextTail = IntArray(0)
            lastBypassContextLength = 0
            lastBypassContextHash = 0
        }
        onCloseHook?.invoke()
    }

    private fun evaluateMatchingPendingDraftLocked(contextTokens: IntArray) {
        for (idx in pendingDrafts.indices.reversed()) {
            val entry = pendingDrafts[idx]
            val offset = findContinuationOffset(
                entry.contextTail,
                contextTokens,
                entry.draftedTokens.size + 1
            )
            if (offset >= 0) {
                pendingDrafts.removeAt(idx)
                val matched = countAcceptedPrefix(entry.draftedTokens, contextTokens, offset)
                recordAcceptanceLocked(matched)
                return
            }
        }
    }

    private fun recordAcceptanceLocked(matchedDraftTokens: Int) {
        if (matchedDraftTokens <= 0) {
            consecutiveZeroAccepted++
            if (consecutiveZeroAccepted >= maxConsecutiveZeroAccepted) {
                tripCircuitBreakerLocked("$consecutiveZeroAccepted consecutive zero-accepted drafts")
            }
        } else {
            consecutiveZeroAccepted = 0
        }
    }

    private fun tripCircuitBreakerLocked(reason: String) {
        circuitBreakerCooldownSteps = cooldownSteps.coerceAtLeast(1)
        consecutiveZeroAccepted = 0
        pendingDrafts.clear()
        lastBypassContextTail = IntArray(0)
        lastBypassContextLength = 0
        lastBypassContextHash = 0
        circuitBreakerTripCount++
        safeLogWarn("EdgeTPU drafter circuit-breaker tripped ($reason); bypassing for $circuitBreakerCooldownSteps steps")
    }

    private fun runLiteRtDraft(decodedContext: String, maxDraftK: Int): LiteRtDraftOutcome {
        val eng = synchronized(lifecycleLock) {
            if (closed.get()) null else engine
        } ?: return LiteRtDraftOutcome(null, timedOut = false)

        val prompt = "Continue the following text verbatim without repeating it:\n$decodedContext"
        val outBuf = StringBuilder()
        val latch = CountDownLatch(1)
        val cancelled = AtomicBoolean(false)
        var timedOut = false

        val convCfg = ConversationConfig(
            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
            thinkingConfig = ThinkingConfig(enableThinking = false)
        )

        eng.createConversation(convCfg).use { conv ->
            activeConversation.set(conv)
            try {
                if (closed.get()) {
                    return LiteRtDraftOutcome(null, timedOut = false)
                }
                conv.sendMessageAsync(
                    Message.user(prompt),
                    object : MessageCallback {
                        override fun onMessage(message: Message) {
                            if (closed.get() || cancelled.get()) return
                            for (c in message.contents.contents) {
                                if (c is Content.Text) {
                                    outBuf.append(c.text)
                                }
                            }
                            if (outBuf.length >= maxDraftK * 6) {
                                if (cancelled.compareAndSet(false, true)) {
                                    try { conv.cancelProcess() } catch (_: Throwable) {}
                                }
                                latch.countDown()
                            }
                        }

                        override fun onDone() {
                            latch.countDown()
                        }

                        override fun onError(throwable: Throwable) {
                            latch.countDown()
                        }
                    },
                    maxOutputToken = maxDraftK,
                    thinkingConfig = ThinkingConfig(enableThinking = false)
                )
                val completed = latch.await(timeoutMs, TimeUnit.MILLISECONDS)
                if (!completed) {
                    timedOut = true
                    if (cancelled.compareAndSet(false, true)) {
                        try { conv.cancelProcess() } catch (_: Throwable) {}
                    }
                }
            } finally {
                activeConversation.compareAndSet(conv, null)
            }
        }
        return if (closed.get()) LiteRtDraftOutcome(null, timedOut = false) else LiteRtDraftOutcome(outBuf.toString(), timedOut = timedOut)
    }

    private fun cancelActiveConversation() {
        val conv = activeConversation.getAndSet(null)
        if (conv != null) {
            try {
                conv.cancelProcess()
            } catch (_: Throwable) {
            }
        }
    }

    private fun safeLogWarn(message: String) {
        try {
            Log.w(TAG, message)
        } catch (_: Throwable) {
        }
    }
}

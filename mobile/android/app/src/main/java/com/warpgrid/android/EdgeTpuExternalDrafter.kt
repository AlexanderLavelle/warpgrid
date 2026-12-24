@file:OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
package com.warpgrid.android

import android.content.Context
import android.content.pm.ApplicationInfo
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.ResponseCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.Session
import com.google.ai.edge.litertlm.SessionConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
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
    private val enableAsyncLookahead: Boolean,
    private val clockNanos: () -> Long,
    private val draftTextProvider: ((String, Int) -> String?)?,
    private val testSessionFactory: DraftSessionFactory?,
    private val testFallbackDraftProvider: ((String, Int) -> LiteRtDraftOutcome)?,
    private val detokenizer: (IntArray) -> String?,
    private val tokenizer: (String) -> IntArray?,
    private val onResetHook: (() -> Unit)?,
    private val onCloseHook: (() -> Unit)?
) : WarpGridNative.ExternalDrafterCallback, AutoCloseable {

    internal data class LiteRtDraftOutcome(val text: String?, val timedOut: Boolean)

    internal interface DraftSession : AutoCloseable {
        fun runPrefill(text: String)
        fun clone(): DraftSession
        fun decodeStream(
            maxDraftK: Int,
            timeoutMs: Long,
            isClosed: () -> Boolean
        ): LiteRtDraftOutcome
        fun cancel()
    }

    internal interface DraftSessionFactory {
        fun createSession(): DraftSession
    }

    private data class SessionDraftResult(
        val outcome: LiteRtDraftOutcome,
        val usedClone: Boolean,
        val didReset: Boolean,
        val prefillTokens: Int,
        val prefillMs: Long,
        val draftMs: Long
    )

    private class PendingDraft(val contextTail: IntArray, val draftedTokens: IntArray)

    private data class LookaheadResult(
        val lookaheadTokens: IntArray,
        val draftText: String,
        val draftMs: Long,
        val timedOut: Boolean
    )

    private class PendingLookahead(
        val generation: Long,
        val baseContext: IntArray,
        val draftedTokens: IntArray,
        val future: Future<LookaheadResult?>
    )

    private data class BaseSyncResult(
        val didReset: Boolean,
        val prefillTokens: Int,
        val prefillMs: Long
    )

    private class LiteRtDraftSession(private val session: Session) : DraftSession {
        private val closed = AtomicBoolean(false)

        override fun runPrefill(text: String) {
            if (text.isEmpty()) return
            session.runPrefill(listOf(InputData.Text(text)))
        }

        override fun clone(): DraftSession {
            return LiteRtDraftSession(session.clone())
        }

        override fun decodeStream(
            maxDraftK: Int,
            timeoutMs: Long,
            isClosed: () -> Boolean
        ): LiteRtDraftOutcome {
            val outBuf = StringBuilder()
            val latch = CountDownLatch(1)
            val cancelled = AtomicBoolean(false)
            val reachedTarget = AtomicBoolean(false)
            val chunkCount = AtomicInteger(0)

            session.runDecodeStream(
                object : ResponseCallback {
                    override fun onNext(response: String) {
                        if (isClosed() || cancelled.get() || response.isEmpty()) return
                        val currentLen = synchronized(outBuf) {
                            outBuf.append(response)
                            outBuf.length
                        }
                        val chunks = chunkCount.incrementAndGet()
                        if (chunks >= maxDraftK || currentLen >= maxDraftK * 8) {
                            reachedTarget.set(true)
                            if (cancelled.compareAndSet(false, true)) {
                                try {
                                    session.cancelProcess()
                                } catch (_: Throwable) {
                                }
                            }
                        }
                    }

                    override fun onDone() {
                        latch.countDown()
                    }

                    override fun onError(throwable: Throwable) {
                        latch.countDown()
                    }
                }
            )

            val completed = latch.await(timeoutMs, TimeUnit.MILLISECONDS)
            val timedOut = !completed && !reachedTarget.get()
            if (!completed) {
                if (cancelled.compareAndSet(false, true)) {
                    try {
                        session.cancelProcess()
                    } catch (_: Throwable) {
                    }
                }
                latch.await(CANCEL_SETTLE_WAIT_MS, TimeUnit.MILLISECONDS)
            }
            if (isClosed()) {
                return LiteRtDraftOutcome(null, timedOut = false)
            }
            val text = synchronized(outBuf) { outBuf.toString() }
            return LiteRtDraftOutcome(text, timedOut = timedOut)
        }

        override fun cancel() {
            try {
                if (session.isAlive) {
                    session.cancelProcess()
                }
            } catch (_: Throwable) {
            }
        }

        override fun close() {
            if (!closed.compareAndSet(false, true)) return
            try {
                session.close()
            } catch (_: Throwable) {
            }
        }
    }

    constructor(
        context: Context,
        modelPath: String,
        timeoutMs: Long = DEFAULT_TIMEOUT_MS,
        maxNumTokens: Int = resolveDefaultMaxNumTokens(modelPath),
        maxDraftLatencyMs: Long = DEFAULT_MAX_DRAFT_LATENCY_MS,
        maxConsecutiveZeroAccepted: Int = DEFAULT_MAX_CONSECUTIVE_ZERO_ACCEPTED,
        cooldownSteps: Int = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_STEPS,
        enableAsyncLookahead: Boolean = DEFAULT_ENABLE_ASYNC_LOOKAHEAD
    ) : this(
        context = context.applicationContext,
        modelPath = modelPath,
        timeoutMs = timeoutMs,
        maxNumTokens = maxNumTokens,
        maxDraftLatencyMs = maxDraftLatencyMs,
        maxConsecutiveZeroAccepted = maxConsecutiveZeroAccepted,
        cooldownSteps = cooldownSteps,
        enableAsyncLookahead = enableAsyncLookahead,
        clockNanos = { System.nanoTime() },
        draftTextProvider = null,
        testSessionFactory = null,
        testFallbackDraftProvider = null,
        detokenizer = { tokens -> WarpGridNative.nativeDetokenizeTokens(tokens) },
        tokenizer = { text -> WarpGridNative.nativeTokenizeDraftText(text) },
        onResetHook = null,
        onCloseHook = null
    )

    companion object {
        private const val TAG = "WarpGridTpuDrafter"
        const val DEFAULT_NGRAM_DRAFT_K = 5
        const val DEFAULT_TPU_DRAFT_K = 6
        const val DEFAULT_TIMEOUT_MS = 700L
        const val DEFAULT_MAX_NUM_TOKENS = 4096
        const val DEFAULT_MAX_NUM_TOKENS_16K = 16384
        const val DEFAULT_ENABLE_ASYNC_LOOKAHEAD = true
        const val DEFAULT_MAX_DRAFT_LATENCY_MS = 600L
        const val DEFAULT_MAX_CONSECUTIVE_ZERO_ACCEPTED = 3
        const val DEFAULT_CIRCUIT_BREAKER_COOLDOWN_STEPS = 64
        private const val CONTEXT_HEADROOM_TOKENS = 64
        private const val FALLBACK_CONTEXT_TAIL_TOKENS = 128
        private const val CANCEL_SETTLE_WAIT_MS = 50L
        private const val EXECUTOR_DRAIN_WAIT_MS = 500L
        private const val MIN_SLIDING_OVERLAP_TOKENS = 16
        private const val DEBUG_TELEMETRY_STEPS = 5L

        fun resolveDefaultMaxNumTokens(modelPath: String): Int {
            val fileName = File(modelPath).name.lowercase()
            return if (fileName.contains("16k")) DEFAULT_MAX_NUM_TOKENS_16K else DEFAULT_MAX_NUM_TOKENS
        }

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
                enableAsyncLookahead = false,
                clockNanos = clockNanos,
                draftTextProvider = draftTextProvider,
                testSessionFactory = null,
                testFallbackDraftProvider = null,
                detokenizer = detokenizer,
                tokenizer = tokenizer,
                onResetHook = onResetHook,
                onCloseHook = onCloseHook
            )
        }

        internal fun createForSessionTesting(
            sessionFactory: DraftSessionFactory,
            fallbackDraftProvider: ((String, Int) -> LiteRtDraftOutcome)? = null,
            detokenizer: (IntArray) -> String? = { tokens -> tokens.joinToString(" ") { "tok$it" } },
            tokenizer: (String) -> IntArray?,
            onResetHook: (() -> Unit)? = null,
            onCloseHook: (() -> Unit)? = null,
            modelPath: String = "test-drafter.litertlm",
            maxNumTokens: Int = resolveDefaultMaxNumTokens(modelPath),
            maxDraftLatencyMs: Long = DEFAULT_MAX_DRAFT_LATENCY_MS,
            maxConsecutiveZeroAccepted: Int = DEFAULT_MAX_CONSECUTIVE_ZERO_ACCEPTED,
            cooldownSteps: Int = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_STEPS,
            enableAsyncLookahead: Boolean = false,
            clockNanos: () -> Long = { System.nanoTime() }
        ): EdgeTpuExternalDrafter {
            return EdgeTpuExternalDrafter(
                context = null,
                modelPath = modelPath,
                timeoutMs = DEFAULT_TIMEOUT_MS,
                maxNumTokens = maxNumTokens,
                maxDraftLatencyMs = maxDraftLatencyMs,
                maxConsecutiveZeroAccepted = maxConsecutiveZeroAccepted,
                cooldownSteps = cooldownSteps,
                enableAsyncLookahead = enableAsyncLookahead,
                clockNanos = clockNanos,
                draftTextProvider = null,
                testSessionFactory = sessionFactory,
                testFallbackDraftProvider = fallbackDraftProvider,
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

        private fun isCloneUnsupportedError(t: Throwable): Boolean {
            if (t is UnsupportedOperationException) return true
            val msg = t.message?.lowercase().orEmpty()
            return msg.contains("unimplemented") ||
                msg.contains("not implemented") ||
                msg.contains("unsupported")
        }

        private fun isPrefix(prefix: IntArray, full: IntArray): Boolean {
            if (prefix.size > full.size) return false
            for (i in prefix.indices) {
                if (prefix[i] != full[i]) return false
            }
            return true
        }

        private fun findSlidingOverlapLength(committedTail: IntArray, nextBase: IntArray): Int {
            if (committedTail.isEmpty() || nextBase.isEmpty()) return -1
            if (isPrefix(committedTail, nextBase)) return committedTail.size
            val minOverlap = minOf(MIN_SLIDING_OVERLAP_TOKENS, committedTail.size)
            val maxShift = committedTail.size - minOverlap
            if (maxShift < 1) return -1
            for (shift in 1..maxShift) {
                val overlapLen = committedTail.size - shift
                if (overlapLen > nextBase.size) continue
                var match = true
                for (i in 0 until overlapLen) {
                    if (committedTail[shift + i] != nextBase[i]) {
                        match = false
                        break
                    }
                }
                if (match) return overlapLen
            }
            return -1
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

        internal fun extractBonusTokenIfFullAccept(
            prevCtx: IntArray,
            prevDrafted: IntArray,
            nextCtx: IntArray
        ): Int? {
            val k = prevDrafted.size
            if (k == 0 || nextCtx.size < k + 1) return null
            val draftStart = nextCtx.size - 1 - k
            for (i in 0 until k) {
                if (nextCtx[draftStart + i] != prevDrafted[i]) return null
            }
            if (draftStart == prevCtx.size) {
                for (i in 0 until prevCtx.size) {
                    if (nextCtx[i] != prevCtx[i]) return null
                }
                return nextCtx[nextCtx.size - 1]
            }
            if (nextCtx.size == prevCtx.size && draftStart > 0) {
                val minOverlap = minOf(MIN_SLIDING_OVERLAP_TOKENS, prevCtx.size)
                if (draftStart < minOverlap) return null
                val shift = k + 1
                for (i in 0 until draftStart) {
                    if (nextCtx[i] != prevCtx[shift + i]) return null
                }
                return nextCtx[nextCtx.size - 1]
            }
            return null
        }

        private fun escapeForLog(text: String, maxChars: Int = 64): String {
            val sb = StringBuilder(minOf(text.length, maxChars))
            for (ch in text) {
                if (sb.length >= maxChars) {
                    sb.append("...")
                    break
                }
                when (ch) {
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    else -> sb.append(ch)
                }
            }
            return sb.toString()
        }
    }

    private val lifecycleLock = Any()
    private val sessionLock = Any()
    private val closed = AtomicBoolean(false)
    private val permanentlyDisabled = AtomicBoolean(false)
    private val activeDraftSession = AtomicReference<DraftSession?>(null)
    private val activeConversation = AtomicReference<Conversation?>(null)
    private val activeForegroundFuture = AtomicReference<Future<*>?>(null)
    private val npuExecutor: ExecutorService? = if (enableAsyncLookahead) {
        Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "WarpGridTpuDrafter-NPU").apply {
                isDaemon = true
            }
        }
    } else {
        null
    }
    private val lookaheadGeneration = AtomicLong(0L)
    private val pendingLookahead = AtomicReference<PendingLookahead?>(null)
    private var engine: Engine? = null
    private var baseSession: DraftSession? = null
    private var committedTokens: IntArray = IntArray(0)
    private var committedTotalTokens: Int = 0
    private var lastPrefillHadReplacementChar: Boolean = false
    private var cloneSupported: Boolean = true
    private var draftStepCount: Long = 0L
    private var acceptanceEvalCount: Long = 0L
    private var consecutiveResetSteps: Int = 0
    private var acceptedTokenCount: Long = 0L
    private var draftedTokenCount: Long = 0L
    private var lookaheadAttemptCount: Long = 0L
    private var lookaheadHitCount: Long = 0L
    private val debugTelemetryEnabled: Boolean =
        ((context?.applicationInfo?.flags ?: 0) and ApplicationInfo.FLAG_DEBUGGABLE) != 0
    private var consecutiveZeroAccepted: Int = 0
    private var circuitBreakerCooldownSteps: Int = 0
    private var circuitBreakerTripCount: Int = 0
    private val pendingDrafts = ArrayDeque<PendingDraft>(MAX_PENDING_DRAFTS)
    private var lastBypassContextTail: IntArray = IntArray(0)
    private var lastBypassContextLength: Int = 0
    private var lastBypassContextHash: Int = 0

    val activeBackendLabel = AtomicReference("Tensor TPU")
    val modelDisplayName: String = formatDrafterShortName(File(modelPath))
    val configuredMaxNumTokens: Int
        get() = maxNumTokens.coerceAtLeast(1024)
    val isCircuitBreakerOpen: Boolean
        get() = synchronized(lifecycleLock) { circuitBreakerCooldownSteps > 0 }
    val circuitBreakerTrips: Int
        get() = synchronized(lifecycleLock) { circuitBreakerTripCount }
    val isCloneSupported: Boolean
        get() = synchronized(lifecycleLock) { cloneSupported }
    val isPermanentlyDisabled: Boolean
        get() = permanentlyDisabled.get()
    val totalAcceptedTokens: Long
        get() = synchronized(lifecycleLock) { acceptedTokenCount }
    val totalDraftedTokens: Long
        get() = synchronized(lifecycleLock) { draftedTokenCount }
    val totalLookaheadAttempts: Long
        get() = synchronized(lifecycleLock) { lookaheadAttemptCount }
    val totalLookaheadHits: Long
        get() = synchronized(lifecycleLock) { lookaheadHitCount }

    fun initialize(): Result<String> {
        if (closed.get()) {
            return Result.failure(IllegalStateException("EdgeTpuExternalDrafter is closed"))
        }
        if (permanentlyDisabled.get()) {
            return Result.failure(IllegalStateException("EdgeTpuExternalDrafter is permanently disabled"))
        }
        if (draftTextProvider != null || testSessionFactory != null) {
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

            val effectiveMaxNumTokens = maxNumTokens.coerceAtLeast(1024)
            var lastErr: Throwable? = null
            for ((label, backend) in candidates) {
                try {
                    val cfg = EngineConfig(
                        modelPath = modelPath,
                        backend = backend,
                        maxNumTokens = effectiveMaxNumTokens,
                        cacheDir = cacheDir
                    )
                    val eng = Engine(cfg)
                    eng.initialize()
                    engine = eng
                    activeBackendLabel.set(label)
                    safeLogInfo("EdgeTPU drafter initialized on $label ($modelDisplayName, maxNumTokens=$effectiveMaxNumTokens)")
                    return@synchronized Result.success(label)
                } catch (e: Throwable) {
                    safeLogWarn("EdgeTPU drafter backend $label failed: ${e.message}")
                    lastErr = e
                }
            }
            Result.failure(lastErr ?: IllegalStateException("All EdgeTPU drafter backends failed"))
        }
    }

    override fun draft(contextTokens: IntArray, maxDraftK: Int): IntArray {
        if (closed.get() || permanentlyDisabled.get() || maxDraftK <= 0 || contextTokens.isEmpty()) {
            return IntArray(0)
        }
        val currentTail = extractContextTail(contextTokens)
        val currentHash = contextTokens.contentHashCode()
        var ctxSyncDebugLog: String? = null
        val shouldBypass = synchronized(lifecycleLock) {
            ctxSyncDebugLog = evaluateMatchingPendingDraftLocked(contextTokens)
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
        ctxSyncDebugLog?.let { safeLogInfo(it) }
        if (shouldBypass) {
            cancelPendingLookahead()
            return IntArray(0)
        }
        val cappedK = maxDraftK.coerceIn(1, 7)
        var draftStartNs = -1L
        var lookaheadWaitMs = 0L
        var lookaheadTimedOut = false
        return try {
            if (draftTextProvider == null && enableAsyncLookahead) {
                val pending = pendingLookahead.getAndSet(null)
                if (pending != null) {
                    val bonusToken = extractBonusTokenIfFullAccept(
                        pending.baseContext,
                        pending.draftedTokens,
                        contextTokens
                    )
                    if (bonusToken != null) {
                        val waitStartNs = clockNanos()
                        draftStartNs = waitStartNs
                        val (lhResult, waitTimedOut) = awaitLookaheadFuture(pending)
                        lookaheadWaitMs = (clockNanos() - waitStartNs) / 1_000_000L
                        lookaheadTimedOut = waitTimedOut || (lhResult?.timedOut == true)
                        if (!closed.get() &&
                            lhResult != null &&
                            !lhResult.timedOut &&
                            lhResult.lookaheadTokens.size >= 2 &&
                            lhResult.lookaheadTokens[0] == bonusToken
                        ) {
                            val hitTokens = lhResult.lookaheadTokens.copyOfRange(
                                1,
                                minOf(1 + cappedK, lhResult.lookaheadTokens.size)
                            )
                            val trippedByLatency = lookaheadWaitMs > maxDraftLatencyMs
                            if (trippedByLatency) {
                                synchronized(lifecycleLock) {
                                    tripCircuitBreakerLocked("lookahead wait ${lookaheadWaitMs}ms > ${maxDraftLatencyMs}ms")
                                }
                            }
                            val (step, totalAcc, totalDrf, lhHits, lhAttempts) = synchronized(lifecycleLock) {
                                draftStepCount++
                                consecutiveResetSteps = 0
                                draftedTokenCount += hitTokens.size.toLong()
                                lookaheadAttemptCount++
                                lookaheadHitCount++
                                if (hitTokens.isNotEmpty()) {
                                    if (pendingDrafts.size >= MAX_PENDING_DRAFTS) {
                                        pendingDrafts.removeFirst()
                                    }
                                    pendingDrafts.addLast(PendingDraft(currentTail, hitTokens.copyOf()))
                                }
                                arrayOf(
                                    draftStepCount,
                                    acceptedTokenCount,
                                    draftedTokenCount,
                                    lookaheadHitCount,
                                    lookaheadAttemptCount
                                )
                            }
                            if (!trippedByLatency && !closed.get() && !permanentlyDisabled.get()) {
                                scheduleAsyncLookahead(contextTokens, hitTokens, cappedK)
                            }
                            safeLogInfo(
                                "draft step=$step mode=session+clone reset=false " +
                                    "prefillTok=0 prefillMs=0 " +
                                    "draftMs=${lhResult.draftMs} totalMs=$lookaheadWaitMs drafted=${hitTokens.size} " +
                                    "accTotal=$totalAcc/$totalDrf " +
                                    "lookaheadHit=true waitMs=$lookaheadWaitMs hitRate=$lhHits/$lhAttempts"
                            )
                            if (debugTelemetryEnabled && step <= DEBUG_TELEMETRY_STEPS) {
                                val tailPreview = currentTail.takeLast(minOf(currentTail.size, 6))
                                    .joinToString(prefix = "[", postfix = "]")
                                safeLogInfo(
                                    "draft debug step=$step draftText=\"${escapeForLog(lhResult.draftText)}\" " +
                                        "draftedIds=${hitTokens.contentToString()} ctxTail=$tailPreview"
                                )
                            }
                            return hitTokens
                        }
                        synchronized(lifecycleLock) {
                            lookaheadAttemptCount++
                        }
                        if (lookaheadTimedOut || lookaheadWaitMs > maxDraftLatencyMs) {
                            val reason = if (lookaheadTimedOut) {
                                "lookahead timeout (${lookaheadWaitMs}ms)"
                            } else {
                                "lookahead miss wait ${lookaheadWaitMs}ms > ${maxDraftLatencyMs}ms"
                            }
                            synchronized(lifecycleLock) {
                                tripCircuitBreakerLocked(reason)
                            }
                            return IntArray(0)
                        }
                    } else {
                        lookaheadGeneration.incrementAndGet()
                        pending.future.cancel(false)
                        cancelActiveOperations()
                        synchronized(lifecycleLock) {
                            lookaheadAttemptCount++
                        }
                    }
                }
            }

            val sessionResult = if (draftTextProvider != null) {
                val decodedContext = detokenizeFallbackTail(contextTokens)
                if (closed.get() || decodedContext.isNullOrBlank()) {
                    return IntArray(0)
                }
                if (draftStartNs < 0L) {
                    draftStartNs = clockNanos()
                }
                val text = draftTextProvider.invoke(decodedContext, cappedK)
                val elapsedMs = (clockNanos() - draftStartNs) / 1_000_000L
                SessionDraftResult(
                    outcome = LiteRtDraftOutcome(text, timedOut = false),
                    usedClone = false,
                    didReset = false,
                    prefillTokens = 0,
                    prefillMs = 0L,
                    draftMs = elapsedMs
                )
            } else {
                if (draftStartNs < 0L) {
                    draftStartNs = clockNanos()
                }
                runStatefulOrFallbackDraft(contextTokens, cappedK) ?: return IntArray(0)
            }

            val totalMs = (clockNanos() - draftStartNs) / 1_000_000L
            val outcome = sessionResult.outcome
            val exemptColdResetPrefill = synchronized(lifecycleLock) {
                if (sessionResult.didReset) {
                    val isFirstReset = consecutiveResetSteps == 0
                    consecutiveResetSteps++
                    isFirstReset
                } else {
                    consecutiveResetSteps = 0
                    false
                }
            }
            val latencyForBreakerMs = if (exemptColdResetPrefill) sessionResult.draftMs else totalMs
            val trippedByLatency = outcome.timedOut || lookaheadTimedOut || latencyForBreakerMs > maxDraftLatencyMs
            if (trippedByLatency) {
                val reason = if (outcome.timedOut) {
                    "timeout (${totalMs}ms)"
                } else if (exemptColdResetPrefill) {
                    "cold-reset decode latency ${sessionResult.draftMs}ms > ${maxDraftLatencyMs}ms"
                } else {
                    "latency ${totalMs}ms > ${maxDraftLatencyMs}ms"
                }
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
            val (step, totalAcc, totalDrf, lhHits, lhAttempts) = synchronized(lifecycleLock) {
                draftStepCount++
                draftedTokenCount += result.size.toLong()
                if (result.isNotEmpty()) {
                    if (pendingDrafts.size >= MAX_PENDING_DRAFTS) {
                        pendingDrafts.removeFirst()
                    }
                    pendingDrafts.addLast(PendingDraft(currentTail, result.copyOf()))
                }
                arrayOf(
                    draftStepCount,
                    acceptedTokenCount,
                    draftedTokenCount,
                    lookaheadHitCount,
                    lookaheadAttemptCount
                )
            }
            if (enableAsyncLookahead &&
                sessionResult.usedClone &&
                result.isNotEmpty() &&
                !trippedByLatency &&
                !closed.get() &&
                !permanentlyDisabled.get() &&
                !isCircuitBreakerOpen
            ) {
                scheduleAsyncLookahead(contextTokens, result, cappedK)
            }
            val mode = if (sessionResult.usedClone) "session+clone" else "fallback"
            safeLogInfo(
                "draft step=$step mode=$mode reset=${sessionResult.didReset} " +
                    "prefillTok=${sessionResult.prefillTokens} prefillMs=${sessionResult.prefillMs} " +
                    "draftMs=${sessionResult.draftMs} totalMs=$totalMs drafted=${result.size} " +
                    "accTotal=$totalAcc/$totalDrf " +
                    "lookaheadHit=false waitMs=$lookaheadWaitMs hitRate=$lhHits/$lhAttempts"
            )
            if (debugTelemetryEnabled && step <= DEBUG_TELEMETRY_STEPS) {
                val tailPreview = currentTail.takeLast(minOf(currentTail.size, 6)).joinToString(prefix = "[", postfix = "]")
                safeLogInfo(
                    "draft debug step=$step draftText=\"${escapeForLog(draftText)}\" " +
                        "draftedIds=${result.contentToString()} ctxTail=$tailPreview"
                )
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
        if (closed.get() || permanentlyDisabled.get()) return
        val debugLog = synchronized(lifecycleLock) {
            if (pendingDrafts.isNotEmpty()) {
                val entry = pendingDrafts.removeLast()
                val matched = countAcceptedPrefix(entry.draftedTokens, acceptedTokens)
                acceptedTokenCount += matched.toLong()
                recordAcceptanceLocked(matched)
                acceptanceEvalCount++
                if (debugTelemetryEnabled && acceptanceEvalCount <= DEBUG_TELEMETRY_STEPS) {
                    "sync debug eval=$acceptanceEvalCount source=onSync matched=$matched/${entry.draftedTokens.size} " +
                        "draftedIds=${entry.draftedTokens.contentToString()} actualIds=${acceptedTokens.contentToString()}"
                } else {
                    null
                }
            } else {
                null
            }
        }
        debugLog?.let { safeLogInfo(it) }
    }

    override fun onReset() {
        cancelPendingLookahead()
        cancelActiveOperations()
        drainAndCloseBaseSession()
        synchronized(lifecycleLock) {
            draftStepCount = 0L
            acceptanceEvalCount = 0L
            consecutiveResetSteps = 0
            acceptedTokenCount = 0L
            draftedTokenCount = 0L
            lookaheadAttemptCount = 0L
            lookaheadHitCount = 0L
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
        cancelPendingLookahead()
        cancelActiveOperations()
        shutdownExecutorAndCloseBaseSession()
        synchronized(lifecycleLock) {
            try {
                engine?.close()
            } catch (_: Throwable) {
            }
            engine = null
            draftStepCount = 0L
            acceptanceEvalCount = 0L
            consecutiveResetSteps = 0
            acceptedTokenCount = 0L
            draftedTokenCount = 0L
            lookaheadAttemptCount = 0L
            lookaheadHitCount = 0L
            consecutiveZeroAccepted = 0
            circuitBreakerCooldownSteps = 0
            pendingDrafts.clear()
            lastBypassContextTail = IntArray(0)
            lastBypassContextLength = 0
            lastBypassContextHash = 0
        }
        onCloseHook?.invoke()
    }

    private fun resolveSessionFactory(): DraftSessionFactory? {
        if (testSessionFactory != null) return testSessionFactory
        val eng = synchronized(lifecycleLock) {
            if (closed.get()) null else engine
        } ?: return null
        return object : DraftSessionFactory {
            override fun createSession(): DraftSession {
                val sessionCfg = SessionConfig(
                    samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                    applyPromptTemplate = false
                )
                return LiteRtDraftSession(eng.createSession(sessionCfg))
            }
        }
    }

    private fun detokenizeFallbackTail(contextTokens: IntArray): String? {
        val tailCount = minOf(contextTokens.size, FALLBACK_CONTEXT_TAIL_TOKENS)
        val tailTokens = if (tailCount == contextTokens.size) {
            contextTokens
        } else {
            contextTokens.copyOfRange(contextTokens.size - tailCount, contextTokens.size)
        }
        return detokenizer(tailTokens)?.trimEnd('\u0000')
    }

    private fun runStatefulOrFallbackDraft(contextTokens: IntArray, cappedK: Int): SessionDraftResult? {
        if (permanentlyDisabled.get()) {
            return null
        }
        val canUseClone = synchronized(lifecycleLock) { cloneSupported }
        if (canUseClone) {
            val factory = resolveSessionFactory()
            if (factory != null) {
                val exec = npuExecutor
                return if (exec != null) {
                    runOnNpuExecutor(exec) {
                        runStatefulSessionDraft(factory, contextTokens, cappedK)
                    }
                } else {
                    runStatefulSessionDraft(factory, contextTokens, cappedK)
                }
            }
        }
        if (permanentlyDisabled.get()) {
            return null
        }
        val fallbackStartNs = clockNanos()
        val decodedContext = detokenizeFallbackTail(contextTokens)
        if (closed.get() || decodedContext.isNullOrBlank()) {
            return null
        }
        val outcome = if (testFallbackDraftProvider != null) {
            testFallbackDraftProvider.invoke(decodedContext, cappedK)
        } else {
            runFallbackConversationDraft(decodedContext, cappedK)
        }
        val draftMs = (clockNanos() - fallbackStartNs) / 1_000_000L
        return SessionDraftResult(
            outcome = outcome,
            usedClone = false,
            didReset = false,
            prefillTokens = 0,
            prefillMs = 0L,
            draftMs = draftMs
        )
    }

    private fun syncBaseSessionLocked(
        factory: DraftSessionFactory,
        contextTokens: IntArray
    ): BaseSyncResult? {
        val maxCommittedBudget = (maxNumTokens - CONTEXT_HEADROOM_TOKENS).coerceAtLeast(128)
        val effectiveTokens = if (contextTokens.size > maxCommittedBudget) {
            contextTokens.copyOfRange(contextTokens.size - maxCommittedBudget, contextTokens.size)
        } else {
            contextTokens
        }
        var didReset = false
        var prefillTokenCount = 0
        val prefillStartNs = clockNanos()

        try {
            val existing = baseSession
            val overlapLen = if (existing != null && !lastPrefillHadReplacementChar && committedTotalTokens > 0) {
                findSlidingOverlapLength(committedTokens, effectiveTokens)
            } else {
                -1
            }
            val canReuseIncremental = overlapLen >= 0 &&
                (committedTotalTokens + (effectiveTokens.size - overlapLen)) <= maxCommittedBudget
            var reused = false
            if (existing != null && canReuseIncremental) {
                val deltaCount = effectiveTokens.size - overlapLen
                if (deltaCount == 0) {
                    committedTokens = effectiveTokens.copyOf()
                    reused = true
                } else {
                    val deltaTokens = effectiveTokens.copyOfRange(overlapLen, effectiveTokens.size)
                    val deltaText = detokenizer(deltaTokens)?.trimEnd('\u0000')
                    if (deltaText == null || !deltaText.contains('\uFFFD')) {
                        if (!deltaText.isNullOrEmpty()) {
                            existing.runPrefill(deltaText)
                        }
                        prefillTokenCount = deltaCount
                        committedTokens = effectiveTokens.copyOf()
                        committedTotalTokens += deltaCount
                        reused = true
                    }
                }
            }
            if (!reused) {
                val baseText = detokenizer(effectiveTokens)?.trimEnd('\u0000')
                if (baseText.isNullOrEmpty()) {
                    closeBaseSessionLocked()
                    return null
                }
                closeBaseSessionLocked()
                val fresh = factory.createSession()
                baseSession = fresh
                didReset = true
                fresh.runPrefill(baseText)
                lastPrefillHadReplacementChar = baseText.contains('\uFFFD')
                prefillTokenCount = effectiveTokens.size
                committedTokens = effectiveTokens.copyOf()
                committedTotalTokens = effectiveTokens.size
            }
        } catch (e: Throwable) {
            closeBaseSessionLocked()
            throw e
        }

        val prefillMs = (clockNanos() - prefillStartNs) / 1_000_000L
        return BaseSyncResult(
            didReset = didReset,
            prefillTokens = prefillTokenCount,
            prefillMs = prefillMs
        )
    }

    private fun runStatefulSessionDraft(
        factory: DraftSessionFactory,
        contextTokens: IntArray,
        cappedK: Int
    ): SessionDraftResult? {
        return synchronized(sessionLock) {
            if (closed.get()) return@synchronized null
            val stillCloneSupported = synchronized(lifecycleLock) { cloneSupported }
            if (!stillCloneSupported) return@synchronized null

            val syncResult = syncBaseSessionLocked(factory, contextTokens) ?: return@synchronized null
            if (closed.get()) return@synchronized null

            val activeBase = baseSession ?: return@synchronized null
            val cloned = try {
                activeBase.clone()
            } catch (e: Throwable) {
                closeBaseSessionLocked()
                if (isCloneUnsupportedError(e)) {
                    val engineToClose = synchronized(lifecycleLock) {
                        cloneSupported = false
                        pendingDrafts.clear()
                        val eng = engine
                        engine = null
                        eng
                    }
                    if (engineToClose != null) {
                        try {
                            engineToClose.close()
                        } catch (_: Throwable) {
                        }
                    }
                    if (permanentlyDisabled.compareAndSet(false, true)) {
                        safeLogWarn(
                            "Session.clone() unsupported on ${activeBackendLabel.get()} (${e.message}); " +
                                "permanently disabling EdgeTPU drafter, releasing engine, and handing off to --spec-ngram"
                        )
                    }
                    return@synchronized null
                }
                throw e
            }

            val draftStartNs = clockNanos()
            activeDraftSession.set(cloned)
            val outcome = try {
                cloned.use { draftSession ->
                    draftSession.decodeStream(
                        maxDraftK = cappedK,
                        timeoutMs = timeoutMs,
                        isClosed = { closed.get() }
                    )
                }
            } finally {
                activeDraftSession.compareAndSet(cloned, null)
            }
            val draftMs = (clockNanos() - draftStartNs) / 1_000_000L
            SessionDraftResult(
                outcome = outcome,
                usedClone = true,
                didReset = syncResult.didReset,
                prefillTokens = syncResult.prefillTokens,
                prefillMs = syncResult.prefillMs,
                draftMs = draftMs
            )
        }
    }

    private fun runOnNpuExecutor(
        exec: ExecutorService,
        task: () -> SessionDraftResult?
    ): SessionDraftResult? {
        val future = try {
            exec.submit(Callable { task() })
        } catch (_: RejectedExecutionException) {
            return null
        }
        activeForegroundFuture.set(future)
        if (closed.get()) {
            future.cancel(false)
            activeForegroundFuture.compareAndSet(future, null)
            return null
        }
        return try {
            future.get()
        } catch (e: ExecutionException) {
            throw e.cause ?: e
        } catch (_: CancellationException) {
            null
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            future.cancel(false)
            cancelActiveOperations()
            null
        } finally {
            activeForegroundFuture.compareAndSet(future, null)
        }
    }

    private fun scheduleAsyncLookahead(
        baseContext: IntArray,
        draftedTokens: IntArray,
        targetK: Int
    ) {
        val exec = npuExecutor ?: return
        if (closed.get() || permanentlyDisabled.get() || draftedTokens.isEmpty()) return
        val factory = resolveSessionFactory() ?: return
        val generation = lookaheadGeneration.incrementAndGet()
        val ctxCopy = baseContext.copyOf()
        val draftedCopy = draftedTokens.copyOf()
        val future = try {
            exec.submit(Callable {
                runLookaheadDraft(factory, generation, ctxCopy, draftedCopy, targetK)
            })
        } catch (_: RejectedExecutionException) {
            return
        }
        val prev = pendingLookahead.getAndSet(PendingLookahead(generation, ctxCopy, draftedCopy, future))
        prev?.future?.cancel(false)
    }

    private fun runLookaheadDraft(
        factory: DraftSessionFactory,
        generation: Long,
        baseContext: IntArray,
        draftedTokens: IntArray,
        targetK: Int
    ): LookaheadResult? {
        if (closed.get() || permanentlyDisabled.get() || generation != lookaheadGeneration.get()) {
            return null
        }
        return synchronized(sessionLock) {
            if (closed.get() || permanentlyDisabled.get() || generation != lookaheadGeneration.get()) {
                return@synchronized null
            }
            val stillCloneSupported = synchronized(lifecycleLock) { cloneSupported }
            if (!stillCloneSupported) return@synchronized null

            try {
                syncBaseSessionLocked(factory, baseContext) ?: return@synchronized null
                if (closed.get() || generation != lookaheadGeneration.get()) {
                    return@synchronized null
                }
                val maxCommittedBudget = (maxNumTokens - CONTEXT_HEADROOM_TOKENS).coerceAtLeast(128)
                if (committedTotalTokens + draftedTokens.size + 1 > maxCommittedBudget) {
                    return@synchronized null
                }
                val draftedText = detokenizer(draftedTokens)?.trimEnd('\u0000')
                if (draftedText.isNullOrEmpty() || draftedText.contains('\uFFFD')) {
                    return@synchronized null
                }
                val activeBase = baseSession ?: return@synchronized null
                val lookaheadClone = activeBase.clone()
                activeDraftSession.set(lookaheadClone)
                try {
                    lookaheadClone.use { cloneSession ->
                        if (closed.get() || generation != lookaheadGeneration.get()) {
                            return@synchronized null
                        }
                        cloneSession.runPrefill(draftedText)
                        if (closed.get() || generation != lookaheadGeneration.get()) {
                            return@synchronized null
                        }
                        val decodeStartNs = clockNanos()
                        val outcome = cloneSession.decodeStream(
                            maxDraftK = targetK + 1,
                            timeoutMs = timeoutMs,
                            isClosed = { closed.get() || generation != lookaheadGeneration.get() }
                        )
                        val draftMs = (clockNanos() - decodeStartNs) / 1_000_000L
                        if (closed.get() || generation != lookaheadGeneration.get()) {
                            return@synchronized null
                        }
                        if (outcome.timedOut || outcome.text.isNullOrEmpty()) {
                            return@synchronized LookaheadResult(
                                lookaheadTokens = IntArray(0),
                                draftText = "",
                                draftMs = draftMs,
                                timedOut = outcome.timedOut
                            )
                        }
                        val tokens = tokenizer(outcome.text) ?: IntArray(0)
                        LookaheadResult(
                            lookaheadTokens = tokens,
                            draftText = outcome.text,
                            draftMs = draftMs,
                            timedOut = false
                        )
                    }
                } finally {
                    activeDraftSession.compareAndSet(lookaheadClone, null)
                }
            } catch (e: Throwable) {
                safeLogWarn("Async lookahead draft failed: ${e.message}")
                null
            }
        }
    }

    private fun awaitLookaheadFuture(pending: PendingLookahead): Pair<LookaheadResult?, Boolean> {
        return try {
            pending.future.get(timeoutMs, TimeUnit.MILLISECONDS) to false
        } catch (_: TimeoutException) {
            lookaheadGeneration.incrementAndGet()
            pending.future.cancel(false)
            cancelActiveOperations()
            null to true
        } catch (_: CancellationException) {
            null to false
        } catch (_: ExecutionException) {
            null to false
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            lookaheadGeneration.incrementAndGet()
            pending.future.cancel(false)
            cancelActiveOperations()
            null to false
        }
    }

    private fun cancelPendingLookahead() {
        lookaheadGeneration.incrementAndGet()
        val pending = pendingLookahead.getAndSet(null)
        pending?.future?.cancel(false)
    }

    private fun drainAndCloseBaseSession() {
        val exec = npuExecutor
        if (exec != null && !exec.isShutdown) {
            try {
                val closeFuture = exec.submit {
                    synchronized(sessionLock) {
                        closeBaseSessionLocked()
                    }
                }
                closeFuture.get(EXECUTOR_DRAIN_WAIT_MS, TimeUnit.MILLISECONDS)
                return
            } catch (_: Throwable) {
            }
        }
        synchronized(sessionLock) {
            closeBaseSessionLocked()
        }
    }

    private fun shutdownExecutorAndCloseBaseSession() {
        activeForegroundFuture.getAndSet(null)?.cancel(false)
        val exec = npuExecutor
        if (exec != null) {
            try {
                exec.submit {
                    synchronized(sessionLock) {
                        closeBaseSessionLocked()
                    }
                }
            } catch (_: RejectedExecutionException) {
            }
            exec.shutdown()
            val terminated = try {
                exec.awaitTermination(EXECUTOR_DRAIN_WAIT_MS, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                false
            }
            if (!terminated) {
                val dropped = exec.shutdownNow()
                for (runnable in dropped) {
                    (runnable as? Future<*>)?.cancel(false)
                }
                activeForegroundFuture.getAndSet(null)?.cancel(false)
            }
        }
        synchronized(sessionLock) {
            closeBaseSessionLocked()
        }
    }

    private fun closeBaseSessionLocked() {
        val session = baseSession
        baseSession = null
        committedTokens = IntArray(0)
        committedTotalTokens = 0
        lastPrefillHadReplacementChar = false
        if (session != null) {
            try {
                session.close()
            } catch (_: Throwable) {
            }
        }
    }

    private fun evaluateMatchingPendingDraftLocked(contextTokens: IntArray): String? {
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
                acceptedTokenCount += matched.toLong()
                recordAcceptanceLocked(matched)
                acceptanceEvalCount++
                if (debugTelemetryEnabled && acceptanceEvalCount <= DEBUG_TELEMETRY_STEPS) {
                    val endIdx = minOf(contextTokens.size, offset + entry.draftedTokens.size + 1)
                    val observed = contextTokens.copyOfRange(offset, endIdx)
                    return "sync debug eval=$acceptanceEvalCount source=ctx matched=$matched/${entry.draftedTokens.size} " +
                        "draftedIds=${entry.draftedTokens.contentToString()} actualIds=${observed.contentToString()}"
                }
                return null
            }
        }
        return null
    }

    private fun recordAcceptanceLocked(matchedDraftTokens: Int) {
        if (matchedDraftTokens <= 0) {
            if (circuitBreakerCooldownSteps <= 0) {
                consecutiveZeroAccepted++
                if (consecutiveZeroAccepted >= maxConsecutiveZeroAccepted) {
                    tripCircuitBreakerLocked("$consecutiveZeroAccepted consecutive zero-accepted drafts")
                }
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

    private fun runFallbackConversationDraft(decodedContext: String, maxDraftK: Int): LiteRtDraftOutcome {
        val eng = synchronized(lifecycleLock) {
            if (closed.get()) null else engine
        } ?: return LiteRtDraftOutcome(null, timedOut = false)

        val prompt = "Continue the following text verbatim without repeating it:\n$decodedContext"
        val outBuf = StringBuilder()
        val latch = CountDownLatch(1)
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
                conv.sendMessageStream(
                    Message.user(prompt),
                    object : MessageCallback {
                        override fun onMessage(message: Message) {
                            if (closed.get()) return
                            synchronized(outBuf) {
                                for (c in message.contents.contents) {
                                    if (c is Content.Text) {
                                        outBuf.append(c.text)
                                    }
                                }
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
                }
            } finally {
                activeConversation.compareAndSet(conv, null)
            }
        }
        if (closed.get()) {
            return LiteRtDraftOutcome(null, timedOut = false)
        }
        val text = synchronized(outBuf) { outBuf.toString() }
        return LiteRtDraftOutcome(text, timedOut = timedOut)
    }

    private fun cancelActiveOperations() {
        val draftSession = activeDraftSession.getAndSet(null)
        if (draftSession != null) {
            try {
                draftSession.cancel()
            } catch (_: Throwable) {
            }
        }
        val conv = activeConversation.getAndSet(null)
        if (conv != null) {
            try {
                conv.cancelProcess()
            } catch (_: Throwable) {
            }
        }
    }

    private fun safeLogInfo(message: String) {
        try {
            Log.i(TAG, message)
        } catch (_: Throwable) {
        }
    }

    private fun safeLogWarn(message: String) {
        try {
            Log.w(TAG, message)
        } catch (_: Throwable) {
        }
    }
}

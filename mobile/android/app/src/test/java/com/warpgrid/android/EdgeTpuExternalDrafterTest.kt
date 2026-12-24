package com.warpgrid.android

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class EdgeTpuExternalDrafterTest {

    @Test
    fun specModeFromExtraParsesKnownValuesAndDefaultsToAuto() {
        assertEquals(SpeculativeDraftMode.AUTO, SpeculativeDraftMode.fromExtra("auto"))
        assertEquals(SpeculativeDraftMode.NGRAM, SpeculativeDraftMode.fromExtra("ngram"))
        assertEquals(SpeculativeDraftMode.OFF, SpeculativeDraftMode.fromExtra("off"))
        assertEquals(SpeculativeDraftMode.AUTO, SpeculativeDraftMode.fromExtra("AUTO"))
        assertEquals(SpeculativeDraftMode.AUTO, SpeculativeDraftMode.fromExtra(null))
        assertEquals(SpeculativeDraftMode.AUTO, SpeculativeDraftMode.fromExtra("unknown"))
    }

    @Test
    fun findDrafterModelFilePrefersTensorE2bForGgufTarget() {
        val dir = Files.createTempDirectory("wg_drafter_test").toFile()
        try {
            val target = File(dir, "google_gemma-4-26B-A4B-it-Q2_K.gguf").apply { writeText("gguf") }
            val e4b = File(dir, "gemma-4-E4B-it.litertlm").apply { writeText("01234567890123456789") }
            val e2bTpu = File(dir, "gemma-4-E2B-it_w48a16_pb_16k_Google_Tensor_G6.litertlm").apply { writeText("tpu") }

            val chosen = EdgeTpuExternalDrafter.findDrafterModelFile(target.absolutePath, dir)
            assertNotNull(chosen)
            assertEquals(e2bTpu.absolutePath, chosen?.absolutePath)

            val noneForLiteRt = EdgeTpuExternalDrafter.findDrafterModelFile(e4b.absolutePath, dir)
            assertNull(noneForLiteRt)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun findDrafterModelFileReturnsNullWhenNoLiteRtBundleExists() {
        val dir = Files.createTempDirectory("wg_drafter_empty").toFile()
        try {
            val target = File(dir, "model.gguf").apply { writeText("gguf") }
            assertNull(EdgeTpuExternalDrafter.findDrafterModelFile(target.absolutePath, dir))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun drafterCapsTokensToMaxDraftKAndHandlesSyncResetClose() {
        val resetCalled = AtomicInteger(0)
        val closedFlag = AtomicBoolean(false)
        val seenPrompt = StringBuilder()
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { ctx, _ ->
                seenPrompt.append(ctx)
                "hello world foo bar"
            },
            detokenizer = { "The quick brown fox" },
            tokenizer = { intArrayOf(11, 22, 33, 44, 55, 66) },
            onResetHook = { resetCalled.incrementAndGet() },
            onCloseHook = { closedFlag.set(true) }
        )

        val out = drafter.draft(intArrayOf(1, 2, 3), 4)
        assertArrayEquals(intArrayOf(11, 22, 33, 44), out)
        assertEquals("The quick brown fox", seenPrompt.toString())

        drafter.onSync(intArrayOf(11, 22))
        drafter.onReset()
        assertEquals(1, resetCalled.get())

        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3), 0))

        drafter.close()
        assertTrue(closedFlag.get())
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3), 4))
    }

    @Test
    fun drafterReturnsEmptyWhenDetokenizedContextIsBlank() {
        val providerCalls = AtomicInteger(0)
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ ->
                providerCalls.incrementAndGet()
                "unused"
            },
            detokenizer = { "   " },
            tokenizer = { intArrayOf(1, 2, 3) }
        )

        val out = drafter.draft(intArrayOf(10, 20), 4)
        assertArrayEquals(IntArray(0), out)
        assertEquals(0, providerCalls.get())
        drafter.close()
    }

    @Test
    fun drafterReturnsEmptyOnProviderException() {
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ -> throw IllegalStateException("tpu busy") },
            detokenizer = { "valid context" },
            tokenizer = { intArrayOf(1, 2, 3) }
        )

        val out = drafter.draft(intArrayOf(10, 20), 4)
        assertArrayEquals(IntArray(0), out)
        drafter.close()
    }

    @Test
    fun latencyCircuitBreakerTripsAboveThresholdAndFallsBackInUnderOneMillisecond() {
        val providerCalls = AtomicInteger(0)
        var nowNs = 1_000_000_000L
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ ->
                providerCalls.incrementAndGet()
                nowNs += 150_000_000L
                "slow draft"
            },
            detokenizer = { "The quick brown fox" },
            tokenizer = { intArrayOf(11, 22, 33, 44) },
            maxDraftLatencyMs = 120L,
            cooldownSteps = 4,
            clockNanos = { nowNs }
        )

        val first = drafter.draft(intArrayOf(1, 2, 3), 4)
        assertArrayEquals(intArrayOf(11, 22, 33, 44), first)
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)
        assertEquals(1, providerCalls.get())

        val wallStartNs = System.nanoTime()
        for (step in 0 until 4) {
            assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 4 + step), 4))
        }
        val wallElapsedMs = (System.nanoTime() - wallStartNs) / 1_000_000.0
        assertTrue("Expected instant circuit-breaker bypass (<1ms), took ${wallElapsedMs}ms", wallElapsedMs < 1.0)
        assertEquals(1, providerCalls.get())

        val afterCooldown = drafter.draft(intArrayOf(1, 2, 3, 9), 4)
        assertArrayEquals(intArrayOf(11, 22, 33, 44), afterCooldown)
        assertEquals(2, providerCalls.get())

        drafter.onReset()
        assertTrue(!drafter.isCircuitBreakerOpen)
        drafter.close()
    }

    @Test
    fun zeroAcceptanceCircuitBreakerTripsAfterThreeZeroAcceptedSyncsAndResetsCleanly() {
        val providerCalls = AtomicInteger(0)
        var nowNs = 1_000_000_000L
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ ->
                providerCalls.incrementAndGet()
                nowNs += 5_000_000L
                "draft text"
            },
            detokenizer = { "Context text" },
            tokenizer = { intArrayOf(101, 102, 103, 104) },
            maxDraftLatencyMs = 120L,
            maxConsecutiveZeroAccepted = 3,
            cooldownSteps = 64,
            clockNanos = { nowNs }
        )

        for (step in 0 until 3) {
            val drafted = drafter.draft(intArrayOf(1, 2, 3 + step), 4)
            assertArrayEquals(intArrayOf(101, 102, 103, 104), drafted)
            drafter.onSync(intArrayOf(999))
        }

        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)
        assertEquals(3, providerCalls.get())

        val wallStartNs = System.nanoTime()
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 999), 4))
        val wallElapsedMs = (System.nanoTime() - wallStartNs) / 1_000_000.0
        assertTrue("Expected instant circuit-breaker bypass (<1ms), took ${wallElapsedMs}ms", wallElapsedMs < 1.0)
        assertEquals(3, providerCalls.get())

        drafter.onReset()
        assertTrue(!drafter.isCircuitBreakerOpen)
        val afterReset = drafter.draft(intArrayOf(1, 2, 3), 4)
        assertArrayEquals(intArrayOf(101, 102, 103, 104), afterReset)
        assertEquals(4, providerCalls.get())
        drafter.close()
    }

    @Test
    fun zeroAcceptanceCircuitBreakerAlsoTripsFromContextProgressionWithoutOnSync() {
        val providerCalls = AtomicInteger(0)
        var nowNs = 1_000_000_000L
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ ->
                providerCalls.incrementAndGet()
                nowNs += 5_000_000L
                "draft text"
            },
            detokenizer = { "Context text" },
            tokenizer = { intArrayOf(101, 102, 103, 104) },
            maxDraftLatencyMs = 120L,
            maxConsecutiveZeroAccepted = 3,
            cooldownSteps = 64,
            clockNanos = { nowNs }
        )

        assertArrayEquals(intArrayOf(101, 102, 103, 104), drafter.draft(intArrayOf(1, 2), 4))
        assertArrayEquals(intArrayOf(101, 102, 103, 104), drafter.draft(intArrayOf(1, 2, 500), 4))
        assertArrayEquals(intArrayOf(101, 102, 103, 104), drafter.draft(intArrayOf(1, 2, 500, 501), 4))
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 500, 501, 502), 4))
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(3, providerCalls.get())
        drafter.close()
    }

    @Test
    fun zeroAcceptanceCircuitBreakerTripsOnFixedLengthSlidingWindow() {
        val providerCalls = AtomicInteger(0)
        var nowNs = 1_000_000_000L
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ ->
                providerCalls.incrementAndGet()
                nowNs += 5_000_000L
                "draft text"
            },
            detokenizer = { "Sliding window" },
            tokenizer = { intArrayOf(701, 702, 703, 704) },
            maxDraftLatencyMs = 120L,
            maxConsecutiveZeroAccepted = 3,
            cooldownSteps = 64,
            clockNanos = { nowNs }
        )

        var window = IntArray(129) { idx -> 10 + idx }
        for (step in 0 until 3) {
            assertArrayEquals(intArrayOf(701, 702, 703, 704), drafter.draft(window, 4))
            window = IntArray(129) { idx -> if (idx < 128) window[idx + 1] else 900 + step }
        }
        assertArrayEquals(IntArray(0), drafter.draft(window, 4))
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(3, providerCalls.get())
        drafter.close()
    }

    @Test
    fun interleavedMultiSlotAcceptedDraftsDoNotFalseTripCircuitBreaker() {
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { ctx, _ -> ctx },
            detokenizer = { tokens -> if (tokens.first() == 1) "slotA" else "slotB" },
            tokenizer = { text ->
                if (text == "slotA") intArrayOf(101, 102, 103, 104) else intArrayOf(201, 202, 203, 204)
            },
            maxDraftLatencyMs = 120L,
            maxConsecutiveZeroAccepted = 3,
            cooldownSteps = 64,
            clockNanos = { 1_000_000_000L }
        )

        val promptA = IntArray(10) { i -> if (i == 0) 1 else 1000 + i }
        val promptB = IntArray(12) { i -> if (i == 0) 2 else 2000 + i }
        assertArrayEquals(intArrayOf(101, 102, 103, 104), drafter.draft(promptA, 4))
        assertArrayEquals(intArrayOf(201, 202, 203, 204), drafter.draft(promptB, 4))

        val nextA = promptA + intArrayOf(101, 102, 103, 104, 999)
        val nextB = promptB + intArrayOf(201, 202, 203, 204, 999)
        assertArrayEquals(intArrayOf(101, 102, 103, 104), drafter.draft(nextA, 4))
        assertArrayEquals(intArrayOf(201, 202, 203, 204), drafter.draft(nextB, 4))
        assertTrue(!drafter.isCircuitBreakerOpen)
        assertEquals(0, drafter.circuitBreakerTrips)
        drafter.close()
    }

    @Test
    fun duplicateBypassCallbacksWithinSameDecodeStepDecrementCooldownOnlyOnce() {
        val providerCalls = AtomicInteger(0)
        var nowNs = 1_000_000_000L
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ ->
                providerCalls.incrementAndGet()
                nowNs += 150_000_000L
                "slow"
            },
            detokenizer = { "Context" },
            tokenizer = { intArrayOf(11, 22, 33, 44) },
            maxDraftLatencyMs = 120L,
            cooldownSteps = 3,
            clockNanos = { nowNs }
        )

        assertArrayEquals(intArrayOf(11, 22, 33, 44), drafter.draft(intArrayOf(1, 2, 3), 4))
        assertTrue(drafter.isCircuitBreakerOpen)

        for (step in 1..3) {
            val stepCtx = intArrayOf(1, 2, 3, 10 + step)
            assertArrayEquals(IntArray(0), drafter.draft(stepCtx, 4))
            assertArrayEquals(IntArray(0), drafter.draft(stepCtx, 4))
        }
        assertEquals(1, providerCalls.get())

        assertArrayEquals(intArrayOf(11, 22, 33, 44), drafter.draft(intArrayOf(1, 2, 3, 99), 4))
        assertEquals(2, providerCalls.get())
        drafter.close()
    }

    @Test
    fun slowBackendExceptionTripsLatencyCircuitBreaker() {
        val providerCalls = AtomicInteger(0)
        var nowNs = 1_000_000_000L
        val drafter = EdgeTpuExternalDrafter.createForTesting(
            draftTextProvider = { _, _ ->
                providerCalls.incrementAndGet()
                nowNs += 150_000_000L
                throw IllegalStateException("tpu stall")
            },
            detokenizer = { "Context" },
            tokenizer = { intArrayOf(11, 22, 33, 44) },
            maxDraftLatencyMs = 120L,
            cooldownSteps = 4,
            clockNanos = { nowNs }
        )

        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3), 4))
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 4), 4))
        assertEquals(1, providerCalls.get())
        drafter.close()
    }

    private class FakeDraftSession(
        val id: Int,
        private val throwOnClone: (() -> Throwable)? = null,
        private val throwOnPrefill: ((String) -> Throwable?)? = null,
        private val onPrefill: ((String) -> Unit)? = null,
        private val decodeHandler: (prefilledHistory: List<String>, maxDraftK: Int) -> EdgeTpuExternalDrafter.LiteRtDraftOutcome
    ) : EdgeTpuExternalDrafter.DraftSession {
        val prefillCalls = mutableListOf<String>()
        val clones = mutableListOf<FakeDraftSession>()
        val decodeCallMaxKs = mutableListOf<Int>()
        var closed = false
        var cancelled = false

        override fun runPrefill(text: String) {
            throwOnPrefill?.invoke(text)?.let { throw it }
            onPrefill?.invoke(text)
            prefillCalls.add(text)
        }

        override fun clone(): EdgeTpuExternalDrafter.DraftSession {
            throwOnClone?.invoke()?.let { throw it }
            val copy = FakeDraftSession(
                id = id * 100 + clones.size + 1,
                throwOnClone = throwOnClone,
                throwOnPrefill = throwOnPrefill,
                onPrefill = onPrefill,
                decodeHandler = decodeHandler
            )
            copy.prefillCalls.addAll(prefillCalls)
            clones.add(copy)
            return copy
        }

        override fun decodeStream(
            maxDraftK: Int,
            timeoutMs: Long,
            isClosed: () -> Boolean
        ): EdgeTpuExternalDrafter.LiteRtDraftOutcome {
            decodeCallMaxKs.add(maxDraftK)
            return decodeHandler(prefillCalls.toList(), maxDraftK)
        }

        override fun cancel() {
            cancelled = true
        }

        override fun close() {
            closed = true
        }
    }

    @Test
    fun statefulSessionPrefillsOnlyDeltaTokensOnPrefixExtension() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("draft_ok", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(5, 6, 7, 8) },
            clockNanos = { 1_000_000_000L }
        )

        val step1 = drafter.draft(intArrayOf(1, 2, 3, 4), 4)
        assertArrayEquals(intArrayOf(5, 6, 7, 8), step1)
        assertEquals(1, createdSessions.size)
        val base = createdSessions[0]
        assertEquals(listOf("t1 t2 t3 t4"), base.prefillCalls)
        assertEquals(1, base.clones.size)
        assertEquals(listOf(4), base.clones[0].decodeCallMaxKs)
        assertTrue(base.clones[0].closed)
        assertTrue(!base.closed)

        val step2 = drafter.draft(intArrayOf(1, 2, 3, 4, 5, 6), 4)
        assertArrayEquals(intArrayOf(5, 6, 7, 8), step2)
        assertEquals(1, createdSessions.size)
        assertEquals(listOf("t1 t2 t3 t4", "t5 t6"), base.prefillCalls)
        assertEquals(2, base.clones.size)
        assertEquals(listOf(4), base.clones[1].decodeCallMaxKs)
        assertTrue(base.clones[1].closed)
        assertTrue(!base.closed)
        assertTrue(drafter.isCloneSupported)

        drafter.close()
        assertTrue(base.closed)
    }

    @Test
    fun statefulSessionResetsOnContextDivergenceAndPrefillsNewBase() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("next", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(21, 22) },
            clockNanos = { 1_000_000_000L }
        )

        assertArrayEquals(intArrayOf(21, 22), drafter.draft(intArrayOf(1, 2, 3, 4), 2))
        assertEquals(1, createdSessions.size)
        assertEquals(listOf("t1 t2 t3 t4"), createdSessions[0].prefillCalls)

        assertArrayEquals(intArrayOf(21, 22), drafter.draft(intArrayOf(9, 8, 7, 6), 2))
        assertEquals(2, createdSessions.size)
        assertTrue(createdSessions[0].closed)
        assertEquals(listOf("t9 t8 t7 t6"), createdSessions[1].prefillCalls)
        assertEquals(listOf(2), createdSessions[1].clones[0].decodeCallMaxKs)
        assertTrue(!createdSessions[1].closed)

        drafter.close()
        assertTrue(createdSessions[1].closed)
    }

    @Test
    fun statefulSessionResetsWhenContextExceedsMaxNumTokensHeadroom() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("ok", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(301, 302) },
            maxNumTokens = 200,
            clockNanos = { 1_000_000_000L }
        )

        val ctx1 = IntArray(150) { it + 1 }
        assertArrayEquals(intArrayOf(301, 302), drafter.draft(ctx1, 2))
        assertEquals(1, createdSessions.size)
        val prefilled1 = createdSessions[0].prefillCalls.single().split(" ")
        assertEquals(136, prefilled1.size)
        assertEquals("t15", prefilled1.first())
        assertEquals("t150", prefilled1.last())
        assertEquals(listOf(2), createdSessions[0].clones[0].decodeCallMaxKs)

        val ctx2 = IntArray(151) { it + 1 }
        assertArrayEquals(intArrayOf(301, 302), drafter.draft(ctx2, 2))
        assertEquals(2, createdSessions.size)
        assertTrue(createdSessions[0].closed)
        val prefilled2 = createdSessions[1].prefillCalls.single().split(" ")
        assertEquals(136, prefilled2.size)
        assertEquals("t16", prefilled2.first())
        assertEquals("t151", prefilled2.last())

        drafter.close()
    }

    @Test
    fun statefulSessionReusesSessionAcrossNativeSlidingWindowContext() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("ok", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(130, 131, 132) },
            maxNumTokens = 4096,
            clockNanos = { 1_000_000_000L }
        )

        val window1 = IntArray(129) { it + 1 }
        assertArrayEquals(intArrayOf(130, 131, 132), drafter.draft(window1, 3))
        assertEquals(1, createdSessions.size)
        assertEquals(1, createdSessions[0].prefillCalls.size)
        assertEquals(129, createdSessions[0].prefillCalls[0].split(" ").size)
        assertEquals(listOf(3), createdSessions[0].clones[0].decodeCallMaxKs)

        val window2 = IntArray(129) { it + 2 }
        assertArrayEquals(intArrayOf(130, 131, 132), drafter.draft(window2, 3))
        assertEquals(1, createdSessions.size)
        assertEquals(2, createdSessions[0].prefillCalls.size)
        assertEquals("t130", createdSessions[0].prefillCalls[1])
        assertEquals(listOf(3), createdSessions[0].clones[1].decodeCallMaxKs)

        val window3 = IntArray(129) { it + 5 }
        assertArrayEquals(intArrayOf(130, 131, 132), drafter.draft(window3, 3))
        assertEquals(1, createdSessions.size)
        assertEquals(3, createdSessions[0].prefillCalls.size)
        assertEquals("t131 t132 t133", createdSessions[0].prefillCalls[2])
        assertEquals(listOf(3), createdSessions[0].clones[2].decodeCallMaxKs)
        assertTrue(!createdSessions[0].closed)

        drafter.close()
    }

    @Test
    fun statefulSessionRebuildsBaseToAvoidCorruptedSplitUtf8Sequence() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("ok", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val byteTokens = mapOf(
            1 to byteArrayOf('A'.code.toByte()),
            2 to byteArrayOf(0xF0.toByte()),
            3 to byteArrayOf(0x9F.toByte()),
            4 to byteArrayOf(0x98.toByte()),
            5 to byteArrayOf(0x80.toByte()),
            6 to byteArrayOf('!'.code.toByte())
        )
        val utf8Detokenizer: (IntArray) -> String = { tokens ->
            val bytes = tokens.flatMap { id -> (byteTokens[id] ?: ByteArray(0)).toList() }.toByteArray()
            String(bytes, Charsets.UTF_8)
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = utf8Detokenizer,
            tokenizer = { intArrayOf(6, 7) },
            clockNanos = { 1_000_000_000L }
        )

        assertArrayEquals(intArrayOf(6, 7), drafter.draft(intArrayOf(1, 2, 3), 2))
        assertEquals(1, createdSessions.size)

        assertArrayEquals(intArrayOf(6, 7), drafter.draft(intArrayOf(1, 2, 3, 4, 5, 6), 2))
        assertEquals(2, createdSessions.size)
        assertTrue(createdSessions[0].closed)
        assertEquals(listOf("A😀!"), createdSessions[1].prefillCalls)
        assertEquals(listOf(2), createdSessions[1].clones[0].decodeCallMaxKs)

        drafter.close()
    }

    @Test
    fun statefulSessionPermanentlyDisablesWhenCloneThrowsUnimplemented() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val fallbackCalls = AtomicInteger(0)
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(
                    id = createdSessions.size + 1,
                    throwOnClone = {
                        IllegalStateException(
                            "Failed to clone session: UNIMPLEMENTED: GetRuntimeConfig not implemented for backend: LiteRT NPU Compiled Model"
                        )
                    }
                ) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("unreachable", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            fallbackDraftProvider = { _, _ ->
                fallbackCalls.incrementAndGet()
                EdgeTpuExternalDrafter.LiteRtDraftOutcome("should_not_run", timedOut = false)
            },
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(41, 42, 43) },
            clockNanos = { 1_000_000_000L }
        )

        val first = drafter.draft(intArrayOf(1, 2, 3, 4), 3)
        assertArrayEquals(IntArray(0), first)
        assertTrue(!drafter.isCloneSupported)
        assertTrue(drafter.isPermanentlyDisabled)
        assertEquals(1, createdSessions.size)
        assertTrue(createdSessions[0].closed)
        assertEquals(0, fallbackCalls.get())

        val wallStartNs = System.nanoTime()
        for (step in 1..10) {
            assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 4, 40 + step), 3))
        }
        val wallElapsedMs = (System.nanoTime() - wallStartNs) / 1_000_000.0
        assertTrue("Expected instant permanent-disable bypass (<1ms), took ${wallElapsedMs}ms", wallElapsedMs < 1.0)
        assertEquals(1, createdSessions.size)
        assertEquals(0, fallbackCalls.get())

        drafter.onReset()
        assertTrue(drafter.isPermanentlyDisabled)
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(9, 8, 7, 6), 3))
        assertEquals(1, createdSessions.size)
        assertEquals(0, fallbackCalls.get())

        drafter.close()
    }

    @Test
    fun statefulSessionPermanentlyDisablesWhenCloneThrowsUnsupportedOperationException() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val fallbackCalls = AtomicInteger(0)
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(
                    id = createdSessions.size + 1,
                    throwOnClone = { UnsupportedOperationException("NPU session clone unsupported") }
                ) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("unreachable", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            fallbackDraftProvider = { _, _ ->
                fallbackCalls.incrementAndGet()
                EdgeTpuExternalDrafter.LiteRtDraftOutcome("should_not_run", timedOut = false)
            },
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(41, 42, 43) },
            clockNanos = { 1_000_000_000L }
        )

        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 4), 3))
        assertTrue(drafter.isPermanentlyDisabled)
        assertEquals(0, fallbackCalls.get())
        drafter.onReset()
        assertTrue(drafter.isPermanentlyDisabled)
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 4, 5), 3))
        assertEquals(1, createdSessions.size)
        assertEquals(0, fallbackCalls.get())
        drafter.close()
    }

    @Test
    fun statefulSessionInvalidatesBaseSessionOnPrefillExceptionAndRecovers() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val failNextPrefill = AtomicBoolean(false)
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(
                    id = createdSessions.size + 1,
                    throwOnPrefill = {
                        if (failNextPrefill.compareAndSet(true, false)) {
                            IllegalStateException("NPU prefill failure")
                        } else {
                            null
                        }
                    }
                ) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("recovered", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(51, 52) },
            clockNanos = { 1_000_000_000L }
        )

        assertArrayEquals(intArrayOf(51, 52), drafter.draft(intArrayOf(1, 2, 3), 2))
        assertEquals(1, createdSessions.size)

        failNextPrefill.set(true)
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 51, 52), 2))
        assertTrue(createdSessions[0].closed)

        assertArrayEquals(intArrayOf(51, 52), drafter.draft(intArrayOf(1, 2, 3, 51, 52, 53), 2))
        assertEquals(2, createdSessions.size)
        assertEquals(listOf("t1 t2 t3 t51 t52 t53"), createdSessions[1].prefillCalls)
        assertTrue(!createdSessions[1].closed)

        drafter.close()
    }

    @Test
    fun statefulSessionClosesBaseSessionOnResetAndSupportsSingleTokenContext() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("single", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(77, 78) },
            clockNanos = { 1_000_000_000L }
        )

        assertArrayEquals(intArrayOf(77, 78), drafter.draft(intArrayOf(42), 2))
        assertEquals(1, createdSessions.size)
        assertEquals(listOf("t42"), createdSessions[0].prefillCalls)
        assertEquals(listOf(2), createdSessions[0].clones[0].decodeCallMaxKs)

        drafter.onReset()
        assertTrue(createdSessions[0].closed)

        assertArrayEquals(intArrayOf(77, 78), drafter.draft(intArrayOf(42, 77), 2))
        assertEquals(2, createdSessions.size)
        assertEquals(listOf("t42 t77"), createdSessions[1].prefillCalls)
        assertEquals(listOf(2), createdSessions[1].clones[0].decodeCallMaxKs)

        drafter.close()
        assertTrue(createdSessions[1].closed)
    }

    @Test
    fun statefulSessionSkipsEmptyDetokenizedContextWithoutCreatingSession() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("unused", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { "" },
            tokenizer = { intArrayOf(1, 2) },
            clockNanos = { 1_000_000_000L }
        )

        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(10, 20), 2))
        assertEquals(0, createdSessions.size)
        drafter.close()
    }

    @Test
    fun statefulSessionTracksAcceptanceTelemetryAndTripsZeroAcceptanceBreaker() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("toks", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(100, 101, 102) },
            maxConsecutiveZeroAccepted = 2,
            cooldownSteps = 8,
            clockNanos = { 1_000_000_000L }
        )

        assertArrayEquals(intArrayOf(100, 101, 102), drafter.draft(intArrayOf(1, 2), 3))
        assertArrayEquals(intArrayOf(100, 101, 102), drafter.draft(intArrayOf(1, 2, 100, 101, 999), 3))
        assertEquals(2L, drafter.totalAcceptedTokens)
        assertEquals(6L, drafter.totalDraftedTokens)
        assertTrue(!drafter.isCircuitBreakerOpen)

        assertArrayEquals(intArrayOf(100, 101, 102), drafter.draft(intArrayOf(1, 2, 100, 101, 999, 888), 3))
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 100, 101, 999, 888, 777), 3))
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)

        drafter.close()
    }

    @Test
    fun defaultLatencyBudgetAndTimeoutMatchTensorG6Headroom() {
        assertEquals(6, EdgeTpuExternalDrafter.DEFAULT_TPU_DRAFT_K)
        assertEquals(600L, EdgeTpuExternalDrafter.DEFAULT_MAX_DRAFT_LATENCY_MS)
        assertEquals(700L, EdgeTpuExternalDrafter.DEFAULT_TIMEOUT_MS)
    }

    @Test
    fun coldResetPrefillLatencyIsExemptFromSteadyStateBreaker() {
        var nowNs = 1_000_000_000L
        var nextPrefillMs = 250L
        var nextDecodeMs = 180L
        val createdSessions = mutableListOf<FakeDraftSession>()
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(
                    id = createdSessions.size + 1,
                    onPrefill = { nowNs += nextPrefillMs * 1_000_000L }
                ) { _, _ ->
                    nowNs += nextDecodeMs * 1_000_000L
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("draft_ok", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(10, 11, 12, 13) },
            maxDraftLatencyMs = 350L,
            cooldownSteps = 8,
            clockNanos = { nowNs }
        )

        val step1 = drafter.draft(intArrayOf(1, 2, 3, 4), 4)
        assertArrayEquals(intArrayOf(10, 11, 12, 13), step1)
        assertTrue(!drafter.isCircuitBreakerOpen)
        assertEquals(0, drafter.circuitBreakerTrips)

        nextPrefillMs = 200L
        nextDecodeMs = 200L
        val step2 = drafter.draft(intArrayOf(1, 2, 3, 4, 10, 11, 12, 13, 99), 4)
        assertArrayEquals(intArrayOf(10, 11, 12, 13), step2)
        assertEquals(4L, drafter.totalAcceptedTokens)
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)

        drafter.close()
    }

    @Test
    fun coldResetWithSlowDecodeStillTripsLatencyBreaker() {
        var nowNs = 1_000_000_000L
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                return FakeDraftSession(
                    id = 1,
                    onPrefill = { nowNs += 50_000_000L }
                ) { _, _ ->
                    nowNs += 400_000_000L
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("slow_decode", timedOut = false)
                }
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(10, 11, 12, 13) },
            maxDraftLatencyMs = 350L,
            cooldownSteps = 8,
            clockNanos = { nowNs }
        )

        val step1 = drafter.draft(intArrayOf(1, 2, 3, 4), 4)
        assertArrayEquals(intArrayOf(10, 11, 12, 13), step1)
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)

        drafter.onSync(intArrayOf(10, 11, 99))
        assertEquals(2L, drafter.totalAcceptedTokens)

        drafter.close()
    }

    @Test
    fun repeatedConsecutiveResetsTripLatencyBreakerInsteadOfBypassingIndefinitely() {
        var nowNs = 1_000_000_000L
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                return FakeDraftSession(
                    id = 1,
                    onPrefill = { nowNs += 500_000_000L }
                ) { _, _ ->
                    nowNs += 100_000_000L
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("ok", timedOut = false)
                }
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(301, 302) },
            maxNumTokens = 200,
            maxDraftLatencyMs = 350L,
            cooldownSteps = 8,
            clockNanos = { nowNs }
        )

        val ctx1 = IntArray(150) { it + 1 }
        assertArrayEquals(intArrayOf(301, 302), drafter.draft(ctx1, 2))
        assertTrue(!drafter.isCircuitBreakerOpen)

        val ctx2 = IntArray(151) { it + 1 }
        assertArrayEquals(intArrayOf(301, 302), drafter.draft(ctx2, 2))
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)

        drafter.close()
    }

    @Test
    fun autoDetects16kKvBudgetFromModelFilenameAndDefaultsTo4096Otherwise() {
        assertEquals(
            16384,
            EdgeTpuExternalDrafter.resolveDefaultMaxNumTokens(
                "/data/local/tmp/gemma-4-E2B-it_w48a16_pb_16k_Google_Tensor_G6.litertlm"
            )
        )
        assertEquals(
            16384,
            EdgeTpuExternalDrafter.resolveDefaultMaxNumTokens("Gemma-4-E2B-16K-TPU.litertlm")
        )
        assertEquals(
            4096,
            EdgeTpuExternalDrafter.resolveDefaultMaxNumTokens(
                "/data/local/tmp/gemma-4-E2B-it_w48a16_pb_4k_Google_Tensor_G6.litertlm"
            )
        )
        assertEquals(
            4096,
            EdgeTpuExternalDrafter.resolveDefaultMaxNumTokens("test-drafter.litertlm")
        )

        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                return FakeDraftSession(1) { _, _ ->
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("ok", timedOut = false)
                }
            }
        }
        val drafter16k = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            tokenizer = { intArrayOf(1, 2) },
            modelPath = "gemma-4-E2B-it_w48a16_pb_16k_Google_Tensor_G6.litertlm"
        )
        assertEquals(16384, drafter16k.configuredMaxNumTokens)
        drafter16k.close()

        val drafterOverride = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            tokenizer = { intArrayOf(1, 2) },
            modelPath = "gemma-4-E2B-it_w48a16_pb_16k_Google_Tensor_G6.litertlm",
            maxNumTokens = 8192
        )
        assertEquals(8192, drafterOverride.configuredMaxNumTokens)
        drafterOverride.close()
    }

    @Test
    fun asyncLookaheadHitReturnsPrecomputedTokensInNearZeroMsAndAdvancesBaseSession() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val lookahead1Done = java.util.concurrent.CountDownLatch(1)
        val lookahead2Done = java.util.concurrent.CountDownLatch(1)
        val decodeCounter = AtomicInteger(0)

        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, maxK ->
                    val call = decodeCounter.incrementAndGet()
                    when (call) {
                        1 -> {
                            assertEquals(3, maxK)
                            EdgeTpuExternalDrafter.LiteRtDraftOutcome("d1", timedOut = false)
                        }
                        2 -> {
                            assertEquals(4, maxK)
                            lookahead1Done.countDown()
                            EdgeTpuExternalDrafter.LiteRtDraftOutcome("lh1", timedOut = false)
                        }
                        3 -> {
                            assertEquals(4, maxK)
                            lookahead2Done.countDown()
                            EdgeTpuExternalDrafter.LiteRtDraftOutcome("lh2", timedOut = false)
                        }
                        else -> EdgeTpuExternalDrafter.LiteRtDraftOutcome("fg_fallback", timedOut = false)
                    }
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { text ->
                when (text) {
                    "d1" -> intArrayOf(10, 11, 12)
                    "lh1" -> intArrayOf(99, 20, 21, 22)
                    "lh2" -> intArrayOf(88, 30, 31, 32)
                    else -> intArrayOf(40, 41, 42)
                }
            },
            enableAsyncLookahead = true
        )

        val step1 = drafter.draft(intArrayOf(1, 2, 3), 3)
        assertArrayEquals(intArrayOf(10, 11, 12), step1)
        assertTrue(lookahead1Done.await(2, java.util.concurrent.TimeUnit.SECONDS))
        Thread.sleep(20)

        val hitStartNs = System.nanoTime()
        val step2 = drafter.draft(intArrayOf(1, 2, 3, 10, 11, 12, 99), 3)
        val hitElapsedMs = (System.nanoTime() - hitStartNs) / 1_000_000.0
        assertArrayEquals(intArrayOf(20, 21, 22), step2)
        assertTrue("Expected near-zero ms lookahead hit, took ${hitElapsedMs}ms", hitElapsedMs < 50.0)
        assertEquals(1L, drafter.totalLookaheadHits)
        assertEquals(1L, drafter.totalLookaheadAttempts)
        assertEquals(3L, drafter.totalAcceptedTokens)

        assertTrue(lookahead2Done.await(2, java.util.concurrent.TimeUnit.SECONDS))
        Thread.sleep(20)

        val step3 = drafter.draft(intArrayOf(1, 2, 3, 10, 11, 12, 99, 20, 21, 22, 88), 3)
        assertArrayEquals(intArrayOf(30, 31, 32), step3)
        assertEquals(2L, drafter.totalLookaheadHits)
        assertEquals(2L, drafter.totalLookaheadAttempts)

        val step4Miss = drafter.draft(intArrayOf(1, 2, 3, 10, 11, 12, 99, 20, 21, 22, 88, 30, 777), 3)
        assertArrayEquals(intArrayOf(40, 41, 42), step4Miss)
        assertEquals(2L, drafter.totalLookaheadHits)
        assertEquals(3L, drafter.totalLookaheadAttempts)
        assertEquals(1, createdSessions.size)
        assertTrue(createdSessions[0].prefillCalls.contains("t10 t11 t12 t99"))

        drafter.close()
        assertTrue(createdSessions[0].closed)
        assertTrue(createdSessions[0].clones.all { it.closed })
    }

    @Test
    fun asyncLookaheadMissesOnBonusTokenMismatchAndPartialAcceptance() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val lookahead1Done = java.util.concurrent.CountDownLatch(1)
        val lookahead2Done = java.util.concurrent.CountDownLatch(1)
        val decodeCounter = AtomicInteger(0)

        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    val call = decodeCounter.incrementAndGet()
                    when (call) {
                        1 -> EdgeTpuExternalDrafter.LiteRtDraftOutcome("d1", timedOut = false)
                        2 -> {
                            lookahead1Done.countDown()
                            EdgeTpuExternalDrafter.LiteRtDraftOutcome("lh1", timedOut = false)
                        }
                        3 -> EdgeTpuExternalDrafter.LiteRtDraftOutcome("d2", timedOut = false)
                        4 -> {
                            lookahead2Done.countDown()
                            EdgeTpuExternalDrafter.LiteRtDraftOutcome("lh2", timedOut = false)
                        }
                        else -> EdgeTpuExternalDrafter.LiteRtDraftOutcome("d3", timedOut = false)
                    }
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { text ->
                when (text) {
                    "d1" -> intArrayOf(10, 11)
                    "lh1" -> intArrayOf(99, 20, 21)
                    "d2" -> intArrayOf(30, 31)
                    "lh2" -> intArrayOf(88, 40, 41)
                    else -> intArrayOf(50, 51)
                }
            },
            enableAsyncLookahead = true
        )

        assertArrayEquals(intArrayOf(10, 11), drafter.draft(intArrayOf(1, 2), 2))
        assertTrue(lookahead1Done.await(2, java.util.concurrent.TimeUnit.SECONDS))
        Thread.sleep(20)

        assertArrayEquals(intArrayOf(30, 31), drafter.draft(intArrayOf(1, 2, 10, 11, 777), 2))
        assertEquals(0L, drafter.totalLookaheadHits)
        assertEquals(1L, drafter.totalLookaheadAttempts)

        assertTrue(lookahead2Done.await(2, java.util.concurrent.TimeUnit.SECONDS))
        Thread.sleep(20)

        assertArrayEquals(intArrayOf(50, 51), drafter.draft(intArrayOf(1, 2, 10, 11, 777, 30, 666), 2))
        assertEquals(0L, drafter.totalLookaheadHits)
        assertEquals(2L, drafter.totalLookaheadAttempts)
        assertEquals(1, createdSessions.size)

        drafter.close()
        assertTrue(createdSessions[0].closed)
        assertTrue(createdSessions[0].clones.all { it.closed })
    }

    @Test
    fun asyncLookaheadCancelsCleanlyOnResetAndCloseWithoutLeakingSessions() {
        val createdSessions = mutableListOf<FakeDraftSession>()
        val lookaheadStarted = java.util.concurrent.CountDownLatch(1)
        val releaseLookahead = java.util.concurrent.CountDownLatch(1)
        val decodeCounter = AtomicInteger(0)

        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                val session = FakeDraftSession(createdSessions.size + 1) { _, _ ->
                    val call = decodeCounter.incrementAndGet()
                    if (call == 2) {
                        lookaheadStarted.countDown()
                        releaseLookahead.await(500, java.util.concurrent.TimeUnit.MILLISECONDS)
                    }
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("tok", timedOut = false)
                }
                createdSessions.add(session)
                return session
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(10, 11, 12) },
            enableAsyncLookahead = true
        )

        assertArrayEquals(intArrayOf(10, 11), drafter.draft(intArrayOf(1, 2, 3), 2))
        assertTrue(lookaheadStarted.await(2, java.util.concurrent.TimeUnit.SECONDS))

        releaseLookahead.countDown()
        drafter.onReset()
        assertEquals(0L, drafter.totalLookaheadAttempts)
        assertEquals(0L, drafter.totalLookaheadHits)
        assertTrue(createdSessions[0].closed)
        assertTrue(createdSessions[0].clones.all { it.closed })

        assertArrayEquals(intArrayOf(10, 11), drafter.draft(intArrayOf(4, 5, 6), 2))
        drafter.close()
        assertEquals(2, createdSessions.size)
        assertTrue(createdSessions.all { it.closed })
        assertTrue(createdSessions.all { s -> s.clones.all { it.closed } })
    }

    @Test
    fun closeUnblocksQueuedForegroundDraftBehindSlowLookahead() {
        val lookaheadStarted = java.util.concurrent.CountDownLatch(1)
        val releaseLookahead = java.util.concurrent.CountDownLatch(1)
        val decodeCounter = AtomicInteger(0)

        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                return FakeDraftSession(1) { _, _ ->
                    val call = decodeCounter.incrementAndGet()
                    if (call == 2) {
                        lookaheadStarted.countDown()
                        try {
                            releaseLookahead.await(5, java.util.concurrent.TimeUnit.SECONDS)
                        } catch (_: InterruptedException) {
                        }
                    }
                    EdgeTpuExternalDrafter.LiteRtDraftOutcome("tok", timedOut = false)
                }
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { intArrayOf(10, 11, 12) },
            enableAsyncLookahead = true
        )

        assertArrayEquals(intArrayOf(10, 11), drafter.draft(intArrayOf(1, 2, 3), 2))
        assertTrue(lookaheadStarted.await(2, java.util.concurrent.TimeUnit.SECONDS))

        val fgFinished = java.util.concurrent.CountDownLatch(1)
        val fgThread = Thread {
            drafter.draft(intArrayOf(1, 2, 3, 99), 2)
            fgFinished.countDown()
        }
        fgThread.start()
        Thread.sleep(50)

        drafter.close()
        releaseLookahead.countDown()
        assertTrue("Foreground draft should unblock after close()", fgFinished.await(2, java.util.concurrent.TimeUnit.SECONDS))
    }

    @Test
    fun failedLookaheadWaitTimeTripsLatencyCircuitBreaker() {
        val decodeCounter = AtomicInteger(0)
        val factory = object : EdgeTpuExternalDrafter.DraftSessionFactory {
            override fun createSession(): EdgeTpuExternalDrafter.DraftSession {
                return FakeDraftSession(1) { _, _ ->
                    val call = decodeCounter.incrementAndGet()
                    if (call == 2) {
                        Thread.sleep(150)
                        EdgeTpuExternalDrafter.LiteRtDraftOutcome("lh_mismatch", timedOut = false)
                    } else {
                        EdgeTpuExternalDrafter.LiteRtDraftOutcome("fg", timedOut = false)
                    }
                }
            }
        }

        val drafter = EdgeTpuExternalDrafter.createForSessionTesting(
            sessionFactory = factory,
            detokenizer = { tokens -> tokens.joinToString(" ") { "t$it" } },
            tokenizer = { text ->
                if (text == "lh_mismatch") intArrayOf(99, 20, 21) else intArrayOf(10, 11)
            },
            maxDraftLatencyMs = 80L,
            cooldownSteps = 4,
            enableAsyncLookahead = true
        )

        assertArrayEquals(intArrayOf(10, 11), drafter.draft(intArrayOf(1, 2, 3), 2))
        assertArrayEquals(IntArray(0), drafter.draft(intArrayOf(1, 2, 3, 10, 11, 777), 2))
        assertTrue(drafter.isCircuitBreakerOpen)
        assertEquals(1, drafter.circuitBreakerTrips)
        assertEquals(1L, drafter.totalLookaheadAttempts)
        assertEquals(0L, drafter.totalLookaheadHits)

        drafter.close()
    }
}

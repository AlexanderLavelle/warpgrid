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
}

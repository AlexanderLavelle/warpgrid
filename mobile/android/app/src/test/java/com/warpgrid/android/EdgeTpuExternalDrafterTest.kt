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
}

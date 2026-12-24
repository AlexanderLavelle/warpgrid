@file:OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
package com.warpgrid.android

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingMode
import com.google.ai.edge.litertlm.ThinkingConfig
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.SynchronousQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * OpenAI-compatible LAN HTTP server backed by Google AI Edge LiteRT-LM on Tensor EdgeTPU.
 * Activated automatically by WarpGridLanService when loading a `.litertlm` or `.task` model.
 */
class LiteRtLmOpenAiServer(
    private val context: Context,
    private val modelPath: String,
    private val port: Int,
    private val maxSeq: Int,
    private val apiKey: String,
    private val preferCpu: Boolean = false
) {
    companion object {
        private const val TAG = "WarpGridLiteRt"
        private const val MAX_CONCURRENT_CONNECTIONS = 16
        private const val MAX_HEADERS = 128
        private const val MAX_HEADER_BYTES = 64 * 1024
        private const val MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024

        fun isLiteRtModelPath(path: String): Boolean {
            val low = path.trim().lowercase()
            return low.endsWith(".litertlm") || low.endsWith(".task")
        }
    }

    private var engine: Engine? = null
    private var serverSocket: ServerSocket? = null
    private var acceptThread: Thread? = null
    private val httpPool = ThreadPoolExecutor(
        2,
        MAX_CONCURRENT_CONNECTIONS,
        30L,
        TimeUnit.SECONDS,
        SynchronousQueue()
    )
    private val inferLock = Any()

    private val running = AtomicBoolean(false)
    val boundPort = AtomicInteger(0)
    val activeRequests = AtomicInteger(0)
    val totalRequests = AtomicInteger(0)
    val lastPrefillTps = AtomicReference(0.0)
    val lastDecodeTps = AtomicReference(0.0)
    val activeBackendLabel = AtomicReference("LiteRT-LM")
    private val activeBackendId = AtomicReference("litert_lm")
    val modelName = AtomicReference(File(modelPath).nameWithoutExtension)
    private val reqSeq = AtomicLong(0)
    private val startMs = System.currentTimeMillis()
    private var loadSec = 0.0

    fun isRunning(): Boolean = running.get()

    fun start(): Result<Int> {
        return try {
            val t0 = System.nanoTime()
            val cacheDir = File(context.codeCacheDir, "litertlm_cache").apply { mkdirs() }.absolutePath
            val nativeLibDir = context.applicationInfo.nativeLibraryDir

            val fileNameLow = File(modelPath).name.lowercase()
            val isAotNpuBundle = fileNameLow.contains("tensor") || fileNameLow.contains("npu") ||
                fileNameLow.contains("qualcomm") || fileNameLow.contains("coreai")

            data class Candidate(val id: String, val label: String, val backend: Backend, val useMtp: Boolean)

            val candidates: List<Candidate> = when {
                isAotNpuBundle -> listOf(
                    Candidate("google_tensor_tpu", "Tensor TPU (LiteRT-LM)", Backend.NPU(nativeLibDir), false),
                    Candidate("litert_gpu", "GPU + MTP (LiteRT-LM)", Backend.GPU(), true),
                    Candidate("litert_cpu", "CPU + MTP (LiteRT-LM)", Backend.CPU(), true)
                )
                preferCpu -> listOf(
                    Candidate("litert_cpu", "CPU + MTP (LiteRT-LM)", Backend.CPU(), true),
                    Candidate("litert_gpu", "GPU + MTP (LiteRT-LM)", Backend.GPU(), true)
                )
                else -> listOf(
                    Candidate("litert_gpu", "GPU + MTP (LiteRT-LM)", Backend.GPU(), true),
                    Candidate("litert_cpu", "CPU + MTP (LiteRT-LM)", Backend.CPU(), true)
                )
            }

            var loaded: Engine? = null
            var chosenLabel = "LiteRT-LM"
            var chosenId = "litert_lm"
            var lastErr: Throwable? = null
            for (cand in candidates) {
                val mtpAttempts = if (cand.useMtp) listOf(true, false) else listOf(false)
                for (enableMtp in mtpAttempts) {
                    try {
                        val effLabel = if (enableMtp) cand.label else cand.label.replace(" + MTP", "")
                        Log.i(TAG, "Initializing LiteRT-LM with $effLabel (maxSeq=$maxSeq, mtp=$enableMtp)...")
                        val cfg = EngineConfig(
                            modelPath = modelPath,
                            backend = cand.backend,
                            maxNumTokens = maxSeq.coerceAtLeast(1024),
                            cacheDir = cacheDir,
                            speculativeDecodingConfig = if (enableMtp) {
                                SpeculativeDecodingConfig(SpeculativeDecodingMode.ADAPTIVE)
                            } else {
                                null
                            }
                        )
                        val eng = Engine(cfg)
                        eng.initialize()
                        loaded = eng
                        chosenLabel = effLabel
                        chosenId = cand.id
                        Log.i(TAG, "LiteRT-LM initialized on $effLabel (maxSeq=$maxSeq)")
                        break
                    } catch (e: Throwable) {
                        Log.w(TAG, "LiteRT-LM backend ${cand.label} (mtp=$enableMtp) failed: ${e.message}")
                        lastErr = e
                    }
                }
                if (loaded != null) break
            }
            if (loaded == null) {
                return Result.failure(lastErr ?: IllegalStateException("All LiteRT-LM backends failed"))
            }
            engine = loaded
            activeBackendLabel.set(chosenLabel)
            activeBackendId.set(chosenId)
            loadSec = (System.nanoTime() - t0) / 1e9

            val ss = ServerSocket(port, 32, InetAddress.getByName("0.0.0.0"))
            serverSocket = ss
            boundPort.set(ss.localPort)
            running.set(true)

            acceptThread = Thread({
                while (running.get()) {
                    try {
                        val sock = ss.accept()
                        try {
                            httpPool.execute { handleClient(sock) }
                        } catch (_: RejectedExecutionException) {
                            try {
                                val err = """{"error":{"message":"Too many concurrent connections","type":"server_error"}}"""
                                writeResponse(sock.getOutputStream(), 503, "Service Unavailable", "application/json", err.toByteArray())
                            } catch (_: Throwable) {
                            } finally {
                                try { sock.close() } catch (_: Throwable) {}
                            }
                        }
                    } catch (_: SocketException) {
                        break
                    } catch (e: Throwable) {
                        if (running.get()) Log.w(TAG, "Accept error: ${e.message}")
                    }
                }
            }, "WarpGrid-LiteRt-HTTP").apply { start() }

            Result.success(ss.localPort)
        } catch (e: Throwable) {
            stop()
            Result.failure(e)
        }
    }

    fun stop() {
        running.set(false)
        try { serverSocket?.close() } catch (_: Exception) {}
        serverSocket = null
        try { acceptThread?.join(1500) } catch (_: Exception) {}
        acceptThread = null
        try { engine?.close() } catch (_: Exception) {}
        engine = null
        httpPool.shutdownNow()
    }

    fun statusJson(): String {
        val obj = JSONObject()
        obj.put("running", running.get())
        obj.put("port", boundPort.get())
        obj.put("backend", activeBackendId.get())
        obj.put("model", modelName.get())
        obj.put("max_seq_len", maxSeq)
        obj.put("max_slots", 1)
        obj.put("active_requests", activeRequests.get())
        obj.put("total_requests", totalRequests.get())
        obj.put("last_prefill_tps", lastPrefillTps.get())
        obj.put("last_decode_tps", lastDecodeTps.get())
        obj.put("uptime_s", (System.currentTimeMillis() - startMs) / 1000.0)
        obj.put("requests", JSONObject().apply {
            put("active", activeRequests.get())
            put("total", totalRequests.get())
        })
        obj.put("latency", JSONObject().apply {
            put("decode_tok_per_sec", lastDecodeTps.get())
            put("prefill_tok_per_sec", lastPrefillTps.get())
        })
        obj.put("runtime_profile", JSONObject().apply {
            put("cpu_isa", activeBackendLabel.get())
            put("model_load_s", loadSec)
        })
        return obj.toString()
    }

    private fun handleClient(sock: Socket) {
        sock.use { s ->
            s.soTimeout = 300_000
            val inp = BufferedInputStream(s.getInputStream())
            val out = s.getOutputStream()

            val reqLine = readLineCrlf(inp) ?: return
            val parts = reqLine.split(" ")
            if (parts.size < 2) return
            val method = parts[0].uppercase()
            val path = parts[1].substringBefore("?")

            val headers = mutableMapOf<String, String>()
            var headerBytes = reqLine.length
            while (true) {
                val h = readLineCrlf(inp) ?: break
                if (h.isEmpty()) break
                headerBytes += h.length
                if (headers.size >= MAX_HEADERS || headerBytes > MAX_HEADER_BYTES) {
                    val err = """{"error":{"message":"Request headers too large","type":"invalid_request_error"}}"""
                    writeResponse(out, 431, "Request Header Fields Too Large", "application/json", err.toByteArray())
                    return
                }
                val colon = h.indexOf(':')
                if (colon > 0) {
                    headers[h.substring(0, colon).trim().lowercase()] = h.substring(colon + 1).trim()
                }
            }

            if (method == "OPTIONS") {
                writeResponse(out, 204, "No Content", "text/plain", ByteArray(0))
                return
            }

            if (path == "/health") {
                val body = """{"status":"ok","backend":"${activeBackendLabel.get()}"}"""
                writeResponse(out, 200, "OK", "application/json", body.toByteArray())
                return
            }

            // Fail-closed Bearer auth
            if (apiKey.isNotEmpty()) {
                val auth = headers["authorization"].orEmpty()
                val expected = "Bearer $apiKey"
                if (auth != expected) {
                    val err = """{"error":{"message":"Unauthorized: invalid or missing API key","type":"authentication_error","code":"invalid_api_key"}}"""
                    writeResponse(out, 401, "Unauthorized", "application/json", err.toByteArray())
                    return
                }
            }

            val rawContentLen = headers["content-length"]
            val contentLen = if (rawContentLen != null) {
                val parsed = rawContentLen.toLongOrNull()
                if (parsed == null || parsed < 0L) {
                    val err = """{"error":{"message":"Invalid Content-Length","type":"invalid_request_error"}}"""
                    writeResponse(out, 400, "Bad Request", "application/json", err.toByteArray())
                    return
                }
                if (parsed > MAX_REQUEST_BODY_BYTES.toLong()) {
                    val err = """{"error":{"message":"Request body exceeds 16 MiB limit","type":"invalid_request_error"}}"""
                    writeResponse(out, 413, "Payload Too Large", "application/json", err.toByteArray())
                    return
                }
                parsed.toInt()
            } else {
                0
            }
            val bodyBytes = if (contentLen > 0) readExact(inp, contentLen) else ByteArray(0)

            when {
                method == "GET" && path == "/v1/models" -> {
                    val resp = JSONObject().apply {
                        put("object", "list")
                        put("data", JSONArray().put(JSONObject().apply {
                            put("id", modelName.get())
                            put("object", "model")
                            put("owned_by", "warpgrid-tpu")
                        }))
                    }
                    writeResponse(out, 200, "OK", "application/json", resp.toString().toByteArray())
                }
                method == "GET" && path == "/status" -> {
                    writeResponse(out, 200, "OK", "application/json", statusJson().toByteArray())
                }
                method == "POST" && path == "/v1/chat/completions" -> {
                    handleChatCompletions(String(bodyBytes, Charsets.UTF_8), out)
                }
                else -> {
                    val err = """{"error":{"message":"Not found: $path","type":"invalid_request_error"}}"""
                    writeResponse(out, 404, "Not Found", "application/json", err.toByteArray())
                }
            }
        }
    }

    private fun handleChatCompletions(bodyStr: String, out: OutputStream) {
        val req = try {
            JSONObject(bodyStr)
        } catch (e: Exception) {
            val err = """{"error":{"message":"Invalid JSON: ${e.message}","type":"invalid_request_error"}}"""
            writeResponse(out, 400, "Bad Request", "application/json", err.toByteArray())
            return
        }

        val stream = req.optBoolean("stream", false)
        val temp = req.optDouble("temperature", 0.2).coerceIn(0.0, 2.0)
        val topP = req.optDouble("top_p", 0.95).coerceIn(0.05, 1.0)
        val maxTokensRaw = when {
            req.has("max_completion_tokens") && !req.isNull("max_completion_tokens") -> req.optInt("max_completion_tokens", 0)
            req.has("max_tokens") && !req.isNull("max_tokens") -> req.optInt("max_tokens", 0)
            else -> 0
        }
        val maxOutputTokens: Int? = if (maxTokensRaw > 0) maxTokensRaw.coerceAtMost(maxSeq) else null
        val reasoningEffort = req.optString("reasoning_effort", "none").lowercase()
        val enableThinking = reasoningEffort == "low" || reasoningEffort == "medium" || reasoningEffort == "high"
        val tools = req.optJSONArray("tools")
        val hasTools = tools != null && tools.length() > 0
        val messages = req.optJSONArray("messages") ?: JSONArray()

        // Build system instruction + transcript prompt
        val sysBuf = StringBuilder()
        val userBuf = StringBuilder()
        for (i in 0 until messages.length()) {
            val m = messages.optJSONObject(i) ?: continue
            val role = m.optString("role", "user")
            val text = extractMessageText(m.opt("content"))
            when (role) {
                "system", "developer" -> {
                    if (sysBuf.isNotEmpty()) sysBuf.append("\n\n")
                    sysBuf.append(text)
                }
                "assistant", "model" -> {
                    if (userBuf.isNotEmpty()) userBuf.append("\n\n")
                    userBuf.append("Assistant: ").append(text)
                    val tcs = m.optJSONArray("tool_calls")
                    if (tcs != null) {
                        for (j in 0 until tcs.length()) {
                            val fn = tcs.optJSONObject(j)?.optJSONObject("function") ?: continue
                            userBuf.append("\n<tool_call>\n{\"name\": ")
                                .append(JSONObject.quote(fn.optString("name")))
                                .append(", \"arguments\": ")
                                .append(fn.optString("arguments", "{}"))
                                .append("}\n</tool_call>")
                        }
                    }
                }
                "tool" -> {
                    if (userBuf.isNotEmpty()) userBuf.append("\n\n")
                    userBuf.append("<tool_response>\n").append(text).append("\n</tool_response>")
                }
                else -> {
                    if (userBuf.isNotEmpty()) userBuf.append("\n\n")
                    if (messages.length() > 2) userBuf.append("User: ")
                    userBuf.append(text)
                }
            }
        }
        if (hasTools) {
            if (sysBuf.isNotEmpty()) sysBuf.append("\n\n")
            sysBuf.append("# Tools\nYou may call functions using <tool_call></tool_call> XML tags.\n<tools>\n")
            for (i in 0 until tools!!.length()) {
                sysBuf.append(tools.get(i).toString()).append("\n")
            }
            sysBuf.append(
                "</tools>\nFor each function call, output a JSON object with \"name\" and \"arguments\" " +
                    "(where \"arguments\" MUST be a JSON object mapping parameter names to values, NEVER a JSON array) " +
                    "inside <tool_call></tool_call> tags. Example:\n" +
                    "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n</tool_call>"
            )
        }

        val eng = engine
        if (eng == null) {
            val err = """{"error":{"message":"Engine not initialized","type":"server_error"}}"""
            writeResponse(out, 503, "Service Unavailable", "application/json", err.toByteArray())
            return
        }

        val rid = reqSeq.incrementAndGet()
        val cmplId = "chatcmpl-wg-tpu-$rid"
        val created = System.currentTimeMillis() / 1000L
        activeRequests.incrementAndGet()
        try {
            val fullText = StringBuilder()
            var errCaught: Throwable? = null
            var promptTok = 0
            var genTok = 0
            var hitTokenLimit = false
            val estPromptTok = ((sysBuf.length + userBuf.length) / 4).coerceAtLeast(1)

            synchronized(inferLock) {
                val convCfg = ConversationConfig(
                    systemInstruction = if (sysBuf.isNotEmpty()) Contents.of(sysBuf.toString()) else null,
                    samplerConfig = SamplerConfig(topK = 40, topP = topP, temperature = temp),
                    thinkingConfig = ThinkingConfig(enableThinking = enableThinking)
                )
                eng.createConversation(convCfg).use { conv ->
                    val latch = CountDownLatch(1)
                    val tStartNs = System.nanoTime()
                    var tFirstNs = 0L
                    var chunkCount = 0
                    var cancelled = false
                    if (stream && !hasTools) {
                        writeSseHeaders(out)
                    }
                    conv.sendMessageStream(
                        Message.user(userBuf.toString()),
                        object : MessageCallback {
                            override fun onMessage(message: Message) {
                                if (cancelled) return
                                val chunk = messageToText(message)
                                if (chunk.isNotEmpty()) {
                                    val nowNs = System.nanoTime()
                                    if (tFirstNs == 0L) {
                                        tFirstNs = nowNs
                                        val ttftSec = ((tFirstNs - tStartNs) / 1e9).coerceAtLeast(1e-3)
                                        lastPrefillTps.set(estPromptTok / ttftSec)
                                    }
                                    chunkCount++
                                    if (chunkCount > 1) {
                                        val decSec = ((nowNs - tFirstNs) / 1e9).coerceAtLeast(1e-3)
                                        lastDecodeTps.set(chunkCount / decSec)
                                    }
                                    fullText.append(chunk)
                                    if (stream && !hasTools) {
                                        try {
                                            writeSseDelta(out, cmplId, created, chunk, null, null)
                                        } catch (_: Throwable) {
                                            cancelled = true
                                            try { conv.cancelProcess() } catch (_: Throwable) {}
                                        }
                                    }
                                    if (maxOutputTokens != null && chunkCount >= maxOutputTokens) {
                                        hitTokenLimit = true
                                        cancelled = true
                                        try { conv.cancelProcess() } catch (_: Throwable) {}
                                    }
                                }
                            }

                            override fun onDone() {
                                latch.countDown()
                            }

                            override fun onError(throwable: Throwable) {
                                if (!cancelled) errCaught = throwable
                                latch.countDown()
                            }
                        },
                        maxOutputToken = maxOutputTokens,
                        thinkingConfig = ThinkingConfig(enableThinking = enableThinking)
                    )
                    latch.await()

                    val tEndNs = System.nanoTime()
                    try {
                        val bm = conv.getBenchmarkInfo()
                        if (bm.lastPrefillTokensPerSecond > 0.0) lastPrefillTps.set(bm.lastPrefillTokensPerSecond)
                        if (bm.lastDecodeTokensPerSecond > 0.0) lastDecodeTps.set(bm.lastDecodeTokensPerSecond)
                        promptTok = bm.lastPrefillTokenCount
                        genTok = bm.lastDecodeTokenCount
                    } catch (_: Throwable) {
                    }
                    if (promptTok <= 0) promptTok = estPromptTok
                    if (genTok <= 0) genTok = chunkCount
                    if (tFirstNs > 0L && chunkCount > 0) {
                        val decSec = ((tEndNs - tFirstNs) / 1e9).coerceAtLeast(1e-3)
                        if (lastDecodeTps.get() <= 0.0) lastDecodeTps.set(chunkCount / decSec)
                    }
                }
            }

            val err = errCaught
            if (err != null) {
                val msg = err.message ?: "LiteRT-LM inference error"
                val isCtxErr = msg.contains("too long", ignoreCase = true) ||
                    msg.contains("maximum number of tokens", ignoreCase = true)
                val errObj = JSONObject().put(
                    "error",
                    JSONObject().apply {
                        put("message", msg)
                        put("type", if (isCtxErr) "invalid_request_error" else "server_error")
                        if (isCtxErr) {
                            put("param", "messages")
                            put("code", "context_length_exceeded")
                        }
                    }
                )
                if (!stream || hasTools) {
                    val code = if (isCtxErr) 400 else 500
                    val reason = if (isCtxErr) "Bad Request" else "Internal Server Error"
                    writeResponse(out, code, reason, "application/json", errObj.toString().toByteArray())
                } else {
                    try {
                        out.write("data: ${errObj}\n\n".toByteArray())
                        out.write("data: [DONE]\n\n".toByteArray())
                        out.flush()
                    } catch (_: Throwable) {
                    }
                }
                return
            }

            if (maxOutputTokens != null && genTok >= maxOutputTokens) {
                hitTokenLimit = true
            }
            totalRequests.incrementAndGet()
            val rawOut = fullText.toString()
            val (cleanContent, parsedCalls) = if (hasTools) extractToolCalls(rawOut, rid, tools) else (rawOut to JSONArray())
            val finishReason = when {
                parsedCalls.length() > 0 -> "tool_calls"
                hitTokenLimit -> "length"
                else -> "stop"
            }

            if (stream) {
                if (hasTools) {
                    writeSseHeaders(out)
                    if (cleanContent.isNotEmpty()) {
                        writeSseDelta(out, cmplId, created, cleanContent, null, null)
                    }
                    if (parsedCalls.length() > 0) {
                        writeSseDelta(out, cmplId, created, null, parsedCalls, null)
                    }
                }
                writeSseDelta(out, cmplId, created, null, null, finishReason)
                out.write("data: [DONE]\n\n".toByteArray())
                out.flush()
            } else {
                val msgObj = JSONObject().apply {
                    put("role", "assistant")
                    put("content", cleanContent)
                    if (parsedCalls.length() > 0) put("tool_calls", parsedCalls)
                }
                val resp = JSONObject().apply {
                    put("id", cmplId)
                    put("object", "chat.completion")
                    put("created", created)
                    put("model", modelName.get())
                    put("choices", JSONArray().put(JSONObject().apply {
                        put("index", 0)
                        put("message", msgObj)
                        put("finish_reason", finishReason)
                    }))
                    put("usage", JSONObject().apply {
                        put("prompt_tokens", promptTok)
                        put("completion_tokens", genTok)
                        put("total_tokens", promptTok + genTok)
                    })
                }
                writeResponse(out, 200, "OK", "application/json", resp.toString().toByteArray())
            }
        } finally {
            activeRequests.decrementAndGet()
        }
    }

    private fun firstToolParamName(toolName: String, tools: JSONArray?): String {
        if (tools != null) {
            for (i in 0 until tools.length()) {
                val t = tools.optJSONObject(i) ?: continue
                val fn = t.optJSONObject("function") ?: t
                if (fn.optString("name") != toolName) continue
                val params = fn.optJSONObject("parameters") ?: continue
                val reqArr = params.optJSONArray("required")
                if (reqArr != null && reqArr.length() > 0) {
                    val k = reqArr.optString(0, "")
                    if (k.isNotEmpty()) return k
                }
                val props = params.optJSONObject("properties")
                if (props != null) {
                    val it = props.keys()
                    if (it.hasNext()) return it.next()
                }
            }
        }
        return when (toolName) {
            "bash", "shell", "exec" -> "command"
            "read", "write", "edit" -> "path"
            else -> "input"
        }
    }

    private fun extractToolCalls(text: String, rid: Long, tools: JSONArray?): Pair<String, JSONArray> {
        val calls = JSONArray()
        val regex = Regex("""(?:<tool_call>\s*([\s\S]*?)\s*</tool_call>|```tool_call\s*([\s\S]*?)\s*```)""")
        var idx = 0
        val clean = regex.replace(text) { m ->
            val rawJson = (m.groupValues[1].ifEmpty { m.groupValues[2] }).trim()
            try {
                val obj = JSONObject(rawJson)
                val name = obj.optString("name", "")
                if (name.isNotEmpty()) {
                    val argsAny = obj.opt("arguments") ?: obj.opt("parameters") ?: JSONObject()
                    val argsObj = when (argsAny) {
                        is JSONObject -> argsAny
                        is JSONArray -> {
                            // Normalize positional array e.g. ["ls -R"] -> {"command": "ls -R"}
                            val mapped = JSONObject()
                            if (argsAny.length() > 0) {
                                mapped.put(firstToolParamName(name, tools), argsAny.get(0))
                            }
                            mapped
                        }
                        is String -> {
                            val trimmed = argsAny.trim()
                            if (trimmed.startsWith("{")) {
                                try { JSONObject(trimmed) } catch (_: Exception) {
                                    JSONObject().put(firstToolParamName(name, tools), argsAny)
                                }
                            } else {
                                JSONObject().put(firstToolParamName(name, tools), argsAny)
                            }
                        }
                        else -> JSONObject()
                    }
                    calls.put(JSONObject().apply {
                        put("index", idx)
                        put("id", "call_tpu_${rid}_${idx}")
                        put("type", "function")
                        put("function", JSONObject().apply {
                            put("name", name)
                            put("arguments", argsObj.toString())
                        })
                    })
                    idx++
                }
            } catch (_: Exception) {
            }
            ""
        }.trim()
        return clean to calls
    }

    private fun messageToText(msg: Message): String {
        val sb = StringBuilder()
        for (c in msg.contents.contents) {
            if (c is Content.Text) sb.append(c.text)
        }
        return sb.toString()
    }

    private fun extractMessageText(content: Any?): String {
        return when (content) {
            is String -> content
            is JSONArray -> {
                val sb = StringBuilder()
                for (i in 0 until content.length()) {
                    val part = content.optJSONObject(i)
                    if (part != null && part.optString("type") == "text") {
                        sb.append(part.optString("text", ""))
                    }
                }
                sb.toString()
            }
            else -> ""
        }
    }

    private fun writeSseHeaders(out: OutputStream) {
        val hdr = "HTTP/1.1 200 OK\r\n" +
            "Content-Type: text/event-stream\r\n" +
            "Cache-Control: no-cache\r\n" +
            "Connection: close\r\n\r\n"
        out.write(hdr.toByteArray())
        out.flush()
    }

    private fun writeSseDelta(
        out: OutputStream,
        id: String,
        created: Long,
        content: String?,
        toolCalls: JSONArray?,
        finishReason: String?
    ) {
        val delta = JSONObject()
        if (content != null) delta.put("content", content)
        if (toolCalls != null) delta.put("tool_calls", toolCalls)
        val choice = JSONObject().apply {
            put("index", 0)
            put("delta", delta)
            put("finish_reason", finishReason ?: JSONObject.NULL)
        }
        val frame = JSONObject().apply {
            put("id", id)
            put("object", "chat.completion.chunk")
            put("created", created)
            put("model", modelName.get())
            put("choices", JSONArray().put(choice))
        }
        out.write("data: $frame\n\n".toByteArray())
        out.flush()
    }

    private fun writeResponse(out: OutputStream, code: Int, reason: String, contentType: String, body: ByteArray) {
        val hdr = "HTTP/1.1 $code $reason\r\n" +
            "Content-Type: $contentType\r\n" +
            "Content-Length: ${body.size}\r\n" +
            "Connection: close\r\n\r\n"
        out.write(hdr.toByteArray())
        if (body.isNotEmpty()) out.write(body)
        out.flush()
    }

    private fun readLineCrlf(inp: BufferedInputStream, maxBytes: Int = MAX_HEADER_BYTES): String? {
        val baos = ByteArrayOutputStream()
        var prev = -1
        while (true) {
            val b = inp.read()
            if (b == -1) return if (baos.size() == 0) null else baos.toString("UTF-8")
            if (b == '\n'.code) {
                val bytes = baos.toByteArray()
                val len = if (prev == '\r'.code && bytes.isNotEmpty()) bytes.size - 1 else bytes.size
                return String(bytes, 0, len, Charsets.UTF_8)
            }
            if (baos.size() >= maxBytes) {
                throw IllegalArgumentException("HTTP header line exceeds $maxBytes bytes")
            }
            baos.write(b)
            prev = b
        }
    }

    private fun readExact(inp: BufferedInputStream, len: Int): ByteArray {
        val buf = ByteArray(len)
        var off = 0
        while (off < len) {
            val n = inp.read(buf, off, len - off)
            if (n <= 0) break
            off += n
        }
        return buf
    }
}

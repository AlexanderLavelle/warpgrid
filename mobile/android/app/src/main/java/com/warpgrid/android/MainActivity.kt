package com.warpgrid.android

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private val handler = Handler(Looper.getMainLooper())
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private lateinit var modelPathInput: EditText

    private val pickModelLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) importModelFromUri(uri)
    }
    private lateinit var portInput: EditText
    private lateinit var maxSeqInput: EditText
    private lateinit var vulkanCheck: CheckBox
    private lateinit var lanUrlText: TextView
    private lateinit var apiKeyText: TextView
    private lateinit var metricsText: TextView

    private val pollRunnable = object : Runnable {
        override fun run() {
            refreshStatus()
            handler.postDelayed(this, 1000L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        val title = TextView(this).apply {
            text = "WarpGrid Mobile LAN Server"
            textSize = 20f
        }
        val defaultModelDir = getExternalFilesDir("models") ?: filesDir
        defaultModelDir.mkdirs()
        modelPathInput = EditText(this).apply {
            hint = "GGUF model path"
            setText(File(defaultModelDir, "gemma-3-4b-it-q4_k_m.gguf").absolutePath)
        }
        val importBtn = Button(this).apply {
            text = "Import GGUF Model..."
            setOnClickListener { pickModelLauncher.launch(arrayOf("*/*")) }
        }
        portInput = EditText(this).apply {
            hint = "Port"
            setText("8000")
        }
        maxSeqInput = EditText(this).apply {
            hint = "Max context (tokens)"
            setText("4096")
        }
        vulkanCheck = CheckBox(this).apply {
            text = "Use Vulkan GPU offload"
            isChecked = true
        }

        val startBtn = Button(this).apply {
            text = "Start LAN Server (0.0.0.0)"
            setOnClickListener { startLanServer() }
        }
        val stopBtn = Button(this).apply {
            text = "Stop LAN Server"
            setOnClickListener { stopLanServer() }
        }
        val copyKeyBtn = Button(this).apply {
            text = "Copy API Key"
            setOnClickListener { copyApiKey() }
        }

        lanUrlText = TextView(this).apply { text = "LAN URL: (stopped)" }
        apiKeyText = TextView(this).apply { text = "API Key: (generated on start)" }
        metricsText = TextView(this).apply { text = "Metrics: idle" }

        root.addView(title)
        root.addView(modelPathInput)
        root.addView(importBtn)
        root.addView(portInput)
        root.addView(maxSeqInput)
        root.addView(vulkanCheck)
        root.addView(startBtn)
        root.addView(stopBtn)
        root.addView(copyKeyBtn)
        root.addView(lanUrlText)
        root.addView(apiKeyText)
        root.addView(metricsText)

        val scroll = ScrollView(this).apply { addView(root) }
        setContentView(scroll)
    }

    override fun onResume() {
        super.onResume()
        handler.post(pollRunnable)
    }

    override fun onPause() {
        handler.removeCallbacks(pollRunnable)
        super.onPause()
    }

    private fun startLanServer() {
        val port = portInput.text.toString().toIntOrNull() ?: 8000
        val maxSeq = maxSeqInput.text.toString().toIntOrNull() ?: 4096
        val key = WarpGridLanService.activeApiKey.get().ifEmpty {
            WarpGridLanService.generateBearerToken()
        }
        WarpGridLanService.activeApiKey.set(key)
        val intent = Intent(this, WarpGridLanService::class.java).apply {
            action = WarpGridLanService.ACTION_START
            putExtra(WarpGridLanService.EXTRA_MODEL_PATH, modelPathInput.text.toString().trim())
            putExtra(WarpGridLanService.EXTRA_PORT, port)
            putExtra(WarpGridLanService.EXTRA_MAX_SEQ, maxSeq)
            putExtra(WarpGridLanService.EXTRA_USE_VULKAN, vulkanCheck.isChecked)
            putExtra(WarpGridLanService.EXTRA_KV_Q8, 1)
            putExtra(WarpGridLanService.EXTRA_API_KEY, key)
            putExtra(WarpGridLanService.EXTRA_MAX_SLOTS, 1)
        }
        ContextCompat.startForegroundService(this, intent)
        refreshStatus()
    }

    private fun stopLanServer() {
        val intent = Intent(this, WarpGridLanService::class.java).apply {
            action = WarpGridLanService.ACTION_STOP
        }
        startService(intent)
        refreshStatus()
    }

    override fun onDestroy() {
        ioExecutor.shutdownNow()
        super.onDestroy()
    }

    private fun importModelFromUri(uri: Uri) {
        Toast.makeText(this, "Importing GGUF into app storage...", Toast.LENGTH_SHORT).show()
        ioExecutor.execute {
            try {
                var displayName = "imported.gguf"
                contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) {
                        val raw = c.getString(0)
                        if (!raw.isNullOrBlank()) {
                            val base = File(raw).name.replace("..", "_").trim()
                            if (base.isNotEmpty() && base != "." && base != "..") {
                                displayName = base
                            }
                        }
                    }
                }
                val dir = getExternalFilesDir("models") ?: filesDir
                dir.mkdirs()
                val dst = File(dir, displayName)
                val tmp = File.createTempFile("import_", ".tmp", dir)
                try {
                    contentResolver.openInputStream(uri)?.use { input ->
                        tmp.outputStream().use { output -> input.copyTo(output) }
                    } ?: throw IllegalStateException("Cannot open selected document")
                    if (!tmp.renameTo(dst)) {
                        throw IllegalStateException("Failed to install imported model")
                    }
                } catch (e: Exception) {
                    tmp.delete()
                    throw e
                }
                runOnUiThread {
                    modelPathInput.setText(dst.absolutePath)
                    Toast.makeText(this, "Imported ${dst.name}", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Import failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun copyApiKey() {
        val key = WarpGridLanService.activeApiKey.get()
        if (key.isEmpty()) return
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        cm.setPrimaryClip(ClipData.newPlainText("WarpGrid API Key", key))
        Toast.makeText(this, "API key copied", Toast.LENGTH_SHORT).show()
    }

    private fun refreshStatus() {
        val url = WarpGridLanService.activeLanUrl.get()
        val key = WarpGridLanService.activeApiKey.get()
        val msg = WarpGridLanService.lastStatusMessage.get()
        lanUrlText.text = if (url.isNotEmpty()) "LAN URL: $url" else "LAN URL: ($msg)"
        apiKeyText.text = if (key.isNotEmpty()) "API Key: $key" else "API Key: (generated on start)"

        try {
            val metrics = JSONObject(WarpGridNative.nativeMetricsJson())
            val srv = JSONObject(WarpGridNative.nativeServerStatusJson())
            val running = srv.optBoolean("running", false)
            val activeReqs = srv.optInt("active_requests", 0)
            val totalReqs = srv.optLong("total_requests", 0)
            val decodeTps = if (running) srv.optDouble("last_decode_tps", 0.0) else metrics.optDouble("last_decode_tps", 0.0)
            val prefillTps = if (running) srv.optDouble("last_prefill_tps", 0.0) else metrics.optDouble("last_prefill_tps", 0.0)
            val rssMb = metrics.optDouble("process_rss_mb", 0.0)
            val availMb = metrics.optDouble("ram_available_mb", 0.0)
            val kvMb = metrics.optDouble("kv_allocated_mb", 0.0)
            val backend = metrics.optString("backend", "none")
            metricsText.text = String.format(
                "Server: %s | Active: %d | Total: %d\nBackend: %s | Decode: %.1f tok/s | Prefill: %.1f tok/s\nRSS: %.0f MB | KV: %.0f MB | Avail RAM: %.0f MB",
                if (running) "RUNNING" else "STOPPED",
                activeReqs,
                totalReqs,
                backend,
                decodeTps,
                prefillTps,
                rssMb,
                kvMb,
                availMb
            )
        } catch (_: Exception) {
        }
    }
}

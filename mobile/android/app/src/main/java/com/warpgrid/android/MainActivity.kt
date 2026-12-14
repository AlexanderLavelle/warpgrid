package com.warpgrid.android

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.text.InputType
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private enum class BackendMode { AUTO, CPU, VULKAN }

    // WarpGrid dark mission-control palette
    private val cBg = Color.parseColor("#0B0F17")
    private val cCard = Color.parseColor("#131B29")
    private val cCardBorder = Color.parseColor("#223047")
    private val cInput = Color.parseColor("#0D1420")
    private val cInputBorder = Color.parseColor("#2A3B56")
    private val cCyan = Color.parseColor("#38BDF8")
    private val cEmerald = Color.parseColor("#10B981")
    private val cAmber = Color.parseColor("#F59E0B")
    private val cRed = Color.parseColor("#EF4444")
    private val cTextPrimary = Color.parseColor("#F8FAFC")
    private val cTextSecondary = Color.parseColor("#94A3B8")
    private val cTextMuted = Color.parseColor("#64748B")

    private lateinit var statusBadge: TextView
    private lateinit var hwChipText: TextView
    private lateinit var kpiDecodeVal: TextView
    private lateinit var kpiPrefillVal: TextView
    private lateinit var kpiReqsVal: TextView
    private lateinit var memBar: ProgressBar
    private lateinit var memDetailText: TextView
    private lateinit var backendPillText: TextView
    private lateinit var tpuPillText: TextView

    private lateinit var lanUrlText: TextView
    private lateinit var apiKeyText: TextView
    private lateinit var toggleKeyBtn: TextView

    private lateinit var modelPathInput: EditText
    private lateinit var portInput: EditText
    private lateinit var maxSeqInput: EditText
    private lateinit var primaryCtaBtn: Button
    private lateinit var backendBtnAuto: TextView
    private lateinit var backendBtnCpu: TextView
    private lateinit var backendBtnVulkan: TextView

    private var backendMode = BackendMode.AUTO
    private var serverRunning = false
    private var revealApiKey = true
    private var tpuDetected = false
    private var tpuSummary = "Probing..."
    private var isPowerVrGpu = false

    private val handler = Handler(Looper.getMainLooper())
    private val ioExecutor = Executors.newSingleThreadExecutor()

    private val pickModelLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri != null) {
                importModelFromUri(uri)
            }
        }

    private val pollRunnable = object : Runnable {
        override fun run() {
            refreshStatus()
            handler.postDelayed(this, if (serverRunning) 350L else 1000L)
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun roundedBg(fill: Int, radiusDp: Int, strokeColor: Int = 0, strokeDp: Int = 0): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(radiusDp).toFloat()
            setColor(fill)
            if (strokeDp > 0 && strokeColor != 0) {
                setStroke(dp(strokeDp), strokeColor)
            }
        }
    }

    private fun makeCard(): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(cCard, 16, cCardBorder, 1)
            setPadding(dp(16), dp(14), dp(16), dp(14))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(12) }
        }
    }

    private fun makeSectionLabel(text: String): TextView {
        return TextView(this).apply {
            this.text = text.uppercase()
            textSize = 11f
            setTextColor(cTextMuted)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            letterSpacing = 0.08f
            setPadding(0, 0, 0, dp(8))
        }
    }

    private fun makeInput(hintText: String, initial: String, type: Int): EditText {
        return EditText(this).apply {
            hint = hintText
            setHintTextColor(cTextMuted)
            setTextColor(cTextPrimary)
            textSize = 14f
            inputType = type
            isSingleLine = true
            background = roundedBg(cInput, 10, cInputBorder, 1)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            setText(initial)
        }
    }

    private fun makePillButton(label: String, onClick: () -> Unit): TextView {
        return TextView(this).apply {
            text = label
            textSize = 12f
            setTextColor(cCyan)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            gravity = Gravity.CENTER
            background = roundedBg(Color.parseColor("#162338"), 8, Color.parseColor("#2A446B"), 1)
            setPadding(dp(12), dp(7), dp(12), dp(7))
            setOnClickListener { onClick() }
        }
    }

    private fun detectPowerVr(): Boolean {
        return try {
            val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else ""
            val vkProp = try {
                val cls = Class.forName("android.os.SystemProperties")
                cls.getMethod("get", String::class.java, String::class.java)
                    .invoke(null, "ro.hardware.vulkan", "") as? String ?: ""
            } catch (_: Exception) {
                ""
            }
            vkProp.contains("powervr", ignoreCase = true) ||
                vkProp.contains("img", ignoreCase = true) ||
                soc.contains("Tensor G5", ignoreCase = true) ||
                soc.contains("Tensor G6", ignoreCase = true)
        } catch (_: Exception) {
            false
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        supportActionBar?.hide()
        window.statusBarColor = cBg
        window.navigationBarColor = cBg
        window.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS)

        isPowerVrGpu = detectPowerVr()
        WarpGridNative.nativeInit()
        probeHardwareNpu()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(cBg)
            setPadding(dp(16), dp(20), dp(16), dp(28))
        }

        // 1. Header row
        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(6) }
        }
        val titleCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val title = TextView(this).apply {
            text = "WarpGrid"
            textSize = 26f
            setTextColor(cTextPrimary)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        }
        val subtitle = TextView(this).apply {
            text = "Mobile LAN OpenAI Runtime"
            textSize = 13f
            setTextColor(cTextSecondary)
        }
        titleCol.addView(title)
        titleCol.addView(subtitle)

        statusBadge = TextView(this).apply {
            text = "● IDLE"
            textSize = 12f
            setTextColor(cTextSecondary)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            background = roundedBg(Color.parseColor("#1E293B"), 20, cCardBorder, 1)
            setPadding(dp(12), dp(6), dp(12), dp(6))
        }
        headerRow.addView(titleCol)
        headerRow.addView(statusBadge)
        root.addView(headerRow)

        val socLabel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && Build.SOC_MODEL.isNotBlank()) {
            "${Build.MODEL} • ${Build.SOC_MODEL}"
        } else {
            Build.MODEL
        }
        hwChipText = TextView(this).apply {
            text = "$socLabel • Android ${Build.VERSION.RELEASE}"
            textSize = 12f
            setTextColor(cCyan)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(14) }
        }
        root.addView(hwChipText)

        // 2. Hero KPI Strip (3 cards)
        val kpiRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(12) }
        }
        fun makeKpiTile(label: String, unit: String, accentColor: Int, marginEndDp: Int): Pair<LinearLayout, TextView> {
            val tile = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = roundedBg(cCard, 14, cCardBorder, 1)
                setPadding(dp(12), dp(12), dp(12), dp(12))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dp(marginEndDp)
                }
            }
            val lbl = TextView(this).apply {
                text = label
                textSize = 10f
                setTextColor(cTextMuted)
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                letterSpacing = 0.06f
            }
            val valTv = TextView(this).apply {
                text = "0.0"
                textSize = 20f
                setTextColor(accentColor)
                typeface = Typeface.MONOSPACE
                setPadding(0, dp(4), 0, dp(1))
            }
            val unitTv = TextView(this).apply {
                text = unit
                textSize = 11f
                setTextColor(cTextSecondary)
            }
            tile.addView(lbl)
            tile.addView(valTv)
            tile.addView(unitTv)
            return tile to valTv
        }
        val (tileDec, tvDec) = makeKpiTile("DECODE", "tok/s", cEmerald, 8)
        val (tilePre, tvPre) = makeKpiTile("PREFILL", "tok/s", cCyan, 8)
        val (tileReq, tvReq) = makeKpiTile("REQUESTS", "active / total", cTextPrimary, 0)
        kpiDecodeVal = tvDec
        kpiPrefillVal = tvPre
        kpiReqsVal = tvReq
        kpiReqsVal.text = "0 / 0"
        kpiRow.addView(tileDec)
        kpiRow.addView(tilePre)
        kpiRow.addView(tileReq)
        root.addView(kpiRow)

        // 3. Memory & Runtime Card
        val memCard = makeCard()
        memCard.addView(makeSectionLabel("Runtime & Memory"))
        memBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(8)
            ).apply { bottomMargin = dp(8) }
        }
        memDetailText = TextView(this).apply {
            text = "RSS: 0 MB • KV: 0 MB • Avail RAM: -- MB"
            textSize = 12f
            setTextColor(cTextSecondary)
            typeface = Typeface.MONOSPACE
            setPadding(0, 0, 0, dp(10))
        }
        val pillRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        backendPillText = TextView(this).apply {
            text = "Backend: idle"
            textSize = 11f
            setTextColor(cTextPrimary)
            background = roundedBg(Color.parseColor("#1B2638"), 8, cCardBorder, 1)
            setPadding(dp(10), dp(5), dp(10), dp(5))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { marginEnd = dp(8) }
        }
        tpuPillText = TextView(this).apply {
            text = tpuSummary
            textSize = 11f
            setTextColor(if (tpuDetected) cEmerald else cTextSecondary)
            background = roundedBg(
                if (tpuDetected) Color.parseColor("#0D2B24") else Color.parseColor("#1B2638"),
                8,
                if (tpuDetected) cEmerald else cCardBorder,
                1
            )
            setPadding(dp(10), dp(5), dp(10), dp(5))
        }
        pillRow.addView(backendPillText)
        pillRow.addView(tpuPillText)
        memCard.addView(memBar)
        memCard.addView(memDetailText)
        memCard.addView(pillRow)
        root.addView(memCard)

        // 4. LAN Endpoint Card
        val lanCard = makeCard()
        lanCard.addView(makeSectionLabel("OpenAI LAN Endpoint (0.0.0.0)"))

        val urlRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        lanUrlText = TextView(this).apply {
            text = "LAN URL: (Idle)"
            textSize = 13f
            setTextColor(cTextPrimary)
            typeface = Typeface.MONOSPACE
            ellipsize = TextUtils.TruncateAt.MIDDLE
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
        }
        val copyUrlBtn = makePillButton("Copy URL") { copyToClipboard("WarpGrid LAN URL", WarpGridLanService.activeLanUrl.get()) }
        urlRow.addView(lanUrlText)
        urlRow.addView(copyUrlBtn)
        lanCard.addView(urlRow)

        val keyRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        apiKeyText = TextView(this).apply {
            text = "API Key: (generated on start)"
            textSize = 12f
            setTextColor(cTextSecondary)
            typeface = Typeface.MONOSPACE
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
        }
        toggleKeyBtn = makePillButton("Hide") {
            revealApiKey = !revealApiKey
            toggleKeyBtn.text = if (revealApiKey) "Hide" else "Show"
            refreshStatus()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { marginEnd = dp(6) }
        }
        val copyKeyBtn = makePillButton("Copy Key") { copyApiKey() }
        keyRow.addView(apiKeyText)
        keyRow.addView(toggleKeyBtn)
        keyRow.addView(copyKeyBtn)
        lanCard.addView(keyRow)
        root.addView(lanCard)

        // 5. Model & Server Controls Card
        val cfgCard = makeCard()
        cfgCard.addView(makeSectionLabel("Model & Acceleration"))

        val defaultModelDir = getExternalFilesDir("models") ?: filesDir
        defaultModelDir.mkdirs()
        modelPathInput = makeInput(
            "GGUF model path",
            File(defaultModelDir, "gemma-3-4b-it-q4_k_m.gguf").absolutePath,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        ).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        cfgCard.addView(modelPathInput)

        val importBtn = makePillButton("Import GGUF Model from Files...") {
            pickModelLauncher.launch(arrayOf("*/*"))
        }.apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(12) }
        }
        cfgCard.addView(importBtn)

        // Backend segmented picker: Auto (Fastest) | CPU (i8mm) | Vulkan GPU
        val segLabel = TextView(this).apply {
            text = if (isPowerVrGpu) "Backend (Auto uses CPU i8mm on Tensor/PowerVR)" else "Backend"
            textSize = 11f
            setTextColor(cTextSecondary)
            setPadding(0, 0, 0, dp(6))
        }
        cfgCard.addView(segLabel)

        val segRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(12) }
        }
        fun makeSegChip(label: String, mode: BackendMode, marginEndDp: Int): TextView {
            return TextView(this).apply {
                text = label
                textSize = 12f
                gravity = Gravity.CENTER
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                setPadding(dp(8), dp(9), dp(8), dp(9))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dp(marginEndDp)
                }
                setOnClickListener {
                    backendMode = mode
                    updateBackendChips()
                }
            }
        }
        backendBtnAuto = makeSegChip("Auto", BackendMode.AUTO, 6)
        backendBtnCpu = makeSegChip("CPU (i8mm)", BackendMode.CPU, 6)
        backendBtnVulkan = makeSegChip("Vulkan GPU", BackendMode.VULKAN, 0)
        segRow.addView(backendBtnAuto)
        segRow.addView(backendBtnCpu)
        segRow.addView(backendBtnVulkan)
        cfgCard.addView(segRow)
        updateBackendChips()

        // Port & Max Context side-by-side
        val numRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        val portCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
        }
        portCol.addView(TextView(this).apply {
            text = "Port"
            textSize = 11f
            setTextColor(cTextSecondary)
            setPadding(0, 0, 0, dp(4))
        })
        portInput = makeInput("8000", "8000", InputType.TYPE_CLASS_NUMBER)
        portCol.addView(portInput)

        val ctxCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        ctxCol.addView(TextView(this).apply {
            text = "Max Context"
            textSize = 11f
            setTextColor(cTextSecondary)
            setPadding(0, 0, 0, dp(4))
        })
        maxSeqInput = makeInput("4096", "4096", InputType.TYPE_CLASS_NUMBER)
        ctxCol.addView(maxSeqInput)
        numRow.addView(portCol)
        numRow.addView(ctxCol)
        cfgCard.addView(numRow)

        // Quick context chips
        val ctxChipRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(14) }
        }
        for ((idx, preset) in listOf("4096" to "4K", "8192" to "8K", "16384" to "16K", "32768" to "32K").withIndex()) {
            val chip = makePillButton(preset.second) { maxSeqInput.setText(preset.first) }.apply {
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = if (idx < 3) dp(6) else 0
                }
            }
            ctxChipRow.addView(chip)
        }
        cfgCard.addView(ctxChipRow)

        // Primary Start / Stop CTA button
        primaryCtaBtn = Button(this).apply {
            text = "Start LAN Server (0.0.0.0)"
            textSize = 15f
            isAllCaps = false
            setTextColor(Color.parseColor("#04110B"))
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            background = roundedBg(cEmerald, 12)
            setPadding(dp(16), dp(14), dp(16), dp(14))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            )
            setOnClickListener {
                if (serverRunning) stopLanServer() else startLanServer()
            }
        }
        cfgCard.addView(primaryCtaBtn)
        root.addView(cfgCard)

        val scroll = ScrollView(this).apply {
            setBackgroundColor(cBg)
            addView(root)
        }
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(dp(16) + bars.left, dp(16) + bars.top, dp(16) + bars.right, dp(24) + bars.bottom)
            insets
        }
        setContentView(scroll)

        maybeRequestNotificationPermission()
        refreshStatus()
    }

    private fun updateBackendChips() {
        fun style(tv: TextView, selected: Boolean) {
            tv.setTextColor(if (selected) Color.parseColor("#04131E") else cTextSecondary)
            tv.background = roundedBg(
                if (selected) cCyan else cInput,
                10,
                if (selected) cCyan else cInputBorder,
                1
            )
        }
        style(backendBtnAuto, backendMode == BackendMode.AUTO)
        style(backendBtnCpu, backendMode == BackendMode.CPU)
        style(backendBtnVulkan, backendMode == BackendMode.VULKAN)
    }

    private fun probeHardwareNpu() {
        try {
            val raw = WarpGridNative.nativeProbeLiteRtNpu("libLiteRtRuntimeCApi.so", "/vendor/lib64")
            val obj = JSONObject(raw)
            val avail = obj.optBoolean("available", false)
            val hw = obj.optBoolean("tpu_hardware_detected", false)
            val vendor = obj.optString("vendor", "none")
            tpuDetected = avail || hw
            tpuSummary = when {
                avail -> "TPU: LiteRT Active ($vendor)"
                hw -> "TPU: Tensor EdgeTPU Detected"
                vendor != "none" -> "NPU: $vendor"
                else -> "NPU: CPU/GPU Mode"
            }
        } catch (_: Exception) {
            tpuDetected = false
            tpuSummary = "NPU: CPU/GPU Mode"
        }
    }

    override fun onResume() {
        super.onResume()
        handler.post(pollRunnable)
    }

    override fun onPause() {
        super.onPause()
        handler.removeCallbacks(pollRunnable)
    }

    override fun onDestroy() {
        super.onDestroy()
        ioExecutor.shutdownNow()
    }

    private fun maybeRequestNotificationPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED
            ) {
                ActivityCompat.requestPermissions(
                    this,
                    arrayOf(Manifest.permission.POST_NOTIFICATIONS),
                    1001
                )
            }
        }
    }

    private fun importModelFromUri(uri: Uri) {
        Toast.makeText(this, "Importing GGUF model...", Toast.LENGTH_SHORT).show()
        ioExecutor.execute {
            try {
                val targetDir = getExternalFilesDir("models") ?: filesDir
                targetDir.mkdirs()
                val rawName = queryDisplayName(uri) ?: "imported.gguf"
                val safeName = File(rawName).name
                    .replace(Regex("[\\\\/:*?\"<>|\\s]+"), "_")
                    .trimStart('.')
                    .ifBlank { "imported.gguf" }
                val dst = File(targetDir, safeName)
                val tmp = File(targetDir, ".${UUID.randomUUID()}.tmp")
                try {
                    contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(tmp).use { out ->
                            val buf = ByteArray(1024 * 1024)
                            while (true) {
                                val n = input.read(buf)
                                if (n <= 0) break
                                out.write(buf, 0, n)
                            }
                            out.fd.sync()
                        }
                    } ?: throw IllegalStateException("Cannot open selected document")
                    if (dst.exists() && !dst.delete()) {
                        throw IllegalStateException("Cannot replace existing model file")
                    }
                    if (!tmp.renameTo(dst)) {
                        throw IllegalStateException("Atomic rename failed")
                    }
                } finally {
                    if (tmp.exists()) tmp.delete()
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

    private fun queryDisplayName(uri: Uri): String? {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) return c.getString(idx)
            }
        }
        return uri.lastPathSegment
    }

    private fun shouldUseVulkan(): Boolean {
        return when (backendMode) {
            BackendMode.CPU -> false
            BackendMode.VULKAN -> true
            BackendMode.AUTO -> !isPowerVrGpu
        }
    }

    private fun startLanServer() {
        val modelPath = modelPathInput.text.toString().trim()
        val port = portInput.text.toString().toIntOrNull() ?: 8000
        val maxSeq = maxSeqInput.text.toString().toIntOrNull() ?: 4096
        val useVulkan = shouldUseVulkan()

        val intent = Intent(this, WarpGridLanService::class.java).apply {
            action = WarpGridLanService.ACTION_START
            putExtra(WarpGridLanService.EXTRA_MODEL_PATH, modelPath)
            putExtra(WarpGridLanService.EXTRA_PORT, port)
            putExtra(WarpGridLanService.EXTRA_MAX_SEQ, maxSeq)
            putExtra(WarpGridLanService.EXTRA_USE_VULKAN, useVulkan)
            putExtra(WarpGridLanService.EXTRA_KV_Q8, true)
            putExtra(WarpGridLanService.EXTRA_MAX_SLOTS, 1)
        }
        ContextCompat.startForegroundService(this, intent)
        statusBadge.text = "● LOADING"
        statusBadge.setTextColor(cAmber)
        Toast.makeText(
            this,
            "Starting LAN server (${if (useVulkan) "Vulkan GPU" else "CPU i8mm"})...",
            Toast.LENGTH_SHORT
        ).show()
    }

    private fun stopLanServer() {
        val intent = Intent(this, WarpGridLanService::class.java).apply {
            action = WarpGridLanService.ACTION_STOP
        }
        startService(intent)
        Toast.makeText(this, "Stopping WarpGrid LAN server...", Toast.LENGTH_SHORT).show()
    }

    private fun copyApiKey() {
        val key = WarpGridLanService.activeApiKey.get()
        if (key.isNullOrEmpty()) {
            Toast.makeText(this, "Start the server first to generate an API key", Toast.LENGTH_SHORT).show()
            return
        }
        copyToClipboard("WarpGrid API Key", key)
    }

    private fun copyToClipboard(label: String, value: String?) {
        if (value.isNullOrEmpty()) {
            Toast.makeText(this, "Nothing to copy yet", Toast.LENGTH_SHORT).show()
            return
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText(label, value))
        Toast.makeText(this, "Copied $label", Toast.LENGTH_SHORT).show()
    }

    private fun refreshStatus() {
        val url = WarpGridLanService.activeLanUrl.get()
        val key = WarpGridLanService.activeApiKey.get()
        val statusMsg = WarpGridLanService.lastStatusMessage.get()
        lanUrlText.text = if (url.isNullOrEmpty()) "LAN URL: ($statusMsg)" else "LAN URL: $url"
        apiKeyText.text = when {
            key.isNullOrEmpty() -> "API Key: (generated on start)"
            revealApiKey -> "API Key: $key"
            else -> "API Key: ${key.take(7)}••••••••••••"
        }

        try {
            val srv = JSONObject(WarpGridNative.nativeServerStatusJson())
            val met = JSONObject(WarpGridNative.nativeMetricsJson())
            val running = srv.optBoolean("running", false)
            serverRunning = running
            val active = srv.optInt("active_requests", 0)
            val total = srv.optLong("total_requests", 0)
            val srvDecTps = srv.optDouble("last_decode_tps", 0.0)
            val srvPreTps = srv.optDouble("last_prefill_tps", 0.0)
            val decTps = if (srvDecTps > 0.0) srvDecTps else met.optDouble("last_decode_tps", 0.0)
            val preTps = if (srvPreTps > 0.0) srvPreTps else met.optDouble("last_prefill_tps", 0.0)
            val rssMb = met.optDouble("process_rss_mb", 0.0)
            val kvMb = met.optDouble("kv_allocated_mb", 0.0)
            val availMb = met.optDouble("ram_available_mb", 0.0)
            val backend = met.optString("backend", "none")
            val cpuIsa = met.optString("cpu_isa", "")

            if (running) {
                statusBadge.text = "● LIVE"
                statusBadge.setTextColor(cEmerald)
                statusBadge.background = roundedBg(Color.parseColor("#0D2B24"), 20, cEmerald, 1)
                primaryCtaBtn.text = "Stop LAN Server"
                primaryCtaBtn.setTextColor(Color.WHITE)
                primaryCtaBtn.background = roundedBg(cRed, 12)
            } else {
                statusBadge.text = "● IDLE"
                statusBadge.setTextColor(cTextSecondary)
                statusBadge.background = roundedBg(Color.parseColor("#1E293B"), 20, cCardBorder, 1)
                primaryCtaBtn.text = "Start LAN Server (0.0.0.0)"
                primaryCtaBtn.setTextColor(Color.parseColor("#04110B"))
                primaryCtaBtn.background = roundedBg(cEmerald, 12)
            }

            kpiDecodeVal.text = String.format("%.1f", decTps)
            kpiPrefillVal.text = String.format("%.1f", preTps)
            kpiReqsVal.text = "$active / $total"

            val denom = (rssMb + availMb).coerceAtLeast(1.0)
            memBar.progress = ((rssMb / denom) * 100.0).toInt().coerceIn(0, 100)
            memDetailText.text = String.format(
                "RSS: %.0f MB • KV: %.0f MB • Avail: %.0f MB",
                rssMb, kvMb, availMb
            )
            backendPillText.text = if (backend == "cpu" && cpuIsa.isNotBlank()) {
                "Backend: $cpuIsa"
            } else {
                "Backend: $backend"
            }
        } catch (_: Exception) {
            // Keep prior UI state on transient parse error.
        }
    }
}

package com.warpgrid.android

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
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
import android.widget.HorizontalScrollView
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
    private lateinit var specPillText: TextView

    private lateinit var lanUrlText: TextView
    private lateinit var apiKeyText: TextView
    private lateinit var toggleKeyBtn: TextView

    private var selectedModelPath: String = ""
    private lateinit var modelChipsContainer: LinearLayout
    private val modelChipViews = mutableListOf<Pair<String, TextView>>()
    private lateinit var portInput: EditText
    private lateinit var maxSeqInput: EditText
    private lateinit var primaryCtaBtn: Button
    private lateinit var backendBtnAuto: TextView
    private lateinit var backendBtnCpu: TextView
    private lateinit var backendBtnVulkan: TextView
    private lateinit var slotsBtn1: TextView
    private lateinit var slotsBtn2: TextView
    private lateinit var slotsBtn4: TextView
    private lateinit var specBtnAuto: TextView
    private lateinit var specBtnNgram: TextView
    private lateinit var specBtnOff: TextView
    private lateinit var drafterHintText: TextView
    private val ctxChipButtons = mutableListOf<Pair<String, TextView>>()

    private var backendMode = BackendMode.AUTO
    private var specMode = SpeculativeDraftMode.AUTO
    private var maxSlots = 2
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
            background = roundedBg(cCard, 15, cCardBorder, 1)
            setPadding(dp(14), dp(12), dp(14), dp(12))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(11) }
        }
    }

    private fun makeSectionLabel(text: String): TextView {
        return TextView(this).apply {
            this.text = text.uppercase()
            textSize = 10.5f
            setTextColor(cTextMuted)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            letterSpacing = 0.08f
            setPadding(0, 0, 0, dp(7))
        }
    }

    private fun makeInput(hintText: String, initial: String, type: Int): EditText {
        return EditText(this).apply {
            hint = hintText
            setHintTextColor(cTextMuted)
            setTextColor(cTextPrimary)
            textSize = 13.5f
            inputType = type
            isSingleLine = true
            background = roundedBg(cInput, 10, cInputBorder, 1)
            setPadding(dp(11), dp(9), dp(11), dp(9))
            setText(initial)
        }
    }

    private fun makePillButton(label: String, onClick: () -> Unit): TextView {
        return TextView(this).apply {
            text = label
            textSize = 11.5f
            setTextColor(cCyan)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            gravity = Gravity.CENTER
            background = roundedBg(Color.parseColor("#162338"), 8, Color.parseColor("#2A446B"), 1)
            setPadding(dp(11), dp(7), dp(11), dp(7))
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

    private inner class CgLabDiamondView(ctx: Context) : View(ctx) {
        private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeJoin = Paint.Join.ROUND
            strokeCap = Paint.Cap.ROUND
        }
        private val tileRect = RectF()
        private val path = Path()

        override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
            super.onSizeChanged(w, h, oldw, oldh)
            val fw = w.toFloat()
            val fh = h.toFloat()
            tileRect.set(0f, 0f, fw, fh)
            bgPaint.shader = LinearGradient(
                0f, 0f, fw, fh,
                intArrayOf(Color.parseColor("#2A357A"), Color.parseColor("#071124"), Color.parseColor("#04B68A")),
                floatArrayOf(0f, 0.55f, 1f),
                Shader.TileMode.CLAMP
            )
            strokePaint.strokeWidth = (22f / 340.25f) * fw
            strokePaint.shader = LinearGradient(
                0.24f * fw, 0.76f * fh, 0.76f * fw, 0.24f * fh,
                intArrayOf(
                    Color.parseColor("#FFFFFF"),
                    Color.parseColor("#DBF7F0"),
                    Color.parseColor("#7FE5CA"),
                    Color.parseColor("#04CC98"),
                    Color.parseColor("#056F71"),
                    Color.parseColor("#081049")
                ),
                floatArrayOf(0f, 0.08f, 0.26f, 0.49f, 0.75f, 1f),
                Shader.TileMode.CLAMP
            )
            // Exact CG/lab diamond path from 340.25x340.25 viewBox
            val sx = fw / 340.25f
            val sy = fh / 340.25f
            path.reset()
            path.moveTo(106.11f * sx, 98.98f * sy)
            path.cubicTo(144.21f * sx, 126.91f * sy, 196.03f * sx, 126.91f * sy, 234.13f * sx, 98.98f * sy)
            path.cubicTo(238.83f * sx, 95.53f * sy, 244.71f * sx, 101.40f * sy, 241.26f * sx, 106.11f * sy)
            path.cubicTo(213.33f * sx, 144.21f * sy, 213.33f * sx, 196.03f * sy, 241.26f * sx, 234.13f * sy)
            path.cubicTo(244.71f * sx, 238.83f * sy, 238.84f * sx, 244.71f * sy, 234.13f * sx, 241.26f * sy)
            path.cubicTo(196.03f * sx, 213.33f * sy, 144.21f * sx, 213.33f * sy, 106.11f * sx, 241.26f * sy)
            path.cubicTo(101.41f * sx, 244.71f * sy, 95.53f * sx, 238.84f * sy, 98.98f * sx, 234.13f * sy)
            path.cubicTo(126.91f * sx, 196.03f * sy, 126.91f * sx, 144.21f * sy, 98.98f * sx, 106.11f * sy)
            path.cubicTo(95.53f * sx, 101.41f * sy, 101.40f * sx, 95.53f * sy, 106.11f * sx, 98.98f * sy)
            path.close()
        }

        override fun onDraw(canvas: Canvas) {
            val r = (37.72f / 340.25f) * width
            canvas.drawRoundRect(tileRect, r, r, bgPaint)
            canvas.drawPath(path, strokePaint)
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
            setPadding(dp(15), dp(14), dp(15), dp(16))
        }

        // 1. Header row
        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        val titleCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val brandRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val logoView = CgLabDiamondView(this).apply {
            layoutParams = LinearLayout.LayoutParams(dp(32), dp(32)).apply {
                marginEnd = dp(9)
            }
        }
        val title = TextView(this).apply {
            text = "WarpGrid"
            textSize = 24f
            setTextColor(cTextPrimary)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        }
        brandRow.addView(logoView)
        brandRow.addView(title)
        val socLabel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && Build.SOC_MODEL.isNotBlank()) {
            "${Build.MODEL} • ${Build.SOC_MODEL}"
        } else {
            Build.MODEL
        }
        hwChipText = TextView(this).apply {
            text = "$socLabel • Android ${Build.VERSION.RELEASE}"
            textSize = 11f
            setTextColor(cCyan)
            setPadding(0, dp(2), 0, 0)
        }
        titleCol.addView(brandRow)
        titleCol.addView(hwChipText)

        statusBadge = TextView(this).apply {
            text = "● IDLE"
            textSize = 11f
            setTextColor(cTextSecondary)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            background = roundedBg(Color.parseColor("#1E293B"), 18, cCardBorder, 1)
            setPadding(dp(10), dp(5), dp(10), dp(5))
        }
        headerRow.addView(titleCol)
        headerRow.addView(statusBadge)
        root.addView(headerRow)

        // 2. Hero KPI Strip (3 cards)
        val kpiRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = dp(4)
                bottomMargin = dp(8)
            }
        }
        fun makeKpiTile(label: String, unit: String, accentColor: Int, marginEndDp: Int): Pair<LinearLayout, TextView> {
            val tile = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = roundedBg(cCard, 12, cCardBorder, 1)
                setPadding(dp(10), dp(8), dp(10), dp(8))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dp(marginEndDp)
                }
            }
            val lbl = TextView(this).apply {
                text = label
                textSize = 9.5f
                setTextColor(cTextMuted)
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                letterSpacing = 0.06f
            }
            val valTv = TextView(this).apply {
                text = "0.0"
                textSize = 18f
                setTextColor(accentColor)
                typeface = Typeface.MONOSPACE
                setPadding(0, dp(2), 0, 0)
            }
            val unitTv = TextView(this).apply {
                text = unit
                textSize = 10f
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
                dp(6)
            ).apply { bottomMargin = dp(5) }
        }
        memDetailText = TextView(this).apply {
            text = "RSS: 0 MB • KV: 0 MB • Avail: -- MB"
            textSize = 11f
            setTextColor(cTextSecondary)
            typeface = Typeface.MONOSPACE
            setPadding(0, 0, 0, dp(6))
        }
        val pillRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        backendPillText = TextView(this).apply {
            text = "Backend: idle"
            textSize = 10.5f
            setTextColor(cTextPrimary)
            background = roundedBg(Color.parseColor("#1B2638"), 7, cCardBorder, 1)
            setPadding(dp(8), dp(4), dp(8), dp(4))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { marginEnd = dp(6) }
        }
        tpuPillText = TextView(this).apply {
            text = tpuSummary
            textSize = 10.5f
            setTextColor(if (tpuDetected) cEmerald else cTextSecondary)
            background = roundedBg(
                if (tpuDetected) Color.parseColor("#0D2B24") else Color.parseColor("#1B2638"),
                7,
                if (tpuDetected) cEmerald else cCardBorder,
                1
            )
            setPadding(dp(8), dp(4), dp(8), dp(4))
        }
        pillRow.addView(backendPillText)
        pillRow.addView(tpuPillText)
        specPillText = TextView(this).apply {
            text = "Spec: Auto (TPU+N-gram)"
            textSize = 10.5f
            setTextColor(cCyan)
            background = roundedBg(Color.parseColor("#13263B"), 7, Color.parseColor("#2A446B"), 1)
            setPadding(dp(8), dp(4), dp(8), dp(4))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(6) }
        }
        memCard.addView(memBar)
        memCard.addView(memDetailText)
        memCard.addView(pillRow)
        memCard.addView(specPillText)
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
            ).apply { bottomMargin = dp(6) }
        }
        lanUrlText = TextView(this).apply {
            text = "LAN URL: (Idle)"
            textSize = 11.5f
            setTextColor(cTextPrimary)
            typeface = Typeface.MONOSPACE
            isSingleLine = true
            ellipsize = TextUtils.TruncateAt.MIDDLE
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(6)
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
            textSize = 11.5f
            setTextColor(cTextSecondary)
            typeface = Typeface.MONOSPACE
            maxLines = 2
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(6)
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
        val e4bCandidate = File(defaultModelDir, "gemma-4-E4B-it.litertlm")
        val tpuCandidate = File(defaultModelDir, "gemma-4-E2B-it_Google_Tensor_G6.litertlm")
        val initialModel = when {
            e4bCandidate.exists() -> e4bCandidate
            tpuCandidate.exists() -> tpuCandidate
            else -> File(defaultModelDir, "gemma-3-4b-it-q4_k_m.gguf")
        }
        selectedModelPath = initialModel.absolutePath

        val modelRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        modelChipsContainer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val modelScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(6)
            }
            addView(modelChipsContainer)
        }
        val importBtn = makePillButton("+ Import") {
            pickModelLauncher.launch(arrayOf("*/*"))
        }
        modelRow.addView(modelScroll)
        modelRow.addView(importBtn)
        cfgCard.addView(modelRow)
        refreshModelChips(selectedModelPath)

        // Backend segmented picker: Auto (Fastest) | CPU (i8mm) | Vulkan GPU
        val segRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        fun makeSegChip(label: String, mode: BackendMode, marginEndDp: Int): TextView {
            return TextView(this).apply {
                text = label
                textSize = 11.5f
                gravity = Gravity.CENTER
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                setPadding(dp(6), dp(7), dp(6), dp(7))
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
            ).apply { bottomMargin = dp(6) }
        }
        val portCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
        }
        portCol.addView(TextView(this).apply {
            text = "Port"
            textSize = 10.5f
            setTextColor(cTextSecondary)
            setPadding(0, 0, 0, dp(2))
        })
        portInput = makeInput("8000", "8000", InputType.TYPE_CLASS_NUMBER)
        portCol.addView(portInput)

        val ctxCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        ctxCol.addView(TextView(this).apply {
            text = "Max Context"
            textSize = 10.5f
            setTextColor(cTextSecondary)
            setPadding(0, 0, 0, dp(2))
        })
        maxSeqInput = makeInput("16384", "16384", InputType.TYPE_CLASS_NUMBER)
        maxSeqInput.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: android.text.Editable?) { updateContextChips() }
        })
        ctxCol.addView(maxSeqInput)
        numRow.addView(portCol)
        numRow.addView(ctxCol)
        cfgCard.addView(numRow)

        // Quick context chips with active highlight + haptic feedback
        val ctxChipRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        ctxChipButtons.clear()
        for ((idx, preset) in listOf("8192" to "8K", "16384" to "16K", "32768" to "32K", "131072" to "128K").withIndex()) {
            val chip = TextView(this).apply {
                text = preset.second
                textSize = 11.5f
                gravity = Gravity.CENTER
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                setPadding(dp(6), dp(6), dp(6), dp(6))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = if (idx < 3) dp(6) else 0
                }
                setOnClickListener {
                    performHapticFeedback(android.view.HapticFeedbackConstants.VIRTUAL_KEY)
                    maxSeqInput.setText(preset.first)
                    maxSeqInput.setSelection(preset.first.length)
                    updateContextChips()
                }
            }
            ctxChipButtons.add(preset.first to chip)
            ctxChipRow.addView(chip)
        }
        cfgCard.addView(ctxChipRow)
        updateContextChips()

        // Parallel slots selector
        val slotsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(10) }
        }
        fun makeSlotChip(label: String, slots: Int, marginEndDp: Int): TextView {
            return TextView(this).apply {
                text = label
                textSize = 11.5f
                gravity = Gravity.CENTER
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                setPadding(dp(6), dp(6), dp(6), dp(6))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dp(marginEndDp)
                }
                setOnClickListener {
                    performHapticFeedback(android.view.HapticFeedbackConstants.VIRTUAL_KEY)
                    maxSlots = slots
                    updateSlotChips()
                }
            }
        }
        slotsBtn1 = makeSlotChip("1 Slot", 1, 6)
        slotsBtn2 = makeSlotChip("2 Slots", 2, 6)
        slotsBtn4 = makeSlotChip("4 Slots", 4, 0)
        slotsRow.addView(slotsBtn1)
        slotsRow.addView(slotsBtn2)
        slotsRow.addView(slotsBtn4)
        cfgCard.addView(slotsRow)
        updateSlotChips()

        cfgCard.addView(TextView(this).apply {
            text = "Speculative Drafting"
            textSize = 10.5f
            setTextColor(cTextSecondary)
            setPadding(0, 0, 0, dp(4))
        })
        val specRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(6) }
        }
        fun makeSpecChip(mode: SpeculativeDraftMode, marginEndDp: Int): TextView {
            return TextView(this).apply {
                text = mode.label
                textSize = 10.5f
                gravity = Gravity.CENTER
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                setPadding(dp(5), dp(6), dp(5), dp(6))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dp(marginEndDp)
                }
                setOnClickListener {
                    performHapticFeedback(android.view.HapticFeedbackConstants.VIRTUAL_KEY)
                    specMode = mode
                    updateSpecChips()
                }
            }
        }
        specBtnAuto = makeSpecChip(SpeculativeDraftMode.AUTO, 6)
        specBtnNgram = makeSpecChip(SpeculativeDraftMode.NGRAM, 6)
        specBtnOff = makeSpecChip(SpeculativeDraftMode.OFF, 0)
        specRow.addView(specBtnAuto)
        specRow.addView(specBtnNgram)
        specRow.addView(specBtnOff)
        cfgCard.addView(specRow)

        drafterHintText = TextView(this).apply {
            textSize = 10.5f
            setPadding(dp(8), dp(5), dp(8), dp(5))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(10) }
        }
        cfgCard.addView(drafterHintText)
        updateSpecChips()

        // Primary Start / Stop CTA button
        primaryCtaBtn = Button(this).apply {
            text = "Start LAN Server (0.0.0.0)"
            textSize = 15f
            isAllCaps = false
            setTextColor(Color.parseColor("#04110B"))
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            background = roundedBg(cEmerald, 12)
            setPadding(dp(16), dp(14), dp(16), dp(14))
            minimumHeight = 0
            minHeight = 0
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
            fitsSystemWindows = true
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

    private fun updateSlotChips() {
        fun style(tv: TextView, selected: Boolean) {
            tv.setTextColor(if (selected) Color.parseColor("#04131E") else cTextSecondary)
            tv.background = roundedBg(
                if (selected) cCyan else cInput,
                8,
                if (selected) cCyan else cInputBorder,
                1
            )
        }
        style(slotsBtn1, maxSlots == 1)
        style(slotsBtn2, maxSlots == 2)
        style(slotsBtn4, maxSlots == 4)
    }

    private fun updateSpecChips() {
        fun style(tv: TextView, selected: Boolean) {
            tv.setTextColor(if (selected) Color.parseColor("#04131E") else cTextSecondary)
            tv.background = roundedBg(
                if (selected) cEmerald else cInput,
                8,
                if (selected) cEmerald else cInputBorder,
                1
            )
        }
        style(specBtnAuto, specMode == SpeculativeDraftMode.AUTO)
        style(specBtnNgram, specMode == SpeculativeDraftMode.NGRAM)
        style(specBtnOff, specMode == SpeculativeDraftMode.OFF)
        updateDrafterHint()
    }

    private fun updateDrafterHint() {
        if (!::drafterHintText.isInitialized) return
        val isLiteRtTarget = LiteRtLmOpenAiServer.isLiteRtModelPath(selectedModelPath)
        if (isLiteRtTarget) {
            drafterHintText.text = "LiteRT-LM target selected (uses native LiteRT MTP when supported)"
            drafterHintText.setTextColor(cTextSecondary)
            drafterHintText.background = roundedBg(cInput, 8, cInputBorder, 1)
            return
        }
        val drafterFile = EdgeTpuExternalDrafter.findDrafterModelFile(
            selectedModelPath,
            getExternalFilesDir("models")
        )
        when (specMode) {
            SpeculativeDraftMode.AUTO -> {
                if (drafterFile != null) {
                    val shortName = EdgeTpuExternalDrafter.formatDrafterShortName(drafterFile)
                    drafterHintText.text = "TPU Drafter detected: $shortName (+ N-gram k=5 fallback)"
                    drafterHintText.setTextColor(cEmerald)
                    drafterHintText.background = roundedBg(Color.parseColor("#0D2B24"), 8, cEmerald, 1)
                } else {
                    drafterHintText.text = "No .litertlm drafter in models/ — using N-gram speculation (k=5)"
                    drafterHintText.setTextColor(cCyan)
                    drafterHintText.background = roundedBg(Color.parseColor("#13263B"), 8, Color.parseColor("#2A446B"), 1)
                }
            }
            SpeculativeDraftMode.NGRAM -> {
                drafterHintText.text = "N-gram speculative decoding enabled (k=5, TPU drafter bypassed)"
                drafterHintText.setTextColor(cCyan)
                drafterHintText.background = roundedBg(Color.parseColor("#13263B"), 8, Color.parseColor("#2A446B"), 1)
            }
            SpeculativeDraftMode.OFF -> {
                drafterHintText.text = "Speculative decoding disabled (standard target decode)"
                drafterHintText.setTextColor(cTextMuted)
                drafterHintText.background = roundedBg(cInput, 8, cInputBorder, 1)
            }
        }
    }

    private fun formatModelChipLabel(file: File): String {
        val name = file.name
        val isTpu = name.endsWith(".litertlm", ignoreCase = true)
        val sizeGb = file.length() / (1024.0 * 1024.0 * 1024.0)
        val sizeStr = String.format(java.util.Locale.US, "%.1fG", sizeGb)
        var shortName = name
            .replace(".litertlm", "", ignoreCase = true)
            .replace(".gguf", "", ignoreCase = true)
            .replace("_Google_Tensor_G6", "", ignoreCase = true)
            .replace("_Google_Tensor_G5", "", ignoreCase = true)
            .replace("-q4_k_m", "", ignoreCase = true)
            .replace("-it", "", ignoreCase = true)
            .replace("-", " ")
            .replace("_", " ")
            .trim()
        if (shortName.isEmpty()) shortName = name
        val tag = when {
            isTpu && (name.contains("Tensor", ignoreCase = true) || name.contains("NPU", ignoreCase = true)) -> "TPU"
            isTpu -> "LiteRT"
            else -> "GGUF"
        }
        return "$shortName ($tag · $sizeStr)"
    }

    private fun refreshModelChips(preferPath: String? = null) {
        val dir = getExternalFilesDir("models") ?: filesDir
        val files = (dir.listFiles() ?: emptyArray())
            .filter { f ->
                f.isFile && (f.name.endsWith(".litertlm", ignoreCase = true) ||
                    f.name.endsWith(".gguf", ignoreCase = true))
            }
            .sortedWith(compareByDescending<File> { it.name.endsWith(".litertlm", ignoreCase = true) }.thenBy { it.name })

        if (preferPath != null && preferPath.isNotEmpty()) {
            selectedModelPath = preferPath
        } else if (files.isNotEmpty() && files.none { it.absolutePath == selectedModelPath }) {
            selectedModelPath = files.first().absolutePath
        }

        modelChipsContainer.removeAllViews()
        modelChipViews.clear()
        if (files.isEmpty()) {
            val emptyTv = TextView(this).apply {
                text = "No models in models/ — tap + Import"
                setTextColor(cTextMuted)
                textSize = 11.5f
                setPadding(dp(8), dp(8), dp(8), dp(8))
            }
            modelChipsContainer.addView(emptyTv)
            return
        }
        for ((idx, f) in files.withIndex()) {
            val path = f.absolutePath
            val tv = TextView(this).apply {
                text = formatModelChipLabel(f)
                textSize = 11.5f
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                setSingleLine(true)
                setPadding(dp(11), dp(8), dp(11), dp(8))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    if (idx < files.size - 1) marginEnd = dp(6)
                }
                setOnClickListener {
                    selectedModelPath = path
                    updateModelChipStyles()
                }
            }
            modelChipViews.add(path to tv)
            modelChipsContainer.addView(tv)
        }
        updateModelChipStyles()
    }

    private fun updateModelChipStyles() {
        for ((path, tv) in modelChipViews) {
            val selected = (path == selectedModelPath)
            tv.setTextColor(if (selected) Color.parseColor("#04131E") else cTextPrimary)
            tv.background = roundedBg(
                if (selected) cCyan else cInput,
                10,
                if (selected) cCyan else cInputBorder,
                1
            )
        }
        updateDrafterHint()
    }

    private fun updateContextChips() {
        val cur = maxSeqInput.text.toString().trim()
        for ((presetVal, tv) in ctxChipButtons) {
            val selected = (cur == presetVal)
            tv.setTextColor(if (selected) Color.parseColor("#04131E") else cCyan)
            tv.background = roundedBg(
                if (selected) cCyan else Color.parseColor("#162338"),
                8,
                if (selected) cCyan else Color.parseColor("#2A446B"),
                1
            )
        }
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
                    refreshModelChips(dst.absolutePath)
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
        val modelPath = selectedModelPath.trim()
        val port = portInput.text.toString().toIntOrNull() ?: 8000
        val maxSeq = maxSeqInput.text.toString().toIntOrNull() ?: 4096
        val useVulkan = if (LiteRtLmOpenAiServer.isLiteRtModelPath(modelPath)) {
            backendMode != BackendMode.CPU
        } else {
            shouldUseVulkan()
        }

        val intent = Intent(this, WarpGridLanService::class.java).apply {
            action = WarpGridLanService.ACTION_START
            putExtra(WarpGridLanService.EXTRA_MODEL_PATH, modelPath)
            putExtra(WarpGridLanService.EXTRA_PORT, port)
            putExtra(WarpGridLanService.EXTRA_MAX_SEQ, maxSeq)
            putExtra(WarpGridLanService.EXTRA_USE_VULKAN, useVulkan)
            putExtra(WarpGridLanService.EXTRA_KV_Q8, 1)
            putExtra(WarpGridLanService.EXTRA_MAX_SLOTS, maxSlots)
            putExtra(WarpGridLanService.EXTRA_SPEC_MODE, specMode.extraValue)
            putExtra(WarpGridLanService.EXTRA_SPEC_DRAFT_K, EdgeTpuExternalDrafter.DEFAULT_NGRAM_DRAFT_K)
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
            val litertSrv = WarpGridLanService.activeLiteRtServer.get()
            val srv = JSONObject(WarpGridNative.nativeServerStatusJson())
            val met = JSONObject(WarpGridNative.nativeMetricsJson())
            val tpuLive = litertSrv != null && litertSrv.isRunning()
            val running = tpuLive || srv.optBoolean("running", false)
            serverRunning = running
            val active = if (tpuLive) litertSrv!!.activeRequests.get() else srv.optInt("active_requests", 0)
            val total = if (tpuLive) litertSrv!!.totalRequests.get().toLong() else srv.optLong("total_requests", 0)
            val srvDecTps = if (tpuLive) litertSrv!!.lastDecodeTps.get() else srv.optDouble("last_decode_tps", 0.0)
            val srvPreTps = if (tpuLive) litertSrv!!.lastPrefillTps.get() else srv.optDouble("last_prefill_tps", 0.0)
            val decTps = if (srvDecTps > 0.0) srvDecTps else met.optDouble("last_decode_tps", 0.0)
            val preTps = if (srvPreTps > 0.0) srvPreTps else met.optDouble("last_prefill_tps", 0.0)
            val rssMb = met.optDouble("process_rss_mb", 0.0)
            val kvMb = met.optDouble("kv_allocated_mb", 0.0)
            val availMb = met.optDouble("ram_available_mb", 0.0)
            val backend = if (tpuLive) litertSrv!!.activeBackendLabel.get() else met.optString("backend", "none")
            val cpuIsa = if (tpuLive) "" else met.optString("cpu_isa", "")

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
            val activeSpec = WarpGridLanService.activeSpecLabel.get()
            val nativeSpecMode = met.optString("spec_mode", "")
            val meanA = met.optDouble("last_spec_mean_a", 0.0)
            specPillText.text = when {
                !running -> "Spec: ${specMode.label}"
                meanA > 0.0 -> String.format(java.util.Locale.US, "Spec: %s (a=%.2f)", activeSpec, meanA)
                activeSpec.isNotBlank() && activeSpec != "Off" -> "Spec: $activeSpec"
                nativeSpecMode.isNotBlank() -> "Spec: $nativeSpecMode"
                else -> "Spec: Off"
            }
        } catch (_: Exception) {
            // Keep prior UI state on transient parse error.
        }
    }
}

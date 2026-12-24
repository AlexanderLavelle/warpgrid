package com.warpgrid.android

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import org.json.JSONObject
import java.net.Inet4Address
import java.net.NetworkInterface
import java.security.SecureRandom
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

class WarpGridLanService : Service() {

    companion object {
        const val ACTION_START = "com.warpgrid.android.action.START_LAN_SERVER"
        const val ACTION_STOP = "com.warpgrid.android.action.STOP_LAN_SERVER"

        const val EXTRA_MODEL_PATH = "model_path"
        const val EXTRA_PORT = "port"
        const val EXTRA_MAX_SEQ = "max_seq"
        const val EXTRA_THREADS = "threads"
        const val EXTRA_USE_VULKAN = "use_vulkan"
        const val EXTRA_KV_Q8 = "kv_q8"
        const val EXTRA_API_KEY = "api_key"
        const val EXTRA_MAX_SLOTS = "max_slots"
        const val EXTRA_SPEC_MODE = "spec_mode"
        const val EXTRA_SPEC_DRAFT_K = "spec_draft_k"

        private const val CHANNEL_ID = "warpgrid_lan_server"
        private const val NOTIFICATION_ID = 4201
        private const val SERVICE_TYPE = "_openai._tcp."
        private const val ACTION_UNLOAD_MODEL = 3

        val activeLanUrl = AtomicReference("")
        val activeApiKey = AtomicReference("")
        val lastStatusMessage = AtomicReference("Idle")
        val activeSpecLabel = AtomicReference("Off")
        val activeLiteRtServer = AtomicReference<LiteRtLmOpenAiServer?>(null)
        val activeExternalDrafter = AtomicReference<EdgeTpuExternalDrafter?>(null)

        fun generateBearerToken(): String {
            val bytes = ByteArray(16)
            SecureRandom().nextBytes(bytes)
            val sb = StringBuilder("wg-")
            for (b in bytes) {
                sb.append(String.format("%02x", b))
            }
            return sb.toString()
        }

        fun resolveLanIpv4(): String {
            try {
                val ifaces = NetworkInterface.getNetworkInterfaces() ?: return "127.0.0.1"
                while (ifaces.hasMoreElements()) {
                    val iface = ifaces.nextElement()
                    if (!iface.isUp || iface.isLoopback) continue
                    val addrs = iface.inetAddresses
                    while (addrs.hasMoreElements()) {
                        val addr = addrs.nextElement()
                        if (addr is Inet4Address && !addr.isLoopbackAddress && addr.isSiteLocalAddress) {
                            return addr.hostAddress ?: continue
                        }
                    }
                }
            } catch (_: Exception) {
            }
            return "127.0.0.1"
        }
    }

    private val worker = Executors.newSingleThreadExecutor()
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var nsdManager: NsdManager? = null
    private var nsdListener: NsdManager.RegistrationListener? = null
    private var thermalListener: PowerManager.OnThermalStatusChangedListener? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        WarpGridNative.nativeInit()
        registerThermalListener()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                worker.execute {
                    stopServerInternal()
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                }
                return START_NOT_STICKY
            }
            ACTION_START -> {
                val modelPath = intent.getStringExtra(EXTRA_MODEL_PATH).orEmpty()
                val port = intent.getIntExtra(EXTRA_PORT, 8000)
                val maxSeq = intent.getIntExtra(EXTRA_MAX_SEQ, 4096)
                val threads = intent.getIntExtra(EXTRA_THREADS, 0)
                val useVulkan = intent.getBooleanExtra(EXTRA_USE_VULKAN, true)
                val kvQ8 = intent.getIntExtra(EXTRA_KV_Q8, 1)
                val maxSlots = intent.getIntExtra(EXTRA_MAX_SLOTS, 1)
                val specMode = SpeculativeDraftMode.fromExtra(intent.getStringExtra(EXTRA_SPEC_MODE))
                val specDraftK = intent.getIntExtra(EXTRA_SPEC_DRAFT_K, EdgeTpuExternalDrafter.DEFAULT_NGRAM_DRAFT_K)
                val rawKey = intent.getStringExtra(EXTRA_API_KEY)?.trim().orEmpty()
                val apiKey = rawKey.ifEmpty { generateBearerToken() }

                startForegroundWithNotification("Starting WarpGrid LAN server...")
                worker.execute {
                    startServerInternal(
                        modelPath,
                        port,
                        maxSeq,
                        threads,
                        useVulkan,
                        kvQ8,
                        apiKey,
                        maxSlots,
                        specMode,
                        specDraftK
                    )
                }
                return START_STICKY
            }
        }
        return START_NOT_STICKY
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        val action = WarpGridNative.nativeOnMemoryPressure(level)
        if (action == ACTION_UNLOAD_MODEL) {
            worker.execute {
                stopServerInternal()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        } else if (action > 0) {
            worker.execute {
                detachExternalDrafter(fallbackToNgramLabel = true)
            }
        }
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        WarpGridNative.nativeCancel()
        unregisterNsd()
        activeLanUrl.set("")
        lastStatusMessage.set("Stopped (Android FGS timeout)")
        releaseLocks()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
        Thread {
            detachExternalDrafter()
            if (WarpGridNative.nativeServerIsRunning()) {
                WarpGridNative.nativeServerStop()
            }
            if (WarpGridNative.nativeIsLoaded()) {
                WarpGridNative.nativeUnload()
            }
        }.start()
    }

    override fun onDestroy() {
        unregisterThermalListener()
        stopServerInternal(preserveStatus = true)
        worker.shutdownNow()
        super.onDestroy()
    }

    private fun startServerInternal(
        modelPath: String,
        port: Int,
        maxSeq: Int,
        threads: Int,
        useVulkan: Boolean,
        kvQ8: Int,
        apiKey: String,
        maxSlots: Int,
        specMode: SpeculativeDraftMode,
        specDraftK: Int
    ) {
        stopServerInternal()
        if (modelPath.isEmpty()) {
            lastStatusMessage.set("Error: model path is empty")
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return
        }

        acquireLocks()
        if (LiteRtLmOpenAiServer.isLiteRtModelPath(modelPath)) {
            lastStatusMessage.set("Loading LiteRT-LM (${java.io.File(modelPath).nameWithoutExtension})...")
            val srv = LiteRtLmOpenAiServer(applicationContext, modelPath, port, maxSeq, apiKey, preferCpu = !useVulkan)
            val res = srv.start()
            if (res.isFailure) {
                val err = res.exceptionOrNull()?.message ?: "unknown LiteRT-LM error"
                lastStatusMessage.set("TPU load failed: $err")
                releaseLocks()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return
            }
            activeLiteRtServer.set(srv)
            activeSpecLabel.set("LiteRT MTP")
            val boundPort = res.getOrDefault(port)
            val lanIp = resolveLanIpv4()
            val url = "http://$lanIp:$boundPort/v1"
            activeLanUrl.set(url)
            activeApiKey.set(apiKey)
            lastStatusMessage.set("Serving on $url (${srv.activeBackendLabel.get()})")
            registerNsd(boundPort)
            updateNotification("LAN TPU: $url")
            return
        }

        WarpGridNative.nativeClearMemoryPressure()
        val spillDir = java.io.File(cacheDir, "kv_spill").apply { mkdirs() }
        WarpGridNative.nativeSetKvSpillDir(spillDir.absolutePath, 4.0)
        val effNgramK = specDraftK.coerceIn(1, 7)
        val enableNgram = specMode != SpeculativeDraftMode.OFF
        WarpGridNative.nativeSetSpecNgram(enableNgram, if (enableNgram) effNgramK else 0)
        activeSpecLabel.set(if (enableNgram) "N-gram (k=$effNgramK)" else "Off")
        lastStatusMessage.set("Loading model...")

        val loadRc = WarpGridNative.nativeLoadModel(modelPath, maxSeq, threads, useVulkan, kvQ8)
        if (loadRc != 0) {
            val err = WarpGridNative.nativeLastError()
            lastStatusMessage.set("Load failed ($loadRc): $err")
            activeSpecLabel.set("Off")
            releaseLocks()
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return
        }

        if (specMode == SpeculativeDraftMode.AUTO) {
            attachEdgeTpuDrafterIfAvailable(modelPath, effNgramK)
        } else {
            WarpGridNative.nativeClearExternalDrafter()
        }

        val startRc = WarpGridNative.nativeServerStart("0.0.0.0", port, apiKey, maxSlots)
        if (startRc != 0) {
            val err = WarpGridNative.nativeLastError()
            lastStatusMessage.set("Server start failed ($startRc): $err")
            detachExternalDrafter()
            WarpGridNative.nativeUnload()
            releaseLocks()
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return
        }

        val boundPort = try {
            val st = JSONObject(WarpGridNative.nativeServerStatusJson())
            val p = st.optInt("port", port)
            if (p > 0) p else port
        } catch (_: Exception) {
            port
        }
        val lanIp = resolveLanIpv4()
        val url = "http://$lanIp:$boundPort/v1"
        activeLanUrl.set(url)
        activeApiKey.set(apiKey)
        lastStatusMessage.set("Serving on $url (${activeSpecLabel.get()})")
        registerNsd(boundPort)
        updateNotification("LAN: $url")
    }

    private fun attachEdgeTpuDrafterIfAvailable(targetModelPath: String, ngramK: Int) {
        val drafterFile = EdgeTpuExternalDrafter.findDrafterModelFile(
            targetModelPath,
            getExternalFilesDir("models")
        ) ?: return

        lastStatusMessage.set("Loading TPU drafter (${EdgeTpuExternalDrafter.formatDrafterShortName(drafterFile)})...")
        val drafter = EdgeTpuExternalDrafter(applicationContext, drafterFile.absolutePath)
        val initRes = drafter.initialize()
        if (initRes.isFailure) {
            drafter.close()
            activeSpecLabel.set("N-gram (k=$ngramK)")
            return
        }
        val tpuDraftK = EdgeTpuExternalDrafter.DEFAULT_TPU_DRAFT_K
        val regRc = WarpGridNative.nativeSetExternalDrafter(drafter, tpuDraftK)
        if (regRc != 0) {
            drafter.close()
            activeSpecLabel.set("N-gram (k=$ngramK)")
            return
        }
        activeExternalDrafter.getAndSet(drafter)?.close()
        activeSpecLabel.set("TPU (${drafter.modelDisplayName}) + N-gram")
    }

    private fun detachExternalDrafter(fallbackToNgramLabel: Boolean = false) {
        val existing = activeExternalDrafter.getAndSet(null)
        try {
            WarpGridNative.nativeClearExternalDrafter()
        } catch (_: Throwable) {
        }
        try {
            existing?.close()
        } catch (_: Throwable) {
        }
        if (fallbackToNgramLabel && WarpGridNative.nativeGetSpecNgramEnabled()) {
            val k = WarpGridNative.nativeGetSpecNgramDraftK()
            activeSpecLabel.set("N-gram (k=$k)")
        } else if (!fallbackToNgramLabel) {
            activeSpecLabel.set("Off")
        }
    }

    private fun stopServerInternal(preserveStatus: Boolean = false) {
        unregisterNsd()
        activeLiteRtServer.getAndSet(null)?.stop()
        if (WarpGridNative.nativeServerIsRunning()) {
            WarpGridNative.nativeServerStop()
        }
        detachExternalDrafter()
        if (WarpGridNative.nativeIsLoaded()) {
            WarpGridNative.nativeUnload()
        }
        activeLanUrl.set("")
        if (!preserveStatus) {
            lastStatusMessage.set("Stopped")
        }
        releaseLocks()
    }

    private fun acquireLocks() {
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
        if (wakeLock == null && pm != null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WarpGrid:LanServer").apply {
                setReferenceCounted(false)
                acquire()
            }
        }
        val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
        if (wifiLock == null && wm != null) {
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                @Suppress("DEPRECATION")
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            wifiLock = wm.createWifiLock(mode, "WarpGrid:LanWifi").apply {
                setReferenceCounted(false)
                acquire()
            }
        }
    }

    private fun releaseLocks() {
        try {
            wakeLock?.let { if (it.isHeld) it.release() }
        } catch (_: Exception) {
        }
        wakeLock = null
        try {
            wifiLock?.let { if (it.isHeld) it.release() }
        } catch (_: Exception) {
        }
        wifiLock = null
    }

    private fun registerThermalListener() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
        WarpGridNative.nativeSetThermalState(pm.currentThermalStatus)
        val listener = PowerManager.OnThermalStatusChangedListener { status ->
            WarpGridNative.nativeSetThermalState(status)
        }
        pm.addThermalStatusListener(listener)
        thermalListener = listener
    }

    private fun unregisterThermalListener() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
        thermalListener?.let { pm.removeThermalStatusListener(it) }
        thermalListener = null
    }

    private fun registerNsd(port: Int) {
        unregisterNsd()
        val mgr = getSystemService(Context.NSD_SERVICE) as? NsdManager ?: return
        val info = NsdServiceInfo().apply {
            serviceName = "WarpGrid-${Build.MODEL.replace(" ", "-")}"
            serviceType = SERVICE_TYPE
            setPort(port)
        }
        val listener = object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(serviceInfo: NsdServiceInfo) {}
            override fun onRegistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {}
            override fun onServiceUnregistered(serviceInfo: NsdServiceInfo) {}
            override fun onUnregistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {}
        }
        try {
            mgr.registerService(info, NsdManager.PROTOCOL_DNS_SD, listener)
            nsdManager = mgr
            nsdListener = listener
        } catch (_: Exception) {
        }
    }

    private fun unregisterNsd() {
        val mgr = nsdManager
        val listener = nsdListener
        if (mgr != null && listener != null) {
            try {
                mgr.unregisterService(listener)
            } catch (_: Exception) {
            }
        }
        nsdManager = null
        nsdListener = null
    }

    private fun createNotificationChannel() {
        val mgr = getSystemService(NotificationManager::class.java) ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "WarpGrid LAN Server",
            NotificationManager.IMPORTANCE_LOW
        )
        mgr.createNotificationChannel(channel)
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, WarpGridLanService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("WarpGrid OpenAI LAN Server")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_upload_done)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Stop", stopIntent)
            .setOngoing(true)
            .build()
    }

    private fun startForegroundWithNotification(text: String) {
        val notification = buildNotification(text)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun updateNotification(text: String) {
        val mgr = getSystemService(NotificationManager::class.java) ?: return
        mgr.notify(NOTIFICATION_ID, buildNotification(text))
    }
}

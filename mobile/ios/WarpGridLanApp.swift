import Foundation
import Security
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import WarpGridMobile
import Darwin

private enum WGPalette {
    static let bg = Color(red: 11/255, green: 15/255, blue: 23/255)
    static let card = Color(red: 19/255, green: 27/255, blue: 41/255)
    static let cardBorder = Color(red: 34/255, green: 48/255, blue: 71/255)
    static let inputBg = Color(red: 13/255, green: 20/255, blue: 32/255)
    static let cyan = Color(red: 56/255, green: 189/255, blue: 248/255)
    static let emerald = Color(red: 16/255, green: 185/255, blue: 129/255)
    static let amber = Color(red: 245/255, green: 158/255, blue: 11/255)
    static let red = Color(red: 239/255, green: 68/255, blue: 68/255)
    static let textPrimary = Color(red: 248/255, green: 250/255, blue: 252/255)
    static let textSecondary = Color(red: 148/255, green: 163/255, blue: 184/255)
    static let textMuted = Color(red: 100/255, green: 116/255, blue: 139/255)
}

final class WarpGridLanController: ObservableObject {
    @Published var modelPath: String = ""
    @Published var portText: String = "8000"
    @Published var maxSeqText: String = "8192"
    @Published var maxSlots: Int = 2
    @Published var isRunning: Bool = false
    @Published var isLoading: Bool = false
    @Published var lanUrl: String = ""
    @Published var apiKey: String = ""
    @Published var statusLine: String = "Idle"

    @Published var decodeTps: Double = 0.0
    @Published var prefillTps: Double = 0.0
    @Published var activeRequests: Int = 0
    @Published var totalRequests: Int = 0
    @Published var rssMb: Double = 0.0
    @Published var kvMb: Double = 0.0
    @Published var availMb: Double = 0.0
    @Published var backendLabel: String = "idle"
    @Published var modelName: String = ""

    private let workQueue = DispatchQueue(label: "com.warpgrid.ios.server", qos: .userInitiated)
    private var bonjourService: NetService?
    private var pollTimer: Timer?
    private var memObserver: NSObjectProtocol?
    private var thermalObserver: NSObjectProtocol?

    init() {
        _ = wg_mobile_init()
        apiKey = Self.generateBearerToken() ?? ""
        installSystemObservers()
        startPolling()
    }

    deinit {
        pollTimer?.invalidate()
        if let o = memObserver { NotificationCenter.default.removeObserver(o) }
        if let o = thermalObserver { NotificationCenter.default.removeObserver(o) }
        bonjourService?.stop()
        bonjourService = nil
        if wg_mobile_server_is_running() != 0 {
            wg_mobile_server_stop()
        }
        if wg_mobile_is_loaded() != 0 {
            wg_mobile_unload()
        }
        DispatchQueue.main.async {
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    func importModel(from url: URL) {
        workQueue.async {
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            do {
                let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
                let modelsDir = docs.appendingPathComponent("models", isDirectory: true)
                try FileManager.default.createDirectory(at: modelsDir, withIntermediateDirectories: true)
                let filename = url.lastPathComponent.isEmpty ? "imported.gguf" : url.lastPathComponent
                let dst = modelsDir.appendingPathComponent(filename)
                let tmp = modelsDir.appendingPathComponent(".\(UUID().uuidString).tmp")
                try FileManager.default.copyItem(at: url, to: tmp)
                if FileManager.default.fileExists(atPath: dst.path) {
                    _ = try FileManager.default.replaceItemAt(dst, withItemAt: tmp)
                } else {
                    try FileManager.default.moveItem(at: tmp, to: dst)
                }
                DispatchQueue.main.async {
                    self.modelPath = dst.path
                    self.statusLine = "Imported \(filename)"
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusLine = "Import failed: \(error.localizedDescription)"
                }
            }
        }
    }

    func startServer() {
        let path = modelPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let port = Int32(portText) ?? 8000
        let maxSeq = Int32(maxSeqText) ?? 8192
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let key = trimmedKey.isEmpty ? Self.generateBearerToken() : trimmedKey else {
            DispatchQueue.main.async {
                self.statusLine = "Error: failed to generate secure bearer token"
                self.isRunning = false
                self.isLoading = false
            }
            return
        }

        DispatchQueue.main.async {
            self.apiKey = key
            self.isLoading = true
            self.statusLine = "Loading model..."
            UIApplication.shared.isIdleTimerDisabled = true
        }

        workQueue.async {
            wg_mobile_clear_memory_pressure()
            let loadRc = path.withCString { cPath in
                wg_mobile_load_model(cPath, maxSeq, 0, 0, 1)
            }
            if loadRc != WG_MOBILE_OK {
                let err = String(cString: wg_mobile_last_error())
                DispatchQueue.main.async {
                    self.statusLine = "Load failed (\(loadRc)): \(err)"
                    self.isRunning = false
                    self.isLoading = false
                    UIApplication.shared.isIdleTimerDisabled = false
                }
                return
            }

            let slots = Int32(max(1, self.maxSlots))
            let startRc = "0.0.0.0".withCString { cHost in
                key.withCString { cKey in
                    wg_mobile_server_start(cHost, port, cKey, slots)
                }
            }
            if startRc != WG_MOBILE_OK {
                let err = String(cString: wg_mobile_last_error())
                wg_mobile_unload()
                DispatchQueue.main.async {
                    self.statusLine = "Server start failed (\(startRc)): \(err)"
                    self.isRunning = false
                    self.isLoading = false
                    UIApplication.shared.isIdleTimerDisabled = false
                }
                return
            }

            let boundPort = Self.parseBoundPort(fallback: port)
            let ip = Self.resolveLanIpv4()
            let url = "http://\(ip):\(boundPort)/v1"
            DispatchQueue.main.async {
                self.lanUrl = url
                self.isRunning = true
                self.isLoading = false
                self.statusLine = "Serving on \(url)"
                self.publishBonjour(port: boundPort)
            }
        }
    }

    func stopServer() {
        DispatchQueue.main.async {
            self.bonjourService?.stop()
            self.bonjourService = nil
            UIApplication.shared.isIdleTimerDisabled = false
        }
        workQueue.async {
            if wg_mobile_server_is_running() != 0 {
                wg_mobile_server_stop()
            }
            if wg_mobile_is_loaded() != 0 {
                wg_mobile_unload()
            }
            DispatchQueue.main.async {
                self.isRunning = false
                self.isLoading = false
                self.lanUrl = ""
                self.statusLine = "Stopped"
            }
        }
    }

    private func publishBonjour(port: Int32) {
        bonjourService?.stop()
        let name = "WarpGrid-\(UIDevice.current.name.replacingOccurrences(of: " ", with: "-"))"
        let svc = NetService(domain: "local.", type: "_openai._tcp.", name: name, port: port)
        svc.publish()
        bonjourService = svc
    }

    private func installSystemObservers() {
        memObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            let action = wg_mobile_on_ios_memory_warning()
            if action == 3 {
                self?.stopServer()
            }
        }
        thermalObserver = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { _ in
            let level: Int32
            switch ProcessInfo.processInfo.thermalState {
            case .nominal: level = 0
            case .fair: level = 1
            case .serious: level = 3
            case .critical: level = 4
            @unknown default: level = 0
            }
            wg_mobile_set_thermal_state(level)
        }
    }

    private func startPolling() {
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            self.isRunning = (wg_mobile_server_is_running() != 0)
            var mDec = 0.0
            var mPre = 0.0
            if let mData = String(cString: wg_mobile_metrics_json()).data(using: .utf8),
               let m = try? JSONSerialization.jsonObject(with: mData) as? [String: Any] {
                mDec = (m["last_decode_tps"] as? Double) ?? 0.0
                mPre = (m["last_prefill_tps"] as? Double) ?? 0.0
                self.rssMb = (m["process_rss_mb"] as? Double) ?? 0.0
                self.kvMb = (m["kv_allocated_mb"] as? Double) ?? 0.0
                self.availMb = (m["ram_available_mb"] as? Double) ?? 0.0
                let bk = (m["backend"] as? String) ?? "idle"
                let isa = (m["cpu_isa"] as? String) ?? ""
                self.backendLabel = (bk == "cpu" && !isa.isEmpty) ? isa : bk
                self.modelName = (m["model_name"] as? String) ?? ""
            }
            if let sData = String(cString: wg_mobile_server_status_json()).data(using: .utf8),
               let s = try? JSONSerialization.jsonObject(with: sData) as? [String: Any] {
                self.activeRequests = (s["active_requests"] as? Int) ?? 0
                self.totalRequests = (s["total_requests"] as? Int) ?? 0
                let sDec = (s["last_decode_tps"] as? Double) ?? 0.0
                let sPre = (s["last_prefill_tps"] as? Double) ?? 0.0
                self.decodeTps = sDec > 0.0 ? sDec : mDec
                self.prefillTps = sPre > 0.0 ? sPre : mPre
            } else {
                self.decodeTps = mDec
                self.prefillTps = mPre
            }
        }
    }

    private static func generateBearerToken() -> String? {
        var bytes = [UInt8](repeating: 0, count: 16)
        let status = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        guard status == errSecSuccess else { return nil }
        return "wg-" + bytes.map { String(format: "%02x", $0) }.joined()
    }

    private static func parseBoundPort(fallback: Int32) -> Int32 {
        let raw = String(cString: wg_mobile_server_status_json())
        guard let data = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let p = obj["port"] as? Int, p > 0 else {
            return fallback
        }
        return Int32(p)
    }

    private static func resolveLanIpv4() -> String {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return "127.0.0.1" }
        defer { freeifaddrs(ifaddr) }
        var cur: UnsafeMutablePointer<ifaddrs>? = first
        while let ptr = cur {
            let iface = ptr.pointee
            if let addr = iface.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET) {
                let name = String(cString: iface.ifa_name)
                if name == "en0" || name == "en1" {
                    var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                    if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                        return String(cString: host)
                    }
                }
            }
            cur = iface.ifa_next
        }
        return "127.0.0.1"
    }
}

private struct CgLabDiamondShape: Shape {
    func path(in rect: CGRect) -> Path {
        let sx = rect.width / 340.25
        let sy = rect.height / 340.25
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: rect.minX + x * sx, y: rect.minY + y * sy)
        }
        var p = Path()
        p.move(to: pt(106.11, 98.98))
        p.addCurve(to: pt(234.13, 98.98), control1: pt(144.21, 126.91), control2: pt(196.03, 126.91))
        p.addCurve(to: pt(241.26, 106.11), control1: pt(238.83, 95.53), control2: pt(244.71, 101.40))
        p.addCurve(to: pt(241.26, 234.13), control1: pt(213.33, 144.21), control2: pt(213.33, 196.03))
        p.addCurve(to: pt(234.13, 241.26), control1: pt(244.71, 238.83), control2: pt(238.84, 244.71))
        p.addCurve(to: pt(106.11, 241.26), control1: pt(196.03, 213.33), control2: pt(144.21, 213.33))
        p.addCurve(to: pt(98.98, 234.13), control1: pt(101.41, 244.71), control2: pt(95.53, 238.84))
        p.addCurve(to: pt(98.98, 106.11), control1: pt(126.91, 196.03), control2: pt(126.91, 144.21))
        p.addCurve(to: pt(106.11, 98.98), control1: pt(95.53, 101.41), control2: pt(101.40, 95.53))
        p.closeSubpath()
        return p
    }
}

private struct CgLabDiamondMark: View {
    var size: CGFloat = 34
    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * (37.72 / 340.25))
                .fill(
                    LinearGradient(
                        colors: [
                            Color(red: 42/255, green: 53/255, blue: 122/255),
                            Color(red: 7/255, green: 17/255, blue: 36/255),
                            Color(red: 4/255, green: 182/255, blue: 138/255)
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
            CgLabDiamondShape()
                .stroke(
                    LinearGradient(
                        stops: [
                            .init(color: .white, location: 0.0),
                            .init(color: Color(red: 219/255, green: 247/255, blue: 240/255), location: 0.08),
                            .init(color: Color(red: 127/255, green: 229/255, blue: 202/255), location: 0.26),
                            .init(color: Color(red: 4/255, green: 204/255, blue: 152/255), location: 0.49),
                            .init(color: Color(red: 5/255, green: 111/255, blue: 113/255), location: 0.75),
                            .init(color: Color(red: 8/255, green: 16/255, blue: 73/255), location: 1.0)
                        ],
                        startPoint: .bottomLeading,
                        endPoint: .topTrailing
                    ),
                    style: StrokeStyle(lineWidth: size * (22.0 / 340.25), lineCap: .round, lineJoin: .round)
                )
        }
        .frame(width: size, height: size)
    }
}

private struct WGCard<Content: View>: View {
    let title: String
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title.uppercased())
                .font(.caption2.weight(.bold))
                .tracking(1.1)
                .foregroundColor(WGPalette.textMuted)
            content
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(WGPalette.card)
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(WGPalette.cardBorder, lineWidth: 1)
        )
        .cornerRadius(16)
    }
}

@main
struct WarpGridLanApp: App {
    @StateObject private var controller = WarpGridLanController()
    @State private var showImporter = false
    @State private var revealKey = true
    @State private var copiedBanner = ""

    var body: some Scene {
        WindowGroup {
            ZStack {
                WGPalette.bg.ignoresSafeArea()
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        headerView
                        kpiRow
                        runtimeCard
                        endpointCard
                        controlsCard
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 18)
                }
            }
            .preferredColorScheme(.dark)
            .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data]) { result in
                if case .success(let url) = result {
                    controller.importModel(from: url)
                }
            }
        }
    }

    private var headerView: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 10) {
                        CgLabDiamondMark(size: 34)
                        Text("WarpGrid")
                            .font(.system(size: 28, weight: .bold))
                            .foregroundColor(WGPalette.textPrimary)
                    }
                    Text("Mobile LAN OpenAI Runtime")
                        .font(.subheadline)
                        .foregroundColor(WGPalette.textSecondary)
                }
                Spacer()
                Text(controller.isRunning ? "● LIVE" : (controller.isLoading ? "● LOADING" : "● IDLE"))
                    .font(.caption.weight(.bold))
                    .foregroundColor(controller.isRunning ? WGPalette.emerald : (controller.isLoading ? WGPalette.amber : WGPalette.textSecondary))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(controller.isRunning ? WGPalette.emerald.opacity(0.16) : WGPalette.card)
                    .overlay(
                        Capsule().stroke(controller.isRunning ? WGPalette.emerald : WGPalette.cardBorder, lineWidth: 1)
                    )
                    .clipShape(Capsule())
            }
            Text("\(UIDevice.current.name) • iOS \(UIDevice.current.systemVersion) • \(controller.modelName.isEmpty ? "No model loaded" : controller.modelName)")
                .font(.caption)
                .foregroundColor(WGPalette.cyan)
        }
    }

    private var kpiRow: some View {
        HStack(spacing: 10) {
            kpiTile(label: "DECODE", value: String(format: "%.1f", controller.decodeTps), unit: "tok/s", accent: WGPalette.emerald)
            kpiTile(label: "PREFILL", value: String(format: "%.1f", controller.prefillTps), unit: "tok/s", accent: WGPalette.cyan)
            kpiTile(label: "REQUESTS", value: "\(controller.activeRequests)/\(controller.totalRequests)", unit: "act / tot", accent: WGPalette.textPrimary)
        }
    }

    private func kpiTile(label: String, value: String, unit: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.caption2.weight(.bold))
                .tracking(0.8)
                .foregroundColor(WGPalette.textMuted)
            Text(value)
                .font(.system(size: 20, weight: .bold, design: .monospaced))
                .foregroundColor(accent)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(unit)
                .font(.caption2)
                .foregroundColor(WGPalette.textSecondary)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(WGPalette.card)
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(WGPalette.cardBorder, lineWidth: 1))
        .cornerRadius(14)
    }

    private var runtimeCard: some View {
        let denom = max(1.0, controller.rssMb + controller.availMb)
        let frac = min(1.0, max(0.0, controller.rssMb / denom))
        return WGCard(title: "Runtime & Memory") {
            ProgressView(value: frac)
                .tint(frac > 0.75 ? WGPalette.red : (frac > 0.55 ? WGPalette.amber : WGPalette.emerald))
            Text(String(format: "RSS: %.0f MB • KV: %.0f MB • Avail: %.0f MB", controller.rssMb, controller.kvMb, controller.availMb))
                .font(.caption.monospaced())
                .foregroundColor(WGPalette.textSecondary)
            HStack(spacing: 8) {
                Text("Backend: \(controller.backendLabel)")
                    .font(.caption2.weight(.semibold))
                    .foregroundColor(WGPalette.textPrimary)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(WGPalette.inputBg)
                    .cornerRadius(8)
                Text("Bonjour _openai._tcp")
                    .font(.caption2.weight(.semibold))
                    .foregroundColor(controller.isRunning ? WGPalette.emerald : WGPalette.textMuted)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(WGPalette.inputBg)
                    .cornerRadius(8)
            }
        }
    }

    private var endpointCard: some View {
        WGCard(title: "OpenAI LAN Endpoint (0.0.0.0)") {
            HStack {
                Text(controller.lanUrl.isEmpty ? controller.statusLine : controller.lanUrl)
                    .font(.caption.monospaced())
                    .foregroundColor(WGPalette.textPrimary)
                    .lineLimit(2)
                    .textSelection(.enabled)
                Spacer()
                if !controller.lanUrl.isEmpty {
                    pillButton("Copy URL") {
                        UIPasteboard.general.string = controller.lanUrl
                        copiedBanner = "Copied URL"
                    }
                }
            }
            HStack {
                let shownKey = revealKey ? controller.apiKey : (String(controller.apiKey.prefix(7)) + "••••••••••••")
                Text(controller.apiKey.isEmpty ? "Key generated on start" : shownKey)
                    .font(.caption.monospaced())
                    .foregroundColor(WGPalette.textSecondary)
                    .lineLimit(1)
                    .textSelection(.enabled)
                Spacer()
                pillButton(revealKey ? "Hide" : "Show") { revealKey.toggle() }
                pillButton("Copy Key") {
                    UIPasteboard.general.string = controller.apiKey
                    copiedBanner = "Copied API Key"
                }
            }
            if !copiedBanner.isEmpty {
                Text(copiedBanner)
                    .font(.caption2)
                    .foregroundColor(WGPalette.emerald)
            }
        }
    }

    private var controlsCard: some View {
        WGCard(title: "Model & Server") {
            TextField("GGUF model path", text: $controller.modelPath)
                .font(.caption.monospaced())
                .foregroundColor(WGPalette.textPrimary)
                .autocapitalization(.none)
                .disableAutocorrection(true)
                .padding(10)
                .background(WGPalette.inputBg)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(WGPalette.cardBorder, lineWidth: 1))
                .cornerRadius(10)

            Button {
                showImporter = true
            } label: {
                Text("Import GGUF from Files...")
                    .font(.caption.weight(.semibold))
                    .foregroundColor(WGPalette.cyan)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 9)
                    .background(WGPalette.cyan.opacity(0.12))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(WGPalette.cyan.opacity(0.35), lineWidth: 1))
                    .cornerRadius(10)
            }

            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Port").font(.caption2).foregroundColor(WGPalette.textSecondary)
                    TextField("8000", text: $controller.portText)
                        .keyboardType(.numberPad)
                        .font(.subheadline.monospaced())
                        .padding(10)
                        .background(WGPalette.inputBg)
                        .cornerRadius(10)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("Max Context").font(.caption2).foregroundColor(WGPalette.textSecondary)
                    TextField("8192", text: $controller.maxSeqText)
                        .keyboardType(.numberPad)
                        .font(.subheadline.monospaced())
                        .padding(10)
                        .background(WGPalette.inputBg)
                        .cornerRadius(10)
                }
            }

            HStack(spacing: 8) {
                ForEach([("4K", "4096"), ("8K", "8192"), ("16K", "16384"), ("32K", "32768")], id: \.0) { label, val in
                    Button {
                        controller.maxSeqText = val
                    } label: {
                        Text(label)
                            .font(.caption2.weight(.bold))
                            .foregroundColor(controller.maxSeqText == val ? WGPalette.bg : WGPalette.cyan)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 7)
                            .background(controller.maxSeqText == val ? WGPalette.cyan : WGPalette.inputBg)
                            .cornerRadius(8)
                    }
                }
            }

            HStack(spacing: 8) {
                ForEach([("1 Slot", 1), ("2 Slots", 2), ("4 Slots", 4)], id: \.1) { label, val in
                    Button {
                        controller.maxSlots = val
                    } label: {
                        Text(label)
                            .font(.caption2.weight(.bold))
                            .foregroundColor(controller.maxSlots == val ? WGPalette.bg : WGPalette.cyan)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 7)
                            .background(controller.maxSlots == val ? WGPalette.cyan : WGPalette.inputBg)
                            .cornerRadius(8)
                    }
                }
            }

            Button {
                if controller.isRunning { controller.stopServer() } else { controller.startServer() }
            } label: {
                Text(controller.isRunning ? "Stop LAN Server" : "Start LAN Server (0.0.0.0)")
                    .font(.headline.weight(.bold))
                    .foregroundColor(controller.isRunning ? .white : Color(red: 4/255, green: 17/255, blue: 11/255))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                    .background(controller.isRunning ? WGPalette.red : WGPalette.emerald)
                    .cornerRadius(12)
            }
            .padding(.top, 4)
        }
    }

    private func pillButton(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.caption2.weight(.bold))
                .foregroundColor(WGPalette.cyan)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(WGPalette.cyan.opacity(0.14))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(WGPalette.cyan.opacity(0.35), lineWidth: 1))
                .cornerRadius(8)
        }
    }
}

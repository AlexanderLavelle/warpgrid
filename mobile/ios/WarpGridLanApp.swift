import Foundation
import Security
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import WarpGridMobile
import Darwin

final class WarpGridLanController: ObservableObject {
    @Published var modelPath: String = ""
    @Published var portText: String = "8000"
    @Published var maxSeqText: String = "4096"
    @Published var isRunning: Bool = false
    @Published var lanUrl: String = ""
    @Published var apiKey: String = ""
    @Published var statusLine: String = "Idle"
    @Published var metricsSummary: String = ""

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
        let maxSeq = Int32(maxSeqText) ?? 4096
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let key = trimmedKey.isEmpty ? Self.generateBearerToken() : trimmedKey else {
            DispatchQueue.main.async {
                self.statusLine = "Error: failed to generate secure bearer token"
                self.isRunning = false
            }
            return
        }

        DispatchQueue.main.async {
            self.apiKey = key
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
                    UIApplication.shared.isIdleTimerDisabled = false
                }
                return
            }

            let startRc = "0.0.0.0".withCString { cHost in
                key.withCString { cKey in
                    wg_mobile_server_start(cHost, port, cKey, 1)
                }
            }
            if startRc != WG_MOBILE_OK {
                let err = String(cString: wg_mobile_last_error())
                wg_mobile_unload()
                DispatchQueue.main.async {
                    self.statusLine = "Server start failed (\(startRc)): \(err)"
                    self.isRunning = false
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
        pollTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            let mJson = String(cString: wg_mobile_metrics_json())
            let sJson = String(cString: wg_mobile_server_status_json())
            self.metricsSummary = "Metrics: \(mJson)\nServer: \(sJson)"
            self.isRunning = (wg_mobile_server_is_running() != 0)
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

@main
struct WarpGridLanApp: App {
    @StateObject private var controller = WarpGridLanController()
    @State private var showImporter = false

    var body: some Scene {
        WindowGroup {
            NavigationView {
                Form {
                    Section(header: Text("Model & Server")) {
                        TextField("GGUF path", text: $controller.modelPath)
                            .autocapitalization(.none)
                            .disableAutocorrection(true)
                        Button("Import GGUF from Files...") {
                            showImporter = true
                        }
                        TextField("Port", text: $controller.portText)
                            .keyboardType(.numberPad)
                        TextField("Max Context", text: $controller.maxSeqText)
                            .keyboardType(.numberPad)
                        if controller.isRunning {
                            Button("Stop LAN Server") { controller.stopServer() }
                                .foregroundColor(.red)
                        } else {
                            Button("Start LAN Server (0.0.0.0)") { controller.startServer() }
                        }
                    }

                    Section(header: Text("LAN Connection")) {
                        Text("Status: \(controller.statusLine)")
                        if !controller.lanUrl.isEmpty {
                            Text("Base URL: \(controller.lanUrl)")
                                .textSelection(.enabled)
                        }
                        Text("API Key: \(controller.apiKey)")
                            .textSelection(.enabled)
                        Button("Copy API Key") {
                            UIPasteboard.general.string = controller.apiKey
                        }
                    }

                    Section(header: Text("Live Metrics")) {
                        Text(controller.metricsSummary)
                            .font(.caption.monospaced())
                    }
                }
                .navigationTitle("WarpGrid LAN")
                .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data]) { result in
                    if case .success(let url) = result {
                        controller.importModel(from: url)
                    }
                }
            }
        }
    }
}

// The app's state: the server, the models, the agent sessions it runs, and the other agents
// using the server (those saetta start registered from a terminal, src/instance.h).
import AppKit
import Foundation
import Observation
import ServiceManagement
import UserNotifications

enum Section: String, CaseIterable, Identifiable, Hashable {
    case overview, models, monitor, agents
    var id: String { rawValue }
    var title: String {
        switch self {
        case .overview: "Server"
        case .models: "Models"
        case .monitor: "Monitor"
        case .agents: "Agents"
        }
    }
    var symbol: String {
        switch self {
        case .overview: "bolt.horizontal"
        case .models: "shippingbox"
        case .monitor: "waveform.path.ecg"
        case .agents: "person.2"
        }
    }
}

enum Selection: Hashable {
    case section(Section)
    case session(UUID)
}

@MainActor @Observable
final class AppModel {
    static let shared = AppModel()

    let server = ServerController()
    let models = ModelsStore()
    let updater = Updater()
    var sessions: [AgentSession] = []
    var selection: Selection? = .section(.overview)
    var showNewSession = false
    /// A folder dropped on the window or the Dock icon, for the next new session.
    var pendingFolder: URL?

    init() {
        server.defaultContext = { [weak self] pack in
            self?.models.list?.models.first { $0.packArg == pack }?.ctx.flatMap { $0 > 0 ? $0 : nil }
        }
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
        // Development: SAETTA_APP_REPLAY=<events.jsonl>[:<folder>] opens a recorded Saetta Code
        // session, to work on the session view without a model loaded.
        if let spec = ProcessInfo.processInfo.environment["SAETTA_APP_REPLAY"] {
            let parts = spec.split(separator: ":", maxSplits: 1).map(String.init)
            let folder = parts.count > 1 ? URL(filePath: parts[1]) : URL(filePath: NSTemporaryDirectory())
            let s = AgentSession(replaying: .code, folder: folder)
            s.items.append(TranscriptItem(.user("Replace alpha with gamma in a.txt")))
            if let d = try? Data(contentsOf: URL(filePath: parts[0])) { s.ingest(d) }
            sessions.append(s)
            selection = .session(s.id)
        }
        if let show = ProcessInfo.processInfo.environment["SAETTA_APP_SHOW"], let sec = Section(rawValue: show) { selection = .section(sec) }
    }

    /// Agents using the server that the app did not start (their pids are not ours).
    var externalSessions: [StatusJSON.Session] {
        let ours = Set(sessions.compactMap(\.pid))
        return (server.status?.sessions ?? []).filter { !ours.contains($0.pid) }
    }

    func session(_ id: UUID) -> AgentSession? { sessions.first { $0.id == id } }

    func newSession(kind: AgentKind, folder: URL, approve: Bool, extraArgs: [String] = [], prompt: String = "", resume: String? = nil, at index: Int? = nil) {
        let s = AgentSession(kind: kind, folder: folder, approve: approve, extraArgs: extraArgs, resume: resume)
        s.onTurnEnd = { [weak self] s in self?.turnEnded(s) }
        s.launchArgs = (approve, extraArgs)
        if let index, index <= sessions.count { sessions.insert(s, at: index) } else { sessions.append(s) }
        selection = .session(s.id)
        noteFolder(folder, kind: kind)
        let p = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !p.isEmpty { s.send(p) }
    }

    /// Folders sessions started in, newest first, for the folder menu.
    var recentFolders: [URL] = (UserDefaults.standard.stringArray(forKey: "recentFolders") ?? [])
        .filter { FileManager.default.fileExists(atPath: $0) }.map { URL(filePath: $0) }

    func noteFolder(_ folder: URL, kind: AgentKind) {
        UserDefaults.standard.set(folder.path, forKey: "lastFolder")
        UserDefaults.standard.set(kind.rawValue, forKey: "lastAgent")
        recentFolders = [folder] + recentFolders.filter { $0.path != folder.path }.prefix(7)
        UserDefaults.standard.set(recentFolders.map(\.path), forKey: "recentFolders")
    }

    /// Starts the session again in its place: the same conversation (resume) or a fresh one.
    func restart(_ s: AgentSession, fresh: Bool) {
        let i = sessions.firstIndex { $0.id == s.id }
        let resume = fresh ? nil : s.sessionFile
        s.stop()
        sessions.removeAll { $0.id == s.id }
        newSession(kind: s.kind, folder: s.folder, approve: s.launchArgs.approve, extraArgs: s.launchArgs.extra, resume: resume, at: i)
    }

    /// Ends the session here and opens the same conversation in the person's terminal.
    func continueInTerminal(_ s: AgentSession) {
        let args = s.resumeArgs + (s.kind == .code && s.launchArgs.approve ? ["--approve"] : [])
        let term = UserDefaults.standard.string(forKey: "terminalApp") ?? "Terminal"
        s.stop()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
            do {
                try TerminalLauncher.open(s.kind, folder: s.folder, app: term, args: args)
            } catch {
                self?.server.lastError = error.localizedDescription
            }
        }
        sessions.removeAll { $0.id == s.id }
        if selection == .session(s.id) { selection = .section(.agents) }
    }

    func close(_ s: AgentSession) {
        s.stop()
        sessions.removeAll { $0.id == s.id }
        if selection == .session(s.id) { selection = .section(.agents) }
    }

    private func turnEnded(_ s: AgentSession) {
        guard !NSApp.isActive || selection != .session(s.id) else { return }
        let c = UNMutableNotificationContent()
        c.title = "\(s.kind.title) in \(s.title)"
        switch s.state {
        case .exited(let code): c.body = code == 0 ? "The session ended." : "The session ended with an error."
        default: c.body = "Finished its turn and is waiting for you."
        }
        c.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: s.id.uuidString, content: c, trigger: nil))
    }

    // MARK: launch at login

    var launchAtLogin: Bool {
        get { SMAppService.mainApp.status == .enabled }
        set {
            do {
                if newValue { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
            } catch {
                server.lastError = error.localizedDescription
            }
        }
    }
}

extension AgentSession {
    /// The pid of the `saetta start` process this session runs (it registers under that pid).
    var pid: Int32? { processID }
}

/// Checks GitHub for a newer release of Saetta.app, as `saetta update` does for the binary:
/// the latest release's tag against this app's version, then the DMG asset and its .sha256.
/// The DMG is downloaded only when the user asks, checked against its published SHA-256, and
/// opened in Finder so the user drags the new app over the old one.
@MainActor @Observable
final class Updater {
    var latest: String?
    var notes: String?
    var checking = false
    var message: String?
    private var dmgURL: URL?
    private var shaURL: URL?

    static let repo = "antonellof/saetta"
    var current: String { Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0" }
    var updateAvailable: Bool { latest.map { Self.newer($0, than: current) } ?? false }

    nonisolated static func newer(_ a: String, than b: String) -> Bool {
        let pa = a.split(separator: ".").map { Int($0) ?? 0 }, pb = b.split(separator: ".").map { Int($0) ?? 0 }
        for i in 0..<max(pa.count, pb.count) {
            let x = i < pa.count ? pa[i] : 0, y = i < pb.count ? pb[i] : 0
            if x != y { return x > y }
        }
        return false
    }

    func check() async {
        checking = true
        defer { checking = false }
        struct Release: Decodable {
            struct Asset: Decodable { var name: String; var browser_download_url: URL }
            var tag_name: String
            var body: String?
            var assets: [Asset]
        }
        var req = URLRequest(url: URL(string: "https://api.github.com/repos/\(Self.repo)/releases/latest")!)
        req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        req.setValue("Saetta.app", forHTTPHeaderField: "User-Agent")
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else { message = "GitHub did not answer"; return }
            let r = try JSONDecoder().decode(Release.self, from: data)
            latest = r.tag_name.hasPrefix("v") ? String(r.tag_name.dropFirst()) : r.tag_name
            notes = r.body
            dmgURL = r.assets.first { $0.name == "Saetta.dmg" }?.browser_download_url
            shaURL = r.assets.first { $0.name == "Saetta.dmg.sha256" }?.browser_download_url
            message = updateAvailable ? (dmgURL == nil ? "Saetta \(latest!) has no app download yet." : nil) : "Saetta is up to date."
        } catch {
            message = error.localizedDescription
        }
    }

    func downloadAndOpen() async {
        guard let dmgURL, let shaURL else { return }
        message = "Downloading…"
        do {
            let (shaData, _) = try await URLSession.shared.data(from: shaURL)
            let want = String(decoding: shaData, as: UTF8.self).split(separator: " ").first.map(String.init) ?? ""
            let (tmp, _) = try await URLSession.shared.download(from: dmgURL)
            let got = try await Task.detached { try SHA256File.hex(of: tmp) }.value
            guard !want.isEmpty, got == want.lowercased() else {
                message = "The download does not match its published checksum; not opened."
                try? FileManager.default.removeItem(at: tmp)
                return
            }
            let dest = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask)[0].appending(path: "Saetta-\(latest ?? "new").dmg")
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.moveItem(at: tmp, to: dest)
            NSWorkspace.shared.open(dest)
            message = "Opened \(dest.lastPathComponent): drag Saetta to Applications, then reopen it."
        } catch {
            message = error.localizedDescription
        }
    }
}

import CryptoKit

enum SHA256File {
    static func hex(of url: URL) throws -> String {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        var hasher = SHA256()
        while let chunk = try h.read(upToCount: 1 << 20), !chunk.isEmpty { hasher.update(data: chunk) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

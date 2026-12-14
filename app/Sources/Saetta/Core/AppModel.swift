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
    case terminal(UUID)
}

@MainActor @Observable
final class AppModel {
    static let shared = AppModel()

    let server = ServerController()
    let models = ModelsStore()
    let updater = Updater()
    var sessions: [AgentSession] = [] {
        didSet {
            unseen = unseen.filter { id in sessions.contains { $0.id == id } }
            // a session that went away leaves its project's tabs; a project with no tab left goes
            for p in projects {
                for case .agent(let id) in p.allTabs where !sessions.contains(where: { $0.id == id }) { p.remove(.agent(id)) }
            }
            for s in sessions where project(of: .agent(s.id)) == nil { project(for: s.folder).add(.agent(s.id)) }
            projects.removeAll { $0.allTabs.isEmpty }
        }
    }
    /// The project folders with sessions or terminals, in the order they were opened.
    var projects: [Project] = []

    func project(for folder: URL) -> Project {
        let k = folder.standardizedFileURL.path
        if let p = projects.first(where: { $0.id == k }) { return p }
        let p = Project(folder: folder)
        projects.append(p)
        return p
    }
    func project(of t: TabRef) -> Project? { projects.first { $0.contains(t) } }
    func terminal(_ id: UUID) -> (Project, TerminalTab)? {
        for p in projects { if let t = p.terminals[id] { return (p, t) } }
        return nil
    }

    /// A shell in the folder, as a tab of its project, shown.
    @discardableResult
    func newTerminal(in folder: URL, pane: Pane? = nil) -> TerminalTab {
        let p = project(for: folder)
        let t = p.newTerminal(font: AppFonts.nsCode(Prefs.string(Prefs.codeFont), size: Self.terminalFontSize), in: pane)
        selection = .terminal(t.id)
        return t
    }
    static var terminalFontSize: CGFloat {
        let v = UserDefaults.standard.double(forKey: "editorFontSize")
        return v > 0 ? v : 12
    }

    func closeTerminal(_ id: UUID) {
        guard let p = project(of: .terminal(id)) else { return }
        p.remove(.terminal(id))
        if p.allTabs.isEmpty { projects.removeAll { $0 === p } }
        if selection == .terminal(id) { selection = p.focused.current.map(\.selection) ?? .section(.agents) }
    }

    func closeAllTerminals() {
        projects.forEach { $0.closeAllTerminals() }
    }
    /// Opens the main window (SwiftUI's openWindow, kept by ContentView) or brings it forward,
    /// and closes the menu bar popover: the popover is AppKit's and has no scene to open from.
    var openMainAction: (() -> Void)?
    var closeMenuBar: (() -> Void)?
    func showMainWindow() {
        closeMenuBar?()
        if let w = NSApp.windows.first(where: { $0.identifier?.rawValue == "main" || $0.frameAutosaveName == "main" }) {
            w.makeKeyAndOrderFront(nil)
        } else {
            openMainAction?()
        }
        NSApp.activate()
    }

    /// The main window's width and the sidebar's, as laid out: a project gives up its panel,
    /// then the sidebar, when its panes would not fit beside them (ProjectLayout).
    var windowWidth: CGFloat = 1100 {
        didSet { if !sidebarSqueezed { sidebarForced = false } }
    }
    /// Not observed: it changes during a divider drag, inside a layout pass, and a view that
    /// read it would re-render and show or hide a column in that same pass, a layout loop
    /// AppKit stops with an exception. Read again on the next window resize or toggle.
    @ObservationIgnored var sidebarWidth: CGFloat = 230
    /// The sidebar hidden by the user (its toolbar button, ⌃⌘S).
    var sidebarHidden = false
    /// The sidebar shown by the user while squeezed: the panes go narrower, down to
    /// ProjectLayout.floor, until the window has room again.
    var sidebarForced = false
    /// The width the selected project's panes and editor need, 0 for the other views.
    var detailMinWidth: CGFloat {
        switch selection {
        case .session(let id): project(of: .agent(id)).map(projectMinWidth) ?? 0
        case .terminal(let id): project(of: .terminal(id)).map(projectMinWidth) ?? 0
        default: 0
        }
    }
    private func projectMinWidth(_ p: Project) -> CGFloat {
        let files = workspaceStore[p.folder.standardizedFileURL.path]?.openFiles.isEmpty == false
        return ProjectLayout.content(panes: p.panes.count, editor: files)
    }
    /// No room for the sidebar beside the project's panes: it hides until the window widens.
    var sidebarSqueezed: Bool { ProjectLayout.squeezed(window: windowWidth, sidebar: sidebarWidth, content: detailMinWidth) }
    var sidebarShown: Bool { !sidebarHidden && (!sidebarSqueezed || sidebarForced) }
    /// The sidebar's toolbar button and menu item.
    func setSidebar(shown: Bool) {
        sidebarHidden = !shown
        sidebarForced = shown && sidebarSqueezed
    }

    var selection: Selection? = .section(.overview) {
        didSet { if case .session(let id) = selection { unseen.remove(id) } }
    }
    /// Sessions whose turn ended while nobody looked: a dot in the sidebar, the Dock badge.
    var unseen: Set<UUID> = [] {
        didSet {
            let n = unseen.count
            NSApp?.dockTile.badgeLabel = Prefs.bool(Prefs.dockBadge) && n > 0 ? "\(n)" : nil
        }
    }
    var showNewSession = false
    /// The session whose name is being edited in the sidebar.
    var renamingSession: UUID?
    /// The first-run setup (Views/OnboardingView.swift): on first launch, and from Quick Setup.
    /// Development: SAETTA_APP_ONBOARDING=<step> opens it on that step (welcome, model, ...).
    var showOnboarding = !UserDefaults.standard.bool(forKey: Prefs.onboarded) || ProcessInfo.processInfo.environment["SAETTA_APP_ONBOARDING"] != nil
    var onboardingStep = ProcessInfo.processInfo.environment["SAETTA_APP_ONBOARDING"].flatMap { s in
        OnboardingView.Step.allCases.first { $0.title.lowercased() == s.lowercased() }
    } ?? .welcome
    /// A folder dropped on the window or the Dock icon, for the next new session.
    var pendingFolder: URL?

    init() {
        Prefs.register()
        server.defaultContext = { [weak self] pack in
            self?.models.list?.models.first { $0.packArg == pack }?.ctx.flatMap { $0 > 0 ? $0 : nil }
        }
        // asked in the setup's Settings step on first run, where the reason is on screen
        if Prefs.bool(Prefs.onboarded) {
            UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
        }
        if Prefs.bool(Prefs.autoCheckUpdates) {
            Task { [updater] in
                await updater.check()
                if updater.updateAvailable, let v = updater.latest {
                    let c = UNMutableNotificationContent()
                    c.title = "Saetta \(v) is available"
                    c.body = "Settings, Updates downloads it."
                    AppModel.notify(c, id: "update")
                }
            }
        }
        // coming back to the window counts as seeing the session it shows
        NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                if let self, case .session(let id) = self.selection { self.unseen.remove(id) }
            }
        }
        // Development: SAETTA_APP_REPLAY=<events.jsonl>[:<folder>] opens a recorded Saetta Code
        // session, to work on the session view without a model loaded.
        if let spec = ProcessInfo.processInfo.environment["SAETTA_APP_REPLAY"] {
            let parts = spec.split(separator: ":", maxSplits: 1).map(String.init)
            let folder = parts.count > 1 ? URL(filePath: parts[1]) : URL(filePath: NSTemporaryDirectory())
            let kind = ProcessInfo.processInfo.environment["SAETTA_APP_REPLAY_KIND"].flatMap(AgentKind.init(rawValue:)) ?? .code
            let s = AgentSession(replaying: kind, folder: folder)
            s.items.append(TranscriptItem(.user("Replace alpha with gamma in a.txt")))
            if let d = try? Data(contentsOf: URL(filePath: parts[0])) { s.ingest(d) }
            sessions.append(s)
            selection = .session(s.id)
            // SAETTA_APP_OPEN=<path>[,<path>...] opens those files of the folder in the editor
            if let open = ProcessInfo.processInfo.environment["SAETTA_APP_OPEN"] {
                let w = workspace(for: folder)
                for p in open.split(separator: ",") { w.open(String(p)); w.reveal(String(p)) }
                UserDefaults.standard.set("files", forKey: "inspectorTab")
            }
        }
        // Development: SAETTA_APP_START=<agent>:<folder>[:<prompt>] starts a session as the Start
        // button does (the server too, when none runs), once the first status has been read;
        // several, separated by "|", start one after the other, and SAETTA_APP_SELECT=<n> shows
        // the n-th (from 0) once they all run. SAETTA_APP_START_ARGS adds the agent's own
        // arguments (space separated).
        if let specs = ProcessInfo.processInfo.environment["SAETTA_APP_START"] {
            let env = ProcessInfo.processInfo.environment
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(3))
                for spec in specs.split(separator: "|") {
                    let p = spec.split(separator: ":", maxSplits: 2).map(String.init)
                    // "terminal:<folder>" opens a terminal there instead of an agent
                    if p.count >= 2, p[0] == "terminal" { _ = self.newTerminal(in: URL(filePath: p[1])); continue }
                    guard p.count >= 2, let kind = AgentKind(rawValue: p[0]) else { continue }
                    if let e = self.startSession(.init(kind: kind, folder: URL(filePath: p[1]), approve: false, extraArgs: (env["SAETTA_APP_START_ARGS"] ?? "").split(separator: " ").map(String.init), prompt: p.count > 2 ? p[2] : "")) {
                        NSLog("SAETTA_APP_START: %@", e)
                    }
                    try? await Task.sleep(for: .seconds(1))
                }
                if let n = env["SAETTA_APP_SELECT"].flatMap(Int.init), n < self.sessions.count {
                    self.selection = .session(self.sessions[n].id)
                    // SAETTA_APP_TERMINAL=<command>: a terminal in that session, running the command
                    if let cmd = env["SAETTA_APP_TERMINAL"] {
                        let proj = self.project(for: self.sessions[n].folder)
                        let t = self.newTerminal(in: self.sessions[n].folder, pane: env["SAETTA_APP_SPLIT"] != nil ? proj.splitRight(nil) : nil)
                        if !cmd.isEmpty {
                            try? await Task.sleep(for: .seconds(1.5))
                            t.view.send(txt: cmd + "\r")
                        }
                    }
                }
            }
        }
        if let show = ProcessInfo.processInfo.environment["SAETTA_APP_SHOW"], let sec = Section(rawValue: show) { selection = .section(sec) }
    }

    /// Stops the server, asking first when agent sessions use it (the app's and those started
    /// in a terminal): stopping it ends their turns and leaves them without a model.
    func stopServerAsking() {
        let ours = sessions.filter(\.isRunning).count, theirs = externalSessions.count
        if ours + theirs > 0 {
            let a = NSAlert()
            a.messageText = "Stop the server?"
            var who: [String] = []
            if ours > 0 { who.append("\(ours) session\(ours == 1 ? "" : "s") in this window") }
            if theirs > 0 { who.append("\(theirs) started in a terminal") }
            a.informativeText = "Agents are using it (" + who.joined(separator: ", ") + "). They lose the model until it starts again, and a turn in progress stops."
            a.addButton(withTitle: "Stop Server")
            a.addButton(withTitle: "Cancel")
            a.buttons.first?.hasDestructiveAction = true
            guard a.runModal() == .alertFirstButtonReturn else { return }
        }
        Task { await server.stop() }
    }

    /// Agents using the server that the app did not start (their pids are not ours).
    var externalSessions: [StatusJSON.Session] {
        let ours = Set(sessions.compactMap(\.pid))
        return (server.status?.sessions ?? []).filter { !ours.contains($0.pid) }
    }

    func session(_ id: UUID) -> AgentSession? { sessions.first { $0.id == id } }

    /// Whether a window session of this agent has a running model to join: the server, or for
    /// Saetta Code a Saetta Code holding the model in its process (it shares it).
    func canJoin(_ kind: AgentKind) -> Bool {
        if server.isUp { return true }
        guard kind == .code, let ip = server.status?.inproc, ip.state == "serving" else { return false }
        return !windowHoldsModel
    }

    /// A session of this window that ended up holding the model itself (its holder quit while it
    /// was joined, and it loaded the model for itself: no one can join that one).
    var windowHoldsModel: Bool {
        guard let ip = server.status?.inproc else { return false }
        return sessions.contains { s in s.processID.map { ProcessInfoReader.descends(ip.pid, from: $0) } ?? false }
    }

    @discardableResult
    func newSession(kind: AgentKind, folder: URL, approve: Bool, extraArgs: [String] = [], prompt: String = "", resume: String? = nil, at index: Int? = nil, replacing: UUID? = nil, pane: Pane? = nil) -> AgentSession {
        let s = AgentSession(kind: kind, folder: folder, approve: approve, extraArgs: extraArgs, resume: resume)
        s.onTurnEnd = { [weak self] s in self?.turnEnded(s) }
        s.onNeedsYou = { [weak self] s in self?.needsYou(s) }
        s.launchArgs = (approve, extraArgs)
        let proj = project(for: folder)
        if !(replacing.map { proj.replace(.agent($0), with: .agent(s.id)) } ?? false) { proj.add(.agent(s.id), to: pane) }
        if let index, index <= sessions.count { sessions.insert(s, at: index) } else { sessions.append(s) }
        selection = .session(s.id)
        noteFolder(folder, kind: kind)
        let p = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !p.isEmpty { s.send(p) }
        return s
    }

    /// The project folders open in the Files pane and the editor, by path: shared by the
    /// sessions in one folder, kept while the app runs.
    @ObservationIgnored private var workspaceStore: [String: Workspace] = [:]
    func workspace(for folder: URL) -> Workspace {
        let k = folder.standardizedFileURL.path
        if let w = workspaceStore[k] { return w }
        let w = Workspace(folder: folder)
        workspaceStore[k] = w
        return w
    }
    @ObservationIgnored private var githubStore: [String: GitHubRepo] = [:]
    func github(for folder: URL) -> GitHubRepo {
        let k = folder.standardizedFileURL.path
        if let g = githubStore[k] { return g }
        let g = GitHubRepo(folder: folder)
        githubStore[k] = g
        return g
    }
    var unsavedFiles: [OpenFile] { workspaceStore.values.flatMap(\.dirtyFiles) }

    /// A session asked for while no model was running: the app started the server for it, and
    /// it opens once the server answers /health (launchQueued, called as the status changes).
    struct QueuedStart { var kind: AgentKind; var folder: URL; var approve: Bool; var extraArgs: [String]; var prompt: String }
    var queuedStart: QueuedStart?

    /// Opens the session now when a model runs, else starts the server with the default pack and
    /// queues it. Returns why it cannot, for the start panel.
    @discardableResult
    /// Opens the new-session sheet with this agent picked (the server page's next step).
    func proposeAgent(_ kind: AgentKind) {
        UserDefaults.standard.set(kind.rawValue, forKey: "lastAgent")
        showNewSession = true
    }

    func startSession(_ q: QueuedStart) -> String? {
        if canJoin(q.kind) {
            newSession(kind: q.kind, folder: q.folder, approve: q.approve, extraArgs: q.extraArgs, prompt: q.prompt)
            return nil
        }
        if q.kind == .code && windowHoldsModel { return "A session in this window holds the model: close it first." }
        if server.status?.inproc != nil { return "Saetta Code is running the model in its own process: close it, or start Saetta Code to share it." }
        guard let pack = models.defaultPack else { return "No model downloaded yet: get one on the Models page." }
        queuedStart = q
        noteFolder(q.folder, kind: q.kind)
        if !server.isUp { server.start(pack: pack.packArg) }
        return nil
    }

    func launchQueued() {
        guard let q = queuedStart else { return }
        guard canJoin(q.kind), server.healthy || !server.isUp else { return }
        queuedStart = nil
        newSession(kind: q.kind, folder: q.folder, approve: q.approve, extraArgs: q.extraArgs, prompt: q.prompt)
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
        let n = newSession(kind: s.kind, folder: s.folder, approve: s.launchArgs.approve, extraArgs: s.launchArgs.extra, resume: resume, at: i, replacing: s.id)
        sessions.removeAll { $0.id == s.id }
        n.customName = s.customName
        if !fresh { n.autoName = s.autoName }
    }

    /// Switches the server to another pack, for every agent on it. The window's sessions are
    /// stopped first and started again on their conversations once the new model serves, so each
    /// one is told the new model and its context (an agent left running would keep the old ones).
    var switchingModel: String?
    func switchServerModel(to pack: String) {
        let running = sessions.filter(\.isRunning).map { s -> (AgentSession, Int) in (s, sessions.firstIndex { $0.id == s.id } ?? 0) }
        let shown: UUID? = { if case .session(let id) = selection { id } else { nil } }()
        for (s, _) in running { s.stop() }
        switchingModel = models.list?.models.first { $0.packArg == pack }.map { $0.title ?? $0.name } ?? pack
        Task {
            await server.switchTo(pack: pack)
            for _ in 0..<1200 where !server.isUp {
                if case .failed = server.phase { break }
                try? await Task.sleep(for: .milliseconds(500))
            }
            switchingModel = nil
            guard server.isUp else { return }
            try? await Task.sleep(for: .seconds(1))
            var reselect: Selection? = shown == nil ? selection : nil
            for (s, _) in running {
                let i = sessions.firstIndex { $0.id == s.id }
                newSession(kind: s.kind, folder: s.folder, approve: s.launchArgs.approve, extraArgs: s.launchArgs.extra, resume: s.sessionFile, at: i, replacing: s.id)
                sessions.removeAll { $0.id == s.id }
                if let new = sessions.first(where: { $0.folder == s.folder && $0.kind == s.kind && $0.items.isEmpty }), s.id == shown { reselect = .session(new.id) }
            }
            if let reselect { selection = reselect }
        }
    }

    /// The downloaded pack the server runs, if any.
    var currentPack: ModelList.Model? {
        guard let p = server.metrics?.pack, server.isUp else { return nil }
        return models.downloaded.first { $0.dir?.hasSuffix("/" + p) ?? false }
    }

    /// Ends the session here and opens the same conversation in the person's terminal.
    func continueInTerminal(_ s: AgentSession) {
        let args = s.terminalArgs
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
        let p = project(of: .agent(s.id))
        sessions.removeAll { $0.id == s.id }
        if selection == .session(s.id) {
            selection = p.flatMap { q in projects.contains { $0 === q } ? q.focused.current?.selection : nil } ?? .section(.agents)
        }
    }

    private func turnEnded(_ s: AgentSession) {
        // a session already closed or replaced (a model switch stops them all) is not news
        guard sessions.contains(where: { $0 === s }) else { return }
        let watching = NSApp.isActive && selection == .session(s.id)
        if !watching { unseen.insert(s.id) }
        if watching && Prefs.bool(Prefs.notifyOnlyAway) { return }
        let c = UNMutableNotificationContent()
        c.title = s.hasOwnName ? "\(s.kind.title): \(s.title)" : "\(s.kind.title) in \(s.title)"
        switch s.state {
        case .exited(let code):
            guard Prefs.bool(Prefs.notifyExit) else { return }
            c.body = code == 0 ? "The session ended." : "The session ended with an error."
        default:
            guard Prefs.bool(Prefs.notifyTurn) else { return }
            c.body = "Finished its turn and is waiting for you."
        }
        Self.notify(c, id: s.id.uuidString)
    }

    private func needsYou(_ s: AgentSession) {
        guard sessions.contains(where: { $0 === s }) else { return }
        let watching = NSApp.isActive && selection == .session(s.id)
        if !watching { unseen.insert(s.id) }
        guard Prefs.bool(Prefs.notifyApproval), !(watching && Prefs.bool(Prefs.notifyOnlyAway)), let a = s.pendingApproval else { return }
        let c = UNMutableNotificationContent()
        c.title = "\(s.kind.title) needs your approval: \(s.title)"
        let info = ToolInfo(name: a.tool, args: a.args)
        c.body = a.tool + (info.subject.isEmpty ? "" : ": " + info.subject)
        Self.notify(c, id: s.id.uuidString)
    }

    /// Posts a notification with the sound chosen in Settings.
    static func notify(_ c: UNMutableNotificationContent, id: String) {
        switch Prefs.string(Prefs.notifySound) {
        case "None": c.sound = nil
        case "Default", "": c.sound = .default
        case let name:
            c.sound = nil
            NSSound(named: NSSound.Name(name))?.play()
        }
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: id, content: c, trigger: nil))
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

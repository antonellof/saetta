import SwiftUI
import UserNotifications

/// The first-run setup: what this Mac can run, a model to download, the coding agents and how
/// they ask for approval, a few settings, then the server started and a first session. Opens
/// once on first launch, and again from Saetta > Quick Setup. Every step can be skipped: each
/// is also on its own page (Models, Agents, Settings).
struct OnboardingView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @AppStorage("onboarded") private var onboarded = false
    @State private var step: Step

    enum Step: Int, CaseIterable, Identifiable {
        case welcome, model, agents, settings, ready
        var id: Int { rawValue }
        var title: String {
            switch self {
            case .welcome: "Welcome"
            case .model: "Model"
            case .agents: "Agents"
            case .settings: "Settings"
            case .ready: "Ready"
            }
        }
        var symbol: String {
            switch self {
            case .welcome: "hand.wave"
            case .model: "cube"
            case .agents: "person.2"
            case .settings: "gearshape"
            case .ready: "checkmark.circle"
            }
        }
    }

    init(start: Step = .welcome) { _step = State(initialValue: start) }

    var body: some View {
        HStack(spacing: 0) {
            sidebar
            Divider()
            VStack(spacing: 0) {
                ScrollView {
                    Group {
                        switch step {
                        case .welcome: WelcomeStep()
                        case .model: ModelStep()
                        case .agents: AgentsStep()
                        case .settings: SettingsStep()
                        case .ready: ReadyStep { finish() }
                        }
                    }
                    .padding(28)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                Divider()
                footer
            }
        }
        .frame(width: 780, height: 560)
        // closed any other way (Escape): setup counts as seen, it does not come back each launch
        .onDisappear { if !onboarded { finish() } }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Image(systemName: "bolt.fill").font(.title2).foregroundStyle(.yellow)
                Text("Saetta").font(.title3.weight(.semibold))
            }
            .padding(.bottom, 18)
            ForEach(Step.allCases) { s in
                Button { step = s } label: {
                    HStack(spacing: 10) {
                        ZStack {
                            Circle().fill(s.rawValue < step.rawValue ? Color.accentColor : s == step ? Color.accentColor.opacity(0.2) : Color.secondary.opacity(0.15))
                                .frame(width: 22, height: 22)
                            if s.rawValue < step.rawValue {
                                Image(systemName: "checkmark").font(.system(size: 10, weight: .bold)).foregroundStyle(.white)
                            } else {
                                Text(verbatim: "\(s.rawValue + 1)").font(.caption.weight(.semibold)).foregroundStyle(s == step ? Color.accentColor : .secondary)
                            }
                        }
                        Text(s.title).fontWeight(s == step ? .semibold : .regular)
                        Spacer()
                    }
                    .padding(.vertical, 6)
                    .padding(.horizontal, 8)
                    .background(s == step ? Color.secondary.opacity(0.12) : .clear, in: .rect(cornerRadius: 8))
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
            }
            Spacer()
            Text("You can come back here from Saetta > Quick Setup.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(18)
        .frame(width: 200)
        .background(.background.secondary)
    }

    private var footer: some View {
        HStack {
            if step == .welcome {
                Button("Skip Setup") { finish() }
                    .help("Close the setup; Models, Agents and Settings each have their own page")
            } else {
                Button("Back") { step = Step(rawValue: step.rawValue - 1) ?? .welcome }
                    .keyboardShortcut(.leftArrow, modifiers: .command)
            }
            Spacer()
            if step != .ready {
                Button(step == .welcome ? "Get Started" : "Continue") { step = Step(rawValue: step.rawValue + 1) ?? .ready }
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
            } else {
                Button("Done") { finish() }
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private func finish() {
        onboarded = true
        // asked here when the Settings step was skipped, not at the next launch
        UNUserNotificationCenter.current().getNotificationSettings { s in
            if s.authorizationStatus == .notDetermined {
                UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
            }
        }
        dismiss()
    }
}

// MARK: steps

private struct StepHeader: View {
    let title: String
    let text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.largeTitle.weight(.semibold))
            Text(text).font(.title3).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(.bottom, 18)
    }
}

private struct WelcomeStep: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            StepHeader(title: "Welcome to Saetta",
                       text: "Coding agents on a model that runs on this Mac: nothing leaves it, and no account or API key is needed.")
            VStack(alignment: .leading, spacing: 12) {
                Point(symbol: "cube", title: "Download a model", text: "One pack, chosen for this Mac's memory. It stays on disk and starts in seconds.")
                Point(symbol: "person.2", title: "Pick your agents", text: "Saetta Code is built in. Claude Code, pi and opencode run on the same local model.")
                Point(symbol: "bolt", title: "Start working", text: "Open a project folder and say what to do. Changes, files and GitHub sit beside the chat.")
            }
            Divider().padding(.vertical, 4)
            if let l = app.models.list {
                HStack(spacing: 18) {
                    Fact(label: "Chip", value: l.chip)
                    Fact(label: "Memory", value: ByteCountFormatter.string(fromByteCount: Int64(l.ram_bytes), countStyle: .memory))
                    Fact(label: "Free disk", value: Fmt.bytes(l.free_disk_bytes))
                    Fact(label: "Models fit", value: "\(l.models.filter(\.fits).count) of \(l.models.count)")
                }
            } else if let e = app.models.lastError {
                Label(e, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            } else {
                HStack { ProgressView().controlSize(.small); Text("Checking this Mac…").foregroundStyle(.secondary) }
            }
            if CLI.binary == nil {
                Label("The saetta binary is missing from the app. Reinstall Saetta.app.", systemImage: "exclamationmark.octagon.fill")
                    .foregroundStyle(.red)
            }
        }
    }
}

private struct Point: View {
    let symbol: String, title: String, text: String
    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: symbol).font(.title2).foregroundStyle(Color.accentColor).frame(width: 30)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.headline)
                Text(text).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

private struct Fact: View {
    let label: String, value: String
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.callout.weight(.medium)).lineLimit(1)
        }
    }
}

private struct ModelStep: View {
    @Environment(AppModel.self) private var app
    @AppStorage(Prefs.preferredPack) private var preferredRaw = ""
    @AppStorage(Prefs.preferredPackDate) private var preferredDate = 0.0
    @State private var showAll = false

    private var list: [ModelList.Model] { app.models.list?.models ?? [] }
    /// The recommended pack, then the downloaded ones, then the rest that fit, smallest first.
    private var suggested: [ModelList.Model] {
        let fit = list.filter(\.fits)
        let top = fit.filter { $0.recommended } + fit.filter { $0.downloaded && !$0.recommended }
        return top + fit.filter { !top.contains($0) }.sorted { $0.disk_gb < $1.disk_gb }.prefix(max(0, 4 - top.count))
    }
    private var others: [ModelList.Model] { list.filter { m in !suggested.contains(m) } }
    /// What the server starts with: defaultPack, which follows the setup's choice until another
    /// pack is loaded (the @AppStorage values only make the view redraw when it changes).
    private var chosen: String { _ = (preferredRaw, preferredDate); return app.models.defaultPack?.packArg ?? "" }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StepHeader(title: "Choose a model",
                       text: "The recommended one is the best fit for this Mac. Downloads resume if they stop, and you can add others later on the Models page.")
            if let p = app.models.progress {
                DownloadBar(progress: p) { app.models.cancelDownload() }
            }
            if let e = app.models.lastError {
                Label(e, systemImage: "exclamationmark.triangle.fill").font(.callout).foregroundStyle(.orange)
            }
            if list.isEmpty {
                HStack { ProgressView().controlSize(.small); Text("Reading the model list…").foregroundStyle(.secondary) }
            }
            ForEach(suggested) { m in row(m) }
            if !others.isEmpty {
                DisclosureGroup(isExpanded: $showAll) {
                    VStack(spacing: 8) { ForEach(others) { m in row(m) } }.padding(.top, 8)
                } label: {
                    Text("All models (\(others.count) more)").font(.callout)
                }
                .padding(.top, 4)
            }
        }
    }

    private func row(_ m: ModelList.Model) -> some View {
        let usable = m.downloaded && m.fits
        let isChosen = usable && m.packArg == chosen
        let downloading = app.models.progress?.pack == m.download
        return HStack(alignment: .center, spacing: 12) {
            Image(systemName: isChosen ? "largecircle.fill.circle" : m.downloaded ? "circle" : "arrow.down.circle")
                .font(.title3)
                .foregroundStyle(isChosen ? Color.accentColor : .secondary)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(m.download ?? m.name).font(.headline)
                    if m.recommended { Badge(text: "Recommended", color: .accentColor) }
                    if m.downloaded { Badge(text: "Downloaded", color: .gitAdded) }
                }
                Text(m.title ?? "").font(.callout).foregroundStyle(.secondary).lineLimit(2)
                Text("\(Fmt.gb(m.disk_gb)) download · needs \(Fmt.gb(m.ram_gb)) of memory" + ((m.ctx ?? 0) > 0 ? " · \(Fmt.tokens(m.ctx ?? 0)) context" : ""))
                    .font(.caption).foregroundStyle(.tertiary)
            }
            Spacer(minLength: 8)
            if usable {
                if !isChosen { Button("Use") { Prefs.prefer(pack: m.packArg); preferredDate = Date().timeIntervalSince1970 } }
            } else if !m.fits {
                Text("Needs more memory").font(.caption).foregroundStyle(.secondary)
            } else if !m.room {
                Text("Not enough disk").font(.caption).foregroundStyle(.secondary)
            } else if downloading {
                ProgressView().controlSize(.small)
            } else {
                Button("Download") { app.models.startDownload(m, makeDefault: true) }
                .disabled(app.models.isDownloading)
                .help(app.models.isDownloading ? "One download at a time" : "Download \(Fmt.gb(m.disk_gb)) into \(app.models.list?.models_dir ?? "~/Models")")
            }
        }
        .padding(12)
        .background(isChosen ? Color.accentColor.opacity(0.08) : Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(isChosen ? Color.accentColor.opacity(0.5) : .clear))
        .contentShape(.rect)
        .onTapGesture { if usable { Prefs.prefer(pack: m.packArg); preferredDate = Date().timeIntervalSince1970 } }
    }
}

private struct Badge: View {
    let text: String, color: Color
    var body: some View {
        Text(text).font(.caption2.weight(.semibold)).foregroundStyle(color)
            .padding(.horizontal, 6).padding(.vertical, 1)
            .background(color.opacity(0.15), in: .capsule)
    }
}

private struct DownloadBar: View {
    let progress: ModelsStore.Progress
    let cancel: () -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("\(progress.phase): \(progress.pack)").font(.callout.weight(.medium))
                Spacer()
                Button("Stop", action: cancel).controlSize(.small)
                    .help("Stops the download; starting it again resumes it")
            }
            if let f = progress.fraction { ProgressView(value: f) } else { ProgressView().progressViewStyle(.linear) }
            if progress.need > 0 {
                Text("\(Fmt.bytes(progress.done)) of \(Fmt.bytes(progress.need))"
                     + (progress.rate > 0 ? " · \(Fmt.bytes(UInt64(progress.rate)))/s" : "")
                     + (progress.eta > 0 ? " · \(Fmt.duration(progress.eta)) left" : ""))
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(Color.accentColor.opacity(0.08), in: .rect(cornerRadius: 10))
    }
}

private struct AgentsStep: View {
    @AppStorage("lastAgent") private var lastAgent = AgentKind.code.rawValue
    @AppStorage("terminalApp") private var terminalApp = "Terminal"
    @AppStorage(Prefs.trustByDefault) private var trust = false
    @AppStorage("claudePermissionMode") private var claudeMode = "default"
    @State private var installed: [AgentKind: Bool] = [:]
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StepHeader(title: "Your coding agents",
                       text: "Every agent works on the same local model. Pick the one the start panel opens on, and install the others you want.")
            ForEach(AgentKind.allCases) { k in
                HStack(alignment: .top, spacing: 12) {
                    Image(systemName: lastAgent == k.rawValue ? "largecircle.fill.circle" : "circle")
                        .font(.title3)
                        .foregroundStyle(lastAgent == k.rawValue ? Color.accentColor : .secondary)
                        .help("Open the start panel on \(k.title)")
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 6) {
                            Label(k.title, systemImage: k.symbol).font(.headline)
                            if lastAgent == k.rawValue { Badge(text: "Default", color: .accentColor) }
                            if installed[k] == true { Badge(text: k == .code ? "Built in" : "Installed", color: .gitAdded) }
                            if !k.native { Badge(text: "Runs in \(terminalApp)", color: .secondary) }
                        }
                        Text(k.blurb).font(.callout).foregroundStyle(.secondary)
                        if k == .code {
                            Toggle("Trust new projects (load AGENTS.md, skills and MCP servers)", isOn: $trust).font(.callout)
                        }
                        if k == .claude && installed[k] == true {
                            Picker("Tools that need approval", selection: $claudeMode) {
                                Text("Ask in the window").tag("default")
                                Text("Allow file edits").tag("acceptEdits")
                                Text("Allow all").tag("bypassPermissions")
                            }
                            .font(.callout)
                            .frame(maxWidth: 360)
                        }
                        if installed[k] == false, let cmd = k.installCommand {
                            CommandBox(command: cmd).padding(.top, 2)
                            Button("Install in \(terminalApp)") {
                                do { try TerminalLauncher.run(cmd, in: nil, app: terminalApp) } catch { self.error = error.localizedDescription }
                            }
                            .help("Runs the official installer above in your terminal")
                        }
                    }
                    Spacer(minLength: 0)
                }
                .padding(12)
                .background(lastAgent == k.rawValue ? Color.accentColor.opacity(0.08) : Color.secondary.opacity(0.06), in: .rect(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(lastAgent == k.rawValue ? Color.accentColor.opacity(0.5) : .clear))
                .contentShape(.rect)
                .onTapGesture { lastAgent = k.rawValue }
            }
            HStack {
                if let error { Label(error, systemImage: "exclamationmark.triangle.fill").font(.caption).foregroundStyle(.orange) }
                Spacer()
                Button("Check Again") { check() }.help("Look for agents installed since this page opened")
            }
        }
        .onAppear { check() }
        // an installer finishing in the terminal is noticed when the app comes back
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in check() }
    }

    private func check() {
        for k in AgentKind.allCases { installed[k] = k.installed }
    }
}

private struct SettingsStep: View {
    @Environment(AppModel.self) private var app
    @AppStorage("stopServerOnQuit") private var stopServerOnQuit = false
    @AppStorage(Prefs.confirmQuit) private var confirmQuit = true
    @AppStorage(Prefs.notifyTurn) private var notifyTurn = true
    @AppStorage(Prefs.notifyApproval) private var notifyApproval = true
    @AppStorage(Prefs.autoCheckUpdates) private var autoCheck = true
    @AppStorage("terminalApp") private var terminalApp = "Terminal"
    @State private var atLogin = false
    @State private var notifications: UNAuthorizationStatus = .notDetermined

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StepHeader(title: "A few settings",
                       text: "Sensible defaults are set. Everything here is also in Settings (⌘,).")
            Form {
                SwiftUI.Section("Notifications") {
                    HStack {
                        Text(notificationText).foregroundStyle(.secondary)
                        Spacer()
                        switch notifications {
                        case .notDetermined:
                            Button("Allow Notifications") {
                                UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in
                                    Task { @MainActor in await readNotifications() }
                                }
                            }
                        case .denied:
                            Button("Open System Settings") {
                                NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.Notifications-Settings.extension")!)
                            }
                        default: EmptyView()
                        }
                    }
                    Toggle("When an agent finishes its turn", isOn: $notifyTurn)
                    Toggle("When an agent asks for approval", isOn: $notifyApproval)
                }
                SwiftUI.Section("Saetta") {
                    Toggle("Open Saetta at login", isOn: Binding(get: { atLogin }, set: { app.launchAtLogin = $0; atLogin = app.launchAtLogin }))
                    Toggle("Stop the server when Saetta quits", isOn: $stopServerOnQuit)
                        .help("Off: the model stays loaded, so the next start is instant")
                    Toggle("Ask before quitting while an agent is working", isOn: $confirmQuit)
                    Toggle("Check for updates when Saetta opens", isOn: $autoCheck)
                    Picker("Terminal for agents that run there", selection: $terminalApp) {
                        ForEach(TerminalLauncher.available(), id: \.self) { Text($0).tag($0) }
                    }
                }
            }
            .formStyle(.grouped)
            .scrollDisabled(true)
            .frame(height: 400)
        }
        .task {
            atLogin = app.launchAtLogin
            await readNotifications()
        }
    }

    private var notificationText: String {
        switch notifications {
        case .authorized, .provisional, .ephemeral: "Allowed"
        case .denied: "Turned off for Saetta in System Settings"
        default: "Not asked yet"
        }
    }

    private func readNotifications() async {
        notifications = await UNUserNotificationCenter.current().notificationSettings().authorizationStatus
    }
}

private struct ReadyStep: View {
    @Environment(AppModel.self) private var app
    @AppStorage("lastAgent") private var lastAgent = AgentKind.code.rawValue
    let done: () -> Void

    private var pack: ModelList.Model? { app.models.defaultPack }
    private var starting: Bool { [.starting, .loading].contains(app.server.phase) }
    private var serverTitle: String {
        if app.server.isUp { return "Server running" }
        if starting { return "Server starting: \(app.server.phase.label.lowercased())" }
        if case .failed = app.server.phase { return "The server did not start" }
        return "Server not started"
    }
    private var serverDetail: String? {
        if app.server.isUp { return "Port \(app.server.port)" }
        if case .failed(let why) = app.server.phase { return why }
        return nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            StepHeader(title: pack == nil ? "Almost ready" : "You're ready",
                       text: pack == nil ? "Download a model to start. You can finish setup now and come back to it." : "Start the server, then open a project and give the agent its first task.")
            Check(ok: pack != nil, title: pack.map { "Model: \($0.download ?? $0.name)" } ?? "No model downloaded yet",
                  detail: app.models.progress.map { p in "Downloading \(p.pack)" + (p.fraction.map { String(format: ", %.0f%%", $0 * 100) } ?? "") })
            Check(ok: true, title: "Agent: \(AgentKind(rawValue: lastAgent)?.title ?? "Saetta Code")", detail: nil)
            Check(ok: app.server.isUp, title: serverTitle, detail: serverDetail)
            HStack(spacing: 10) {
                if !app.server.isUp {
                    Button("Start the Server") { if let p = pack { app.server.start(pack: p.packArg) } }
                        .disabled(pack == nil || starting)
                }
                Button("Start a Session…") {
                    done()
                    app.selection = .section(.agents)
                    // after this sheet has gone: one sheet at a time on the window
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { app.showNewSession = true }
                }
                .buttonStyle(.borderedProminent)
                .help("Choose a project folder and an agent")
            }
            .controlSize(.large)
            .padding(.top, 6)
            Text("Tip: drop a folder on Saetta's window or Dock icon to start a session there. ⌘N starts one from anywhere.")
                .font(.callout).foregroundStyle(.secondary).padding(.top, 10)
        }
    }
}

private struct Check: View {
    let ok: Bool, title: String, detail: String?
    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: ok ? "checkmark.circle.fill" : "circle.dashed")
                .font(.title3)
                .foregroundStyle(ok ? Color.gitAdded : .secondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.headline)
                if let detail { Text(detail).font(.caption).foregroundStyle(.secondary) }
            }
        }
    }
}

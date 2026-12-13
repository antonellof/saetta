import SwiftUI
import UserNotifications

/// Settings (⌘,): each one maps to an option the server already has (docs/http-api.md, Server
/// options). They take effect the next time the server starts.
struct SettingsView: View {
    @Environment(AppModel.self) private var app
    @AppStorage("port") private var port = 8080
    @AppStorage("ctx") private var ctx = 0
    @AppStorage("conversations") private var conversations = 0
    @AppStorage("batch") private var batch = "default"
    @AppStorage("dspark") private var dspark = false
    @AppStorage("stopServerOnQuit") private var stopServerOnQuit = false
    @AppStorage("terminalApp") private var terminalApp = "Terminal"
    @AppStorage("settingsPane") private var pane = "general"
    @AppStorage(Prefs.confirmQuit) private var confirmQuit = true
    @AppStorage(Prefs.dockBadge) private var dockBadge = true
    @AppStorage(Prefs.autoCheckUpdates) private var autoCheck = true

    var body: some View {
        TabView(selection: $pane) {
            Tab("General", systemImage: "gearshape", value: "general") { general }
            Tab("Agents", systemImage: "person.2", value: "agents") { AgentSettings() }
            Tab("Chat", systemImage: "text.bubble", value: "chat") { ChatSettings() }
            Tab("Notifications", systemImage: "bell.badge", value: "notifications") { NotificationSettings() }
            Tab("Server", systemImage: "bolt.horizontal", value: "server") { server }
            Tab("Updates", systemImage: "arrow.down.circle", value: "updates") { updates }
        }
        .frame(width: 580, height: 560)
        .scenePadding()
    }

    private var server: some View {
        Form {
            TextField("Port", value: $port, format: .number.grouping(.never))
            Picker("Context", selection: $ctx) {
                Text("The model's default").tag(0)
                ForEach([32768, 65536, 131072, 262144, 1048576], id: \.self) { Text("\(Fmt.tokens($0)) tokens").tag($0) }
            }
            Picker("Conversations kept", selection: $conversations) {
                Text("Default (4)").tag(0)
                ForEach(1...8, id: \.self) { Text("\($0)").tag($0) }
            }
            Picker("Batched decoding", selection: $batch) {
                Text("Default (on for Qwen4-35B-A3B)").tag("default")
                Text("On").tag("on")
                Text("Off").tag("off")
            }
            Toggle("DSpark drafter for Inkling 2 Mini", isOn: $dspark)
            Text("The server listens on 127.0.0.1 only. Changes apply the next time it starts.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .formStyle(.grouped)
    }

    private var general: some View {
        Form {
            Toggle("Open Saetta at login", isOn: Binding(get: { app.launchAtLogin }, set: { app.launchAtLogin = $0 }))
            SwiftUI.Section("Quitting") {
                Toggle("Stop the server when Saetta quits", isOn: $stopServerOnQuit)
                Toggle("Ask before quitting while an agent is working", isOn: $confirmQuit)
            }
            SwiftUI.Section("Agents in your terminal") {
                Picker("Open them in", selection: $terminalApp) {
                    ForEach(TerminalLauncher.available(), id: \.self) { Text($0).tag($0) }
                }
                LabeledContent("Command", value: CLI.commandName)
                    .textSelection(.enabled)
                LabeledContent("saetta binary", value: CLI.binary?.path ?? "not found")
                    .textSelection(.enabled)
            }
            SwiftUI.Section("Dock") {
                Toggle("Count sessions that finished while you were away", isOn: $dockBadge)
                    .onChange(of: dockBadge) { _, _ in let u = app.unseen; app.unseen = u }
            }
        }
        .formStyle(.grouped)
    }

    private var updates: some View {
        Form {
            Toggle("Check for updates when Saetta opens", isOn: $autoCheck)
            LabeledContent("This version", value: app.updater.current)
            if let l = app.updater.latest { LabeledContent("Latest release", value: l) }
            HStack {
                Button("Check for Updates") { Task { await app.updater.check() } }
                    .disabled(app.updater.checking)
                if app.updater.updateAvailable {
                    Button("Download and Open") { Task { await app.updater.downloadAndOpen() } }
                        .buttonStyle(.borderedProminent)
                }
            }
            if let m = app.updater.message { Text(m).foregroundStyle(.secondary) }
        }
        .formStyle(.grouped)
    }
}

/// Defaults for each agent: what Orca and Deckard call default arguments, plus the choices the
/// start panel presets (Saetta Code's trust, Claude Code's permission mode).
struct AgentSettings: View {
    @AppStorage("lastAgent") private var lastAgent = AgentKind.code.rawValue
    @AppStorage(Prefs.trustByDefault) private var trust = false
    @AppStorage("claudePermissionMode") private var claudeMode = "default"
    @State private var installed: [AgentKind: Bool] = [:]

    var body: some View {
        Form {
            SwiftUI.Section {
                Picker("Start panel opens on", selection: $lastAgent) {
                    ForEach(AgentKind.allCases) { Text($0.title).tag($0.rawValue) }
                }
            } footer: {
                Text("It then remembers the agent you started last.").font(.caption).foregroundStyle(.secondary)
            }
            ForEach(AgentKind.allCases) { k in
                SwiftUI.Section {
                    ArgsField(kind: k)
                    if k == .code {
                        Toggle("Trust new projects (load AGENTS.md, skills, MCP servers)", isOn: $trust)
                    }
                    if k == .claude {
                        Picker("Tools that need approval, in the window", selection: $claudeMode) {
                            Text("Ask").tag("default")
                            Text("Allow file edits").tag("acceptEdits")
                            Text("Allow all").tag("bypassPermissions")
                        }
                        .help("Ask shows each request in the session for you to allow or deny; the others are Claude Code's --permission-mode")
                    }
                } header: {
                    HStack {
                        Label { Text(k.title) } icon: { AgentIcon(kind: k, size: 18) }
                        Spacer()
                        if installed[k] == false {
                            Text("not installed").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .formStyle(.grouped)
        .task {
            for k in AgentKind.allCases { installed[k] = k.installed }
        }
    }
}

/// One agent's default arguments, with the command they make.
struct ArgsField: View {
    let kind: AgentKind
    @AppStorage private var text: String

    init(kind: AgentKind) {
        self.kind = kind
        _text = AppStorage(wrappedValue: "", Prefs.argsKey(kind))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            LabeledContent("Default arguments") {
                TextField("Default arguments", text: $text, prompt: Text(placeholder))
                    .labelsHidden()
                    .font(.body.monospaced())
                    .multilineTextAlignment(.trailing)
            }
            Text(kind.cliCommand + (Prefs.split(text).isEmpty ? "" : " -- " + Prefs.split(text).map(AgentSession.shellQuote).joined(separator: " ")))
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .lineLimit(2)
        }
    }

    private var placeholder: String {
        switch kind {
        case .code: "--thinking high"
        case .pi: "--thinking medium"
        case .claude: "--add-dir ../shared"
        case .opencode: "--print-logs"
        }
    }
}

/// How the chat reads: size, width, and what is folded.
struct ChatSettings: View {
    @AppStorage(Prefs.chatTextSize) private var size = "default"
    @AppStorage(Prefs.chatWidth) private var width = "default"
    @AppStorage(Prefs.toolRuns) private var toolRuns = "auto"
    @AppStorage(Prefs.thinkingOpen) private var thinkingOpen = false
    @AppStorage(Prefs.followOutput) private var followOutput = true

    var body: some View {
        Form {
            SwiftUI.Section("Text") {
                Picker("Size", selection: $size) {
                    Text("Small").tag("small")
                    Text("Default").tag("default")
                    Text("Large").tag("large")
                }
                .pickerStyle(.segmented)
                Picker("Width", selection: $width) {
                    Text("Narrow").tag("narrow")
                    Text("Default").tag("default")
                    Text("Full window").tag("full")
                }
                .pickerStyle(.segmented)
            }
            SwiftUI.Section("Agent's work") {
                Picker("Tool calls", selection: $toolRuns) {
                    Text("Open while they run, then folded").tag("auto")
                    Text("Always folded").tag("folded")
                    Text("Always open").tag("open")
                }
                Toggle("Show thinking open", isOn: $thinkingOpen)
                Toggle("Scroll to the latest output", isOn: $followOutput)
            }
        }
        .formStyle(.grouped)
    }
}

/// When Saetta tells you about a session, and how.
struct NotificationSettings: View {
    @AppStorage(Prefs.notifyTurn) private var turn = true
    @AppStorage(Prefs.notifyApproval) private var approval = true
    @AppStorage(Prefs.notifyExit) private var exit = true
    @AppStorage(Prefs.notifyOnlyAway) private var onlyAway = true
    @AppStorage(Prefs.notifySound) private var sound = "Default"

    var body: some View {
        Form {
            SwiftUI.Section("Notify me when") {
                Toggle("An agent finishes its turn", isOn: $turn)
                Toggle("An agent asks for your approval", isOn: $approval)
                Toggle("A session ends", isOn: $exit)
                Toggle("Only when I am not looking at that session", isOn: $onlyAway)
            }
            SwiftUI.Section {
                Picker("Sound", selection: $sound) {
                    Text("Default").tag("Default")
                    Text("None").tag("None")
                    Divider()
                    ForEach(Prefs.systemSounds, id: \.self) { Text($0).tag($0) }
                }
                .onChange(of: sound) { _, s in
                    if s != "None" && s != "Default" { NSSound(named: s)?.play() }
                }
                HStack {
                    Button("Send a Test Notification") {
                        let c = UNMutableNotificationContent()
                        c.title = "Saetta"
                        c.body = "This is how an agent tells you it is done."
                        AppModel.notify(c, id: "test")
                    }
                    Spacer()
                    Button("Open System Settings") {
                        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.Notifications-Settings.extension")!)
                    }
                }
            } footer: {
                Text("Banners and alert style are set in System Settings, Notifications.").font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
    }
}

import SwiftUI

/// Every coding agent on the server: the sessions this app runs and the ones started from a
/// terminal, with their share of the engine (the server keeps a few conversations; sessions past
/// that lose their fast follow-up turns).
struct AgentsView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        Form {
            SwiftUI.Section {
                if app.sessions.isEmpty && app.externalSessions.isEmpty {
                    ContentUnavailableView {
                        Label("No agents yet", systemImage: "person.2")
                    } description: {
                        Text("Start Saetta Code, Claude Code, pi or opencode in a project folder. They share the server and its model.")
                    } actions: {
                        Button("New Session…") { app.showNewSession = true }
                            .buttonStyle(.borderedProminent)
                    }
                }
                ForEach(app.sessions) { s in
                    Button {
                        app.selection = .session(s.id)
                    } label: {
                        HStack {
                            SessionRow(session: s)
                            Spacer()
                            if let t = s.contextTokens { Text("\(Fmt.tokens(t)) tokens").foregroundStyle(.secondary).monospacedDigit() }
                        }
                    }
                    .buttonStyle(.plain)
                }
                ForEach(app.externalSessions, id: \.self) { s in
                    Label {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(AgentKind(rawValue: s.agent)?.title ?? s.agent)
                            Text("Started from a terminal · pid \(s.pid)").font(.caption).foregroundStyle(.secondary)
                        }
                    } icon: {
                        Image(systemName: AgentKind(rawValue: s.agent)?.symbol ?? "terminal")
                    }
                }
            } header: {
                Text("Sessions")
            } footer: {
                if let m = app.server.metrics {
                    let n = app.sessions.filter(\.isRunning).count + app.externalSessions.count
                    if n > m.convs, m.convs > 0 {
                        Text("\(n) sessions share \(m.convs) kept conversations: some will read their whole prompt again on each turn. Raise Conversations in Settings (up to 8).")
                            .foregroundStyle(.orange)
                    }
                }
            }
            SwiftUI.Section("Installed agents") {
                ForEach(AgentKind.allCases) { k in
                    LabeledContent {
                        if k.installed {
                            Text(k.native ? "Runs in this window" : "Opens in your terminal").foregroundStyle(.secondary)
                        } else if let cmd = k.installCommand {
                            Button("Copy Install Command") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(cmd, forType: .string)
                            }
                            .help(cmd)
                        }
                    } label: {
                        Label(k.title, systemImage: k.symbol)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .navigationTitle("Agents")
    }
}

struct NewSessionSheet: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @State private var kind: AgentKind = AgentKind(rawValue: UserDefaults.standard.string(forKey: "lastAgent") ?? "") ?? .code
    @State private var folder: URL? = UserDefaults.standard.string(forKey: "lastFolder").map { URL(filePath: $0) }
    @State private var approve = false
    @State private var claudeMode = UserDefaults.standard.string(forKey: "claudePermissionMode") ?? "default"
    @State private var terminalApp = UserDefaults.standard.string(forKey: "terminalApp") ?? "Terminal"
    @State private var inTerminal = false
    @State private var error: String?

    var body: some View {
        Form {
            Picker("Agent", selection: $kind) {
                ForEach(AgentKind.allCases) { k in
                    Label(k.title + (k.installed ? "" : " (not installed)"), systemImage: k.symbol).tag(k)
                }
            }
            LabeledContent("Folder") {
                HStack {
                    Text(folder.map { ($0.path as NSString).abbreviatingWithTildeInPath } ?? "None")
                        .foregroundStyle(folder == nil ? .secondary : .primary)
                        .lineLimit(1)
                        .truncationMode(.head)
                    Button("Choose…") { choose() }
                }
            }
            if kind == .code {
                Toggle("Trust this folder's project settings", isOn: $approve)
                    .help("Loads the project's AGENTS.md, skills and MCP servers (saetta code --approve)")
            }
            if kind == .claude && !inTerminal {
                Picker("Permissions", selection: $claudeMode) {
                    Text("Refuse tools that need approval").tag("default")
                    Text("Accept file edits").tag("acceptEdits")
                    Text("Allow everything").tag("bypassPermissions")
                }
                .help("Claude Code's --permission-mode: in the app it cannot ask, so a tool that needs approval is refused unless allowed here")
            }
            if kind.native {
                Toggle("Open in my terminal instead", isOn: $inTerminal)
            }
            if !kind.native || inTerminal {
                Picker("Terminal", selection: $terminalApp) {
                    ForEach(TerminalLauncher.available(), id: \.self) { Text($0).tag($0) }
                }
            }
            if !app.server.isUp {
                Text("No server is running. Start one in Server first; the session joins it.")
                    .foregroundStyle(.orange)
            }
            if !kind.installed, let cmd = kind.installCommand {
                Text("\(kind.title) is not installed. Install it with: \(cmd)")
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            if let error { Text(error).foregroundStyle(.red) }
        }
        .formStyle(.grouped)
        .frame(width: 480)
        .navigationTitle("New Session")
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            ToolbarItem(placement: .confirmationAction) {
                Button("Start") { start() }
                    .disabled(folder == nil || !kind.installed || !app.server.isUp)
            }
        }
        .onAppear {
            if let f = app.pendingFolder { folder = f; app.pendingFolder = nil }
        }
    }

    private func choose() {
        let p = NSOpenPanel()
        p.canChooseDirectories = true
        p.canChooseFiles = false
        p.allowsMultipleSelection = false
        p.prompt = "Choose"
        p.directoryURL = folder
        if p.runModal() == .OK, let u = p.url { folder = u }
    }

    private func start() {
        guard let folder else { return }
        if !kind.native || inTerminal {
            do {
                UserDefaults.standard.set(terminalApp, forKey: "terminalApp")
                try TerminalLauncher.open(kind, folder: folder, app: terminalApp)
                dismiss()
            } catch {
                self.error = error.localizedDescription
            }
            return
        }
        var extra: [String] = []
        if kind == .claude && claudeMode != "default" {
            extra = ["--permission-mode", claudeMode]
            UserDefaults.standard.set(claudeMode, forKey: "claudePermissionMode")
        }
        app.newSession(kind: kind, folder: folder, approve: approve, extraArgs: extra)
        dismiss()
    }
}

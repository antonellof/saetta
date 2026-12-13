import SwiftUI

/// The Agents page: start an agent (in this window or in a terminal, with the exact command
/// shown), the sessions running on the server, and how to run each agent by hand.
struct AgentsView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 30) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Coding agents").font(.largeTitle.weight(.semibold))
                    Text("Pick an agent and a project, and say what to do. Every agent shares the server and its model.")
                        .foregroundStyle(.secondary)
                }
                StartPanel()
                RunningSessions()
            }
            .padding(28)
            .frame(maxWidth: 900, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle("Agents")
    }
}

// MARK: start

/// Starting an agent, as one composer: pick the agent and the project, say what to do, Start.
/// Start works from any state: with no model running it starts the server with the default
/// pack and opens the session once the model answers. Running it in a terminal instead is a
/// section below with the exact command (new or continue), Copy and Open. An agent the window
/// cannot drive (opencode) shows that section as its main card; one not installed shows its
/// installer.
struct StartPanel: View {
    @Environment(AppModel.self) private var app
    var onStart: (() -> Void)? = nil
    @AppStorage("lastAgent") private var kindRaw = AgentKind.code.rawValue
    @AppStorage("claudePermissionMode") private var claudeMode = "default"
    @AppStorage("terminalApp") private var terminalApp = "Terminal"
    @AppStorage("startTerminalOpen") private var terminalOpen = false
    @State private var folder: URL? = UserDefaults.standard.string(forKey: "lastFolder").map { URL(filePath: $0) }
    @State private var approve = Prefs.bool(Prefs.trustByDefault)
    @State private var task = ""
    @State private var continueLast = false
    @State private var error: String?
    @FocusState private var focused: Bool

    private var kind: AgentKind { AgentKind(rawValue: kindRaw) ?? .code }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            agentPicker
            if let q = app.queuedStart { queuedBanner(q) }
            if !kind.installed, let cmd = kind.installCommand {
                installCard(cmd)
            } else if kind.native {
                composer
                recentRow
                DisclosureGroup(isExpanded: $terminalOpen) {
                    terminalBody(primary: false).padding(.top, 8)
                } label: {
                    Label("Run it in your terminal instead", systemImage: "apple.terminal")
                        .foregroundStyle(.secondary)
                        .contentShape(.rect)
                        .onTapGesture { withAnimation { terminalOpen.toggle() } }
                }
            } else {
                terminalCard
            }
            if let error { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.red).font(.callout) }
        }
        .onAppear {
            if let f = app.pendingFolder { folder = f; app.pendingFolder = nil }
            focused = true
        }
        .onChange(of: kindRaw) { error = nil; continueLast = false }
    }

    // MARK: agent

    private var agentPicker: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                ForEach(AgentKind.allCases) { k in
                    AgentPill(kind: k, selected: k == kind) { kindRaw = k.rawValue }
                }
            }
            Text(kind.blurb).font(.callout).foregroundStyle(.secondary)
        }
    }

    // MARK: composer

    private var composer: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                folderChip
                Spacer()
                readinessLabel
            }
            .padding([.horizontal, .top], 12)
            TextField(placeholder, text: $task, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .lineLimit(4...10)
                .focused($focused)
                .onSubmit(start)
                .padding(.horizontal, 14)
                .padding(.vertical, 12)
            HStack(spacing: 8) {
                options
                Spacer()
                Text("⌘↩").font(.caption).foregroundStyle(.tertiary)
                Button(action: start) {
                    Label("Start", systemImage: "arrow.up").padding(.horizontal, 6)
                }
                .buttonStyle(.borderedProminent)
                .buttonBorderShape(.capsule)
                .controlSize(.large)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(readiness.blocked || app.queuedStart != nil)
                .help(folder == nil ? "Choose the project folder, then start" : "Start \(kind.title) in \(folder!.lastPathComponent)")
            }
            .padding([.horizontal, .bottom], 12)
        }
        .background(.background.secondary, in: .rect(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(focused ? AnyShapeStyle(.tint.opacity(0.6)) : AnyShapeStyle(.quaternary), lineWidth: focused ? 1.5 : 1))
    }

    private var placeholder: String {
        let where_ = folder.map { " in \($0.lastPathComponent)" } ?? ""
        return "What should \(kind.title) do\(where_)? Leave it empty to just open the session."
    }

    private var folderChip: some View {
        Menu {
            ForEach(app.recentFolders, id: \.self) { f in
                // the name to find it by, and where it is to tell two of the same name apart
                Button("\(f.lastPathComponent)    \(Pasteboard.tilde(f.deletingLastPathComponent().path))") { folder = f }
            }
            if !app.recentFolders.isEmpty { Divider() }
            Button("Choose…") { choose() }
        } label: {
            Label(folder?.lastPathComponent ?? "Choose a project folder", systemImage: "folder")
                .lineLimit(1)
        } primaryAction: {
            choose()
        }
        .menuStyle(.button)
        .buttonStyle(.bordered)
        .buttonBorderShape(.capsule)
        .tint(folder == nil ? .accentColor : nil)
        .fixedSize()
        .help(folder.map { "\(Pasteboard.tilde($0.path))\n\nThe project the agent works in. Click to choose another, or pick a recent one from the arrow" }
              ?? "The project the agent works in. Click to choose, or pick a recent one from the arrow")
    }

    @ViewBuilder private var options: some View {
        if kind == .code {
            Toggle(isOn: $approve) {
                Label("Trust project", systemImage: approve ? "checkmark.shield.fill" : "shield")
            }
            .toggleStyle(.button)
            .buttonBorderShape(.capsule)
            .help("Load the project's AGENTS.md, skills and MCP servers (--approve)")
        } else if kind == .claude {
            Picker(selection: $claudeMode) {
                Text("Ask me each time").tag("default")
                Text("Allow file edits").tag("acceptEdits")
                Text("Allow everything").tag("bypassPermissions")
            } label: {
                Label("Approvals", systemImage: "hand.raised")
            }
            .pickerStyle(.menu)
            .fixedSize()
            .help("Tools that need approval: Ask shows each request in the session to allow or deny; the others are Claude Code's --permission-mode")
        }
    }

    /// Whether Start can run now, and what it will do: shown above the text.
    private var readiness: (text: String, color: Color, blocked: Bool) {
        if app.canJoin(kind) {
            if app.server.isUp {
                let m = app.server.metrics.map { " · \($0.model)" } ?? ""
                return (app.server.healthy ? "Server running\(m)" : "Loading the model\(m)", .green, false)
            }
            return ("Shares the model Saetta Code holds", .green, false)
        }
        if kind == .code && app.windowHoldsModel { return ("A session here holds the model: close it first", .orange, true) }
        if app.server.status?.inproc != nil { return ("Saetta Code holds the model: close it first", .orange, true) }
        guard let p = app.models.defaultPack else { return ("No model downloaded", .orange, true) }
        return ("Start loads \(p.title ?? p.name) first", .secondary, false)
    }

    private var readinessLabel: some View {
        let r = readiness
        return HStack(spacing: 6) {
            Circle().fill(r.color).frame(width: 7, height: 7)
            Text(r.text).font(.caption).foregroundStyle(r.blocked ? AnyShapeStyle(.orange) : AnyShapeStyle(.secondary)).lineLimit(1)
            if r.blocked && app.models.defaultPack == nil && app.server.status?.inproc == nil {
                Button("Models") { app.selection = .section(.models); onStart?() }.controlSize(.small)
            }
        }
    }

    @ViewBuilder private var recentRow: some View {
        let others = app.recentFolders.filter { $0.path != folder?.path }.prefix(5)
        if !others.isEmpty {
            HStack(spacing: 6) {
                Text("Recent").font(.caption).foregroundStyle(.tertiary)
                ForEach(Array(others), id: \.self) { f in
                    Button(f.lastPathComponent) { folder = f }
                        .buttonStyle(.bordered)
                        .buttonBorderShape(.capsule)
                        .controlSize(.small)
                        .help(Pasteboard.tilde(f.path))
                }
            }
        }
    }

    private func queuedBanner(_ q: AppModel.QueuedStart) -> some View {
        let failed: Bool = { if case .failed = app.server.phase { return true }; return false }()
        return HStack(spacing: 10) {
            if failed { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange) } else { ProgressView().controlSize(.small) }
            VStack(alignment: .leading, spacing: 2) {
                Text("\(q.kind.title) in \(q.folder.lastPathComponent) opens when the model is ready").font(.callout.weight(.medium))
                Text(app.server.phase.label).font(.caption).foregroundStyle(failed ? .orange : .secondary)
            }
            Spacer()
            Button("Cancel") { app.queuedStart = nil }
        }
        .padding(12)
        .background(.tint.opacity(0.08), in: .rect(cornerRadius: 12))
    }

    // MARK: terminal

    private var terminalCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("\(kind.title) runs in your terminal", systemImage: "apple.terminal").font(.headline)
                Spacer()
                folderChip
            }
            terminalBody(primary: true)
        }
        .padding(14)
        .background(.background.secondary, in: .rect(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.quaternary))
    }

    private func terminalBody(primary: Bool) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            if kind != .opencode {
                Picker("Conversation", selection: $continueLast) {
                    Text("New conversation").tag(false)
                    Text("Continue the last one").tag(true)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
            }
            CommandBox(command: command(extra: continueLast ? ["--continue"] : []))
            HStack {
                Text(app.server.isUp ? "Joins the running server." :
                        kind == .code && app.server.status?.inproc != nil ? "Shares the model Saetta Code holds." :
                        app.server.status?.inproc != nil ? "Saetta Code holds the model: close it first." : "Starts the server if none runs.")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
                Picker("Terminal", selection: $terminalApp) {
                    ForEach(TerminalLauncher.available(), id: \.self) { Text($0).tag($0) }
                }
                .labelsHidden()
                .fixedSize()
                Button("Open in \(terminalApp)") { openTerminal(extra: continueLast ? ["--continue"] : []) }
                    .buttonStyle(primary ? AnyButtonStyle(.borderedProminent) : AnyButtonStyle(.bordered))
                    .disabled(folder == nil)
                    .help(folder == nil ? "Choose the project folder first" : "Open \(terminalApp) in the folder and run the command")
            }
        }
    }

    private func installCard(_ cmd: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Install \(kind.title)", systemImage: "arrow.down.circle").font(.headline)
            Text("\(kind.title) is not installed. Install it with its official installer, then come back here.")
                .font(.callout).foregroundStyle(.secondary)
            CommandBox(command: cmd)
            HStack {
                Text("Then: \(kind.cliCommand)").font(.caption.monospaced()).foregroundStyle(.secondary).textSelection(.enabled)
                Spacer()
                Button("Run in \(terminalApp)") {
                    do { try TerminalLauncher.run(cmd, in: nil, app: terminalApp) } catch { self.error = error.localizedDescription }
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(14)
        .background(.background.secondary, in: .rect(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.quaternary))
    }

    /// The command as a person would type it.
    private func command(extra: [String] = []) -> String {
        var c = ""
        if let f = folder { c += "cd " + AgentSession.shellQuote(f.path) + "\n" }
        c += kind.cliCommand
        let args = extraArgs + extra
        if !args.isEmpty { c += " -- " + args.map(AgentSession.shellQuote).joined(separator: " ") }
        return c
    }

    /// --approve when trusted, then the agent's default arguments from Settings.
    private var extraArgs: [String] { (kind == .code && approve ? ["--approve"] : []) + Prefs.args(for: kind) }

    @discardableResult
    private func choose() -> Bool {
        let p = NSOpenPanel()
        p.canChooseDirectories = true
        p.canChooseFiles = false
        p.allowsMultipleSelection = false
        p.prompt = "Choose"
        p.message = "The project folder \(kind.title) works in"
        p.directoryURL = folder
        if p.runModal() == .OK, let u = p.url { folder = u; return true }
        return false
    }

    private func start() {
        guard !readiness.blocked, app.queuedStart == nil else { return }
        if folder == nil && !choose() { return }
        guard let folder else { return }
        var extra = Prefs.args(for: kind)
        if kind == .claude && claudeMode != "default" && !extra.contains(where: { $0 == "--permission-mode" || $0.hasPrefix("--permission-mode=") }) { extra += ["--permission-mode", claudeMode] }
        let queued = !app.canJoin(kind)
        if let why = app.startSession(.init(kind: kind, folder: folder, approve: approve, extraArgs: extra, prompt: task)) {
            error = why
            return
        }
        error = nil
        task = ""
        if queued { app.selection = .section(.agents) }
        onStart?()
    }

    private func openTerminal(extra: [String] = []) {
        guard let folder else { return }
        do {
            try TerminalLauncher.open(kind, folder: folder, app: terminalApp, args: extraArgs + extra)
            app.noteFolder(folder, kind: kind)
            onStart?()
        } catch {
            self.error = error.localizedDescription
        }
    }
}

private struct AnyButtonStyle: PrimitiveButtonStyle {
    private let make: (Configuration) -> AnyView
    init<S: PrimitiveButtonStyle>(_ s: S) { make = { AnyView(s.makeBody(configuration: $0)) } }
    func makeBody(configuration: Configuration) -> some View { make(configuration) }
}

/// One agent in the picker: its icon and name, with a tag when it runs only in a terminal or is
/// not installed.
private struct AgentPill: View {
    let kind: AgentKind
    let selected: Bool
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                AgentIcon(kind: kind, size: 18)
                Text(kind.title).fontWeight(selected ? .semibold : .regular)
                if !kind.installed {
                    Text("Install").font(.caption2).foregroundStyle(.secondary)
                } else if !kind.native {
                    Image(systemName: "apple.terminal").font(.caption2).foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .foregroundStyle(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.primary))
            .background(selected ? AnyShapeStyle(.tint.opacity(0.15)) : AnyShapeStyle(.background.secondary), in: .capsule)
            .overlay(Capsule().strokeBorder(selected ? AnyShapeStyle(.tint.opacity(0.7)) : AnyShapeStyle(.quaternary)))
            .contentShape(.capsule)
        }
        .buttonStyle(.plain)
        .help(kind.installed ? (kind.native ? kind.blurb : "\(kind.blurb). Runs in your terminal") : "\(kind.title) is not installed")
    }
}

/// A command in a monospaced, selectable box, with a Copy button.
struct CommandBox: View {
    let command: String
    @State private var copied = false
    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Text(command)
                .font(.system(.callout, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 2)
            Button {
                Pasteboard.copy(command)
                copied = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
            } label: {
                Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc")
            }
            .buttonStyle(.borderless)
            .help("Copy the command")
        }
        .padding(12)
        .background(Color(white: 0.11), in: .rect(cornerRadius: 10))
        .foregroundStyle(.white)
        .environment(\.colorScheme, .dark)
    }
}

// MARK: running

private struct RunningSessions: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let ext = app.externalSessions
        if !app.sessions.isEmpty || !ext.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Running").font(.title3.weight(.semibold))
                    Spacer()
                    if app.server.isUp, let m = app.server.metrics, m.convs > 0 {
                        let n = app.sessions.filter(\.isRunning).count + ext.count
                        Text("\(n) of \(m.convs) kept conversations")
                            .font(.callout)
                            .foregroundStyle(n > m.convs ? .orange : .secondary)
                            .help("The server keeps this many conversations ready for fast follow-up turns; past that, a session reads its whole prompt again (Settings, Conversations kept)")
                    }
                }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 260), spacing: 12)], spacing: 12) {
                    ForEach(app.sessions) { s in
                        Button { app.selection = .session(s.id) } label: { SessionCard(session: s) }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button("Rename…") { app.renamingSession = s.id }
                                Button("Continue in Terminal") { app.continueInTerminal(s) }
                                Button("Reveal Folder in Finder") { NSWorkspace.shared.activateFileViewerSelecting([s.folder]) }
                                Divider()
                                Button("Close Session", role: .destructive) { app.close(s) }
                            }
                    }
                    ForEach(ext, id: \.self) { s in ExternalCard(session: s) }
                }
            }
        }
    }
}

private struct SessionCard: View {
    let session: AgentSession
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                AgentIcon(kind: session.kind, size: 22, working: session.state == .working)
                Text(session.title).font(.headline).lineLimit(1)
                Spacer()
                Text(session.statusLabel).font(.caption).foregroundStyle(session.pendingApproval != nil ? .orange : session.state == .working ? .green : .secondary)
            }
            Text(lastLine).font(.callout).foregroundStyle(.secondary).lineLimit(2, reservesSpace: true)
            HStack {
                Text(session.kind.title + " · " + session.folder.lastPathComponent).font(.caption).foregroundStyle(.tertiary)
                Spacer()
                if let t = session.contextTokens { ContextMeter(used: t, window: session.contextWindow) }
            }
        }
        .padding(14)
        .background(.background.secondary, in: .rect(cornerRadius: 14))
        .contentShape(.rect)
    }

    private var lastLine: String {
        for it in session.items.reversed() {
            switch it.kind {
            case .assistant(let t) where !t.isEmpty: return Self.plain(t)
            case .user(let t): return "You: " + t
            default: continue
            }
        }
        return Pasteboard.tilde(session.folder.path)
    }

    /// Agent text without markdown marks, on one line.
    static func plain(_ t: String) -> String {
        let blocks = MarkdownText.parse(t).compactMap { b -> String? in
            switch b {
            case .paragraph(let s), .heading(_, let s), .quote(let s), .bullet(_, _, let s): s
            case .code: nil
            case .rule: nil
            }
        }
        let a = (try? AttributedString(markdown: blocks.joined(separator: " "), options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
        return (a.map { String($0.characters) } ?? blocks.joined(separator: " ")).replacingOccurrences(of: "\n", with: " ")
    }
}

private struct ExternalCard: View {
    let session: StatusJSON.Session
    var body: some View {
        let kind = AgentKind(rawValue: session.agent)
        let cwd = ProcessInfoReader.cwd(session.pid)
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                if let kind { AgentIcon(kind: kind, size: 22) } else { Image(systemName: "terminal").foregroundStyle(.secondary) }
                Text(cwd.map { URL(filePath: $0).lastPathComponent } ?? (kind?.title ?? session.agent)).font(.headline).lineLimit(1)
                Spacer()
                Image(systemName: "apple.terminal").foregroundStyle(.tertiary)
            }
            Text(cwd.map(Pasteboard.tilde) ?? "Folder unknown").font(.callout).foregroundStyle(.secondary).lineLimit(2, reservesSpace: true)
            Text((kind?.title ?? session.agent) + " · in a terminal · pid \(session.pid)").font(.caption).foregroundStyle(.tertiary)
        }
        .padding(14)
        .background(.background.secondary, in: .rect(cornerRadius: 14))
    }
}

// MARK: new session sheet

struct NewSessionSheet: View {
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("New Session").font(.title2.weight(.semibold))
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            .padding([.horizontal, .top], 20)
            StartPanel { dismiss() }
                .padding(20)
        }
        .frame(width: 660)
    }
}

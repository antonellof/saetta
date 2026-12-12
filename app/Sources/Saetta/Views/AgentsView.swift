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
                    Text("Every agent shares the server and its model. Run one here, or in your terminal with the command shown.")
                        .foregroundStyle(.secondary)
                }
                StartPanel()
                    .padding(20)
                    .background(.background.secondary, in: .rect(cornerRadius: 16))
                RunningSessions()
                AllAgents()
            }
            .padding(28)
            .frame(maxWidth: 900, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle("Agents")
    }
}

// MARK: start

/// Pick the agent, the folder and where it runs. In this window: an optional first task and
/// Start. In a terminal: the command to run, in full, with Copy and Open in Terminal.
struct StartPanel: View {
    @Environment(AppModel.self) private var app
    var onStart: (() -> Void)? = nil
    @AppStorage("lastAgent") private var kindRaw = AgentKind.code.rawValue
    @AppStorage("startInTerminal") private var inTerminal = false
    @AppStorage("claudePermissionMode") private var claudeMode = "default"
    @AppStorage("terminalApp") private var terminalApp = "Terminal"
    @State private var folder: URL? = UserDefaults.standard.string(forKey: "lastFolder").map { URL(filePath: $0) }
    @State private var approve = false
    @State private var task = ""
    @State private var error: String?
    @FocusState private var taskFocused: Bool

    private var kind: AgentKind { AgentKind(rawValue: kindRaw) ?? .code }
    private var terminal: Bool { inTerminal || !kind.native }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            agentPicker
            folderRow
            optionsRow
            Divider()
            if !kind.installed, let cmd = kind.installCommand {
                installBox(cmd)
            } else if terminal {
                terminalBox
            } else {
                inAppBox
            }
            if let error { Text(error).foregroundStyle(.red).font(.callout) }
        }
        .onAppear {
            if let f = app.pendingFolder { folder = f; app.pendingFolder = nil }
        }
    }

    private var agentPicker: some View {
        HStack(spacing: 10) {
            ForEach(AgentKind.allCases) { k in
                AgentTile(kind: k, selected: k == kind) { kindRaw = k.rawValue }
            }
        }
    }

    private var folderRow: some View {
        HStack(spacing: 8) {
            Image(systemName: "folder").foregroundStyle(.secondary).frame(width: 18)
            Menu {
                ForEach(app.recentFolders, id: \.self) { f in
                    Button(Pasteboard.tilde(f.path)) { folder = f }
                }
                if !app.recentFolders.isEmpty { Divider() }
                Button("Choose…") { choose() }
            } label: {
                Text(folder.map { Pasteboard.tilde($0.path) } ?? "Choose a project folder")
                    .foregroundStyle(folder == nil ? .secondary : .primary)
                    .lineLimit(1)
                    .truncationMode(.head)
            } primaryAction: {
                choose()
            }
            .menuStyle(.button)
            .fixedSize(horizontal: false, vertical: true)
            Spacer()
            if kind.native {
                Picker("Run", selection: $inTerminal) {
                    Label("In Saetta", systemImage: "macwindow").tag(false)
                    Label("In Terminal", systemImage: "apple.terminal").tag(true)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
            } else {
                Label("Runs in your terminal", systemImage: "apple.terminal").font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder private var optionsRow: some View {
        if kind == .code {
            Toggle("Trust this project: load its AGENTS.md, skills and MCP servers", isOn: $approve)
                .toggleStyle(.checkbox)
        } else if kind == .claude && !terminal {
            HStack {
                Text("When a tool needs approval")
                Picker("When a tool needs approval", selection: $claudeMode) {
                    Text("Refuse it").tag("default")
                    Text("Allow file edits").tag("acceptEdits")
                    Text("Allow everything").tag("bypassPermissions")
                }
                .labelsHidden()
                .fixedSize()
                Text("The window cannot ask, as the terminal does.").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var inAppBox: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .bottom, spacing: 10) {
                TextField("What should \(kind.title) do? (optional)", text: $task, axis: .vertical)
                    .textFieldStyle(.plain)
                    .lineLimit(2...6)
                    .focused($taskFocused)
                    .padding(10)
                    .background(.background, in: .rect(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.quaternary))
                    .onSubmit(start)
                Button(action: start) {
                    Label("Start", systemImage: "arrow.up").frame(minWidth: 70)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(folder == nil || !app.server.isUp)
            }
            if !app.server.isUp {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.circle").foregroundStyle(.orange)
                    Text("Sessions in this window join the server, and none is running.")
                    Button("Start Server") {
                        if let p = app.models.defaultPack?.packArg { app.server.start(pack: p) }
                    }
                    .disabled(app.models.defaultPack == nil)
                }
                .font(.callout)
            }
        }
    }

    private var terminalBox: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Run this in your terminal").font(.headline)
            CommandBox(command: command)
            HStack {
                Text(app.server.isUp ? "It joins the running server." : "It starts the server if none is running, and stops it with the last agent.")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
                Picker("Terminal", selection: $terminalApp) {
                    ForEach(TerminalLauncher.available(), id: \.self) { Text($0).tag($0) }
                }
                .labelsHidden()
                .fixedSize()
                Button("Open in \(terminalApp)") { openTerminal() }
                    .buttonStyle(.borderedProminent)
                    .disabled(folder == nil)
            }
        }
    }

    private func installBox(_ cmd: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("\(kind.title) is not installed").font(.headline)
            Text("Install it with its official installer, then come back here.").font(.callout).foregroundStyle(.secondary)
            CommandBox(command: cmd)
            HStack {
                Spacer()
                Button("Run in \(terminalApp)") {
                    do { try TerminalLauncher.run(cmd, in: nil, app: terminalApp) } catch { self.error = error.localizedDescription }
                }
                .buttonStyle(.borderedProminent)
            }
        }
    }

    /// The command as a person would type it.
    private var command: String {
        var c = ""
        if let f = folder { c += "cd " + AgentSession.shellQuote(f.path) + "\n" }
        c += kind.cliCommand
        let args = extraArgs
        if !args.isEmpty { c += " -- " + args.joined(separator: " ") }
        return c
    }

    private var extraArgs: [String] { kind == .code && approve ? ["--approve"] : [] }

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
        guard let folder, app.server.isUp else { return }
        var extra: [String] = []
        if kind == .claude && claudeMode != "default" { extra = ["--permission-mode", claudeMode] }
        app.newSession(kind: kind, folder: folder, approve: approve, extraArgs: extra, prompt: task)
        task = ""
        onStart?()
    }

    private func openTerminal() {
        guard let folder else { return }
        do {
            try TerminalLauncher.open(kind, folder: folder, app: terminalApp, args: extraArgs)
            app.noteFolder(folder, kind: kind)
            onStart?()
        } catch {
            self.error = error.localizedDescription
        }
    }
}

private struct AgentTile: View {
    let kind: AgentKind
    let selected: Bool
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Image(systemName: kind.symbol).font(.title3).foregroundStyle(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                    Spacer()
                    if !kind.installed {
                        Text("Not installed").font(.caption2).foregroundStyle(.secondary)
                    } else if !kind.native {
                        Image(systemName: "apple.terminal").font(.caption).foregroundStyle(.tertiary).help("Runs in your terminal")
                    }
                }
                Text(kind.title).font(.headline).foregroundStyle(.primary)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(selected ? AnyShapeStyle(.tint.opacity(0.12)) : AnyShapeStyle(.background), in: .rect(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(selected ? AnyShapeStyle(.tint) : AnyShapeStyle(.quaternary), lineWidth: selected ? 1.5 : 1))
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .opacity(kind.installed ? 1 : 0.7)
        .help(kind.blurb)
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
                Image(systemName: session.kind.symbol)
                    .foregroundStyle(.tint)
                    .symbolEffect(.pulse, isActive: session.state == .working)
                Text(session.title).font(.headline).lineLimit(1)
                Spacer()
                Text(session.state.label).font(.caption).foregroundStyle(session.state == .working ? .green : .secondary)
            }
            Text(lastLine).font(.callout).foregroundStyle(.secondary).lineLimit(2, reservesSpace: true)
            HStack {
                Text(session.kind.title + " · in Saetta").font(.caption).foregroundStyle(.tertiary)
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
                Image(systemName: kind?.symbol ?? "terminal").foregroundStyle(.secondary)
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

// MARK: every agent

/// Each agent with how to run it by hand: the command in a box, always visible.
private struct AllAgents: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("From your terminal").font(.title3.weight(.semibold))
            Text("In a project folder, each command starts the agent on saetta's model. It joins the server when one runs, and starts one otherwise.")
                .font(.callout).foregroundStyle(.secondary)
            VStack(spacing: 0) {
                ForEach(Array(AgentKind.allCases.enumerated()), id: \.element) { i, k in
                    if i > 0 { Divider() }
                    HStack(alignment: .center, spacing: 14) {
                        Image(systemName: k.symbol).font(.title3).foregroundStyle(.secondary).frame(width: 26)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(k.title).font(.headline)
                                if !k.installed { Text("not installed").font(.caption).foregroundStyle(.orange) }
                            }
                            Text(k.blurb).font(.caption).foregroundStyle(.secondary)
                        }
                        .frame(width: 250, alignment: .leading)
                        CommandBox(command: k.installed ? k.cliCommand : (k.installCommand ?? k.cliCommand))
                    }
                    .padding(.vertical, 10)
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 4)
            .background(.background.secondary, in: .rect(cornerRadius: 16))
            Text("Arguments after -- go to the agent, for example: saetta start code -- --continue")
                .font(.caption).foregroundStyle(.tertiary)
        }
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

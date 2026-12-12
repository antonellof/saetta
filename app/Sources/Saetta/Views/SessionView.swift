import SwiftUI

/// One agent session, laid out like a coding agent's window: the conversation in a centered
/// column, the composer floating at the bottom on Liquid Glass (the one custom glass control),
/// and the project's Git changes in an inspector on the right. Everything the terminal agent
/// does has a place here: `!command` runs a shell command, `/` lists the session commands, Escape
/// stops the turn, and Continue in Terminal hands the same conversation to the real CLI.
struct SessionView: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession
    @State private var changes: GitChanges
    @AppStorage("showChanges") private var showChanges = true
    @State private var showDetails = false

    init(session: AgentSession) {
        self.session = session
        _changes = State(initialValue: GitChanges(folder: session.folder))
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    if session.items.isEmpty && session.isRunning {
                        SessionHero(session: session)
                    }
                    ForEach(TranscriptRow.build(session.items)) { row in
                        RowView(row: row).id(row.id)
                    }
                    if session.state == .working { WorkingLine(session: session) }
                    Color.clear.frame(height: 1).id("end")
                }
                .padding(.horizontal, 28)
                .padding(.top, 18)
                .padding(.bottom, 8)
                .frame(maxWidth: 820, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .defaultScrollAnchor(.bottom)
            .onChange(of: session.items.count) { _, _ in
                withAnimation(.easeOut(duration: 0.15)) { proxy.scrollTo("end", anchor: .bottom) }
            }
            .onChange(of: session.items.last) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
            .safeAreaInset(edge: .bottom) {
                if session.isRunning {
                    Composer(session: session)
                } else {
                    EndedBar(session: session)
                }
            }
        }
        .navigationTitle(session.title)
        .navigationSubtitle(subtitle)
        .inspector(isPresented: $showChanges) {
            ChangesPane(changes: changes, session: session)
                .inspectorColumnWidth(min: 280, ideal: 380, max: 640)
        }
        .toolbar {
            ToolbarItemGroup {
                Button {
                    app.continueInTerminal(session)
                } label: {
                    Label("Continue in Terminal", systemImage: "apple.terminal")
                }
                .help("Close this window's session and continue the same conversation in your terminal")
                Menu {
                    Button("Reveal Folder in Finder") { NSWorkspace.shared.activateFileViewerSelecting([session.folder]) }
                    Button("Copy Terminal Command") { Pasteboard.copy(session.terminalCommand) }
                    if session.kind != .claude {
                        Button("Compact Conversation") { session.compact() }
                            .disabled(!session.isRunning || session.state == .working)
                    }
                    Divider()
                    Button("Session Details…") { showDetails = true }
                    Divider()
                    Button("Close Session", role: .destructive) { app.close(session) }
                } label: {
                    Label("More", systemImage: "ellipsis")
                }
                Button {
                    showChanges.toggle()
                } label: {
                    Label("Changes", systemImage: "sidebar.trailing")
                }
                .help("Show the project's changes (⌥⌘I)")
                .keyboardShortcut("i", modifiers: [.command, .option])
            }
        }
        .sheet(isPresented: $showDetails) { SessionDetails(session: session) }
        .task { await changes.refresh() }
        .onChange(of: session.fileChanges) { _, _ in Task { await changes.refresh() } }
        .onChange(of: session.state) { _, s in if s == .idle { Task { await changes.refresh() } } }
    }

    private var subtitle: String {
        var parts = [session.kind.title]
        if let b = changes.branch { parts.append(b) }
        parts.append(session.state.label)
        return parts.joined(separator: " · ")
    }
}

// MARK: transcript rows

private struct RowView: View {
    let row: TranscriptRow
    var body: some View {
        switch row {
        case .tools(let t): ActivityGroup(tools: t)
        case .item(let item): ItemView(item: item)
        }
    }
}

struct ItemView: View {
    let item: TranscriptItem

    var body: some View {
        switch item.kind {
        case .user(let t):
            HStack {
                Spacer(minLength: 80)
                Text(t)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(.fill.tertiary, in: .rect(cornerRadius: 16))
            }
            .padding(.top, 6)
        case .assistant(let t):
            MarkdownText(text: t)
        case .thinking(let t):
            ThinkingRow(item: item, text: t)
        case .tool:
            ToolRow(item: item)
        case .shell(let cmd, let out, let code, let running):
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark").font(.caption.weight(.bold)).foregroundStyle(.orange)
                    Text("Shell command").font(.callout).foregroundStyle(.secondary)
                    if running { ProgressView().controlSize(.mini) }
                }
                TerminalBox(command: cmd, text: out, isError: (code ?? 0) != 0, exitCode: code)
            }
        case .turnEnd(let s):
            HStack(spacing: 8) {
                Rectangle().fill(.quaternary).frame(height: 1)
                Text("Worked for \(Fmt.duration(s))").font(.caption).foregroundStyle(.tertiary).fixedSize()
                Rectangle().fill(.quaternary).frame(height: 1)
            }
            .padding(.vertical, 2)
        case .notice(let t):
            Label(t, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary)
        case .error(let t):
            Label {
                Text(t).textSelection(.enabled)
            } icon: {
                Image(systemName: "exclamationmark.octagon.fill")
            }
            .foregroundStyle(.red)
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.red.opacity(0.08), in: .rect(cornerRadius: 10))
        }
    }
}

/// The live line under the last row while the agent works: elapsed time and how to stop it.
private struct WorkingLine: View {
    let session: AgentSession
    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { ctx in
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Working").foregroundStyle(.secondary)
                if let t = session.turnStarted {
                    Text(Fmt.duration(ctx.date.timeIntervalSince(t))).foregroundStyle(.tertiary).monospacedDigit()
                }
                Text("esc to stop").font(.caption).foregroundStyle(.tertiary)
            }
            .font(.callout)
        }
    }
}

/// An empty session: what to ask, with a few starting points.
private struct SessionHero: View {
    let session: AgentSession
    private let suggestions = [
        ("Explain this project", "Give me a short tour of this project: what it does, how it is laid out, and where to start reading."),
        ("Find a bug", "Look for a likely bug in this project and explain it before changing anything."),
        ("Write tests", "Find the least tested part of this project and add tests for it."),
        ("Review my changes", "Review the uncommitted changes in this repository (git diff) and point out problems."),
    ]

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: session.kind.symbol)
                .font(.system(size: 30, weight: .medium))
                .foregroundStyle(.tint)
                .frame(width: 64, height: 64)
                .background(.tint.opacity(0.12), in: .rect(cornerRadius: 18))
            Text("What should \(session.kind.title) do?").font(.title2.weight(.semibold))
            Label(Pasteboard.tilde(session.folder.path), systemImage: "folder")
                .font(.callout)
                .foregroundStyle(.secondary)
            FlowRow(spacing: 8) {
                ForEach(suggestions, id: \.0) { title, prompt in
                    Button(title) { session.send(prompt) }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                        .disabled(session.state == .starting)
                }
            }
            .padding(.top, 6)
            if session.canSteer {
                Text("Type ! to run a shell command, / for session commands.")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 70)
    }
}

/// Lays children out in rows, wrapping (suggestion chips).
struct FlowRow: Layout {
    var spacing: CGFloat = 8
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = arrange(subviews, width: proposal.width ?? 600)
        return CGSize(width: rows.map(\.width).max() ?? 0, height: rows.map(\.height).reduce(0, +) + spacing * CGFloat(max(rows.count - 1, 0)))
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for row in arrange(subviews, width: bounds.width) {
            var x = bounds.minX + (bounds.width - row.width) / 2
            for i in row.items {
                let s = subviews[i].sizeThatFits(.unspecified)
                subviews[i].place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(s))
                x += s.width + spacing
            }
            y += row.height + spacing
        }
    }
    private func arrange(_ subviews: Subviews, width: CGFloat) -> [(items: [Int], width: CGFloat, height: CGFloat)] {
        var rows: [(items: [Int], width: CGFloat, height: CGFloat)] = []
        var cur: [Int] = [], w: CGFloat = 0, h: CGFloat = 0
        for i in subviews.indices {
            let s = subviews[i].sizeThatFits(.unspecified)
            if !cur.isEmpty && w + spacing + s.width > width { rows.append((cur, w, h)); cur = []; w = 0; h = 0 }
            w += (cur.isEmpty ? 0 : spacing) + s.width
            h = max(h, s.height)
            cur.append(i)
        }
        if !cur.isEmpty { rows.append((cur, w, h)) }
        return rows
    }
}

// MARK: composer

private struct SlashCommand: Identifiable {
    var id: String { name }
    let name: String
    let help: String
}

/// The input: a glass card with the text, and under it the session's controls (model, effort,
/// context used) and the send or stop button.
struct Composer: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession
    @State private var draft = ""
    @State private var history: [String] = []
    @State private var historyIndex: Int?
    @FocusState private var focused: Bool

    private var isShell: Bool { session.canSteer && draft.hasPrefix("!") }
    private var commands: [SlashCommand] {
        var c = [SlashCommand(name: "/terminal", help: "continue this conversation in your terminal")]
        if session.kind != .claude {
            c.insert(SlashCommand(name: "/compact", help: "summarize the conversation to free context"), at: 0)
            c.insert(SlashCommand(name: "/new", help: "start a fresh conversation in this folder"), at: 1)
        }
        c.append(SlashCommand(name: "/changes", help: "show the project's changes"))
        return c
    }
    private var matching: [SlashCommand] {
        guard draft.hasPrefix("/"), !draft.contains(" ") else { return [] }
        return commands.filter { $0.name.hasPrefix(draft.lowercased()) }
    }

    var body: some View {
        VStack(spacing: 6) {
            if !matching.isEmpty {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(matching) { c in
                        Button {
                            draft = c.name
                            submit()
                        } label: {
                            HStack {
                                Text(c.name).font(.callout.monospaced())
                                Text(c.help).font(.callout).foregroundStyle(.secondary)
                                Spacer()
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .contentShape(.rect)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.vertical, 4)
                .glassEffect(.regular, in: .rect(cornerRadius: 14))
            }
            GlassEffectContainer(spacing: 8) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        if isShell {
                            Text("shell").font(.caption.weight(.semibold)).foregroundStyle(.orange)
                                .padding(.horizontal, 6).padding(.vertical, 2)
                                .background(.orange.opacity(0.15), in: .capsule)
                        }
                        TextField(placeholder, text: $draft, axis: .vertical)
                            .textFieldStyle(.plain)
                            .font(isShell ? .body.monospaced() : .body)
                            .lineLimit(1...10)
                            .focused($focused)
                            .onSubmit(submit)
                            .onKeyPress(.upArrow) { recall(-1) }
                            .onKeyPress(.downArrow) { recall(1) }
                    }
                    HStack(spacing: 10) {
                        controls
                        Spacer(minLength: 8)
                        sendButton
                    }
                }
                .padding(.horizontal, 14)
                .padding(.top, 12)
                .padding(.bottom, 9)
                .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 20))
            }
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 14)
        .frame(maxWidth: 820)
        .frame(maxWidth: .infinity)
        .onAppear { focused = true }
    }

    @ViewBuilder private var controls: some View {
        Label(session.model ?? session.kind.title, systemImage: session.kind.symbol)
            .font(.caption)
            .foregroundStyle(.secondary)
            .lineLimit(1)
        if !session.thinkingLevels.isEmpty {
            Menu {
                ForEach(session.thinkingLevels, id: \.self) { l in
                    Button {
                        session.setThinking(l)
                    } label: {
                        if l == session.thinkingLevel { Label(l.capitalized, systemImage: "checkmark") } else { Text(l.capitalized) }
                    }
                }
            } label: {
                Label((session.thinkingLevel ?? "auto").capitalized, systemImage: "brain")
            }
            .menuStyle(.button)
            .buttonStyle(.borderless)
            .font(.caption)
            .fixedSize()
            .help("Thinking effort")
        }
        if let t = session.contextTokens {
            ContextMeter(used: t, window: session.contextWindow)
        }
    }

    @ViewBuilder private var sendButton: some View {
        if session.state == .working && (draft.isEmpty || !session.canSteer) {
            Button(action: session.abort) {
                Image(systemName: "stop.fill").frame(width: 18, height: 18)
            }
            .buttonStyle(.glass)
            .help("Stop the turn (Escape)")
            .keyboardShortcut(.escape, modifiers: [])
        } else {
            Button(action: submit) {
                Image(systemName: "arrow.up").fontWeight(.semibold).frame(width: 18, height: 18)
            }
            .buttonStyle(.glassProminent)
            .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || session.state == .starting)
            .help(session.state == .working ? "Steer: send now, read at the next step (Return)" : "Send (Return)")
        }
    }

    private var placeholder: String {
        if session.state == .starting { return "Starting \(session.kind.title)…" }
        if session.state == .working { return session.canSteer ? "Steer the agent while it works" : "Claude Code is working (esc to stop)" }
        return session.canSteer ? "Ask \(session.kind.title), ! for a shell command, / for commands" : "Ask \(session.kind.title), / for commands"
    }

    private func recall(_ step: Int) -> KeyPress.Result {
        guard !history.isEmpty, draft.isEmpty || historyIndex != nil else { return .ignored }
        let i = max(0, min(history.count, (historyIndex ?? history.count) + step))
        historyIndex = i == history.count ? nil : i
        draft = historyIndex.map { history[$0] } ?? ""
        return .handled
    }

    private func submit() {
        let t = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        if t.hasPrefix("/"), let c = commands.first(where: { $0.name == t.lowercased() }) {
            draft = ""
            switch c.name {
            case "/compact": session.compact()
            case "/new": app.restart(session, fresh: true)
            case "/terminal": app.continueInTerminal(session)
            case "/changes": UserDefaults.standard.set(true, forKey: "showChanges")
            default: break
            }
            return
        }
        if session.kind == .claude && session.state == .working { return }
        history.append(t)
        historyIndex = nil
        draft = ""
        if session.canSteer && t.hasPrefix("!") {
            let cmd = String(t.dropFirst()).trimmingCharacters(in: .whitespaces)
            if !cmd.isEmpty { session.shell(cmd) }
        } else {
            session.send(t)
        }
    }
}

/// Context used, as a small ring and "48K of 1M".
struct ContextMeter: View {
    let used: Int
    let window: Int?
    var body: some View {
        let frac = window.map { min(1, Double(used) / Double(max($0, 1))) }
        HStack(spacing: 5) {
            if let frac {
                ZStack {
                    Circle().stroke(.quaternary, lineWidth: 2.5)
                    Circle().trim(from: 0, to: frac)
                        .stroke(frac > 0.85 ? Color.orange : Color.accentColor, style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                }
                .frame(width: 12, height: 12)
            }
            Text(window.map { "\(Fmt.tokens(used)) of \(Fmt.tokens($0))" } ?? "\(Fmt.tokens(used)) tokens")
                .monospacedDigit()
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .help("Context used by the conversation")
    }
}

/// In place of the composer once the agent has exited.
private struct EndedBar: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession
    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "stop.circle").foregroundStyle(.secondary)
            Text(session.state.label).foregroundStyle(.secondary)
            Spacer()
            if session.sessionFile != nil {
                Button("Continue in Terminal") { app.continueInTerminal(session) }
                    .buttonStyle(.glass)
                Button("Resume Here") { app.restart(session, fresh: false) }
                    .buttonStyle(.glassProminent)
                    .disabled(!app.server.isUp)
            } else {
                Button("New Session Here") { app.restart(session, fresh: true) }
                    .buttonStyle(.glassProminent)
                    .disabled(!app.server.isUp)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .glassEffect(.regular, in: .rect(cornerRadius: 18))
        .padding(.horizontal, 24)
        .padding(.bottom, 14)
        .frame(maxWidth: 820)
        .frame(maxWidth: .infinity)
    }
}

// MARK: changes

/// The project's uncommitted changes, file by file, with each file's diff.
struct ChangesPane: View {
    let changes: GitChanges
    let session: AgentSession
    @State private var selected: String?

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Changes").font(.headline)
                    if let b = changes.branch {
                        Label(b, systemImage: "arrow.triangle.branch").font(.caption).foregroundStyle(.secondary)
                    }
                }
                Spacer()
                if !changes.files.isEmpty {
                    let t = changes.totals
                    HStack(spacing: 4) {
                        Text("+\(t.added)").foregroundStyle(.green)
                        Text("−\(t.removed)").foregroundStyle(.red)
                    }
                    .font(.caption.monospacedDigit())
                }
                Button {
                    Task { await changes.refresh() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .disabled(changes.loading)
                .help("Refresh")
            }
            .padding(12)
            Divider()
            content
        }
    }

    @ViewBuilder private var content: some View {
        if changes.isRepo == false {
            ContentUnavailableView("Not a Git repository", systemImage: "arrow.triangle.branch",
                                   description: Text("Changes show here when the folder is a Git repository."))
        } else if changes.files.isEmpty {
            ContentUnavailableView(changes.isRepo == nil ? "Reading changes" : "No changes", systemImage: "checkmark.circle",
                                   description: Text(changes.isRepo == nil ? "" : "The working tree matches the last commit. Files the agent edits show here."))
        } else {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    ForEach(changes.files) { f in
                        FileChange(file: f, diff: changes.diffs[f.path] ?? "", folder: session.folder,
                                   open: selected == nil ? changes.files.count <= 4 : selected == f.path) {
                            selected = selected == f.path ? "" : f.path
                        }
                    }
                }
                .padding(12)
            }
        }
    }
}

private struct FileChange: View {
    let file: GitChanges.File
    let diff: String
    let folder: URL
    let open: Bool
    let toggle: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button(action: toggle) {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.right")
                        .font(.caption2.weight(.semibold))
                        .rotationEffect(.degrees(open ? 90 : 0))
                        .foregroundStyle(.tertiary)
                    Text(badge).font(.caption2.weight(.bold).monospaced()).foregroundStyle(badgeColor).frame(width: 14)
                    Text((file.path as NSString).lastPathComponent).lineLimit(1)
                    Text((file.path as NSString).deletingLastPathComponent).font(.caption).foregroundStyle(.tertiary).lineLimit(1).truncationMode(.head)
                    Spacer(minLength: 4)
                    HStack(spacing: 3) {
                        if file.added > 0 { Text("+\(file.added)").foregroundStyle(.green) }
                        if file.removed > 0 { Text("−\(file.removed)").foregroundStyle(.red) }
                    }
                    .font(.caption.monospacedDigit())
                }
                .font(.callout)
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .contextMenu {
                Button("Open") { NSWorkspace.shared.open(folder.appending(path: file.path)) }
                Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([folder.appending(path: file.path)]) }
                Button("Copy Path") { Pasteboard.copy(file.path) }
            }
            if open {
                if diff.isEmpty { Text(file.status == "D" ? "Deleted" : "No text changes").font(.caption).foregroundStyle(.secondary) }
                else { DiffView(diff: Self.body(diff), maxLines: 600) }
            }
        }
    }

    private var badge: String { file.status == "??" ? "U" : String(file.status.prefix(1)) }
    private var badgeColor: Color {
        switch badge {
        case "A", "U": .green
        case "D": .red
        default: .orange
        }
    }

    /// The hunks of `git diff` output, without its header lines.
    static func body(_ d: String) -> String {
        d.split(separator: "\n", omittingEmptySubsequences: false)
            .drop { !$0.hasPrefix("@@") && !$0.hasPrefix("+") }
            .joined(separator: "\n")
    }
}

// MARK: details

struct SessionDetails: View {
    let session: AgentSession
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        Form {
            LabeledContent("Agent", value: session.kind.title)
            LabeledContent("Folder", value: session.folder.path)
            if let m = session.model { LabeledContent("Model", value: m) }
            if let f = session.sessionFile { LabeledContent(session.kind == .claude ? "Session ID" : "Session file", value: f).textSelection(.enabled) }
            if let p = session.processID { LabeledContent("Process", value: "\(p)") }
            SwiftUI.Section("Continue in a terminal") {
                CommandBox(command: session.terminalCommand)
            }
            SwiftUI.Section("Log") {
                ScrollView {
                    Text(session.log.isEmpty ? "Nothing logged." : session.log)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 200)
            }
        }
        .formStyle(.grouped)
        .frame(width: 600)
        .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
    }
}

enum Pasteboard {
    static func copy(_ s: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(s, forType: .string)
    }
    static func tilde(_ p: String) -> String { (p as NSString).abbreviatingWithTildeInPath }
}

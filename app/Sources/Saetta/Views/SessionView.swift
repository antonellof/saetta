import SwiftUI
import UniformTypeIdentifiers

/// One agent session, laid out like a coding agent's window: the conversation in a centered
/// column, the composer floating at the bottom on Liquid Glass (the one custom glass control),
/// and the project's Git changes in an inspector on the right. Everything the terminal agent
/// does has a place here: `!command` runs a shell command, `/` lists the session commands, Escape
/// stops the turn, and Continue in Terminal hands the same conversation to the real CLI.
struct SessionView: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession
    @State private var changes: GitChanges
    @State private var workspace: Workspace
    @State private var github: GitHubRepo
    @AppStorage("showChanges") private var showChanges = true
    @AppStorage("inspectorTab") private var inspectorTab = "changes"
    @State private var showDetails = false
    @AppStorage(Prefs.chatWidth) private var width = "default"
    @AppStorage(Prefs.chatTextSize) private var size = "default"
    @AppStorage(Prefs.textFont) private var textFamily = ""
    @AppStorage(Prefs.followOutput) private var followOutput = true

    private var chatWidth: CGFloat { width == "narrow" ? 680 : width == "full" ? .infinity : 820 }
    private var textScale: CGFloat { size == "small" ? 0.9 : size == "large" ? 1.2 : 1 }

    init(session: AgentSession) {
        self.session = session
        _changes = State(initialValue: GitChanges(folder: session.folder))
        _workspace = State(initialValue: AppModel.shared.workspace(for: session.folder))
        _github = State(initialValue: AppModel.shared.github(for: session.folder))
    }

    var body: some View {
        HSplitView {
            conversation
                .frame(minWidth: 420, idealWidth: workspace.openFiles.isEmpty ? 900 : 480, maxWidth: .infinity)
            if !workspace.openFiles.isEmpty {
                EditorArea(workspace: workspace)
                    .frame(minWidth: 420, idealWidth: 760, maxWidth: .infinity)
                    .layoutPriority(1)
            }
        }
        .navigationTitle(session.title)
        .navigationSubtitle(subtitle)
        .inspector(isPresented: $showChanges) {
            VStack(spacing: 0) {
                Picker("Panel", selection: $inspectorTab) {
                    Text("Files").tag("files")
                    Text(changes.files.isEmpty ? "Changes" : "Changes \(changes.files.count)").tag("changes")
                    Text("GitHub").tag("github")
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .padding(.horizontal, 12)
                .padding(.top, 8)
                .padding(.bottom, 2)
                if inspectorTab == "files" {
                    FilesPane(workspace: workspace, changes: changes)
                } else if inspectorTab == "github" {
                    GitHubPane(github: github, session: session)
                } else {
                    ChangesPane(changes: changes, session: session, workspace: workspace)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .inspectorColumnWidth(min: 260, ideal: 340, max: 640)
        }
        .toolbar { toolbar }
        .sheet(isPresented: $showDetails) { SessionDetails(session: session) }
        .task { await changes.refresh() }
        .onChange(of: session.fileChanges) { _, _ in diskChanged() }
        .onChange(of: session.state) { _, s in if s == .idle { diskChanged() } }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in diskChanged() }
        .task(id: session.id) {
            // open tabs follow the disk also for changes this session did not report (another
            // session in the folder, an editor elsewhere): a date check per open file
            while !Task.isCancelled {
                workspace.syncWithDisk()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    /// The agent (or something else) changed files: Changes, the tree and the open tabs follow.
    private func diskChanged() {
        Task { await changes.refresh() }
        workspace.syncWithDisk()
        workspace.reloadExpanded()
    }

    private var conversation: some View {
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
                .frame(maxWidth: chatWidth, alignment: .leading)
                .frame(maxWidth: .infinity)
                .environment(\.chatScale, textScale)
                .environment(\.agentSession, session)
                .font(AppFonts.text(textFamily, size: 13 * textScale))
            }
            .defaultScrollAnchor(followOutput ? .bottom : .top)
            .onChange(of: session.items.count) { _, _ in
                guard followOutput else { return }
                withAnimation(.easeOut(duration: 0.15)) { proxy.scrollTo("end", anchor: .bottom) }
            }
            .onChange(of: session.items.last) { _, _ in if followOutput { proxy.scrollTo("end", anchor: .bottom) } }
            .safeAreaInset(edge: .bottom) {
                if session.isRunning {
                    Composer(session: session)
                } else {
                    EndedBar(session: session)
                }
            }
        }
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
            ToolbarItemGroup {
                Button {
                    app.continueInTerminal(session)
                } label: {
                    Label("Continue in Terminal", systemImage: "apple.terminal")
                }
                .help("Close this window's session and continue the same conversation in your terminal")
                .disabled(session.sessionFile == nil && !session.items.isEmpty)
                Menu {
                    Button("Go to File…") {
                        showChanges = true
                        inspectorTab = "files"
                        workspace.searchRequest += 1
                    }
                    .keyboardShortcut("p", modifiers: .command)
                    Button("Pull Requests and Issues") {
                        showChanges = true
                        inspectorTab = "github"
                    }
                    .keyboardShortcut("g", modifiers: [.command, .option])
                    Button("Rename Session…") { app.renamingSession = session.id }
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
                    Label("Files, Changes and GitHub", systemImage: "sidebar.trailing")
                }
                .help("Show the project's files, changes, pull requests and issues (⌥⌘I)")
                .keyboardShortcut("i", modifiers: [.command, .option])
            }
    }

    private var subtitle: String {
        var parts = [session.kind.title]
        if let b = changes.branch { parts.append(b) }
        parts.append(session.statusLabel)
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
                VStack(alignment: .trailing, spacing: 6) {
                    if !item.images.isEmpty {
                        HStack(spacing: 6) {
                            ForEach(item.images, id: \.self) { Thumbnail(url: $0, size: 96) }
                        }
                    }
                    if !t.isEmpty {
                        Text(t)
                            .textSelection(.enabled)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 9)
                            .background(.fill.tertiary, in: .rect(cornerRadius: 16))
                    }
                }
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
                    Image(systemName: "exclamationmark").chatFont(10, .bold).foregroundStyle(.orange)
                    Text("Shell command").chatFont(12).foregroundStyle(.secondary)
                    if running { ProgressView().controlSize(.mini) }
                }
                TerminalBox(command: cmd, text: out, isError: (code ?? 0) != 0, exitCode: code)
            }
        case .turnEnd(let s):
            HStack(spacing: 8) {
                Rectangle().fill(.quaternary).frame(height: 1)
                Text("Worked for \(Fmt.duration(s))").chatFont(10).foregroundStyle(.tertiary).fixedSize()
                Rectangle().fill(.quaternary).frame(height: 1)
            }
            .padding(.vertical, 2)
        case .notice(let t):
            Label(t, systemImage: "info.circle").chatFont(12).foregroundStyle(.secondary)
        case .approval(let a):
            ApprovalCard(approval: a)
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
                Text("esc to stop").chatFont(10).foregroundStyle(.tertiary)
            }
            .chatFont(12)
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
            AgentIcon(kind: session.kind, size: 64)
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
    @State private var attachments: [Attachment] = []
    @AppStorage(Prefs.textFont) private var textFamily = ""
    @AppStorage(Prefs.codeFont) private var codeFamily = ""
    @State private var attachError: String?
    @State private var dropTarget = false
    @State private var pasteMonitor: Any?
    @State private var history: [String] = []
    @State private var historyIndex: Int?
    @State private var confirmPack: ModelList.Model?
    @State private var showContext = ProcessInfo.processInfo.environment["SAETTA_APP_SHOW"] == "context" // development
    @FocusState private var focused: Bool

    private var isShell: Bool { session.canSteer && draft.hasPrefix("!") }
    private var commands: [SlashCommand] {
        var c = [SlashCommand(name: "/terminal", help: "continue this conversation in your terminal")]
        if session.kind != .claude {
            c.insert(SlashCommand(name: "/compact", help: "summarize the conversation to free context"), at: 0)
            c.insert(SlashCommand(name: "/new", help: "start a fresh conversation in this folder"), at: 1)
        }
        c.append(SlashCommand(name: "/changes", help: "show the project's changes"))
        c.append(SlashCommand(name: "/files", help: "show the project's files"))
        c.append(SlashCommand(name: "/github", help: "show the repository's pull requests and issues"))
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
                    if !attachments.isEmpty || attachError != nil {
                        attachmentStrip
                    }
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        if isShell {
                            Text("shell").font(.caption.weight(.semibold)).foregroundStyle(.orange)
                                .padding(.horizontal, 6).padding(.vertical, 2)
                                .background(.orange.opacity(0.15), in: .capsule)
                        }
                        TextField(placeholder, text: $draft, axis: .vertical)
                            .textFieldStyle(.plain)
                            .font(isShell ? AppFonts.code(codeFamily, size: 13) : AppFonts.text(textFamily, size: 13))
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
                    .background {
                        // Escape stops the turn even while a steer is being typed
                        if session.state == .working {
                            Button("", action: session.abort).keyboardShortcut(.escape, modifiers: []).hidden()
                        }
                    }
                }
                .padding(.horizontal, 14)
                .padding(.top, 12)
                .padding(.bottom, 9)
                .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 20))
                .overlay {
                    if dropTarget {
                        RoundedRectangle(cornerRadius: 20).strokeBorder(.tint, style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                    }
                }
                .dropDestination(for: URL.self) { urls, _ in
                    let images = urls.filter { u in UTType(filenameExtension: u.pathExtension)?.conforms(to: .image) ?? false }
                    guard !images.isEmpty else { return false }
                    attach(images)
                    return true
                } isTargeted: { dropTarget = $0 }
            }
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 14)
        .frame(maxWidth: 820)
        .frame(maxWidth: .infinity)
        .onAppear {
            focused = true
            // ⌘V with an image (and no text) on the clipboard attaches it; text pastes as usual
            pasteMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { e in
                guard focused, e.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
                      e.charactersIgnoringModifiers == "v", pasteImage() else { return e }
                return nil
            }
        }
        .onDisappear { if let m = pasteMonitor { NSEvent.removeMonitor(m); pasteMonitor = nil } }
        .onChange(of: session.composerInsert) { _, t in
            guard let t else { return }
            draft = draft.isEmpty ? t : draft + "\n\n" + t
            session.composerInsert = nil
            focused = true
        }
        .confirmationDialog("Switch the server to \(confirmPack.map { $0.title ?? $0.name } ?? "")?", isPresented: Binding(get: { confirmPack != nil }, set: { if !$0 { confirmPack = nil } }), presenting: confirmPack) { m in
            Button("Switch Model") { app.switchServerModel(to: m.packArg) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            let n = app.sessions.filter(\.isRunning).count + app.externalSessions.count
            Text("Every agent on the server moves to the new model. \(n > 1 ? "The \(n) sessions" : "This session") stop while it loads, and the ones in this window continue their conversations on it. Agents in a terminal need a restart to see its context size.")
        }
    }

    @ViewBuilder private var controls: some View {
        Button { chooseImages() } label: {
            Image(systemName: "paperclip")
        }
        .buttonStyle(.borderless)
        .help(session.modelTakesImages ? "Attach images (or paste or drop them here)"
              : "Attach images (or paste or drop them here). This model reads text only: the agent gets the files' paths, to use with its tools")
        modelMenu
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
        Button {
            session.refreshStats()
            showContext.toggle()
        } label: {
            ContextMeter(used: session.contextTokens ?? 0, window: session.contextWindow)
        }
        .buttonStyle(.borderless)
        .help("Context details")
        .popover(isPresented: $showContext, arrowEdge: .top) {
            ContextDetails(session: session)
        }
    }

    /// The model: this session's choices (Saetta Code and pi switch among the loaded model and
    /// their models.json providers), and the local packs the server can switch to.
    private var modelMenu: some View {
        Menu {
            if session.canSteer && session.availableModels.count > 1 {
                SwiftUI.Section("This session") {
                    ForEach(session.availableModels, id: \.self) { m in
                        Button {
                            session.setModel(m)
                        } label: {
                            if isCurrent(m) { Label(m.name, systemImage: "checkmark") } else { Text(choiceLabel(m)) }
                        }
                        .disabled(session.state == .working)
                    }
                }
            }
            SwiftUI.Section(app.server.isUp ? "Local model, for every agent" : "Local model") {
                let current = app.currentPack
                ForEach(app.models.downloaded) { m in
                    Button {
                        if m.id != current?.id { confirmPack = m }
                    } label: {
                        if m.id == current?.id { Label(m.title ?? m.name, systemImage: "checkmark") } else { Text(m.title ?? m.name) }
                    }
                    .disabled(!app.server.isUp || m.fits == false)
                }
            }
            Divider()
            Button("Manage Models…") { app.selection = .section(.models) }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: session.kind.symbol)
                Text(app.switchingModel.map { "Switching to \($0)…" } ?? session.model ?? session.kind.title).lineLimit(1)
            }
        }
        .menuStyle(.button)
        .buttonStyle(.borderless)
        .font(.caption)
        .fixedSize()
        .help(app.server.isUp ? "Switch the model" : "This session shares a model Saetta Code holds; switch it there")
    }

    private func isCurrent(_ m: AgentSession.ModelChoice) -> Bool {
        let sameID: Bool = m.id == session.modelID
        let sameProvider: Bool = m.provider == session.modelProvider
        return sameID && sameProvider
    }

    private func choiceLabel(_ m: AgentSession.ModelChoice) -> String {
        m.provider == "saetta" ? m.name : m.name + "  ·  " + m.provider
    }

    @ViewBuilder private var sendButton: some View {
        if session.state == .working && (draft.isEmpty || !session.canSteer) {
            Button(action: session.abort) {
                Image(systemName: "stop.fill").font(.system(size: 11, weight: .bold)).frame(width: 22, height: 22)
            }
            .buttonStyle(.glassProminent)
            .buttonBorderShape(.circle)
            .tint(.primary)
            .help("Stop the turn (Escape)")
        } else {
            Button(action: submit) {
                Image(systemName: "arrow.up").font(.system(size: 13, weight: .bold)).frame(width: 22, height: 22)
            }
            .buttonStyle(.glassProminent)
            .buttonBorderShape(.circle)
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

    private var attachmentStrip: some View {
        HStack(spacing: 8) {
            ForEach(attachments) { a in
                ZStack(alignment: .topTrailing) {
                    Thumbnail(url: a.url, size: 54)
                    Button {
                        attachments.removeAll { $0.id == a.id }
                    } label: {
                        Image(systemName: "xmark.circle.fill").symbolRenderingMode(.palette)
                            .foregroundStyle(.white, .black.opacity(0.7))
                    }
                    .buttonStyle(.plain)
                    .offset(x: 5, y: -5)
                    .help("Remove")
                }
            }
            if let attachError {
                Label(attachError, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
            } else if !session.modelTakesImages {
                Text("The model reads text: \(session.kind.title) gets the image files by path.")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(2)
            }
            Spacer(minLength: 0)
        }
        .padding(.top, 4)
    }

    private func chooseImages() {
        let p = NSOpenPanel()
        p.allowedContentTypes = [.image]
        p.allowsMultipleSelection = true
        p.canChooseDirectories = false
        p.prompt = "Attach"
        if p.runModal() == .OK { attach(p.urls) }
        focused = true
    }

    private func attach(_ urls: [URL]) {
        attachError = nil
        for u in urls {
            do { attachments.append(try Attachment.copy(u)) } catch { attachError = error.localizedDescription }
        }
    }

    /// Attaches the clipboard's image when it holds one and no text; false otherwise.
    private func pasteImage() -> Bool {
        let pb = NSPasteboard.general
        if pb.string(forType: .string) != nil { return false }
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingContentsConformToTypes: [UTType.image.identifier]]) as? [URL], !urls.isEmpty {
            attach(urls)
            return true
        }
        guard let img = NSImage(pasteboard: pb) else { return false }
        attachError = nil
        do { attachments.append(try Attachment.save(img)) } catch { attachError = error.localizedDescription }
        return true
    }

    private func submit() {
        let t = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.isEmpty && !attachments.isEmpty {
            draft = ""
            session.send("", images: attachments)
            attachments = []
            return
        }
        guard !t.isEmpty else { return }
        if t.hasPrefix("/"), let c = commands.first(where: { $0.name == t.lowercased() }) ?? (matching.count == 1 ? matching.first : nil) {
            draft = ""
            switch c.name {
            case "/compact": session.compact()
            case "/new": app.restart(session, fresh: true)
            case "/terminal": app.continueInTerminal(session)
            case "/changes", "/files", "/github":
                UserDefaults.standard.set(true, forKey: "showChanges")
                UserDefaults.standard.set(String(c.name.dropFirst()), forKey: "inspectorTab")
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
            session.send(t, images: attachments)
            attachments = []
            attachError = nil
        }
    }
}

/// A small preview of an image file, rounded; a click opens the file.
struct Thumbnail: View {
    let url: URL
    var size: CGFloat = 54
    var body: some View {
        Group {
            if let img = NSImage(contentsOf: url) {
                Image(nsImage: img).resizable().scaledToFill()
            } else {
                Image(systemName: "photo").foregroundStyle(.secondary)
            }
        }
        .frame(width: size, height: size)
        .clipShape(.rect(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(.quaternary))
        .contentShape(.rect)
        .onTapGesture { NSWorkspace.shared.open(url) }
        .help(url.lastPathComponent)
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
                .lineLimit(1)
                .fixedSize()
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .help("Context used by the conversation")
    }
}

/// The context in detail, as `/context` and `/session` show it in the terminal: how full the
/// window is, what is in the conversation, the tokens of the session, and the server's share.
struct ContextDetails: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession

    var body: some View {
        let st = session.stats
        let used = st.contextTokens.map { Int($0) } ?? session.contextTokens ?? 0
        let window = session.contextWindow
        let frac = window.map { min(1, Double(used) / Double(max($0, 1))) } ?? 0
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .firstTextBaseline) {
                    Text("Context").font(.headline)
                    Spacer()
                    Text(window.map { _ in String(format: "%.1f%%", frac * 100) } ?? "").font(.headline.monospacedDigit())
                        .foregroundStyle(frac > 0.85 ? .orange : .primary)
                }
                GeometryReader { g in
                    ZStack(alignment: .leading) {
                        Capsule().fill(.quaternary)
                        Capsule().fill(frac > 0.85 ? Color.orange : Color.accentColor).frame(width: max(4, g.size.width * frac))
                    }
                }
                .frame(height: 8)
                HStack {
                    Text("\(Fmt.tokens(used)) used").monospacedDigit()
                    Spacer()
                    if let w = window { Text("\(Fmt.tokens(max(0, w - used))) free of \(Fmt.tokens(w))").monospacedDigit() }
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            Divider()
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 5) {
                section("Conversation")
                row("Your messages", "\(st.userMessages)")
                row("Agent replies", "\(st.assistantMessages)")
                row("Tool calls", "\(st.toolCalls)")
                section("Tokens this session")
                row("Prompt, read anew", Fmt.tokens(Int(st.input)))
                row("Prompt, reused", Fmt.tokens(Int(st.cacheRead)))
                if st.cacheWrite > 0 { row("Prompt, kept for reuse", Fmt.tokens(Int(st.cacheWrite))) }
                row("Written by the model", Fmt.tokens(Int(st.output)))
                if st.cost > 0 { row("Cost", String(format: "$%.4f", st.cost)) }
                section("Model")
                row("Model", session.model ?? "?")
                if let w = window { row("Context window", Fmt.tokens(w)) }
                if let m = app.server.metrics, app.server.isUp {
                    section("Server")
                    row("Largest context", Fmt.tokens(m.ctx))
                    row("Conversations kept", "\(m.conversations.count) of \(m.convs)")
                    if let last = m.recent.last, last.prompt > 0 {
                        row("Last request", "\(Fmt.tokens(last.prompt)) prompt, \(Int(Double(last.reused) / Double(last.prompt) * 100))% reused")
                    }
                }
            }
            .font(.callout)
            if session.kind != .claude {
                Divider()
                HStack {
                    Text("Compacting summarizes the conversation so far to free the window.")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Compact") { session.compact() }
                        .disabled(session.state == .working || !session.isRunning)
                }
            }
        }
        .padding(16)
        .frame(width: 360)
    }

    private func section(_ t: String) -> some View {
        GridRow {
            Text(t).font(.caption.weight(.semibold)).foregroundStyle(.secondary).padding(.top, 6)
                .gridCellColumns(2)
        }
    }

    private func row(_ k: String, _ v: String) -> some View {
        GridRow {
            Text(k).foregroundStyle(.secondary)
            Text(v).monospacedDigit().frame(maxWidth: .infinity, alignment: .trailing)
        }
    }
}

/// In place of the composer once the agent has exited.
private struct EndedBar: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession
    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "stop.circle").foregroundStyle(.secondary)
            Text(session.statusLabel).foregroundStyle(.secondary)
            Spacer()
            if session.sessionFile != nil {
                Button("Continue in Terminal") { app.continueInTerminal(session) }
                    .buttonStyle(.glass)
                Button("Resume Here") { app.restart(session, fresh: false) }
                    .buttonStyle(.glassProminent)
                    .disabled(!app.canJoin(session.kind))
            } else {
                Button("New Session Here") { app.restart(session, fresh: true) }
                    .buttonStyle(.glassProminent)
                    .disabled(!app.canJoin(session.kind))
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

/// The project's uncommitted changes as a Git client shows them: the branch and its upstream,
/// the last commit, the files grouped as staged, unstaged and untracked with their diffstat, and
/// the selected file's diff with line numbers below.
struct ChangesPane: View {
    let changes: GitChanges
    let session: AgentSession
    var workspace: Workspace? = nil
    @State private var selected: String?

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if changes.isRepo == false {
                ContentUnavailableView("Not a Git repository", systemImage: "arrow.triangle.branch",
                                       description: Text("Changes show here when the folder is a Git repository."))
            } else if changes.isRepo == nil {
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if changes.files.isEmpty {
                ContentUnavailableView("Working tree clean", systemImage: "checkmark.circle",
                                       description: Text("Nothing to commit. Files the agent changes show here."))
            } else {
                fileList.frame(height: listHeight)
                Divider()
                diffPane.frame(maxHeight: .infinity)
            }
        }
        .onChange(of: changes.files) { _, files in
            if selected == nil || !files.contains(where: { $0.id == selected }) { selected = firstWithDiff }
        }
        .onAppear { if selected == nil { selected = firstWithDiff } }
    }

    private var listHeight: CGFloat { min(CGFloat(changes.files.count) * 24 + CGFloat(groups.count) * 26 + 14, 240) }
    /// The first file in the list's order with lines to show.
    private var firstWithDiff: String? {
        let ordered = groups.flatMap { changes.files(in: $0) }
        return (ordered.first { $0.added + $0.removed > 0 } ?? ordered.first)?.id
    }
    private var groups: [GitChanges.File.Group] { GitChanges.File.Group.allCases.filter { !changes.files(in: $0).isEmpty } }

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "arrow.triangle.branch").foregroundStyle(.secondary)
                Text(changes.branch ?? "No branch").font(.headline).lineLimit(1)
                if changes.upstream != nil {
                    HStack(spacing: 6) {
                        if changes.ahead > 0 { Label("\(changes.ahead)", systemImage: "arrow.up") }
                        if changes.behind > 0 { Label("\(changes.behind)", systemImage: "arrow.down") }
                        if changes.ahead == 0 && changes.behind == 0 { Text("up to date") }
                    }
                    .labelStyle(.titleAndIcon)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .help("Against \(changes.upstream ?? "")")
                }
                Spacer()
                Button {
                    Task { await changes.refresh() }
                } label: {
                    if changes.loading { ProgressView().controlSize(.mini) } else { Image(systemName: "arrow.clockwise") }
                }
                .buttonStyle(.borderless)
                .help("Refresh")
            }
            if let c = changes.lastCommit {
                HStack(spacing: 6) {
                    Text(c.hash).font(.caption.monospaced()).foregroundStyle(.secondary)
                    Text(c.subject).font(.caption).lineLimit(1).truncationMode(.tail)
                    Spacer(minLength: 4)
                    Text(c.when).font(.caption).foregroundStyle(.tertiary).fixedSize()
                }
                .help("Last commit")
            }
            if !changes.files.isEmpty {
                let t = changes.totals
                HStack(spacing: 6) {
                    Text("\(changes.files.count) \(changes.files.count == 1 ? "file" : "files") changed").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    DiffStat(added: t.added, removed: t.removed)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
    }

    private var fileList: some View {
        List(selection: $selected) {
            ForEach(groups, id: \.self) { g in
                SwiftUI.Section {
                    ForEach(changes.files(in: g)) { f in
                        FileRow(file: f).tag(f.id)
                            .contextMenu { fileMenu(f) }
                    }
                } header: {
                    Text("\(title(g)) · \(changes.files(in: g).count)")
                }
            }
        }
        .listStyle(.sidebar)
        .scrollContentBackground(.hidden)
    }

    @ViewBuilder private var diffPane: some View {
        if let id = selected, let f = changes.files.first(where: { $0.id == id }) {
            VStack(spacing: 0) {
                HStack(spacing: 8) {
                    StatusBadge(code: f.code)
                    VStack(alignment: .leading, spacing: 0) {
                        Text(f.path).font(.callout.monospaced()).lineLimit(1).truncationMode(.head)
                        if let o = f.oldPath { Text("renamed from \(o)").font(.caption).foregroundStyle(.secondary).lineLimit(1) }
                        if let n = f.note { Text(n).font(.caption).foregroundStyle(.secondary).lineLimit(1) }
                    }
                    Spacer(minLength: 6)
                    DiffStat(added: f.added, removed: f.removed, bar: false)
                    Menu {
                        fileMenu(f)
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                    .menuStyle(.button)
                    .buttonStyle(.borderless)
                    .fixedSize()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(.bar)
                Divider()
                ScrollView([.vertical]) {
                    let d = changes.diffs[f.id] ?? ""
                    if f.binary {
                        Text("Binary file not shown").font(.callout).foregroundStyle(.secondary).padding(20)
                    } else if UnifiedDiff(d).lines.isEmpty, f.code == "R" || f.code == "C" {
                        Text("Renamed from \(f.oldPath ?? "its old path") with no other change").font(.callout).foregroundStyle(.secondary).padding(20)
                    } else if false {
                        Text("Binary file not shown").font(.callout).foregroundStyle(.secondary).padding(20)
                    } else if d.isEmpty {
                        Text(f.code == "D" ? "File deleted" : f.code == "R" ? "Renamed without changes" : "No text changes")
                            .font(.callout).foregroundStyle(.secondary).padding(20)
                    } else {
                        DiffView(diff: d, maxLines: 3000, framed: false)
                    }
                }
            }
        } else {
            Text("Select a file").foregroundStyle(.secondary).frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    @ViewBuilder private func fileMenu(_ f: GitChanges.File) -> some View {
        let url = changes.url(of: f)
        if let workspace, f.code != "D" { Button("Open in Editor") { workspace.open(url: url) } }
        Button("Open with Default App") { NSWorkspace.shared.open(url) }
        Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
        Divider()
        Button("Copy Path") { Pasteboard.copy(f.path) }
        Button("Copy Diff") { Pasteboard.copy(changes.diffs[f.id] ?? "") }
    }

    private func title(_ g: GitChanges.File.Group) -> String {
        switch g {
        case .conflicted: "Conflicts"
        case .staged: "Staged"
        case .unstaged: "Changes"
        case .untracked: "Untracked"
        }
    }
}

private struct FileRow: View {
    let file: GitChanges.File
    var body: some View {
        HStack(spacing: 7) {
            StatusBadge(code: file.code)
            Text((file.path as NSString).lastPathComponent).lineLimit(1)
            Text((file.path as NSString).deletingLastPathComponent)
                .font(.caption)
                .foregroundStyle(.tertiary)
                .lineLimit(1)
                .truncationMode(.head)
            Spacer(minLength: 4)
            if file.binary {
                Text("bin").font(.caption).foregroundStyle(.tertiary)
            } else {
                DiffStat(added: file.added, removed: file.removed)
            }
        }
        .help(file.path)
    }
}

/// M, A, D, R, U as Git clients show them: a letter in its color.
struct StatusBadge: View {
    let code: Character
    var body: some View {
        Text(code == "?" ? "U" : String(code))
            .font(.system(size: 10, weight: .bold, design: .monospaced))
            .foregroundStyle(color)
            .frame(width: 16, height: 16)
            .background(color.opacity(0.15), in: .rect(cornerRadius: 4))
            .help(label)
    }
    private var color: Color {
        switch code {
        case "A", "?": .gitAdded
        case "D", "U": .gitRemoved
        case "R", "C": .gitRenamed
        default: .gitModified
        }
    }
    private var label: String {
        switch code {
        case "A": "Added"
        case "?": "Untracked"
        case "D": "Deleted"
        case "R": "Renamed"
        case "C": "Copied"
        case "U": "Conflict: resolve it, then stage the file"
        default: "Modified"
        }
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

extension EnvironmentValues {
    /// The session the transcript belongs to, for rows that act on it (approvals).
    @Entry var agentSession: AgentSession?
}

/// Claude Code asking before a tool runs: what it wants to do, then Deny, Allow for this
/// session (its suggested rule) or Allow. Once answered it folds to one line.
struct ApprovalCard: View {
    @Environment(\.agentSession) private var session
    let approval: TranscriptItem.Approval

    var body: some View {
        let info = ToolInfo(name: approval.tool, args: approval.args)
        if let d = approval.decision {
            HStack(spacing: 6) {
                Image(systemName: d == .denied || d == .cancelled ? "hand.raised" : "checkmark.shield")
                    .foregroundStyle(d == .denied ? Color.red : d == .cancelled ? Color.secondary : Color.green)
                Text(decided(d)).foregroundStyle(.secondary)
                Text(info.subject).chatFont(12, design: .monospaced).foregroundStyle(.secondary).lineLimit(1)
            }
            .chatFont(12)
        } else {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "hand.raised.fill").foregroundStyle(.orange)
                    Text("\(session?.kind.title ?? "The agent") wants to \(action(info))")
                        .chatFont(13, .semibold)
                }
                if let d = approval.description, !d.isEmpty, d != info.command {
                    Text(d).chatFont(12).foregroundStyle(.secondary)
                }
                detail(info)
                HStack {
                    Spacer()
                    Button("Deny", role: .destructive) { session?.answer(approval.requestID, .denied) }
                    if approval.canRemember {
                        Button(approval.remembersEdits ? "Allow Edits for This Session" : "Allow for This Session") { session?.answer(approval.requestID, .allowedForSession) }
                            .help(approval.remembersEdits ? "Claude Code accepts file edits without asking until the session ends"
                                                          : "Claude Code keeps the rule it suggested until the session ends")
                    }
                    Button("Allow") { session?.answer(approval.requestID, .allowed) }
                        .buttonStyle(.borderedProminent)
                }
                .controlSize(.regular)
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.orange.opacity(0.07), in: .rect(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.orange.opacity(0.35)))
        }
    }

    private func action(_ i: ToolInfo) -> String {
        switch i.kind {
        case .shell: "run a command"
        case .edit: "edit " + i.subject
        case .write: "write " + i.subject
        case .read: "read " + i.subject
        case .web: "fetch " + i.subject
        default: "use " + approval.tool
        }
    }

    @ViewBuilder private func detail(_ i: ToolInfo) -> some View {
        if let c = i.command {
            TerminalBox(command: c, text: "", isError: false, exitCode: nil)
        } else if let d = i.argumentDiff {
            DiffView(diff: d, framed: true)
        } else if let p = i.path {
            Text(p).chatFont(11.5, design: .monospaced).textSelection(.enabled)
        } else if !i.subject.isEmpty {
            Text(i.subject).chatFont(11.5, design: .monospaced).textSelection(.enabled)
        }
    }

    private func decided(_ d: TranscriptItem.Approval.Decision) -> String {
        switch d {
        case .allowed: "Allowed"
        case .allowedForSession: "Allowed for this session"
        case .denied: "Denied"
        case .cancelled: "No longer asked"
        }
    }
}

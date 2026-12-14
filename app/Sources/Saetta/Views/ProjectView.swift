import SwiftUI

/// A project folder's window: its agent sessions and terminals as tabs, in panes side by side
/// (Split Right, ⌘D), the editor for the files opened from the Files panel, and the Files,
/// Changes and GitHub panel on the right. The tab the sidebar selects shows in its pane.
struct ProjectView: View {
    @Environment(AppModel.self) private var app
    let project: Project
    @State private var changes: GitChanges
    @State private var workspace: Workspace
    @State private var github: GitHubRepo
    @State private var showDetails = false
    /// The panel's width as last laid out: it comes back at that width, not at its minimum.
    /// Kept out of SwiftUI's state (a plain box): it changes while the divider is dragged,
    /// inside a layout pass, and panelFits reading it as state would hide the panel in that
    /// same pass, a layout loop AppKit stops with an exception.
    @State private var panelWidth = WidthBox()
    @AppStorage("showChanges") private var showChanges = true
    @AppStorage("inspectorTab") private var inspectorTab = "changes"
    @AppStorage("editorFontSize") private var editorFontSize = 12.0
    @AppStorage(Prefs.codeFont) private var codeFamily = ""

    init(project: Project) {
        self.project = project
        _changes = State(initialValue: GitChanges(folder: project.folder))
        _workspace = State(initialValue: AppModel.shared.workspace(for: project.folder))
        _github = State(initialValue: AppModel.shared.github(for: project.folder))
    }

    /// The tab of the focused pane.
    private var focusedTab: TabRef? { project.focused.current }
    /// The session the panel's actions go to (Ask Agent to Fix): the focused one, else the last.
    private var agent: AgentSession? {
        if case .agent(let id) = focusedTab, let s = app.session(id) { return s }
        return project.allTabs.reversed().lazy.compactMap { t -> AgentSession? in
            if case .agent(let id) = t { return app.session(id) } else { return nil }
        }.first
    }
    private var sessions: [AgentSession] {
        project.allTabs.compactMap { t in if case .agent(let id) = t { app.session(id) } else { nil } }
    }

    var body: some View {
        HSplitView {
            HSplitView {
                ForEach(project.panes) { pane in
                    PaneView(project: project, pane: pane, showDetails: $showDetails)
                        .frame(minWidth: ProjectLayout.floor, maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .frame(minWidth: CGFloat(project.panes.count) * ProjectLayout.floor, idealWidth: workspace.openFiles.isEmpty ? 900 : 560, maxWidth: .infinity)
            if !workspace.openFiles.isEmpty {
                EditorArea(workspace: workspace)
                    .frame(minWidth: ProjectLayout.floor, idealWidth: 760, maxWidth: .infinity)
                    .layoutPriority(1)
            }
        }
        .navigationTitle(project.name)
        .navigationSubtitle(subtitle)
        // the panel hides while the window has no room for it beside the panes, and comes back
        // when it widens; showChanges keeps the user's choice
        .inspector(isPresented: Binding(get: { showChanges && panelFits }, set: { v in if panelFits { showChanges = v } })) {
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
                    GitHubPane(github: github, session: agent)
                } else {
                    ChangesPane(changes: changes, session: agent, workspace: workspace)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { w in if w > 0 { panelWidth.value = w } }
            .inspectorColumnWidth(min: ProjectLayout.inspector, ideal: 340, max: 640)
        }
        .toolbar { toolbar }
        .task { await changes.refresh() }
        .onChange(of: sessions.map(\.fileChanges)) { _, _ in diskChanged() }
        .onChange(of: sessions.map { $0.state == .idle }) { _, _ in diskChanged() }
        .onChange(of: app.selection, initial: true) { _, sel in
            // the sidebar picked one of this project's tabs: show it in its pane
            switch sel {
            case .session(let id): project.show(.agent(id))
            case .terminal(let id): project.show(.terminal(id))
            default: break
            }
        }
        .onChange(of: editorFontSize) { _, _ in project.setTerminalFont(font) }
        .onChange(of: codeFamily) { _, _ in project.setTerminalFont(font) }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in diskChanged() }
        .task(id: project.id) {
            // open tabs follow the disk also for changes no session reported (an editor
            // elsewhere, a terminal tab): a date check per open file
            while !Task.isCancelled {
                workspace.syncWithDisk()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    /// Room for the panel, at the width it had, beside the sidebar and the panes at their narrowest.
    private var panelFits: Bool {
        let content = ProjectLayout.content(panes: project.panes.count, editor: !workspace.openFiles.isEmpty)
        return ProjectLayout.panelFits(window: app.windowWidth, sidebar: app.sidebarShown ? app.sidebarWidth : 0, content: content, panel: panelWidth.value)
    }

    private var font: NSFont { AppFonts.nsCode(codeFamily, size: editorFontSize) }

    /// The agent (or something else) changed files: Changes, the tree and the open tabs follow.
    private func diskChanged() {
        Task { await changes.refresh() }
        workspace.syncWithDisk()
        workspace.reloadExpanded()
    }

    private var subtitle: String {
        var parts: [String] = []
        switch focusedTab {
        case .agent(let id):
            if let s = app.session(id) { parts = [s.kind.title, s.statusLabel] }
        case .terminal(let id):
            if let t = project.terminals[id] { parts = [t.label] }
        case nil: break
        }
        if let b = changes.branch { parts.insert(b, at: min(1, parts.count)) }
        return parts.joined(separator: " · ")
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        ToolbarItemGroup {
            Button {
                app.newTerminal(in: project.folder)
            } label: {
                Label("New Terminal", systemImage: "apple.terminal")
            }
            .help("A terminal in the project's folder (⌃`)")
            .keyboardShortcut("`", modifiers: .control)
            Button {
                let p = project.splitRight(focusedTab)
                if p.tabs.isEmpty { app.newTerminal(in: project.folder, pane: p) }
            } label: {
                Label("Split Right", systemImage: "rectangle.split.2x1")
            }
            .help("Show the tab in a new pane on the right; a terminal fills it when the tab is alone (⌘D)")
            .keyboardShortcut("d", modifiers: .command)
            Menu {
                if case .agent(let id) = focusedTab, let s = app.session(id) {
                    Button("Rename Session…") { app.renamingSession = s.id }
                    Button("Copy Terminal Command") { Pasteboard.copy(s.terminalCommand) }
                    Button("Continue in Terminal App") { app.continueInTerminal(s) }
                        .disabled(s.sessionFile == nil && !s.items.isEmpty)
                    if s.kind != .claude {
                        Button("Compact Conversation") { s.compact() }
                            .disabled(!s.isRunning || s.state == .working)
                    }
                    Button("Session Details…") { showDetails = true }
                    Divider()
                }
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
                Button("Reveal Folder in Finder") { NSWorkspace.shared.activateFileViewerSelecting([project.folder]) }
                if let t = focusedTab {
                    Divider()
                    Button(isAgent(t) ? "Close Session" : "Close Terminal", role: .destructive) { close(t) }
                }
            } label: {
                Label("More", systemImage: "ellipsis")
            }
            Button {
                if showChanges && panelFits {
                    showChanges = false
                } else {
                    // hidden for want of room: the sidebar makes way for it
                    showChanges = true
                    if !panelFits && app.sidebarShown { app.sidebarHidden = true }
                }
            } label: {
                Label("Files, Changes and GitHub", systemImage: "sidebar.trailing")
            }
            .help("Show the project's files, changes, pull requests and issues (⌥⌘I)")
            .keyboardShortcut("i", modifiers: [.command, .option])
        }
    }

    private func isAgent(_ t: TabRef) -> Bool { if case .agent = t { true } else { false } }

    private func close(_ t: TabRef) {
        switch t {
        case .agent(let id): if let s = app.session(id) { app.close(s) }
        case .terminal(let id): app.closeTerminal(id)
        }
    }
}

/// The + menu's items: an agent session (the New Session sheet, on this folder) or a terminal.
struct NewTabItems: View {
    @Environment(AppModel.self) private var app
    let project: Project
    let pane: Pane?

    var body: some View {
        Button("New Terminal") { app.newTerminal(in: project.folder, pane: pane) }
        Divider()
        ForEach(AgentKind.allCases.filter { $0 != .opencode }) { k in
            Button {
                if let pane { project.focusedPane = pane.id }
                app.pendingFolder = project.folder
                app.proposeAgent(k)
            } label: {
                Label { Text("New \(k.title) Session…") } icon: { AgentIcon(kind: k, size: 16) }
            }
        }
    }
}

/// One pane: its tab strip (agents and terminals, + for another, split and close) and the
/// selected tab. A click anywhere in the pane focuses it.
private struct PaneView: View {
    @Environment(AppModel.self) private var app
    let project: Project
    let pane: Pane
    @Binding var showDetails: Bool

    private var focused: Bool { project.focusedPane == pane.id && project.panes.count > 1 }

    var body: some View {
        VStack(spacing: 0) {
            TabStrip(project: project, pane: pane)
            Divider()
            Group {
                switch pane.current {
                case .agent(let id):
                    if let s = app.session(id) {
                        SessionView(session: s, showDetails: $showDetails).id(s.id)
                    }
                case .terminal(let id):
                    if let t = project.terminals[id] { TerminalTabView(tab: t, focus: project.focusedPane == pane.id) }
                case nil:
                    EmptyPane(project: project, pane: pane)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .overlay(alignment: .top) {
            if focused { Rectangle().fill(.tint).frame(height: 2) }
        }
        .simultaneousGesture(TapGesture().onEnded { focus() })
    }

    private func focus() {
        guard project.focusedPane != pane.id else { return }
        project.focusedPane = pane.id
        if let t = pane.current { app.selection = t.selection }
    }
}

/// A pane with no tab: what to open in it.
private struct EmptyPane: View {
    @Environment(AppModel.self) private var app
    let project: Project
    let pane: Pane

    var body: some View {
        ContentUnavailableView {
            Label("Empty pane", systemImage: "rectangle.split.2x1")
        } description: {
            Text("Open a terminal or start an agent in \(project.name).")
        } actions: {
            HStack {
                Button("New Terminal") { app.newTerminal(in: project.folder, pane: pane) }
                    .buttonStyle(.borderedProminent)
                if project.panes.count > 1 { Button("Close Pane") { project.closePane(pane) } }
            }
        }
    }
}

/// A pane's tabs, Orca style: icon, title, a status dot, × on the selected or hovered tab.
private struct TabStrip: View {
    @Environment(AppModel.self) private var app
    let project: Project
    let pane: Pane

    var body: some View {
        HStack(spacing: 0) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 2) {
                    ForEach(pane.tabs, id: \.self) { t in
                        TabItem(project: project, pane: pane, tab: t)
                    }
                }
                .padding(.horizontal, 6)
            }
            Menu {
                NewTabItems(project: project, pane: pane)
            } label: {
                Image(systemName: "plus").font(.system(size: 12, weight: .medium)).frame(width: 24, height: 24)
            }
            .menuStyle(.button)
            .buttonStyle(.borderless)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("New terminal or agent session in this pane")
            .padding(.leading, 4)
            .padding(.trailing, project.panes.count > 1 ? 0 : 6)
            if project.panes.count > 1 {
                Button {
                    project.closePane(pane)
                } label: {
                    Image(systemName: "xmark.square").frame(width: 24, height: 24)
                }
                .buttonStyle(.borderless)
                .help("Close this pane (its tabs move to the pane beside it)")
                .padding(.trailing, 6)
            }
        }
        .frame(height: 34)
    }
}

private struct TabItem: View {
    @Environment(AppModel.self) private var app
    let project: Project
    let pane: Pane
    let tab: TabRef
    @State private var hover = false

    private var selected: Bool { pane.current == tab }

    var body: some View {
        HStack(spacing: 6) {
            icon
            Text(title).lineLimit(1).truncationMode(.tail).frame(maxWidth: 170, alignment: .leading)
            status
            Button {
                close()
            } label: {
                Image(systemName: "xmark").font(.system(size: 9, weight: .bold)).frame(width: 14, height: 14)
            }
            .buttonStyle(.borderless)
            .opacity(selected || hover ? 1 : 0)
            .help(closeHelp)
        }
        .font(.callout)
        .foregroundStyle(selected ? .primary : .secondary)
        .padding(.leading, 8)
        .padding(.trailing, 4)
        .frame(height: 26)
        .background(selected ? Color.primary.opacity(0.1) : hover ? Color.primary.opacity(0.05) : .clear,
                    in: .rect(cornerRadius: 6, style: .continuous))
        .contentShape(.rect)
        .onHover { hover = $0 }
        .onTapGesture {
            project.show(tab)
            app.selection = tab.selection
        }
        .contextMenu {
            Button("Split Right") {
                let p = project.splitRight(tab)
                if p.tabs.isEmpty { app.newTerminal(in: project.folder, pane: p) }
            }
            let others = project.panes.filter { $0.id != pane.id }
            if !others.isEmpty {
                Menu("Move to Pane") {
                    ForEach(Array(others.enumerated()), id: \.element.id) { i, p in
                        Button("Pane \((project.panes.firstIndex { $0.id == p.id } ?? i) + 1)") { project.move(tab, to: p) }
                    }
                }
            }
            if case .agent(let id) = tab {
                Button("Rename…") { app.renamingSession = id; app.selection = .session(id) }
            }
            Divider()
            Button(closeHelp, role: .destructive) { close() }
        }
        .help(tooltip)
    }

    @ViewBuilder private var icon: some View {
        switch tab {
        case .agent(let id):
            if let s = app.session(id) { AgentIcon(kind: s.kind, size: 16) }
        case .terminal:
            Image(systemName: "terminal").font(.system(size: 11)).frame(width: 16, height: 16)
        }
    }

    @ViewBuilder private var status: some View {
        if case .agent(let id) = tab, let s = app.session(id) {
            if s.pendingApproval != nil {
                Circle().fill(.orange).frame(width: 6, height: 6).help("Needs your approval")
            } else if s.state == .working {
                ProgressView().controlSize(.mini).scaleEffect(0.7).frame(width: 10, height: 10)
            } else if app.unseen.contains(id) {
                Circle().fill(.tint).frame(width: 6, height: 6).help("New since you last looked")
            }
        }
    }

    private var title: String {
        switch tab {
        case .agent(let id): app.session(id)?.title ?? "Session"
        case .terminal(let id): project.terminals[id]?.label ?? "Terminal"
        }
    }
    private var tooltip: String {
        switch tab {
        case .agent(let id): app.session(id).map { "\($0.kind.title): \($0.title)" } ?? ""
        case .terminal(let id): project.terminals[id]?.directory.path ?? ""
        }
    }
    private var closeHelp: String {
        if case .agent = tab { "Close Session" } else { "Close Terminal" }
    }

    private func close() {
        switch tab {
        case .agent(let id): if let s = app.session(id) { app.close(s) }
        case .terminal(let id): app.closeTerminal(id)
        }
    }
}

/// The narrowest a project's columns get. The window's own minimum leaves room for one pane and
/// the sidebar; past that the panel on the right hides first, then the sidebar, so the panes
/// keep these widths instead of pushing the columns out of the window. Shown again by the user,
/// the sidebar takes its room from the panes, down to floor.
enum ProjectLayout {
    static let pane: CGFloat = 300
    static let editor: CGFloat = 300
    static let inspector: CGFloat = 240
    /// What a pane or the editor can be squeezed to when the user shows the sidebar anyway.
    static let floor: CGFloat = 210

    /// The panes and the editor side by side.
    static func content(panes: Int, editor files: Bool) -> CGFloat {
        CGFloat(panes) * pane + (files ? editor : 0)
    }
    /// No room for the sidebar beside content.
    static func squeezed(window: CGFloat, sidebar: CGFloat, content: CGFloat) -> Bool {
        window - sidebar < content
    }
    /// Room for the panel, at the width it had, beside the sidebar (0 when hidden) and content.
    static func panelFits(window: CGFloat, sidebar: CGFloat, content: CGFloat, panel: CGFloat) -> Bool {
        window - sidebar - content >= max(inspector, panel)
    }
}

/// A width remembered without invalidating any view when it changes.
final class WidthBox {
    var value: CGFloat = 340
}

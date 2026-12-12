import SwiftUI

/// The project's files, in the right panel beside Changes: a tree read a folder at a time as it
/// is expanded, git's changes marked on each row (letter at the right, as in Changes; folders
/// holding changes get a dot), ignored entries dimmed, and a filter that searches every file by
/// name (Command-P). Clicking a file opens it in an editor tab.
struct FilesPane: View {
    let workspace: Workspace
    let changes: GitChanges
    @State private var query = ""
    @State private var selected: String?
    @State private var lastClick: (path: String, at: TimeInterval)?
    @FocusState private var searching: Bool

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if query.isEmpty { tree } else { results }
        }
        .onAppear {
            if workspace.children("") == nil { workspace.load("") }
            focusIfAsked()
        }
        .onChange(of: workspace.activeID) {
            // the tree's selection follows the active tab
            selected = workspace.active?.relativePath
        }
        .onChange(of: workspace.searchRequest) { focusIfAsked() }
    }

    private var header: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
            TextField("Go to file", text: $query)
                .textFieldStyle(.plain)
                .focused($searching)
                .onSubmit { if let first = matches.first { open(first) } }
                .onExitCommand { query = ""; searching = false }
            if !query.isEmpty {
                Button { query = "" } label: { Image(systemName: "xmark.circle.fill") }
                    .buttonStyle(.borderless).foregroundStyle(.secondary)
            }
            Menu {
                Toggle("Show Hidden Files", isOn: Binding(get: { workspace.showHidden }, set: { workspace.showHidden = $0 }))
                Button("Collapse All") { workspace.expanded = [""] }
                Button("Refresh") { workspace.reloadExpanded() }
                Divider()
                Button("Reveal Folder in Finder") { NSWorkspace.shared.activateFileViewerSelecting([workspace.folder]) }
            } label: {
                Image(systemName: "ellipsis.circle")
            }
            .menuStyle(.button)
            .buttonStyle(.borderless)
            .fixedSize()
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
    }

    // MARK: tree

    private struct Row: Identifiable { let node: Workspace.Node; let depth: Int; var id: String { node.path } }

    /// The visible rows: the root's entries, and inside each expanded folder its entries.
    private var rows: [Row] {
        var out: [Row] = []
        func add(_ dir: String, _ depth: Int) {
            for n in workspace.children(dir) ?? [] {
                out.append(Row(node: n, depth: depth))
                if n.isDir && workspace.expanded.contains(n.path) { add(n.path, depth + 1) }
            }
        }
        add("", 0)
        return out
    }

    private var tree: some View {
        List(selection: $selected) {
            ForEach(rows) { r in
                NodeRow(node: r.node, depth: r.depth, expanded: workspace.expanded.contains(r.node.path),
                        status: status[r.node.path], dirHasChanges: r.node.isDir && changedDirs.contains(r.node.path),
                        dirty: workspace.openFiles.contains { $0.relativePath == r.node.path && $0.dirty })
                .tag(r.node.path)
                .contentShape(.rect)
                .simultaneousGesture(TapGesture().onEnded { click(r.node) })
                .contextMenu { menu(r.node) }
            }
        }
        .listStyle(.sidebar)
        .scrollContentBackground(.hidden)
        .environment(\.defaultMinListRowHeight, 22)
        .overlay {
            if workspace.children("")?.isEmpty == true { Text("Empty folder").foregroundStyle(.secondary) }
        }
        // the keyboard moves the selection; Return opens the file or folder
        .onKeyPress(.return) {
            guard let p = selected, let n = rows.first(where: { $0.node.path == p })?.node else { return .ignored }
            activate(n)
            return .handled
        }
    }

    /// Command-P, also when it opened this pane: focus the search once per request.
    private func focusIfAsked() {
        guard workspace.searchRequest > workspace.searchHandled else { return }
        workspace.searchHandled = workspace.searchRequest
        DispatchQueue.main.async { searching = true }
    }

    /// A click. One click opens or closes a folder, so the second click of a double-click (the
    /// habit from Finder) is dropped: it would close the folder the first one opened.
    private func click(_ n: Workspace.Node) {
        let now = ProcessInfo.processInfo.systemUptime
        if n.isDir, let l = lastClick, l.path == n.path, now - l.at < NSEvent.doubleClickInterval { lastClick = nil; return }
        lastClick = (n.path, now)
        activate(n)
    }

    /// A click (or Return): a folder opens or closes, a file opens in a tab.
    private func activate(_ n: Workspace.Node) {
        if n.isDir { workspace.toggle(n.path) } else { workspace.open(n.path) }
    }

    /// git's letter per path (the side that changed; a conflict wins).
    private var status: [String: Character] {
        var m: [String: Character] = [:]
        for f in changes.files {
            guard let p = changes.folderPath(of: f) else { continue }
            if m[p] == nil || f.code == "U" { m[p] = f.code }
        }
        return m
    }

    private var changedDirs: Set<String> {
        var s: Set<String> = []
        for f in changes.files {
            guard var p = changes.folderPath(of: f) else { continue }
            while true {
                let d = (p as NSString).deletingLastPathComponent
                if d.isEmpty || d == p { break }
                s.insert(d)
                p = d
            }
        }
        return s
    }

    @ViewBuilder private func menu(_ n: Workspace.Node) -> some View {
        let url = workspace.folder.appending(path: n.path)
        if !n.isDir { Button("Open in Editor") { workspace.open(n.path) } }
        Button(n.isDir ? "Open in Finder" : "Open with Default App") { NSWorkspace.shared.open(url) }
        Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
        Divider()
        Button("Copy Path") { Pasteboard.copy(n.path) }
        Button("Copy Full Path") { Pasteboard.copy(url.path) }
    }

    // MARK: search

    private var matches: [String] { Workspace.match(query, in: workspace.allFiles ?? []) }

    private var results: some View {
        List {
            if workspace.allFiles == nil {
                HStack { ProgressView().controlSize(.small); Text("Reading the file list").foregroundStyle(.secondary) }
            } else if matches.isEmpty {
                Text("No file matches").foregroundStyle(.secondary)
            }
            ForEach(matches, id: \.self) { p in
                Button { open(p) } label: {
                    HStack(spacing: 6) {
                        Image(systemName: FileIcon.symbol(for: p)).foregroundStyle(.secondary).frame(width: 16)
                        Text((p as NSString).lastPathComponent).lineLimit(1)
                        Text((p as NSString).deletingLastPathComponent).font(.caption).foregroundStyle(.tertiary).lineLimit(1).truncationMode(.head)
                        Spacer(minLength: 4)
                        if let c = status[p] { StatusLetter(code: c) }
                    }
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
            }
        }
        .listStyle(.sidebar)
        .scrollContentBackground(.hidden)
        .task(id: workspace.allFiles == nil) { await workspace.loadAllFiles() }
    }

    private func open(_ p: String) {
        workspace.open(p)
        workspace.reveal(p)
        query = ""
        searching = false
        selected = p
    }
}

private struct NodeRow: View {
    let node: Workspace.Node
    let depth: Int
    let expanded: Bool
    let status: Character?
    let dirHasChanges: Bool
    let dirty: Bool

    var body: some View {
        HStack(spacing: 4) {
            if node.isDir {
                Image(systemName: "chevron.right")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .rotationEffect(.degrees(expanded ? 90 : 0))
                    .frame(width: 12)
            } else {
                Color.clear.frame(width: 12)
            }
            Image(systemName: node.isDir ? (expanded ? "folder.fill" : "folder") : FileIcon.symbol(for: node.name))
                .foregroundStyle(node.isDir ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                .frame(width: 16)
            Text(node.name)
                .lineLimit(1)
                .truncationMode(.middle)
                .foregroundStyle(nameColor)
            if dirty { Circle().fill(.primary).frame(width: 6, height: 6).help("Unsaved edits") }
            Spacer(minLength: 4)
            if let status { StatusLetter(code: status) }
            else if dirHasChanges { Circle().fill(Color.gitModified).frame(width: 6, height: 6).help("Has changes") }
        }
        .padding(.leading, CGFloat(depth) * 14)
        .opacity(node.ignored ? 0.5 : 1)
        .help(node.ignored ? "\(node.path) (ignored by git)" : node.path)
    }

    private var nameColor: Color {
        switch status {
        case "A", "?": .gitAdded
        case "D", "U": .gitRemoved
        case .some: .gitModified
        case nil: .primary
        }
    }
}

/// git's letter at the right of a row, as in Orca and VS Code.
struct StatusLetter: View {
    let code: Character
    var body: some View {
        Text(code == "?" ? "U" : String(code))
            .font(.system(size: 10, weight: .semibold, design: .monospaced))
            .foregroundStyle(code == "A" || code == "?" ? Color.gitAdded : code == "D" || code == "U" ? Color.gitRemoved : Color.gitModified)
            .help(code == "?" ? "Untracked" : code == "U" ? "Conflict" : code == "A" ? "Added" : code == "D" ? "Deleted" : "Modified")
    }
}

enum FileIcon {
    static func symbol(for name: String) -> String {
        switch (name as NSString).pathExtension.lowercased() {
        case "swift", "c", "h", "m", "mm", "cpp", "hpp", "metal", "js", "ts", "tsx", "jsx", "py", "rs", "go", "zig", "rb", "lua", "java", "kt": "chevron.left.forwardslash.chevron.right"
        case "md", "markdown", "txt", "rtf": "doc.text"
        case "json", "jsonl", "yml", "yaml", "toml", "plist", "xml": "curlybraces"
        case "png", "jpg", "jpeg", "gif", "heic", "svg", "webp", "icns", "tiff": "photo"
        case "pdf": "doc.richtext"
        case "sh", "bash", "zsh": "terminal"
        case "zip", "gz", "tar", "xz", "dmg": "archivebox"
        case "html", "htm", "css": "globe"
        default: (name as NSString).lastPathComponent.lowercased() == "makefile" ? "hammer" : "doc"
        }
    }
}

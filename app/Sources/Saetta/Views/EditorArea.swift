import SwiftUI

/// The files open from the Files pane (or Changes), in tabs beside the conversation: code in the
/// editor, Markdown as a rendered page or its source, images shown, other files offered to their
/// default app. Command-S saves; a tab with edits shows a dot and asks before it closes; a file
/// the agent changes reloads, or, under edits, asks.
struct EditorArea: View {
    let workspace: Workspace
    @AppStorage("editorWrap") private var wrap = false
    @AppStorage("editorFontSize") private var fontSize = 12.0
    @State private var cursor = (line: 1, col: 1)

    var body: some View {
        VStack(spacing: 0) {
            tabBar
            Divider()
            if let f = workspace.active {
                FileView(file: f, wrap: wrap, fontSize: fontSize, cursor: $cursor)
                    .id(f.url)
                Divider()
                statusBar(f)
            } else {
                ContentUnavailableView("No file open", systemImage: "doc", description: Text("Pick a file in the Files panel."))
            }
        }
        .background(.background)
        .onChange(of: workspace.activeID) { workspace.active?.checkDisk() }
    }

    // MARK: tabs

    private var tabBar: some View {
        HStack(spacing: 0) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 0) {
                    ForEach(workspace.openFiles) { f in
                        Tab(file: f, active: f.url == workspace.activeID,
                            select: { workspace.activeID = f.url },
                            close: { close(f) })
                    }
                }
            }
            Spacer(minLength: 0)
            Button {
                for f in workspace.openFiles.reversed() where !close(f) { break }
            } label: {
                Image(systemName: "xmark")
            }
            .buttonStyle(.borderless)
            .padding(.horizontal, 10)
            .help("Close all files")
        }
        .frame(height: 32)
        .background(.bar)
    }

    /// Closes a tab, asking first when it has edits; false when the person cancelled.
    @discardableResult
    private func close(_ f: OpenFile) -> Bool {
        if workspace.close(f) { return true }
        let a = NSAlert()
        a.messageText = "Save the changes to \(f.name)?"
        a.informativeText = "Your edits are lost if you don't save them."
        a.addButton(withTitle: "Save")
        a.addButton(withTitle: "Cancel")
        a.addButton(withTitle: "Don't Save")
        switch a.runModal() {
        case .alertFirstButtonReturn:
            // not saved (changed on disk, encoding, write error): the tab stays, with the reason
            guard f.save() else { workspace.activeID = f.url; return false }
            return workspace.close(f)
        case .alertThirdButtonReturn:
            return workspace.close(f, force: true)
        default:
            return false
        }
    }

    private func statusBar(_ f: OpenFile) -> some View {
        HStack(spacing: 14) {
            Text(f.relativePath).lineLimit(1).truncationMode(.head)
            Spacer()
            if f.content == .text && !(f.preview && OpenFile.isMarkdown(f.url)) {
                Text("Ln \(cursor.line), Col \(cursor.col)").monospacedDigit()
                Text(Syntax.language(for: f.url).title)
                Button(wrap ? "Wrap" : "No Wrap") { wrap.toggle() }
                    .buttonStyle(.borderless)
                    .help("Wrap long lines")
                HStack(spacing: 2) {
                    Button { fontSize = max(9, fontSize - 1) } label: { Image(systemName: "textformat.size.smaller") }
                    Button { fontSize = min(24, fontSize + 1) } label: { Image(systemName: "textformat.size.larger") }
                }
                .buttonStyle(.borderless)
                .help("Text size")
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .padding(.horizontal, 12)
        .frame(height: 24)
        .background(.bar)
    }
}

private struct Tab: View {
    let file: OpenFile
    let active: Bool
    let select: () -> Void
    let close: () -> Void
    @State private var hover = false

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: FileIcon.symbol(for: file.name)).font(.caption).foregroundStyle(.secondary)
            Text(file.name).lineLimit(1).foregroundStyle(active ? .primary : .secondary)
            ZStack {
                if file.dirty && !hover {
                    Circle().fill(.primary).frame(width: 7, height: 7)
                } else {
                    Button(action: close) { Image(systemName: "xmark").font(.system(size: 9, weight: .bold)) }
                        .buttonStyle(.borderless)
                        .opacity(active || hover ? 1 : 0)
                }
            }
            .frame(width: 14, height: 14)
        }
        .font(.callout)
        .padding(.horizontal, 12)
        .frame(height: 32)
        .background(active ? AnyShapeStyle(.background) : AnyShapeStyle(.clear))
        .overlay(alignment: .bottom) { if active { Rectangle().fill(.tint).frame(height: 2) } }
        .overlay(alignment: .trailing) { Rectangle().fill(.separator).frame(width: 1) }
        .contentShape(.rect)
        .onTapGesture(perform: select)
        .onHover { hover = $0 }
        .help(file.relativePath)
        .contextMenu {
            Button("Close", action: close)
            Button("Copy Path") { Pasteboard.copy(file.relativePath) }
            Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([file.url]) }
        }
    }
}

/// One open file: its header (save, revert, preview), a banner when the disk changed under
/// edits, and the content.
private struct FileView: View {
    @Bindable var file: OpenFile
    let wrap: Bool
    let fontSize: Double
    @Binding var cursor: (line: Int, col: Int)
    @AppStorage(Prefs.codeFont) private var codeFamily = ""

    var body: some View {
        VStack(spacing: 0) {
            if file.changedOnDisk {
                banner("\(file.name) changed on disk while you were editing it.", color: .orange) {
                    Button("Reload") { file.revert() }
                    Button("Keep Mine") { file.keepMine() }
                }
            }
            if file.needsUTF8 {
                banner("\(file.name) is Latin-1, and the text now has characters Latin-1 cannot hold.", color: .orange) {
                    Button("Save as UTF-8") { file.save(asUTF8: true) }
                }
            }
            if let e = file.error {
                banner(e, color: .red) { Button("Dismiss") { file.error = nil } }
            }
            if file.content == .text { toolbar }
            content.frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background {
            // Command-S, while the file is shown
            Button("Save") { file.save() }
                .keyboardShortcut("s", modifiers: .command)
                .disabled(!file.dirty)
                .opacity(0)
                .accessibilityHidden(true)
        }
    }

    private var toolbar: some View {
        HStack(spacing: 10) {
            if OpenFile.isMarkdown(file.url) {
                Picker("View", selection: $file.preview) {
                    Text("Preview").tag(true)
                    Text("Source").tag(false)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
            }
            Spacer()
            if file.dirty {
                Text("Edited").font(.caption).foregroundStyle(.secondary)
                Button("Revert") { file.revert() }.controlSize(.small)
            }
            Button("Save") { file.save() }
                .controlSize(.small)
                .buttonStyle(.borderedProminent)
                .disabled(!file.dirty)
                .help("Save (⌘S)")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    @ViewBuilder private var content: some View {
        switch file.content {
        case .text:
            if file.preview && OpenFile.isMarkdown(file.url) {
                ScrollView {
                    MarkdownText(text: file.text)
                        .textSelection(.enabled)
                        .padding(24)
                        .frame(maxWidth: 820, alignment: .leading)
                        .frame(maxWidth: .infinity)
                }
            } else {
                CodeEditor(text: $file.text, reloadToken: file.loads, language: Syntax.language(for: file.url), wrap: wrap, fontSize: fontSize, fontFamily: codeFamily) { l, c in
                    cursor = (l, c)
                }
            }
        case .image:
            if let img = NSImage(contentsOf: file.url) {
                ScrollView([.horizontal, .vertical]) {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: min(img.size.width, 1600))
                        .padding(20)
                }
                .overlay(alignment: .bottomTrailing) {
                    Text("\(Int(img.size.width)) × \(Int(img.size.height))").font(.caption).foregroundStyle(.secondary).padding(8)
                }
            } else {
                unavailable("Cannot show this image", "photo")
            }
        case .binary: unavailable("Binary file", "doc.zipper")
        case .tooLarge: unavailable("Too large to edit here (over \(OpenFile.maxBytes >> 20) MB)", "doc.badge.ellipsis")
        case .missing: unavailable("The file is gone", "questionmark.folder")
        }
    }

    private func unavailable(_ title: String, _ symbol: String) -> some View {
        ContentUnavailableView {
            Label(title, systemImage: symbol)
        } actions: {
            if file.content != .missing {
                Button("Open with Default App") { NSWorkspace.shared.open(file.url) }
            }
        }
    }

    private func banner<A: View>(_ text: String, color: Color, @ViewBuilder actions: () -> A) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(color)
            Text(text).font(.callout).lineLimit(2)
            Spacer()
            actions().controlSize(.small)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(color.opacity(0.12))
    }
}

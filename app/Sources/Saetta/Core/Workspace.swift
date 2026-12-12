// A project folder as the Files pane and the editor see it: the file tree (read a folder at a
// time, as it is expanded, with git's ignored entries marked), the list of every file for quick
// open, and the files open in editor tabs. One per folder, shared by the sessions working in it,
// kept by AppModel so tabs survive switching sessions.
//
// An open file follows the disk: when the agent changes it and the tab has no edits, the tab
// reloads; when the tab has edits too, it says so and offers Reload or Keep Mine. Saving writes
// atomically and keeps the file's line endings and encoding as read (UTF-8, else Latin-1).
import AppKit
import Foundation
import Observation

@MainActor @Observable
final class Workspace {
    let folder: URL
    var openFiles: [OpenFile] = []
    var activeID: URL?
    /// Directories expanded in the tree, by path relative to the folder ("" is the root).
    var expanded: Set<String> = [""]
    /// Directory listings read so far, by relative path.
    private(set) var listings: [String: [Node]] = [:]
    /// Every file for quick open (git's list in a repository, else a walk), read on demand.
    private(set) var allFiles: [String]?
    var showHidden = false { didSet { listings = [:]; reloadExpanded() } }
    /// Bumped by Command-P: the Files pane focuses its search field.
    var searchRequest = 0
    /// The last request the Files pane acted on (it may appear after the request).
    var searchHandled = 0
    private var loadGeneration: [String: Int] = [:]

    init(folder: URL) { self.folder = folder }

    struct Node: Identifiable, Hashable, Sendable {
        var id: String { path }
        let name: String
        let path: String // relative to the folder
        let isDir: Bool
        let ignored: Bool
    }

    var active: OpenFile? { openFiles.first { $0.url == activeID } }
    var dirtyFiles: [OpenFile] { openFiles.filter(\.dirty) }

    // MARK: tree

    func children(_ dir: String) -> [Node]? { listings[dir] }

    /// Reads a folder; a read that started earlier and ends later does not win.
    func load(_ dir: String) {
        let root = folder, hidden = showHidden
        let gen = (loadGeneration[dir] ?? 0) + 1
        loadGeneration[dir] = gen
        Task {
            let nodes = await Task.detached { Self.list(root, dir, hidden: hidden) }.value
            guard loadGeneration[dir] == gen else { return }
            listings[dir] = nodes
        }
    }

    /// Opens or closes a folder; opening reads it again (the agent may have changed it).
    func toggle(_ dir: String) {
        if expanded.contains(dir) { expanded.remove(dir) } else { expanded.insert(dir); load(dir) }
    }

    /// Reads every expanded folder again (after the agent made or deleted files).
    func reloadExpanded() {
        for d in expanded { load(d) }
        allFiles = nil
    }

    /// Opens the folders down to a file and selects nothing else: for "reveal in tree".
    func reveal(_ rel: String) {
        var parts = rel.split(separator: "/").map(String.init)
        parts.removeLast()
        var p = ""
        for c in parts {
            p = p.isEmpty ? c : p + "/" + c
            if !expanded.contains(p) { expanded.insert(p); load(p) }
        }
    }

    nonisolated static func list(_ root: URL, _ dir: String, hidden: Bool) -> [Node] {
        let url = dir.isEmpty ? root : root.appending(path: dir)
        let keys: [URLResourceKey] = [.isDirectoryKey, .isSymbolicLinkKey]
        guard let items = try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: keys) else { return [] }
        var nodes: [(String, Bool)] = []
        var links: Set<String> = []
        for u in items {
            let name = u.lastPathComponent
            if name == ".git" || name == ".DS_Store" { continue }
            if !hidden && name.hasPrefix(".") { continue }
            let v = try? u.resourceValues(forKeys: Set(keys))
            var isDir = v?.isDirectory == true
            if v?.isSymbolicLink == true {
                links.insert(name)
                // a link to a folder opens like a folder
                var d: ObjCBool = false
                isDir = FileManager.default.fileExists(atPath: u.path, isDirectory: &d) && d.boolValue
            }
            nodes.append((name, isDir))
        }
        let rels = nodes.map { dir.isEmpty ? $0.0 : dir + "/" + $0.0 }
        // git refuses a path inside a symlink or submodule for the whole call: ask in batches,
        // and only about entries that are not links
        let ignored = gitIgnored(root, zip(nodes, rels).filter { !links.contains($0.0.0) }.map(\.1))
        return zip(nodes, rels).map { Node(name: $0.0, path: $1, isDir: $0.1, ignored: ignored.contains($1)) }
            .sorted { a, b in a.isDir != b.isDir ? a.isDir : a.name.localizedStandardCompare(b.name) == .orderedAscending }
    }

    /// The paths git ignores, out of these (none outside a repository). One git process: the
    /// list goes to `check-ignore --stdin -z` from a temporary file, not a pipe, so git leaving
    /// early (not a repository, a path in a submodule) cannot break the write.
    nonisolated static func gitIgnored(_ root: URL, _ paths: [String]) -> Set<String> {
        guard !paths.isEmpty else { return [] }
        let r = checkIgnore(root, paths)
        if r.code == 0 || r.code == 1 { return r.ignored }
        // 128: not a repository, or git refused one of the paths for the whole call
        guard paths.count <= 64, GitChanges.git(root, ["rev-parse", "--is-inside-work-tree"]).code == 0 else { return [] }
        var out: Set<String> = []
        for p in paths where checkIgnore(root, [p]).code == 0 { out.insert(p) }
        return out
    }

    nonisolated private static func checkIgnore(_ root: URL, _ paths: [String]) -> (ignored: Set<String>, code: Int32) {
        let list = FileManager.default.temporaryDirectory.appending(path: "saetta-ignore-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: list) }
        guard (try? Data(paths.joined(separator: "\0").utf8 + [0]).write(to: list)) != nil,
              let input = try? FileHandle(forReadingFrom: list) else { return ([], 128) }
        defer { try? input.close() }
        let p = Process()
        p.executableURL = URL(filePath: "/usr/bin/git")
        p.arguments = ["-C", root.path, "check-ignore", "--stdin", "-z"]
        let out = Pipe()
        p.standardInput = input
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        guard (try? p.run()) != nil else { return ([], 128) }
        let o = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (Set(String(decoding: o, as: UTF8.self).split(separator: "\0").map(String.init)), p.terminationStatus)
    }

    // MARK: quick open

    func loadAllFiles() async {
        if allFiles != nil { return }
        let root = folder
        allFiles = await Task.detached { Self.walk(root) }.value
    }

    nonisolated static func walk(_ root: URL, limit: Int = 50_000) -> [String] {
        let g = GitChanges.git(root, ["ls-files", "-co", "--exclude-standard", "-z"])
        if g.code == 0 { return g.out.split(separator: "\0").map(String.init).sorted() }
        var out: [String] = []
        let base = root.standardizedFileURL.path.count + 1
        guard let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else { return [] }
        for case let u as URL in e {
            if (try? u.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
                if ["node_modules", "build", ".build", "target", "dist"].contains(u.lastPathComponent) { e.skipDescendants() }
                continue
            }
            out.append(String(u.standardizedFileURL.path.dropFirst(base)))
            if out.count >= limit { break }
        }
        return out.sorted()
    }

    /// Files whose path contains the query's characters in order, best first: a match in the
    /// file name beats one in the folders, then a shorter path.
    static func match(_ query: String, in files: [String], limit: Int = 200) -> [String] {
        let q = query.lowercased().filter { !$0.isWhitespace }
        guard !q.isEmpty else { return Array(files.prefix(limit)) }
        var scored: [(String, Int)] = []
        for f in files {
            let l = f.lowercased()
            guard let s = score(q, l) else { continue }
            scored.append((f, s))
        }
        return scored.sorted { $0.1 != $1.1 ? $0.1 > $1.1 : $0.0.count < $1.0.count }.prefix(limit).map(\.0)
    }

    private static func score(_ q: String, _ path: String) -> Int? {
        let name = path.split(separator: "/").last.map(String.init) ?? path
        if name.contains(q) { return 1000 - name.count + (name.hasPrefix(q) ? 200 : 0) }
        if path.contains(q) { return 500 - path.count }
        var i = path.startIndex
        for c in q {
            guard let j = path[i...].firstIndex(of: c) else { return nil }
            i = path.index(after: j)
        }
        return 100 - path.count
    }

    // MARK: open files

    func open(_ rel: String) { open(url: folder.appending(path: rel)) }

    func open(url: URL) {
        let u = url.standardizedFileURL
        if !openFiles.contains(where: { $0.url == u }) { openFiles.append(OpenFile(url: u, folder: folder)) }
        activeID = u
    }

    /// Closes a tab; false when it has edits and the caller must ask first.
    @discardableResult
    func close(_ f: OpenFile, force: Bool = false) -> Bool {
        if f.dirty && !force { return false }
        guard let i = openFiles.firstIndex(where: { $0 === f }) else { return true }
        openFiles.remove(at: i)
        if activeID == f.url { activeID = openFiles.isEmpty ? nil : openFiles[min(i, openFiles.count - 1)].url }
        return true
    }

    /// Checks every open file against the disk (after the agent's turn or a file change).
    func syncWithDisk() {
        for f in openFiles { f.checkDisk() }
    }
}

/// One file in an editor tab.
///
/// Edits are counted rather than compared: `dirty` is "edited since read or saved", so it costs
/// nothing per keystroke on a large file. Saving never overwrites a change it has not seen:
/// it checks the file's date first, and a file changed on disk is saved only after Keep Mine.
/// A symlink is saved through to its target.
@MainActor @Observable
final class OpenFile: Identifiable {
    enum Content: Equatable { case text, image, binary, tooLarge, missing }
    nonisolated let url: URL
    let folder: URL
    nonisolated var id: URL { url }
    var content: Content = .text
    /// The text as edited; the editor sets it on every change.
    var text = "" { didSet { edits &+= 1 } }
    private var edits = 0
    private var savedEdits = 0
    /// Bumped when the text is read from disk again: the editor replaces its contents (and
    /// drops its undo history) only then, never on its own typing.
    private(set) var loads = 0
    /// The disk changed under edits: Reload or Keep Mine.
    var changedOnDisk = false
    /// The text has characters the file's encoding (Latin-1) cannot hold.
    var needsUTF8 = false
    var error: String?
    /// Markdown: show the rendered page instead of the source.
    var preview = false
    private var modDate: Date?
    private(set) var encoding: String.Encoding = .utf8

    static let maxBytes = 4 << 20

    init(url: URL, folder: URL) {
        self.url = url
        self.folder = folder
        preview = Self.isMarkdown(url)
        read()
    }

    var dirty: Bool { content == .text && edits != savedEdits }
    var name: String { url.lastPathComponent }
    var relativePath: String {
        let base = folder.standardizedFileURL.path + "/"
        let p = url.path
        return p.hasPrefix(base) ? String(p.dropFirst(base.count)) : Pasteboard.tilde(p)
    }
    static func isMarkdown(_ u: URL) -> Bool { ["md", "markdown", "mdx"].contains(u.pathExtension.lowercased()) }
    static let imageExtensions: Set<String> = ["png", "jpg", "jpeg", "gif", "heic", "tiff", "bmp", "webp", "icns", "pdf"]

    /// Where saving writes: the file, or through a symlink to its target.
    private var target: URL { url.resolvingSymlinksInPath() }
    /// Read from the file system each time: URL caches its resource values, so a URL would
    /// keep the date it saw first.
    private var diskDate: Date? { (try? FileManager.default.attributesOfItem(atPath: target.path))?[.modificationDate] as? Date }

    func read() {
        error = nil
        changedOnDisk = false
        needsUTF8 = false
        modDate = diskDate
        defer { savedEdits = edits; loads &+= 1 }
        guard FileManager.default.fileExists(atPath: target.path) else { content = .missing; text = ""; return }
        if Self.imageExtensions.contains(url.pathExtension.lowercased()) { content = .image; return }
        let size = ((try? FileManager.default.attributesOfItem(atPath: target.path))?[.size] as? NSNumber)?.intValue ?? 0
        if size > Self.maxBytes { content = .tooLarge; return }
        guard let data = try? Data(contentsOf: target) else { content = .missing; error = "Cannot read the file"; return }
        if data.prefix(8000).contains(0) { content = .binary; return }
        if let s = String(data: data, encoding: .utf8) { encoding = .utf8; text = s }
        else if let s = String(data: data, encoding: .isoLatin1) { encoding = .isoLatin1; text = s }
        else { content = .binary; return }
        content = .text
    }

    /// Saves; false when it did not (the disk changed, an encoding problem, a write error),
    /// with the reason on the tab.
    @discardableResult
    func save(asUTF8: Bool = false) -> Bool {
        guard content == .text else { return true }
        guard dirty else { return true }
        if diskDate != modDate {
            changedOnDisk = true
            return false
        }
        if asUTF8 { encoding = .utf8 }
        guard let data = text.data(using: encoding) else {
            needsUTF8 = true
            return false
        }
        do {
            try data.write(to: target, options: .atomic)
            savedEdits = edits
            modDate = diskDate
            changedOnDisk = false
            needsUTF8 = false
            error = nil
            return true
        } catch {
            self.error = "Not saved: \(error.localizedDescription)"
            return false
        }
    }

    func revert() { read() }

    /// Keep Mine: the edits stay, and the next save overwrites the disk.
    func keepMine() { changedOnDisk = false; modDate = diskDate }

    func checkDisk() {
        guard diskDate != modDate else { return }
        if dirty { changedOnDisk = true } else { read() }
    }
}

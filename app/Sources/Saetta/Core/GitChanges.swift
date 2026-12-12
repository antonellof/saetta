// The working tree's changes in a session's folder, for the Changes pane: `git status` split
// into staged, unstaged and untracked as git reports them, each file's diff against HEAD
// (untracked files shown whole), the branch with its upstream, and the last commit. Read-only:
// the app never stages, commits or reverts.
import Foundation
import Observation

@MainActor @Observable
final class GitChanges {
    struct File: Identifiable, Hashable {
        enum Group: Int, CaseIterable { case conflicted, staged, unstaged, untracked }
        var id: String { "\(group.rawValue):\(path)" }
        let path: String
        let oldPath: String?
        let code: Character // M A D R C U ? (the side that changed)
        /// For a conflict git has no combined diff for: which side did what.
        var note: String?
        let group: Group
        var added: Int
        var removed: Int
        var binary = false
    }

    let folder: URL
    var isRepo: Bool?
    /// The repository's top folder: git's paths are relative to it, not to `folder`.
    var root: URL?
    /// `folder` inside the repository ("" at the top, else "sub/dir/").
    var prefix = ""
    var branch: String?
    var upstream: String?
    var ahead = 0
    var behind = 0
    var lastCommit: (hash: String, subject: String, when: String)?
    var files: [File] = []
    var diffs: [String: String] = [:] // File.id -> unified diff
    var loading = false
    private var again = false

    init(folder: URL) { self.folder = folder }

    var totals: (added: Int, removed: Int) { files.reduce((0, 0)) { ($0.0 + $1.added, $0.1 + $1.removed) } }
    func files(in g: File.Group) -> [File] { files.filter { $0.group == g } }
    /// Where a changed file is on disk (git's path is relative to the repository).
    /// Inside the folder it is the folder's own path (git resolves symlinks in the top folder,
    /// and one file must not open in two tabs under two paths).
    func url(of f: File) -> URL { folderPath(of: f).map { folder.appending(path: $0) } ?? (root ?? folder).appending(path: f.path) }
    /// A changed file's path relative to `folder`, or nil when it is outside it.
    func folderPath(of f: File) -> String? {
        guard f.path.hasPrefix(prefix) else { return nil }
        return String(f.path.dropFirst(prefix.count))
    }

    private struct Snapshot: Sendable {
        var repo = false
        var root: String?
        var prefix = ""
        var branch: String?, upstream: String?
        var ahead = 0, behind = 0
        var commit: [String]?
        var files: [File] = []
        var diffs: [String: String] = [:]
    }

    /// Reads the state again; a call while a read runs makes it run once more after.
    func refresh() async {
        if loading { again = true; return }
        loading = true
        defer { loading = false }
        repeat {
            again = false
            await readOnce()
        } while again
    }

    private func readOnce() async {
        let dir = folder
        let r = await Task.detached { Self.read(dir) }.value
        isRepo = r.repo
        root = r.root.map { URL(filePath: $0) }
        prefix = r.prefix
        branch = r.branch
        upstream = r.upstream
        ahead = r.ahead
        behind = r.behind
        lastCommit = r.commit.flatMap { $0.count == 3 ? ($0[0], $0[1], $0[2]) : nil }
        files = r.files
        diffs = r.diffs
    }

    nonisolated private static func read(_ dir: URL) -> Snapshot {
        var s = Snapshot()
        guard git(dir, ["rev-parse", "--is-inside-work-tree"]).code == 0 else { return s }
        s.repo = true
        s.root = git(dir, ["rev-parse", "--show-toplevel"]).out.trimmingCharacters(in: .whitespacesAndNewlines)
        s.prefix = git(dir, ["rev-parse", "--show-prefix"]).out.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = git(dir, ["branch", "--show-current"]).out.trimmingCharacters(in: .whitespacesAndNewlines)
        s.branch = b.isEmpty ? git(dir, ["rev-parse", "--short", "HEAD"]).out.trimmingCharacters(in: .whitespacesAndNewlines) : b
        let up = git(dir, ["rev-parse", "--abbrev-ref", "@{upstream}"])
        if up.code == 0 {
            s.upstream = up.out.trimmingCharacters(in: .whitespacesAndNewlines)
            let c = git(dir, ["rev-list", "--left-right", "--count", "@{upstream}...HEAD"]).out.split(whereSeparator: \.isWhitespace)
            if c.count == 2 { s.behind = Int(c[0]) ?? 0; s.ahead = Int(c[1]) ?? 0 }
        }
        let hasHead = git(dir, ["rev-parse", "--verify", "-q", "HEAD"]).code == 0
        if hasHead {
            let l = git(dir, ["log", "-1", "--format=%h%x00%s%x00%cr"]).out.trimmingCharacters(in: .newlines)
            s.commit = l.components(separatedBy: "\u{0}")
        }
        // numstat per side: staged (index vs HEAD) and unstaged (worktree vs index)
        // numstat -z: "add\tdel\tpath\0", and for a rename "add\tdel\t\0old\0new\0"
        func numstat(_ args: [String]) -> [String: (Int, Int, Bool)] {
            var m: [String: (Int, Int, Bool)] = [:]
            var parts = git(dir, ["diff", "--numstat", "-z", "-M"] + args).out.split(separator: "\u{0}", omittingEmptySubsequences: false).map(String.init)[...]
            while let head = parts.popFirst() {
                let f = head.split(separator: "\t", maxSplits: 2, omittingEmptySubsequences: false).map(String.init)
                guard f.count == 3 else { continue }
                var path = f[2]
                if path.isEmpty { _ = parts.popFirst(); path = parts.popFirst() ?? "" }
                m[path] = (Int(f[0]) ?? 0, Int(f[1]) ?? 0, f[0] == "-")
            }
            return m
        }
        let staged = hasHead ? numstat(["--cached"]) : numstat(["--cached", "--root"])
        let unstaged = numstat([])
        // -z: "XY path\0", and for renames and copies "XY new\0old\0"
        var entries: [(String, String?)] = []
        var wantOld = false
        for part in git(dir, ["status", "--porcelain=v1", "-z", "--untracked-files=all"]).out.split(separator: "\u{0}") {
            let line = String(part)
            if wantOld { entries[entries.count - 1].1 = line; wantOld = false; continue }
            guard line.count > 3 else { continue }
            entries.append((line, nil))
            let xy = line.prefix(2)
            wantOld = xy.contains("R") || xy.contains("C")
        }
        for raw in entries {
            let line = raw.0
            let x = line[line.startIndex], y = line[line.index(after: line.startIndex)]
            let path = String(line.dropFirst(3))
            let old = raw.1
            if x == "?" {
                let url = dir.appending(path: path)
                var f = File(path: path, oldPath: nil, code: "?", group: .untracked, added: 0, removed: 0)
                // read only small files, and only the first few hundred (a build folder that is
                // not ignored would mean thousands of reads on every refresh)
                let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                let readable = size <= 512_000 && s.files.count(where: { $0.group == .untracked }) < 300
                let data = readable ? ((try? Data(contentsOf: url)) ?? Data()) : Data()
                let text = readable && !data.contains(0) ? String(decoding: data, as: UTF8.self) : nil
                if let text {
                    let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
                    let n = text.hasSuffix("\n") ? lines.count - 1 : lines.count
                    f.added = n
                    s.diffs[f.id] = n == 0 ? "" : "@@ -0,0 +1,\(n) @@\n" + lines.prefix(n).prefix(3000).map { "+" + $0 }.joined(separator: "\n")
                } else { f.binary = true }
                s.files.append(f)
                continue
            }
            // unmerged (DD AU UD UA DU AA UU): one entry, with git's combined diff of both sides
            if x == "U" || y == "U" || (x == "A" && y == "A") || (x == "D" && y == "D") {
                var d = git(dir, ["diff", "--", path]).out
                var note: String?
                if !d.contains("@@@") {
                    // modify/delete and add/add-by-one-side: git has no combined diff, only
                    // "* Unmerged path"; show who did what and the copy left in the folder
                    note = switch (x, y) {
                    case ("D", "U"): "deleted by you, changed by them"
                    case ("U", "D"): "changed by you, deleted by them"
                    case ("A", "U"): "added by you"
                    case ("U", "A"): "added by them"
                    case ("D", "D"): "deleted on both sides"
                    default: "unmerged"
                    }
                    let text = (try? String(contentsOf: dir.appending(path: path), encoding: .utf8)) ?? ""
                    let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
                    let n = text.hasSuffix("\n") ? lines.count - 1 : lines.count
                    d = n <= 0 ? "" : "@@ -0,0 +1,\(n) @@\n" + lines.prefix(n).prefix(3000).map { "+" + $0 }.joined(separator: "\n")
                }
                let u = UnifiedDiff(d)
                var f = File(path: path, oldPath: nil, code: "U", group: .conflicted, added: u.added, removed: u.removed)
                f.note = note
                s.files.append(f)
                s.diffs["\(File.Group.conflicted.rawValue):\(path)"] = d
                continue
            }
            if x != " " {
                let st = staged[path] ?? (0, 0, false)
                var f = File(path: path, oldPath: old, code: x, group: .staged, added: st.0, removed: st.1, binary: st.2)
                f.binary = st.2
                s.diffs[f.id] = git(dir, ["diff", "--cached", "-M"] + (hasHead ? [] : ["--root"]) + ["--", path] + (old.map { [$0] } ?? [])).out
                s.files.append(f)
            }
            if y != " " {
                let st = unstaged[path] ?? (0, 0, false)
                let f = File(path: path, oldPath: nil, code: y, group: .unstaged, added: st.0, removed: st.1, binary: st.2)
                s.diffs[f.id] = git(dir, ["diff", "--", path]).out
                s.files.append(f)
            }
        }
        return s
    }

    nonisolated static func git(_ dir: URL, _ args: [String]) -> (out: String, code: Int32) {
        let p = Process()
        p.executableURL = URL(filePath: "/usr/bin/git")
        p.arguments = ["-C", dir.path, "-c", "core.quotepath=off", "-c", "color.ui=never"] + args
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        p.standardInput = FileHandle.nullDevice
        do { try p.run() } catch { return ("", 127) }
        let d = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (String(decoding: d, as: UTF8.self), p.terminationStatus)
    }
}

/// A unified diff as hunks of numbered lines, for drawing with gutters.
struct UnifiedDiff {
    struct Line: Hashable {
        enum Kind { case context, added, removed, hunk, note, conflict }
        let kind: Kind
        let old: Int?
        let new: Int?
        let text: String
    }
    let lines: [Line]
    var added: Int { lines.filter { $0.kind == .added }.count }
    var removed: Int { lines.filter { $0.kind == .removed }.count }

    init(_ diff: String) {
        var out: [Line] = []
        var o = 0, n = 0, inHunk = false
        var columns = 1 // 2 in a combined diff (diff --cc of an unmerged file): one per parent
        for raw in diff.split(separator: "\n", omittingEmptySubsequences: false) {
            let l = String(raw)
            if l.hasPrefix("@@@") {
                // @@@ -a,b -c,d +e,f @@@: the result's lines are numbered, the parents' are not
                columns = l.prefix(while: { $0 == "@" }).count - 1
                let parts = l.split(separator: " ")
                if let plus = parts.first(where: { $0.hasPrefix("+") }) { n = Int(plus.dropFirst().split(separator: ",").first ?? "") ?? 0 }
                inHunk = true
                out.append(Line(kind: .hunk, old: nil, new: nil, text: l))
                continue
            }
            if columns > 1 && inHunk {
                if l.isEmpty && raw.endIndex == diff.endIndex { continue }
                let signs = l.prefix(columns), text = String(l.dropFirst(min(columns, l.count)))
                let marker = ["<<<<<<<", "=======", ">>>>>>>", "|||||||"].contains { text.hasPrefix($0) }
                if signs.contains("-") { out.append(Line(kind: .removed, old: nil, new: nil, text: text)); continue }
                n += 1
                out.append(Line(kind: marker ? .conflict : signs.contains("+") ? .added : .context, old: nil, new: n - 1, text: text))
                continue
            }
            if l.hasPrefix("@@") {
                // @@ -a,b +c,d @@ context
                let parts = l.split(separator: " ")
                if parts.count >= 3 {
                    o = Int(parts[1].dropFirst().split(separator: ",").first ?? "") ?? 0
                    n = Int(parts[2].dropFirst().split(separator: ",").first ?? "") ?? 0
                }
                inHunk = true
                out.append(Line(kind: .hunk, old: nil, new: nil, text: l))
                continue
            }
            if !inHunk {
                // headers (diff --git, index, ---, +++) are dropped; a diff with no hunk header
                // (an edit's arguments) is drawn without numbers
                if l.hasPrefix("diff ") || l.hasPrefix("index ") || l.hasPrefix("--- ") || l.hasPrefix("+++ ") || l.hasPrefix("new file") || l.hasPrefix("deleted file") || l.hasPrefix("similarity") || l.hasPrefix("rename ") || l.hasPrefix("old mode") || l.hasPrefix("new mode") { continue }
                if l.hasPrefix("Binary files") { out.append(Line(kind: .note, old: nil, new: nil, text: "Binary file")); continue }
                if l.hasPrefix("+") { out.append(Line(kind: .added, old: nil, new: nil, text: String(l.dropFirst()))) }
                else if l.hasPrefix("-") { out.append(Line(kind: .removed, old: nil, new: nil, text: String(l.dropFirst()))) }
                else if l == "@@" { out.append(Line(kind: .hunk, old: nil, new: nil, text: "")) }
                else if !l.isEmpty { out.append(Line(kind: .context, old: nil, new: nil, text: l.hasPrefix(" ") ? String(l.dropFirst()) : l)) }
                continue
            }
            if l.hasPrefix("\\") { out.append(Line(kind: .note, old: nil, new: nil, text: String(l.dropFirst(2)))); continue }
            if l.hasPrefix("+") { n += 1; out.append(Line(kind: .added, old: nil, new: n - 1, text: String(l.dropFirst()))) }
            else if l.hasPrefix("-") { o += 1; out.append(Line(kind: .removed, old: o - 1, new: nil, text: String(l.dropFirst()))) }
            else if l.hasPrefix(" ") || l.isEmpty {
                if l.isEmpty && raw.endIndex == diff.endIndex { continue }
                o += 1; n += 1
                out.append(Line(kind: .context, old: o - 1, new: n - 1, text: String(l.dropFirst())))
            }
        }
        lines = out
    }
}

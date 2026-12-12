// The working tree's changes in a session's folder, for the Changes pane: `git status` and
// `git diff` against HEAD, untracked files shown whole. Read-only: the app never stages, commits
// or reverts.
import Foundation
import Observation

@MainActor @Observable
final class GitChanges {
    struct File: Identifiable, Hashable {
        var id: String { path }
        let path: String
        let status: String // M, A, D, R, ?? (untracked)
        var added: Int
        var removed: Int
    }

    let folder: URL
    var isRepo: Bool?
    var branch: String?
    var files: [File] = []
    var diffs: [String: String] = [:]
    var loading = false
    var error: String?

    init(folder: URL) { self.folder = folder }

    var totals: (added: Int, removed: Int) { files.reduce((0, 0)) { ($0.0 + $1.added, $0.1 + $1.removed) } }

    func refresh() async {
        guard !loading else { return }
        loading = true
        defer { loading = false }
        let dir = folder
        let r = await Task.detached { () -> (Bool, String?, [File], [String: String]) in
            guard Self.git(dir, ["rev-parse", "--is-inside-work-tree"]).code == 0 else { return (false, nil, [], [:]) }
            let branch = Self.git(dir, ["branch", "--show-current"]).out.trimmingCharacters(in: .whitespacesAndNewlines)
            let hasHead = Self.git(dir, ["rev-parse", "--verify", "-q", "HEAD"]).code == 0
            let base = hasHead ? ["HEAD"] : ["--cached"]
            var stats: [String: (Int, Int)] = [:]
            for l in Self.git(dir, ["diff", "--numstat"] + base).out.split(separator: "\n") {
                let p = l.split(separator: "\t", maxSplits: 2)
                if p.count == 3 { stats[String(p[2])] = (Int(p[0]) ?? 0, Int(p[1]) ?? 0) }
            }
            var files: [File] = []
            var diffs: [String: String] = [:]
            for l in Self.git(dir, ["status", "--porcelain=v1", "--untracked-files=all"]).out.split(separator: "\n") where l.count > 3 {
                let st = l.prefix(2).trimmingCharacters(in: .whitespaces)
                var path = String(l.dropFirst(3))
                if let arrow = path.range(of: " -> ") { path = String(path[arrow.upperBound...]) }
                if path.hasPrefix("\"") { path = String(path.dropFirst().dropLast()) }
                if st == "??" {
                    let url = dir.appending(path: path)
                    let text = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
                    let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
                    files.append(File(path: path, status: "??", added: text.isEmpty ? 0 : lines.count, removed: 0))
                    diffs[path] = text.isEmpty ? "" : lines.prefix(2000).map { "+" + $0 }.joined(separator: "\n")
                } else {
                    let s = stats[path] ?? (0, 0)
                    files.append(File(path: path, status: st, added: s.0, removed: s.1))
                    diffs[path] = Self.git(dir, ["diff"] + base + ["--", path]).out
                }
            }
            return (true, branch.isEmpty ? nil : branch, files, diffs)
        }.value
        isRepo = r.0
        branch = r.1
        files = r.2
        diffs = r.3
    }

    nonisolated static func git(_ dir: URL, _ args: [String]) -> (out: String, code: Int32) {
        let p = Process()
        p.executableURL = URL(filePath: "/usr/bin/git")
        p.arguments = ["-C", dir.path, "-c", "core.quotepath=off"] + args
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

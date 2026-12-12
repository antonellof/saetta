// The Changes pane's reading of git: diff numbering, and status groups on a scratch repository.
import Foundation
import Testing
@testable import Saetta

@MainActor @Suite struct GitTests {
    @Test func numbering() {
        let d = UnifiedDiff("diff --git a/x b/x\nindex 1..2 100644\n--- a/x\n+++ b/x\n@@ -3,3 +3,4 @@ func f\n ctx\n-old\n+new\n+more\n tail\n")
        #expect(d.added == 2 && d.removed == 1)
        let body = d.lines.filter { $0.kind != .hunk }
        #expect(body.map(\.old) == [3, 4, nil, nil, 5])
        #expect(body.map(\.new) == [3, nil, 4, 5, 6])
        #expect(d.lines.first?.kind == .hunk)
        // an edit's arguments: no header, no numbers
        let e = UnifiedDiff("-a\n+b")
        #expect(e.lines.map(\.kind) == [.removed, .added] && e.lines.allSatisfy { $0.old == nil && $0.new == nil })
    }

    @Test func statusGroups() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-git-\(UUID().uuidString.prefix(6))")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func sh(_ a: [String]) { _ = GitChanges.git(dir, a) }
        sh(["init", "-q"])
        try "one\ntwo\nthree\n".write(to: dir.appending(path: "a.txt"), atomically: true, encoding: .utf8)
        try "keep\n".write(to: dir.appending(path: "b.txt"), atomically: true, encoding: .utf8)
        try "moved content line\nsecond\nthird\n".write(to: dir.appending(path: "old.txt"), atomically: true, encoding: .utf8)
        sh(["add", "."])
        sh(["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "first commit"])
        try "one\nTWO\nthree\nfour\n".write(to: dir.appending(path: "a.txt"), atomically: true, encoding: .utf8) // unstaged
        try "kept\n".write(to: dir.appending(path: "b.txt"), atomically: true, encoding: .utf8)
        sh(["add", "b.txt"]) // staged
        sh(["mv", "old.txt", "new.txt"]) // staged rename
        try "x\ny\n".write(to: dir.appending(path: "n.md"), atomically: true, encoding: .utf8) // untracked
        let g = GitChanges(folder: dir)
        await g.refresh()
        #expect(g.isRepo == true)
        #expect(g.lastCommit?.subject == "first commit")
        let a = try #require(g.files.first { $0.path == "a.txt" })
        #expect(a.group == .unstaged && a.code == "M" && a.added == 2 && a.removed == 1)
        let b = try #require(g.files.first { $0.path == "b.txt" })
        #expect(b.group == .staged && b.added == 1 && b.removed == 1)
        let r = try #require(g.files.first { $0.path == "new.txt" })
        #expect(r.group == .staged && r.code == "R" && r.oldPath == "old.txt")
        let n = try #require(g.files.first { $0.path == "n.md" })
        #expect(n.group == .untracked && n.added == 2)
        #expect(UnifiedDiff(g.diffs[n.id] ?? "").lines.filter { $0.kind == .added }.map(\.new) == [1, 2])
        #expect(UnifiedDiff(g.diffs[a.id] ?? "").added == 2)
    }

    @Test func quotedPathsAndRefreshQueue() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-git-\(UUID().uuidString.prefix(6))")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func sh(_ a: [String]) { _ = GitChanges.git(dir, a) }
        sh(["init", "-q"])
        let odd = "we \"ird\" name.txt"
        try "a\n".write(to: dir.appending(path: odd), atomically: true, encoding: .utf8)
        sh(["add", "."])
        sh(["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"])
        try "a\nb\nc\n".write(to: dir.appending(path: odd), atomically: true, encoding: .utf8)
        let g = GitChanges(folder: dir)
        async let first: Void = g.refresh()
        async let second: Void = g.refresh() // during the first: runs again after it, not dropped
        _ = await (first, second)
        let f = try #require(g.files.first { $0.path == odd })
        #expect(f.added == 2 && f.removed == 0)
    }

    // A merge conflict: one Conflicts entry (not one under Staged and one under Changes), git's
    // combined diff numbered on the result, and the conflict markers marked.
    @Test func mergeConflict() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-git-\(UUID().uuidString.prefix(6))")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func sh(_ a: [String]) { _ = GitChanges.git(dir, ["-c", "user.name=t", "-c", "user.email=t@t"] + a) }
        sh(["init", "-q", "-b", "main"])
        try "top\nline\nend\n".write(to: dir.appending(path: "c.txt"), atomically: true, encoding: .utf8)
        sh(["add", "."]); sh(["commit", "-qm", "base"])
        sh(["checkout", "-qb", "other"])
        try "top\ntheirs\nend\n".write(to: dir.appending(path: "c.txt"), atomically: true, encoding: .utf8)
        sh(["commit", "-qam", "theirs"])
        sh(["checkout", "-q", "main"])
        try "top\nours\nend\n".write(to: dir.appending(path: "c.txt"), atomically: true, encoding: .utf8)
        sh(["commit", "-qam", "ours"])
        sh(["merge", "-q", "other"])
        let g = GitChanges(folder: dir)
        await g.refresh()
        let c = g.files.filter { $0.path == "c.txt" }
        #expect(c.count == 1 && c.first?.group == .conflicted && c.first?.code == "U")
        let d = UnifiedDiff(g.diffs[c.first?.id ?? ""] ?? "")
        #expect(d.lines.first?.kind == .hunk)
        #expect(d.lines.filter { $0.kind == .conflict }.count == 3) // <<<<<<< ======= >>>>>>>
        #expect(d.lines.filter { $0.kind == .context }.map(\.text) == ["top", "end"])
        #expect(d.lines.filter { $0.kind == .context }.map(\.new) == [1, 7])
    }

    // Changed on one side, deleted on the other: git gives no combined diff; the entry says who
    // did what and shows the copy left in the folder.
    @Test func modifyDeleteConflict() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-git-\(UUID().uuidString.prefix(6))")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func sh(_ a: [String]) { _ = GitChanges.git(dir, ["-c", "user.name=t", "-c", "user.email=t@t"] + a) }
        sh(["init", "-q", "-b", "main"])
        try "a\nb\n".write(to: dir.appending(path: "m.txt"), atomically: true, encoding: .utf8)
        sh(["add", "."]); sh(["commit", "-qm", "base"])
        sh(["checkout", "-qb", "other"]); sh(["rm", "-q", "m.txt"]); sh(["commit", "-qm", "delete"])
        sh(["checkout", "-q", "main"])
        try "a\nB\nc\n".write(to: dir.appending(path: "m.txt"), atomically: true, encoding: .utf8)
        sh(["commit", "-qam", "change"])
        sh(["merge", "-q", "other"])
        let g = GitChanges(folder: dir)
        await g.refresh()
        let m = try #require(g.files.first { $0.path == "m.txt" })
        #expect(m.group == .conflicted && m.note == "changed by you, deleted by them" && m.added == 3)
    }

}

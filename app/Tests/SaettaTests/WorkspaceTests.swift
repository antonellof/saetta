// The Files pane and the editor: the tree with git's ignored entries, quick-open matching, an
// open file following the disk (reload, or ask under edits), saving in the encoding read, and
// the syntax tokenizer.
import Foundation
import Testing
@testable import Saetta

@MainActor @Suite struct WorkspaceTests {
    private func scratch() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-ws-\(UUID().uuidString.prefix(6))")
        try FileManager.default.createDirectory(at: dir.appending(path: "src/deep"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir.appending(path: "build"), withIntermediateDirectories: true)
        return dir
    }

    @Test func treeMarksIgnoredAndSortsFoldersFirst() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = GitChanges.git(dir, ["init", "-q"])
        try "build/\n*.log\n".write(to: dir.appending(path: ".gitignore"), atomically: true, encoding: .utf8)
        try "x".write(to: dir.appending(path: "b.c"), atomically: true, encoding: .utf8)
        try "x".write(to: dir.appending(path: "a.log"), atomically: true, encoding: .utf8)
        try "x".write(to: dir.appending(path: ".env"), atomically: true, encoding: .utf8)
        try "x".write(to: dir.appending(path: "src/deep/main.swift"), atomically: true, encoding: .utf8)
        let nodes = Workspace.list(dir, "", hidden: false)
        #expect(nodes.map(\.name) == ["build", "src", "a.log", "b.c"])
        #expect(nodes.filter(\.ignored).map(\.name) == ["build", "a.log"])
        #expect(Workspace.list(dir, "", hidden: true).contains { $0.name == ".env" })
        #expect(Workspace.list(dir, "src/deep", hidden: false).map(\.path) == ["src/deep/main.swift"])
        // quick open: git's list, without the ignored files
        let all = Workspace.walk(dir)
        #expect(all.contains("src/deep/main.swift") && !all.contains("a.log"))
    }

    @Test func matching() {
        let files = ["src/main.c", "src/metal/shim.h", "docs/main-notes.md", "app/Sources/Saetta/Views/SessionView.swift"]
        #expect(Workspace.match("main", in: files).prefix(2) == ["src/main.c", "docs/main-notes.md"])
        #expect(Workspace.match("sessview", in: files) == ["app/Sources/Saetta/Views/SessionView.swift"])
        #expect(Workspace.match("zzz", in: files).isEmpty)
        #expect(Workspace.match("", in: files).count == 4)
    }

    @Test func openFileFollowsTheDisk() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let u = dir.appending(path: "f.txt")
        try "one\n".write(to: u, atomically: true, encoding: .utf8)
        let ws = Workspace(folder: dir)
        ws.open("f.txt")
        let f = try #require(ws.active)
        #expect(f.content == .text && f.text == "one\n" && !f.dirty)
        // the agent writes, no edits here: the tab reloads
        try "two\n".write(to: u, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(5)], ofItemAtPath: u.path)
        ws.syncWithDisk()
        #expect(f.text == "two\n" && !f.changedOnDisk)
        // edits here, then the agent writes: ask
        f.text = "mine\n"
        #expect(f.dirty)
        #expect(!ws.close(f)) // asks first
        try "theirs\n".write(to: u, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(10)], ofItemAtPath: u.path)
        ws.syncWithDisk()
        #expect(f.changedOnDisk && f.text == "mine\n")
        f.keepMine()
        f.save()
        #expect(try String(contentsOf: u, encoding: .utf8) == "mine\n" && !f.dirty && !f.changedOnDisk)
        #expect(ws.close(f) && ws.openFiles.isEmpty && ws.activeID == nil)
    }

    @Test func encodingsAndKinds() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let latin = dir.appending(path: "l.txt")
        try Data([0x63, 0x61, 0x66, 0xE9, 0x0A]).write(to: latin) // "café\n" in Latin-1
        let f = OpenFile(url: latin, folder: dir)
        #expect(f.content == .text && f.text == "café\n")
        f.text = "caffè\n"
        f.save()
        #expect(try Data(contentsOf: latin) == Data([0x63, 0x61, 0x66, 0x66, 0xE8, 0x0A]))
        let bin = dir.appending(path: "b.bin")
        try Data([1, 0, 2, 3]).write(to: bin)
        #expect(OpenFile(url: bin, folder: dir).content == .binary)
        #expect(OpenFile(url: dir.appending(path: "nope.txt"), folder: dir).content == .missing)
        #expect(OpenFile(url: dir.appending(path: "README.md"), folder: dir).preview)
        #expect(OpenFile(url: dir.appending(path: "src/deep/x.c"), folder: dir).relativePath == "src/deep/x.c")
    }

    @Test func syntaxTokens() {
        let src = "int x = 42; // note\nchar *s = \"a \\\" b\"; /* block\n */ return x;"
        let t = Syntax.tokens(src, language: .c)
        let ns = src as NSString
        let words = t.map { ($0.kind, ns.substring(with: $0.range)) }
        #expect(words.contains { $0.0 == .keyword && $0.1 == "int" })
        #expect(words.contains { $0.0 == .number && $0.1 == "42" })
        #expect(words.contains { $0.0 == .comment && $0.1 == "// note" })
        #expect(words.contains { $0.0 == .string && $0.1 == "\"a \\\" b\"" })
        #expect(words.contains { $0.0 == .comment && $0.1 == "/* block\n */" })
        #expect(words.contains { $0.0 == .keyword && $0.1 == "return" })
        #expect(!words.contains { $0.1 == "x" })
        #expect(Syntax.tokens("# a comment\nx = 'y'", language: .python).map(\.kind) == [.comment, .string])
        #expect(Syntax.language(for: URL(filePath: "/a/Makefile")) == .make)
        #expect(Syntax.language(for: URL(filePath: "/a/k.metal")) == .c)
    }

    @Test func saveNeverOverwritesAnUnseenChange() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let u = dir.appending(path: "f.txt")
        try "one\n".write(to: u, atomically: true, encoding: .utf8)
        let f = OpenFile(url: u, folder: dir)
        f.text = "mine\n"
        // another session's agent writes; this tab has not synced
        try "theirs\n".write(to: u, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(5)], ofItemAtPath: u.path)
        #expect(!f.save())
        #expect(f.changedOnDisk && f.dirty)
        #expect(try String(contentsOf: u, encoding: .utf8) == "theirs\n")
        f.keepMine()
        #expect(f.save() && !f.dirty)
        #expect(try String(contentsOf: u, encoding: .utf8) == "mine\n")
        // a reload is not an edit
        try "again\n".write(to: u, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(10)], ofItemAtPath: u.path)
        let before = f.loads
        f.checkDisk()
        #expect(f.text == "again\n" && !f.dirty && f.loads == before + 1)
    }

    @Test func symlinkAndEncoding() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let target = dir.appending(path: "target.txt"), link = dir.appending(path: "link.txt")
        try "old\n".write(to: target, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        let f = OpenFile(url: link, folder: dir)
        f.text = "new\n"
        #expect(f.save())
        #expect(try String(contentsOf: target, encoding: .utf8) == "new\n")
        #expect((try FileManager.default.attributesOfItem(atPath: link.path))[.type] as? FileAttributeType == .typeSymbolicLink)
        // a Latin-1 file with a character Latin-1 cannot hold: not saved until asked for UTF-8
        let latin = dir.appending(path: "l.txt")
        try Data([0x63, 0x61, 0x66, 0xE9, 0x0A]).write(to: latin)
        let l = OpenFile(url: latin, folder: dir)
        l.text = "café €\n"
        #expect(!l.save() && l.needsUTF8)
        #expect(try Data(contentsOf: latin) == Data([0x63, 0x61, 0x66, 0xE9, 0x0A]))
        #expect(l.save(asUTF8: true) && l.encoding == .utf8)
        #expect(try String(contentsOf: latin, encoding: .utf8) == "café €\n")
    }

    @Test func ignoreCheckOutsideARepositoryAndInsideOne() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        // not a repository, many entries: no marks, and no crash
        let many = (0..<2000).map { "some/long/enough/path/to/a/file/number-\($0).txt" }
        #expect(Workspace.gitIgnored(dir, many).isEmpty)
        // a link inside a repository is listed, as a folder when it points at one
        _ = GitChanges.git(dir, ["init", "-q"])
        try "*.log\n".write(to: dir.appending(path: ".gitignore"), atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(at: dir.appending(path: "srclink"), withDestinationURL: dir.appending(path: "src"))
        try "x".write(to: dir.appending(path: "a.log"), atomically: true, encoding: .utf8)
        let nodes = Workspace.list(dir, "", hidden: false)
        #expect(nodes.first { $0.name == "srclink" }?.isDir == true)
        #expect(nodes.first { $0.name == "a.log" }?.ignored == true)
    }

    @Test func folderInsideARepository() async throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = GitChanges.git(dir, ["init", "-q"])
        try "x\n".write(to: dir.appending(path: "src/deep/new.c"), atomically: true, encoding: .utf8)
        let g = GitChanges(folder: dir.appending(path: "src"))
        await g.refresh()
        let f = try #require(g.files.first)
        #expect(f.path == "src/deep/new.c")
        #expect(g.folderPath(of: f) == "deep/new.c")
        #expect(FileManager.default.fileExists(atPath: g.url(of: f).path))
    }

    @Test func lineIndexFollowsEdits() {
        var text = "a\nbb\nccc\n" as NSString
        let ix = LineIndex()
        ix.reset(text)
        #expect(ix.total == 4)
        #expect(ix.line(at: 0, in: text) == (1, 0))
        #expect(ix.line(at: 6, in: text) == (3, 5)) // the second c
        #expect(ix.line(at: 2, in: text) == (2, 2)) // backwards from the anchor
        #expect(ix.line(at: 9, in: text) == (4, 9)) // the empty last line
        // insert two lines before the anchor, then ask again
        _ = ix.line(at: 9, in: text)
        ix.edit(NSRange(location: 0, length: 0), "x\ny\n", in: text)
        text = ("x\ny\n" + (text as String)) as NSString
        #expect(ix.total == 6)
        #expect(ix.line(at: 13, in: text) == (6, 13))
        #expect(ix.line(at: 9, in: text) == (5, 9))
        // delete across the anchor: it starts over, and stays right
        ix.edit(NSRange(location: 2, length: 5), "", in: text)
        text = text.replacingCharacters(in: NSRange(location: 2, length: 5), with: "") as NSString
        #expect(ix.total == 4 && ix.line(at: text.length, in: text).line == 4)
        let fresh = LineIndex(); fresh.reset(text)
        #expect(fresh.total == ix.total)
    }

    @Test func ignoreCheckIsOneCallInARepository() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = GitChanges.git(dir, ["init", "-q"])
        try "*.log\n".write(to: dir.appending(path: ".gitignore"), atomically: true, encoding: .utf8)
        let paths = (0..<600).map { $0 % 2 == 0 ? "f\($0).log" : "f\($0).c" }
        let t0 = Date()
        let ig = Workspace.gitIgnored(dir, paths)
        #expect(ig.count == 300 && ig.contains("f0.log") && !ig.contains("f1.c"))
        #expect(Date().timeIntervalSince(t0) < 1.0) // one git process, not 600
    }

    @Test func changedFileURLKeepsTheFolderPath() async throws {
        let real = try scratch()
        defer { try? FileManager.default.removeItem(at: real) }
        let link = FileManager.default.temporaryDirectory.appending(path: "saetta-link-\(UUID().uuidString.prefix(6))")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: real)
        defer { try? FileManager.default.removeItem(at: link) }
        _ = GitChanges.git(real, ["init", "-q"])
        try "x\n".write(to: real.appending(path: "a.c"), atomically: true, encoding: .utf8)
        let g = GitChanges(folder: link)
        await g.refresh()
        let f = try #require(g.files.first)
        #expect(g.url(of: f) == link.appending(path: "a.c"))
    }
}

// The agent drivers against recorded sessions: Saetta Code and pi over pi's rpc mode, Claude
// Code over stream-json, each run through `saetta start <agent> --join` against a Qwen4-35B-A3B
// server, asked to read a.txt ("alpha beta"). Recorded 2026-12-11; system prompts and the
// recording machine's paths removed.
import Foundation
import Testing
@testable import Saetta

@MainActor @Suite struct AgentReplayTests {
    func replay(_ kind: AgentKind, _ name: String, chunk: Int = 4096) throws -> AgentSession {
        let url = try #require(Bundle.module.url(forResource: name, withExtension: "jsonl", subdirectory: "Fixtures"))
        let data = try Data(contentsOf: url)
        let s = AgentSession(replaying: kind)
        // in pieces that split lines, as a pipe delivers them
        var i = 0
        while i < data.count {
            s.ingest(data.subdata(in: i..<min(i + chunk, data.count)))
            i += chunk
        }
        return s
    }

    func check(_ s: AgentSession) {
        let tools = s.items.compactMap { if case .tool(let n, _, let o, let e, let r) = $0.kind { (n, o, e, r) } else { nil } }
        #expect(tools.count >= 1)
        #expect(tools.allSatisfy { !$0.3 }) // none left running
        #expect(tools.contains { $0.0.lowercased() == "read" && $0.1.contains("alpha beta") && !$0.2 })
        let text = s.items.compactMap { if case .assistant(let t) = $0.kind { t } else { nil } }.joined()
        #expect(text.contains("alpha beta"))
        #expect(s.state == .idle)
        #expect(!s.items.contains { if case .error = $0.kind { true } else { false } })
    }

    @Test func saettaCode() throws {
        let s = try replay(.code, "code", chunk: 777)
        check(s)
        #expect(s.model != nil)
        #expect(s.contextWindow == 32768)
    }

    @Test func pi() throws {
        let s = try replay(.pi, "pi")
        check(s)
        #expect(s.contextWindow == 1_048_576)
    }

    @Test func claudeCode() throws {
        let s = try replay(.claude, "claude", chunk: 1000)
        check(s)
        #expect(s.model == "qwen4-35b-a3b")
    }
}

// An edit, a command and a `!command`, in the event shapes Saetta Code's rpc mode writes
// (src/code_tools.c edit details: diff and patch; src/code_rpc.c bash response). Written by hand,
// not recorded: no server was free when this test was added.
@MainActor @Suite struct AgentEditTests {
    @Test func editDiffAndShell() throws {
        let url = try #require(Bundle.module.url(forResource: "edit", withExtension: "jsonl", subdirectory: "Fixtures"))
        let s = AgentSession(replaying: .code)
        s.ingest(try Data(contentsOf: url))
        #expect(s.thinkingLevels == ["off", "low", "medium", "high"])
        #expect(s.thinkingLevel == "medium")
        #expect(s.sessionFile == "/Users/u/.saetta/sessions/ws/s1.jsonl")
        let edit = try #require(s.items.first { if case .tool("edit", _, _, _, _) = $0.kind { true } else { false } })
        #expect(edit.diff?.contains("+gamma beta") == true)
        #expect(s.fileChanges == 2) // the edit and the bash call
        let thought = try #require(s.items.first { if case .thinking = $0.kind { true } else { false } })
        #expect(thought.seconds != nil)
        // rows: thinking, one activity group of three calls, the answer
        let rows = TranscriptRow.build(s.items)
        #expect(rows.contains { if case .tools(let t) = $0 { t.count == 3 } else { false } })
        let answer = s.items.compactMap { if case .assistant(let t) = $0.kind { t } else { nil } }.joined()
        let blocks = MarkdownText.parse(answer)
        #expect(blocks.contains(.code(lang: "text", body: "gamma beta\nsecond line")))
        #expect(blocks.filter { if case .bullet = $0 { true } else { false } }.count == 2)
        // a !command: the request goes out (no process here) and its response fills the item
        s.shell("ls")
        let rid = try #require(s.pendingRequestIDs.first)
        s.ingest(Data(#"{"id":"\#(rid)","type":"response","command":"bash","success":true,"data":{"output":"a.txt\n","exitCode":0,"cancelled":false,"truncated":false}}"#.utf8 + [0x0A]))
        let sh = try #require(s.items.last)
        #expect(sh.kind == .shell(command: "ls", output: "a.txt\n", exitCode: 0, running: false))
        #expect(s.terminalCommand.hasSuffix("saetta start code -- --session /Users/u/.saetta/sessions/ws/s1.jsonl"))
    }

    @Test func toolInfo() {
        let e = ToolInfo(name: "Edit", args: #"{"file_path":"/x/main.c","old_string":"a\nb","new_string":"c"}"#)
        #expect(e.kind == .edit && e.subject == "main.c")
        #expect(e.argumentDiff == "-a\n-b\n+c")
        #expect(ToolInfo(name: "bash", args: #"{"command":"make test\necho"}"#).subject == "make test")
    }

    @Test func history() {
        let msgs: [[String: Any]] = [
            ["role": "user", "content": [["type": "text", "text": "hi"]]],
            ["role": "assistant", "content": [["type": "text", "text": "reading"], ["type": "toolCall", "id": "t1", "name": "read", "arguments": ["path": "a"]]]],
            ["role": "toolResult", "toolCallId": "t1", "content": [["type": "text", "text": "body"]], "isError": false],
        ]
        let items = AgentSession.history(msgs)
        #expect(items.count == 4)
        #expect(items[2].kind == .tool(name: "read", args: #"{"path":"a"}"#, output: "body", isError: false, running: false))
    }
}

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

// A recorded Saetta Code rpc session (2026-12-12, Inkling 2 Mini, joined through `saetta start
// code --join` to a Saetta Code holding the model): an edit of a.txt. Reduced to the fields the
// app reads (no system prompt, no local paths); the requests were sent by hand, so their ids are
// not the app's and the `!git diff --stat` response at the end matches no item.
@MainActor @Suite struct AgentLiveEditTests {
    @Test func recordedEdit() throws {
        let url = try #require(Bundle.module.url(forResource: "edit-live", withExtension: "jsonl", subdirectory: "Fixtures"))
        let data = try Data(contentsOf: url)
        let s = AgentSession(replaying: .code)
        var i = 0
        while i < data.count { s.ingest(data.subdata(in: i..<min(i + 900, data.count))); i += 900 }
        #expect(s.model == "inkling-2-mini")
        #expect(s.thinkingLevels.contains("medium"))
        let edit = try #require(s.items.first { if case .tool("edit", _, _, false, false) = $0.kind { true } else { false } })
        let d = UnifiedDiff(edit.diff ?? "")
        #expect(d.added == 1 && d.removed == 1)
        #expect(d.lines.contains { $0.kind == .added && $0.text.contains("gamma") && $0.new == 1 })
        #expect(s.state == .idle)
        #expect(s.fileChanges >= 1)
        #expect(!s.items.contains { if case .error = $0.kind { true } else { false } })
    }
}

// Model switching in a session: get_available_models fills the menu, a set_model response
// (src/code_rpc.c: the model object) updates the model and its context.
@MainActor @Suite struct AgentModelTests {
    @Test func switchModel() throws {
        let s = AgentSession(replaying: .code)
        func feed(_ j: String) { s.ingest(Data(j.utf8) + [0x0A]) }
        feed(#"{"type":"response","command":"get_state","success":true,"data":{"model":{"id":"inkling-2-mini","name":"inkling-2-mini","provider":"saetta","contextWindow":1048576}}}"#)
        feed(#"{"type":"response","command":"get_available_models","success":true,"data":{"models":[{"id":"inkling-2-mini","name":"inkling-2-mini","provider":"saetta","contextWindow":1048576},{"id":"gpt-x","name":"GPT X","provider":"work","contextWindow":200000}]}}"#)
        #expect(s.availableModels.count == 2)
        #expect(s.modelID == "inkling-2-mini" && s.modelProvider == "saetta")
        s.setModel(s.availableModels[1])
        feed(#"{"type":"response","command":"set_model","success":true,"data":{"id":"gpt-x","name":"GPT X","provider":"work","contextWindow":200000}}"#)
        #expect(s.model == "GPT X" && s.modelID == "gpt-x" && s.contextWindow == 200000)
        feed(#"{"type":"response","command":"set_model","success":false,"error":"Model not found: a/b"}"#)
        #expect(s.items.contains { $0.kind == .error("Model not found: a/b") })
        #expect(s.model == "GPT X")
    }
}

// Review findings 2026-12-12: agent_end before a retry does not end the turn; a steer queued as
// the run ended returns the session to idle once get_state says nothing runs.
@MainActor @Suite struct AgentStateTests {
    func feed(_ s: AgentSession, _ j: String) { s.ingest(Data(j.utf8) + [0x0A]) }

    @Test func agentEndIsNotTheEnd() {
        let s = AgentSession(replaying: .code)
        feed(s, #"{"type":"agent_start"}"#)
        #expect(s.state == .working)
        feed(s, #"{"type":"agent_end","willRetry":true}"#)
        feed(s, #"{"type":"auto_retry_start"}"#)
        #expect(s.state == .working)
        feed(s, #"{"type":"agent_settled"}"#)
        #expect(s.state == .idle)
    }

    @Test func queuedSteer() {
        let s = AgentSession(replaying: .code)
        feed(s, #"{"type":"agent_start"}"#)
        s.send("also check b.txt") // a steer while working
        feed(s, #"{"type":"response","command":"steer","success":true,"data":{"disposition":"queued"}}"#)
        #expect(s.state == .working)
        feed(s, #"{"type":"response","command":"get_state","success":true,"data":{"isStreaming":false}}"#)
        #expect(s.state == .idle)
        // a get_state that is not that check leaves a working session alone
        feed(s, #"{"type":"agent_start"}"#)
        feed(s, #"{"type":"response","command":"get_state","success":true,"data":{"isStreaming":false}}"#)
        #expect(s.state == .working)
    }

    @Test func resumedThinkingIsNotLive() {
        let items = AgentSession.history([["role": "assistant", "content": [["type": "thinking", "thinking": "hmm"]]]])
        #expect(items.first?.seconds == -1)
    }
}

// The context details: get_session_stats (src/code_rpc.c stats_json) fills the session's numbers.
@MainActor @Suite struct AgentStatsTests {
    @Test func sessionStats() {
        let s = AgentSession(replaying: .code)
        s.ingest(Data(#"{"type":"response","command":"get_session_stats","success":true,"data":{"userMessages":3,"assistantMessages":5,"toolCalls":7,"toolResults":7,"totalMessages":15,"tokens":{"input":1200,"output":340,"cacheRead":50000,"cacheWrite":0,"total":51540},"cost":0,"contextUsage":{"tokens":48200,"contextWindow":1048576,"percent":4.6}}}"#.utf8) + [0x0A])
        #expect(s.stats.userMessages == 3 && s.stats.toolCalls == 7)
        #expect(s.stats.cacheRead == 50000 && s.stats.output == 340)
        #expect(s.stats.contextTokens == 48200 && s.contextWindow == 1_048_576)
    }
}

// Settings: an agent's default arguments are split as a shell would.
@Suite struct PrefsTests {
    @Test func splitArguments() {
        #expect(Prefs.split("--model sonnet  --add-dir '../my dir'") == ["--model", "sonnet", "--add-dir", "../my dir"])
        #expect(Prefs.split(#"--x "a \"b\" c" d\ e ''"#) == ["--x", #"a "b" c"#, "d e", ""])
        #expect(Prefs.split("   ").isEmpty)
        #expect(Prefs.split(#""a\b" c\"#) == [#"a\b"#, #"c\"#])
    }
}

// Claude Code's approvals: a can_use_tool request (recorded from Claude Code 2.1.345 with
// --permission-prompt-tool stdio, paths replaced) and the replies the live check accepted.
@MainActor @Suite struct AgentApprovalTests {
    static let request = #"{"type":"control_request","request_id":"r1","request":{"subtype":"can_use_tool","tool_name":"Bash","display_name":"Bash","input":{"command":"touch made.txt","description":"Create empty file made.txt"},"description":"Create empty file made.txt","permission_suggestions":[{"type":"addRules","rules":[{"toolName":"Bash","ruleContent":"touch made.txt"}],"behavior":"allow","destination":"localSettings"},{"type":"addDirectories","directories":["/tmp/w"],"destination":"session"},{"type":"setMode","mode":"acceptEdits","destination":"session"}],"blocked_path":"/tmp/w/made.txt","tool_use_id":"toolu_1"}}"#

    func session() -> AgentSession {
        let s = AgentSession(replaying: .claude)
        s.ingest(Data(Self.request.utf8) + [0x0A])
        return s
    }

    func reply(_ s: AgentSession) -> [String: Any]? {
        ((s.written.last?["response"] as? [String: Any])?["response"]) as? [String: Any]
    }

    @Test func asksAndAllowsForSession() {
        let s = session()
        #expect(s.pendingApproval?.tool == "Bash" && s.pendingApproval?.canRemember == true)
        s.answer("r1", .allowedForSession)
        let r = reply(s)
        #expect(r?["behavior"] as? String == "allow")
        #expect((r?["updatedInput"] as? [String: Any])?["command"] as? String == "touch made.txt")
        let rules = r?["updatedPermissions"] as? [[String: Any]]
        #expect(rules?.count == 1 && rules?.first?["destination"] as? String == "session")
        #expect(s.pendingApproval == nil)
    }

    @Test func deny() {
        let s = session()
        s.answer("r1", .denied)
        #expect(reply(s)?["behavior"] as? String == "deny")
        #expect((s.written.last?["response"] as? [String: Any])?["request_id"] as? String == "r1")
    }

    @Test func cancelledAndUnknownRequests() {
        let s = session()
        s.ingest(Data(#"{"type":"control_cancel_request","request_id":"r1"}"#.utf8) + [0x0A])
        #expect(s.pendingApproval == nil)
        s.ingest(Data(#"{"type":"control_request","request_id":"r2","request":{"subtype":"hook_callback"}}"#.utf8) + [0x0A])
        #expect((s.written.last?["response"] as? [String: Any])?["subtype"] as? String == "error")
        // the main turn's result leaves the card open: a background agent can still be waiting
        let t = session()
        t.ingest(Data(#"{"type":"result","subtype":"success","is_error":false,"result":""}"#.utf8) + [0x0A])
        #expect(t.pendingApproval != nil)
        // stopping denies it
        t.abort()
        #expect(t.pendingApproval == nil)
        #expect(t.written.contains { (($0["response"] as? [String: Any])?["response"] as? [String: Any])?["behavior"] as? String == "deny" })
        // a request with no body still gets a reply
        s.ingest(Data(#"{"type":"control_request","request_id":"r3"}"#.utf8) + [0x0A])
        #expect((s.written.last?["response"] as? [String: Any])?["request_id"] as? String == "r3")
    }
}

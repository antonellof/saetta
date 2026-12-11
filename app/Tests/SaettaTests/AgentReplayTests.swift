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

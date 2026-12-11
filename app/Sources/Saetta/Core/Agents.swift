// Coding agent sessions the app runs itself, each a child process driven over its own JSON
// protocol and drawn natively:
//   Saetta Code and pi: pi's rpc mode (--mode rpc; docs/print-json-rpc.md)
//   Claude Code: its stream-json mode (-p --input-format stream-json --output-format stream-json)
// Each starts through `saetta start <agent> --join -- <flags>`, so it joins the app's server with
// the settings saetta start gives that agent. Agents without such a mode (opencode) open in the
// user's terminal app instead (TerminalLauncher).
import AppKit
import Foundation
import Observation

enum AgentKind: String, CaseIterable, Identifiable, Codable {
    case code, claude, pi, opencode
    var id: String { rawValue }
    var title: String {
        switch self {
        case .code: "Saetta Code"
        case .claude: "Claude Code"
        case .pi: "pi"
        case .opencode: "opencode"
        }
    }
    var symbol: String {
        switch self {
        case .code: "bolt"
        case .claude: "sparkle"
        case .pi: "terminal"
        case .opencode: "chevron.left.forwardslash.chevron.right"
        }
    }
    /// Whether the app can drive it natively (an rpc or stream-json mode).
    var native: Bool { self != .opencode }
    /// The command on PATH (Saetta Code is part of the saetta binary).
    var command: String? { self == .code ? nil : rawValue }
    var installed: Bool {
        guard let c = command else { return true }
        return CLI.loginPath.split(separator: ":").contains {
            FileManager.default.isExecutableFile(atPath: URL(filePath: String($0)).appending(path: c).path)
        }
    }
    /// The official installer saetta's guided start offers (src/launch.c launch_install_command).
    var installCommand: String? {
        switch self {
        case .claude: "curl -fsSL https://claude.ai/install.sh | bash"
        case .pi: "curl -fsSL https://pi.dev/install.sh | sh"
        case .opencode: "curl -fsSL https://opencode.ai/install | bash"
        case .code: nil
        }
    }
}

/// One entry of a session's transcript.
struct TranscriptItem: Identifiable, Equatable {
    enum Kind: Equatable {
        case user(String)
        case assistant(String)
        case thinking(String)
        case tool(name: String, args: String, output: String, isError: Bool, running: Bool)
        case notice(String)
        case error(String)
    }
    let id: UUID
    var kind: Kind
    var toolID: String?
    init(_ kind: Kind, toolID: String? = nil) {
        self.id = UUID()
        self.kind = kind
        self.toolID = toolID
    }
}

@MainActor @Observable
final class AgentSession: Identifiable {
    enum State: Equatable {
        case starting, idle, working, exited(Int32)
        var label: String {
            switch self {
            case .starting: "Starting"
            case .idle: "Waiting for you"
            case .working: "Working"
            case .exited(let c): c == 0 ? "Ended" : "Ended (exit \(c))"
            }
        }
    }

    let id = UUID()
    let kind: AgentKind
    let folder: URL
    let created = Date()
    var title: String
    var state: State = .starting
    var items: [TranscriptItem] = []
    var contextTokens: Int?
    var contextWindow: Int?
    var model: String?
    var sessionFile: String?
    var log: String = "" // stderr, for the details sheet
    var onTurnEnd: ((AgentSession) -> Void)?

    private var process: Process?
    private var stdin: FileHandle?
    private var splitter = LineSplitter()
    private var nextID = 1
    private var streamText: [Int: UUID] = [:] // content index -> item, for the message being streamed
    private var toolItems: [String: UUID] = [:]

    init(kind: AgentKind, folder: URL, approve: Bool, extraArgs: [String] = []) {
        self.kind = kind
        self.folder = folder
        self.title = folder.lastPathComponent
        start(approve: approve, extraArgs: extraArgs)
    }

    /// A session with no process, fed recorded output (tests).
    init(replaying kind: AgentKind) {
        self.kind = kind
        self.folder = URL(filePath: "/tmp")
        self.title = "replay"
        self.state = .idle
    }

    /// Feeds the agent's stdout as it would arrive (tests).
    func ingest(_ data: Data) { receive(data) }

    var isRunning: Bool { if case .exited = state { false } else { true } }
    var processID: Int32? { process?.processIdentifier }

    // MARK: process

    private func start(approve: Bool, extraArgs: [String]) {
        guard let bin = CLI.binary else {
            state = .exited(127)
            items.append(TranscriptItem(.error(CLI.Failure.notFound.localizedDescription)))
            return
        }
        var flags: [String]
        switch kind {
        case .code, .pi:
            flags = ["--mode", "rpc"]
            if approve && kind == .code { flags.append("--approve") }
        case .claude:
            flags = ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--include-partial-messages", "--verbose"]
        case .opencode:
            flags = []
        }
        flags += extraArgs
        let p = Process()
        p.executableURL = bin
        p.arguments = ["start", kind.rawValue, "--join", "--"] + flags
        p.currentDirectoryURL = folder
        p.environment = CLI.environment
        let inPipe = Pipe(), outPipe = Pipe(), errPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = errPipe
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            Task { @MainActor in self?.receive(d) }
        }
        errPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            Task { @MainActor in self?.log += String(decoding: d, as: UTF8.self) }
        }
        p.terminationHandler = { [weak self] proc in
            let code = proc.terminationStatus
            Task { @MainActor in
                guard let self else { return }
                self.state = .exited(code)
                if code != 0 {
                    let tail = self.log.split(separator: "\n").suffix(3).joined(separator: "\n")
                    self.items.append(TranscriptItem(.error(tail.isEmpty ? "The agent exited with code \(code)." : tail)))
                }
                self.onTurnEnd?(self)
            }
        }
        do {
            try p.run()
            process = p
            stdin = inPipe.fileHandleForWriting
            if kind == .claude { state = .idle } else { request(["type": "get_state"]) }
        } catch {
            state = .exited(126)
            items.append(TranscriptItem(.error(error.localizedDescription)))
        }
    }

    func stop() {
        guard let p = process, p.isRunning else { return }
        try? stdin?.close() // rpc and stream-json modes end when stdin closes
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { if p.isRunning { p.terminate() } }
    }

    private func write(_ obj: [String: Any]) {
        guard let h = stdin, let data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        do {
            try h.write(contentsOf: data + Data([0x0A]))
        } catch {
            items.append(TranscriptItem(.error("Could not write to the agent: \(error.localizedDescription)")))
        }
    }

    private func request(_ obj: [String: Any]) {
        var o = obj
        o["id"] = "app_\(nextID)"
        nextID += 1
        write(o)
    }

    // MARK: user actions

    func send(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty, isRunning else { return }
        items.append(TranscriptItem(.user(t)))
        switch kind {
        case .code, .pi:
            if state == .working { request(["type": "steer", "message": t]) } else { request(["type": "prompt", "message": t]) }
        case .claude:
            write(["type": "user", "message": ["role": "user", "content": [["type": "text", "text": t]]]])
        case .opencode:
            return
        }
        state = .working
    }

    func abort() {
        switch kind {
        case .code, .pi: request(["type": "abort"])
        case .claude: write(["type": "control_request", "request_id": "app_\(nextID)", "request": ["subtype": "interrupt"]]); nextID += 1
        case .opencode: break
        }
    }

    func compact() { if kind != .claude { request(["type": "compact"]) } }

    // MARK: events

    private func receive(_ data: Data) {
        for line in splitter.feed(data) {
            guard let obj = (try? JSONSerialization.jsonObject(with: line)) as? [String: Any] else { continue }
            switch kind {
            case .code, .pi: rpcEvent(obj)
            case .claude: claudeEvent(obj)
            case .opencode: break
            }
        }
    }

    private func update(_ id: UUID?, _ f: (inout TranscriptItem) -> Void) {
        guard let id, let i = items.lastIndex(where: { $0.id == id }) else { return }
        f(&items[i])
    }

    private static func compactJSON(_ v: Any?) -> String {
        guard let v else { return "" }
        if let s = v as? String { return s }
        guard JSONSerialization.isValidJSONObject(v), let d = try? JSONSerialization.data(withJSONObject: v, options: [.sortedKeys]) else { return "\(v)" }
        return String(decoding: d, as: UTF8.self)
    }

    private static func text(ofContent c: Any?) -> String {
        if let s = c as? String { return s }
        guard let arr = c as? [[String: Any]] else { return "" }
        return arr.compactMap { $0["text"] as? String }.joined(separator: "\n")
    }

    /// pi's rpc events (Saetta Code and pi).
    private func rpcEvent(_ e: [String: Any]) {
        let type = e["type"] as? String ?? ""
        switch type {
        case "response":
            let cmd = e["command"] as? String
            if e["success"] as? Bool == false, let err = e["error"] as? String {
                items.append(TranscriptItem(.error(err)))
                if state == .working, cmd == "prompt" { state = .idle }
            }
            if cmd == "get_state", let d = e["data"] as? [String: Any] {
                if let m = d["model"] as? [String: Any] {
                    model = m["name"] as? String ?? m["id"] as? String
                    contextWindow = m["contextWindow"] as? Int
                }
                sessionFile = d["sessionFile"] as? String
                if state == .starting { state = (d["isStreaming"] as? Bool == true) ? .working : .idle }
            }
        case "agent_start":
            state = .working
        case "message_start":
            streamText = [:]
        case "message_update":
            guard let ev = e["assistantMessageEvent"] as? [String: Any], let t = ev["type"] as? String else { return }
            let idx = ev["contentIndex"] as? Int ?? 0
            switch t {
            case "text_start":
                let it = TranscriptItem(.assistant(""))
                streamText[idx] = it.id
                items.append(it)
            case "thinking_start":
                let it = TranscriptItem(.thinking(""))
                streamText[idx] = it.id
                items.append(it)
            case "text_delta", "thinking_delta":
                let delta = ev["delta"] as? String ?? ""
                update(streamText[idx]) { item in
                    switch item.kind {
                    case .assistant(let s): item.kind = .assistant(s + delta)
                    case .thinking(let s): item.kind = .thinking(s + delta)
                    default: break
                    }
                }
            case "toolcall_end":
                if let tc = ev["toolCall"] as? [String: Any], let id = tc["id"] as? String {
                    let it = TranscriptItem(.tool(name: tc["name"] as? String ?? "tool", args: Self.compactJSON(tc["arguments"]),
                                                  output: "", isError: false, running: false), toolID: id)
                    toolItems[id] = it.id
                    items.append(it)
                }
            default: break
            }
        case "message_end":
            if let m = e["message"] as? [String: Any], m["role"] as? String == "assistant" {
                if let u = m["usage"] as? [String: Any], let tot = u["totalTokens"] as? Int, tot > 0 { contextTokens = tot }
                if m["stopReason"] as? String == "error", let err = m["errorMessage"] as? String { items.append(TranscriptItem(.error(err))) }
            }
        case "tool_execution_start":
            if let id = e["toolCallId"] as? String {
                if toolItems[id] == nil {
                    let it = TranscriptItem(.tool(name: e["toolName"] as? String ?? "tool", args: Self.compactJSON(e["args"]), output: "",
                                                  isError: false, running: true), toolID: id)
                    toolItems[id] = it.id
                    items.append(it)
                }
                update(toolItems[id]) { if case .tool(let n, let a, let o, let er, _) = $0.kind { $0.kind = .tool(name: n, args: a, output: o, isError: er, running: true) } }
            }
        case "tool_execution_update", "tool_execution_end":
            guard let id = e["toolCallId"] as? String else { return }
            let res = (e["result"] as? [String: Any]) ?? (e["partialResult"] as? [String: Any])
            let out = Self.text(ofContent: res?["content"])
            let done = type == "tool_execution_end"
            let isErr = e["isError"] as? Bool ?? false
            update(toolItems[id]) { if case .tool(let n, let a, _, _, _) = $0.kind { $0.kind = .tool(name: n, args: a, output: out, isError: isErr, running: !done) } }
        case "compaction_start":
            items.append(TranscriptItem(.notice("Compacting the conversation")))
        case "auto_retry_start":
            items.append(TranscriptItem(.notice("Retrying a failed request")))
        case "agent_settled" where e["aborted"] as? Bool == true:
            items.append(TranscriptItem(.notice("Stopped")))
            state = .idle
            request(["type": "get_state"])
            onTurnEnd?(self)
        case "agent_settled", "agent_end":
            if type == "agent_settled" || state == .working {
                state = .idle
                request(["type": "get_state"])
                if type == "agent_settled" { onTurnEnd?(self) }
            }
        default: break
        }
    }

    /// Claude Code's stream-json events.
    private func claudeEvent(_ e: [String: Any]) {
        let type = e["type"] as? String ?? ""
        switch type {
        case "system":
            if e["subtype"] as? String == "init" {
                model = e["model"] as? String
                if let sid = e["session_id"] as? String { sessionFile = sid }
            }
        case "stream_event":
            guard let ev = e["event"] as? [String: Any], let t = ev["type"] as? String else { return }
            let idx = ev["index"] as? Int ?? 0
            switch t {
            case "message_start":
                streamText = [:]
                state = .working
            case "content_block_start":
                let cb = ev["content_block"] as? [String: Any]
                switch cb?["type"] as? String {
                case "text": let it = TranscriptItem(.assistant("")); streamText[idx] = it.id; items.append(it)
                case "thinking": let it = TranscriptItem(.thinking("")); streamText[idx] = it.id; items.append(it)
                default: break
                }
            case "content_block_delta":
                guard let d = ev["delta"] as? [String: Any] else { return }
                let delta = (d["text"] as? String) ?? (d["thinking"] as? String) ?? ""
                if delta.isEmpty { return }
                update(streamText[idx]) { item in
                    switch item.kind {
                    case .assistant(let s): item.kind = .assistant(s + delta)
                    case .thinking(let s): item.kind = .thinking(s + delta)
                    default: break
                    }
                }
            default: break
            }
        case "assistant":
            // the complete message: tool calls are taken from here (text was streamed)
            guard let m = e["message"] as? [String: Any], let content = m["content"] as? [[String: Any]] else { return }
            if let u = m["usage"] as? [String: Any] {
                let total = (u["input_tokens"] as? Int ?? 0) + (u["cache_read_input_tokens"] as? Int ?? 0) + (u["cache_creation_input_tokens"] as? Int ?? 0)
                if total > 0 { contextTokens = total }
            }
            for c in content where c["type"] as? String == "tool_use" {
                guard let id = c["id"] as? String, toolItems[id] == nil else { continue }
                let it = TranscriptItem(.tool(name: c["name"] as? String ?? "tool", args: Self.compactJSON(c["input"]), output: "", isError: false, running: true), toolID: id)
                toolItems[id] = it.id
                items.append(it)
            }
            // text blocks not streamed (no partial messages)
            if streamText.isEmpty {
                for c in content {
                    if c["type"] as? String == "text", let t = c["text"] as? String, !t.isEmpty { items.append(TranscriptItem(.assistant(t))) }
                }
            }
        case "user":
            guard let m = e["message"] as? [String: Any], let content = m["content"] as? [[String: Any]] else { return }
            for c in content where c["type"] as? String == "tool_result" {
                guard let id = c["tool_use_id"] as? String else { continue }
                let out = Self.text(ofContent: c["content"])
                let isErr = c["is_error"] as? Bool ?? false
                update(toolItems[id]) { if case .tool(let n, let a, _, _, _) = $0.kind { $0.kind = .tool(name: n, args: a, output: out, isError: isErr, running: false) } }
            }
        case "result":
            if (e["terminal_reason"] as? String)?.hasPrefix("aborted") == true {
                items.append(TranscriptItem(.notice("Stopped")))
            } else if e["is_error"] as? Bool == true {
                let msg = (e["result"] as? String) ?? (e["subtype"] as? String) ?? "error"
                items.append(TranscriptItem(.error(msg)))
            }
            state = .idle
            onTurnEnd?(self)
        default: break
        }
    }
}

/// Opens an agent in the user's terminal app: a .command file that cds to the folder and runs
/// `saetta start <agent> --join`. Terminal, iTerm and Ghostty all run .command files.
enum TerminalLauncher {
    static let apps = ["Terminal", "iTerm", "Ghostty"]

    static func open(_ kind: AgentKind, folder: URL, app: String) throws {
        guard let bin = CLI.binary else { throw CLI.Failure.notFound }
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-app", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appending(path: "\(kind.rawValue)-\(UUID().uuidString.prefix(8)).command")
        func q(_ s: String) -> String { "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let script = """
        #!/bin/zsh -l
        cd \(q(folder.path)) || exit 1
        rm -f \(q(file.path))
        exec \(q(bin.path)) start \(kind.rawValue) --join

        """
        try script.write(to: file, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: file.path)
        let cfg = NSWorkspace.OpenConfiguration()
        cfg.activates = true
        let appURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID(app)) ??
            NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.Terminal")!
        NSWorkspace.shared.open([file], withApplicationAt: appURL, configuration: cfg)
    }

    static func bundleID(_ app: String) -> String {
        switch app {
        case "iTerm": "com.googlecode.iterm2"
        case "Ghostty": "com.mitchellh.ghostty"
        default: "com.apple.Terminal"
        }
    }

    static func available() -> [String] {
        apps.filter { NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID($0)) != nil }
    }
}

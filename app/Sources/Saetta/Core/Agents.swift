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
    /// What it is, in one line, for the Agents page.
    var blurb: String {
        switch self {
        case .code: "saetta's own agent: a C port of pi with the model in process when it runs alone"
        case .claude: "Anthropic's agent, pointed at the local model"
        case .pi: "The pi coding agent, over the server's OpenAI API"
        case .opencode: "opencode's terminal interface, over the server's OpenAI API"
        }
    }
    /// The command a person types for it (from the project folder).
    var cliCommand: String { CLI.commandName + " start \(rawValue)" }
    /// Whether the app can drive it natively (an rpc or stream-json mode).
    var native: Bool { self != .opencode }
    /// The command on PATH (Saetta Code is part of the saetta binary).
    var command: String? { self == .code ? nil : rawValue }
    var installed: Bool {
        guard let c = command else { return true }
        // the login PATH is read once per launch: an installer that adds its own folder to the
        // shell's rc file (claude: ~/.local/bin, opencode: ~/.opencode/bin) is found here too
        // CLI.environment adds the same folders to every child's PATH
        return (CLI.environment["PATH"] ?? "").split(separator: ":").map(String.init).contains {
            FileManager.default.isExecutableFile(atPath: URL(filePath: $0).appending(path: c).path)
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
        /// A `!command` the person ran in the session's folder (Saetta Code and pi).
        case shell(command: String, output: String, exitCode: Int?, running: Bool)
        /// The end of a turn: how long it took.
        case turnEnd(seconds: Double)
        case notice(String)
        case error(String)
        /// Claude Code asking before a tool runs (--permission-prompt-tool stdio).
        case approval(Approval)
    }

    struct Approval: Equatable {
        enum Decision: Equatable { case allowed, allowedForSession, denied, cancelled }
        let requestID: String
        let tool: String
        /// The tool's input as JSON, for ToolInfo.
        let args: String
        /// Claude Code's own words for the call, when it gives them.
        let description: String?
        /// A rule Claude Code suggests (such as "Bash(touch made.txt)") can be kept for the session.
        let canRemember: Bool
        /// The session-wide answer is "accept edits" (Claude Code suggested a mode, not a rule).
        var remembersEdits = false
        var decision: Decision?
    }
    let id: UUID
    var kind: Kind
    var toolID: String?
    /// For an edit: the unified diff the agent reported (pi's details.diff), else none.
    var diff: String?
    /// For thinking: how long it lasted, once it ended.
    var seconds: Double?
    /// For a message of yours: the images attached to it.
    var images: [URL] = []
    var started = Date()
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
    /// The name the person gave it (Rename), else one taken from its first task, else the folder.
    var customName: String?
    var autoName: String?
    var title: String { customName ?? autoName ?? folder.lastPathComponent }
    /// Whether the name says more than the folder (the row then shows the folder below it).
    var hasOwnName: Bool { customName != nil || autoName != nil }
    func rename(_ s: String) {
        let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
        customName = t.isEmpty ? nil : t
    }
    /// A short name from a task: its first line, cut at a word near 40 characters.
    nonisolated static func name(fromTask t: String) -> String? {
        let line = t.split(whereSeparator: \.isNewline).first.map(String.init)?.trimmingCharacters(in: .whitespaces) ?? ""
        guard !line.isEmpty else { return nil }
        if line.count <= 40 { return line }
        let cut = line.prefix(40)
        let word = cut.lastIndex(of: " ").map { cut[..<$0] } ?? cut
        return word.trimmingCharacters(in: .punctuationCharacters.union(.whitespaces)) + "…"
    }
    var state: State = .starting {
        didSet {
            if state == .working, oldValue != .working { turnStarted = Date() }
            if oldValue == .working, state != .working, let t = turnStarted {
                endThinking()
                let secs = Date().timeIntervalSince(t)
                if secs >= 1 { items.append(TranscriptItem(.turnEnd(seconds: secs))) }
                turnStarted = nil
            }
        }
    }
    var items: [TranscriptItem] = []
    var contextTokens: Int?
    var contextWindow: Int?
    /// Whether the session's model reads images (pi reports the model's input kinds). The
    /// saetta models are text only: their server turns an image into a note.
    var modelTakesImages = false
    var model: String?
    var sessionFile: String?
    /// Thinking effort (Saetta Code and pi): the current level and the ones the model takes.
    var thinkingLevel: String?
    var thinkingLevels: [String] = []
    /// Models this session can switch to (Saetta Code and pi: the loaded model and the
    /// providers of models.json), from get_available_models.
    struct ModelChoice: Hashable { let provider: String; let id: String; let name: String; let contextWindow: Int? }
    var availableModels: [ModelChoice] = []
    /// The session's numbers for the context details (get_session_stats for Saetta Code and pi;
    /// summed from each message's usage for Claude Code).
    struct Stats: Equatable {
        var userMessages = 0, assistantMessages = 0, toolCalls = 0
        var input = 0.0, output = 0.0, cacheRead = 0.0, cacheWrite = 0.0
        var cost = 0.0
        var contextTokens: Double?
        var percent: Double?
    }
    var stats = Stats()
    var modelID: String?
    var modelProvider: String?
    /// When the running turn began, for the "Working 12s" line.
    var turnStarted: Date?
    /// Bumped when a tool that may change files finishes, so the Changes pane refreshes.
    var fileChanges = 0
    /// Text another pane hands to this session's composer (an issue to fix, a pull request to
    /// review): the composer puts it in the draft for the person to read and send.
    var composerInsert: String?
    var log: String = "" // stderr, for the details sheet
    /// How it was started, to start it again (resume, new conversation).
    var launchArgs: (approve: Bool, extra: [String]) = (false, [])
    var onTurnEnd: ((AgentSession) -> Void)?
    /// Claude Code asked for an approval.
    var onNeedsYou: ((AgentSession) -> Void)?
    /// What the tests read: messages written while there is no process.
    private(set) var written: [[String: Any]] = []
    /// For each open approval: the tool's input (sent back as updatedInput) and the rules
    /// Claude Code suggested, turned to session scope.
    private var approvalInput: [String: [String: Any]] = [:]
    private var approvalRules: [String: [[String: Any]]] = [:]

    /// The state as the sidebar and title show it.
    var statusLabel: String { pendingApproval != nil ? "Needs your approval" : state.label }

    /// The approval the session waits on, if any.
    var pendingApproval: TranscriptItem.Approval? {
        for it in items.reversed() { if case .approval(let a) = it.kind, a.decision == nil { return a } }
        return nil
    }

    private var process: Process?
    private var stdin: FileHandle?
    private var splitter = LineSplitter()
    private var nextID = 1
    private var streamText: [Int: UUID] = [:] // content index -> item, for the message being streamed
    private var toolItems: [String: UUID] = [:]
    private var pending: [String: UUID] = [:] // request id -> item (bash)
    private var thinkingItem: UUID?
    private var checkIdle = false
    private var lastUsageID: String?
    private let resumeRef: String?

    /// resume: a session file (Saetta Code, pi) or session id (Claude Code) to continue.
    init(kind: AgentKind, folder: URL, approve: Bool, extraArgs: [String] = [], resume: String? = nil) {
        self.kind = kind
        self.folder = folder
        self.resumeRef = resume
        start(approve: approve, extraArgs: extraArgs)
    }

    /// A session with no process, fed recorded output (tests).
    init(replaying kind: AgentKind, folder: URL = URL(filePath: "/tmp")) {
        self.kind = kind
        self.folder = folder
        self.state = .idle
        self.resumeRef = nil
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
            // --permission-prompt-tool stdio: Claude Code asks this window (can_use_tool) instead of refusing
            flags = ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--include-partial-messages", "--verbose",
                     "--permission-prompt-tool", "stdio"]
        case .opencode:
            flags = []
        }
        if let r = resumeRef { flags += kind == .claude ? ["--resume", r] : ["--session", r] }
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
                self.cancelApprovals() // nobody is left to answer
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
            if kind == .claude {
                state = .idle
                if let r = resumeRef { sessionFile = r; items.append(TranscriptItem(.notice("Continuing Claude Code session \(r.prefix(8))"))) }
            } else {
                request(["type": "get_state"])
                request(["type": "get_available_thinking_levels"])
                request(["type": "get_available_models"])
                if resumeRef != nil { request(["type": "get_messages"]) }
            }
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

    /// At quit: the app does not live the 3 s stop() waits, so the launcher gets SIGTERM now and
    /// passes it to the agent (`saetta start` ends its agent with it, and when the app is gone).
    func stopNow() {
        guard let p = process, p.isRunning else { return }
        try? stdin?.close()
        p.terminate()
    }

    private func write(_ obj: [String: Any]) {
        if process == nil { written.append(obj) }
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

    func send(_ text: String, images: [Attachment] = []) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty || !images.isEmpty, isRunning else { return }
        var item = TranscriptItem(.user(t))
        item.images = images.map(\.url)
        items.append(item)
        if autoName == nil, !t.hasPrefix("/") { autoName = Self.name(fromTask: t.isEmpty ? "Image" : t) }
        if kind == .claude { stats.userMessages += 1 }
        // every agent gets the files' paths, so it can read, copy or show them with its tools;
        // a model that reads images also gets the images themselves
        let message = Attachment.prompt(t, images)
        switch kind {
        case .code, .pi:
            var o: [String: Any] = ["type": state == .working ? "steer" : "prompt", "message": message]
            if modelTakesImages && !images.isEmpty {
                o["images"] = images.compactMap { a in a.base64.map { ["type": "image", "data": $0, "mimeType": a.mime] } }
            }
            request(o)
        case .claude:
            write(["type": "user", "message": ["role": "user", "content": [["type": "text", "text": message]]]])
        case .opencode:
            return
        }
        state = .working
    }

    func abort() {
        switch kind {
        case .code, .pi: request(["type": "abort"])
        case .claude:
            // stopping denies what is still asked, so nothing waits on this window
            for it in items { if case .approval(let a) = it.kind, a.decision == nil { answer(a.requestID, .cancelled) } }
            write(["type": "control_request", "request_id": "app_\(nextID)", "request": ["subtype": "interrupt"]]); nextID += 1
        case .opencode: break
        }
    }

    func compact() { if kind != .claude { request(["type": "compact"]) } }

    /// Runs a shell command in the session's folder, as `!command` does in the terminal: its
    /// output goes into the conversation (Saetta Code and pi).
    func shell(_ command: String) {
        guard kind == .code || kind == .pi, isRunning else { return }
        let it = TranscriptItem(.shell(command: command, output: "", exitCode: nil, running: true))
        items.append(it)
        let id = "app_\(nextID)"
        pending[id] = it.id
        request(["type": "bash", "command": command])
    }

    /// Switches this session to another of its models (Saetta Code and pi).
    func setModel(_ m: ModelChoice) {
        guard canSteer, isRunning else { return }
        request(["type": "set_model", "provider": m.provider, "modelId": m.id])
    }

    /// Asks for fresh numbers for the context details (Saetta Code and pi).
    func refreshStats() { if canSteer && isRunning { request(["type": "get_session_stats"]) } }

    func setThinking(_ level: String) {
        guard kind == .code || kind == .pi else { return }
        request(["type": "set_thinking_level", "level": level])
        thinkingLevel = level
    }

    var canSteer: Bool { kind == .code || kind == .pi }
    /// Requests still waiting for their response (tests).
    var pendingRequestIDs: [String] { Array(pending.keys) }

    /// The shell command that continues this conversation in a terminal.
    var terminalCommand: String {
        var c = "cd " + Self.shellQuote(folder.path) + "\n" + kind.cliCommand
        let args = terminalArgs
        if !args.isEmpty { c += " -- " + args.map(Self.shellQuote).joined(separator: " ") }
        return c
    }

    /// The agent's arguments that continue this conversation in a terminal.
    /// The resume flag, then what the session was started with (trust, default arguments, mode).
    var terminalArgs: [String] { resumeArgs + (kind == .code && launchArgs.approve ? ["--approve"] : []) + launchArgs.extra }

    var resumeArgs: [String] {
        guard let r = sessionFile else { return [] }
        return kind == .claude ? ["--resume", r] : ["--session", r]
    }

    nonisolated static func shellQuote(_ s: String) -> String {
        if s.allSatisfy({ $0.isLetter || $0.isNumber || "/._-~+".contains($0) }) {
            let home = FileManager.default.homeDirectoryForCurrentUser.path
            return s.hasPrefix(home + "/") ? "~" + s.dropFirst(home.count) : s
        }
        return "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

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

    private func beginThinking(_ id: UUID) { endThinking(); thinkingItem = id }
    private func endThinking() {
        guard let id = thinkingItem else { return }
        update(id) { $0.seconds = Date().timeIntervalSince($0.started) }
        thinkingItem = nil
    }

    private static let editTools: Set<String> = ["edit", "write", "multiedit", "notebookedit", "bash", "apply_patch"]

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
            if cmd == "bash", let rid = e["id"] as? String, let item = pending.removeValue(forKey: rid) {
                let d = e["data"] as? [String: Any]
                update(item) {
                    if case .shell(let c, _, _, _) = $0.kind {
                        $0.kind = .shell(command: c, output: (d?["output"] as? String) ?? (e["error"] as? String ?? ""),
                                         exitCode: d?["exitCode"] as? Int ?? (e["success"] as? Bool == false ? -1 : nil), running: false)
                    }
                }
                fileChanges += 1
            }
            if cmd == "get_available_models", let d = e["data"] as? [String: Any], let ms = d["models"] as? [[String: Any]] {
                availableModels = ms.compactMap { m in
                    guard let id = m["id"] as? String, let p = m["provider"] as? String else { return nil }
                    return ModelChoice(provider: p, id: id, name: m["name"] as? String ?? id, contextWindow: m["contextWindow"] as? Int)
                }
            }
            if cmd == "set_model", e["success"] as? Bool == true, let m = e["data"] as? [String: Any] {
                model = m["name"] as? String ?? m["id"] as? String
                modelID = m["id"] as? String
                modelProvider = m["provider"] as? String
                contextWindow = m["contextWindow"] as? Int
                modelTakesImages = (m["input"] as? [String])?.contains("image") ?? false
                items.append(TranscriptItem(.notice("Model: \(model ?? "?")")))
                request(["type": "get_available_thinking_levels"])
            }
            if cmd == "get_session_stats", let d = e["data"] as? [String: Any] {
                var st = Stats()
                st.userMessages = d["userMessages"] as? Int ?? 0
                st.assistantMessages = d["assistantMessages"] as? Int ?? 0
                st.toolCalls = d["toolCalls"] as? Int ?? 0
                let t = d["tokens"] as? [String: Any]
                st.input = (t?["input"] as? NSNumber)?.doubleValue ?? 0
                st.output = (t?["output"] as? NSNumber)?.doubleValue ?? 0
                st.cacheRead = (t?["cacheRead"] as? NSNumber)?.doubleValue ?? 0
                st.cacheWrite = (t?["cacheWrite"] as? NSNumber)?.doubleValue ?? 0
                st.cost = (d["cost"] as? NSNumber)?.doubleValue ?? 0
                if let u = d["contextUsage"] as? [String: Any] {
                    st.contextTokens = (u["tokens"] as? NSNumber)?.doubleValue
                    st.percent = (u["percent"] as? NSNumber)?.doubleValue
                    if let w = u["contextWindow"] as? Int { contextWindow = w }
                }
                stats = st
            }
            if cmd == "get_available_thinking_levels", let d = e["data"] as? [String: Any] {
                thinkingLevels = d["levels"] as? [String] ?? []
                if let l = d["currentLevel"] as? String { thinkingLevel = l }
            }
            if cmd == "get_messages", let d = e["data"] as? [String: Any], let msgs = d["messages"] as? [[String: Any]] {
                items.insert(contentsOf: Self.history(msgs), at: 0)
            }
            if cmd == "steer" || cmd == "prompt", (e["data"] as? [String: Any])?["disposition"] as? String == "queued" {
                // sent as the run ended: it waits for the next one, so check whether one runs
                checkIdle = true
                request(["type": "get_state"])
            }
            if cmd == "get_state", let d = e["data"] as? [String: Any] {
                if checkIdle, state == .working, d["isStreaming"] as? Bool == false {
                    state = .idle
                    items.append(TranscriptItem(.notice("Your message arrived as the turn ended: send it again to start a new turn")))
                }
                checkIdle = false
                if let l = d["thinkingLevel"] as? String { thinkingLevel = l }
                if let m = d["model"] as? [String: Any] {
                    model = m["name"] as? String ?? m["id"] as? String
                    modelID = m["id"] as? String
                    modelProvider = m["provider"] as? String
                    contextWindow = m["contextWindow"] as? Int
                    modelTakesImages = (m["input"] as? [String])?.contains("image") ?? false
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
                endThinking()
                let it = TranscriptItem(.assistant(""))
                streamText[idx] = it.id
                items.append(it)
            case "thinking_start":
                let it = TranscriptItem(.thinking(""))
                streamText[idx] = it.id
                items.append(it)
                beginThinking(it.id)
            case "thinking_end":
                endThinking()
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
                endThinking()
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
            let det = res?["details"] as? [String: Any]
            let diff = (det?["patch"] as? String) ?? (det?["diff"] as? String)
            update(toolItems[id]) {
                if case .tool(let n, let a, _, _, _) = $0.kind {
                    $0.kind = .tool(name: n, args: a, output: out, isError: isErr, running: !done)
                    if done, let diff, !diff.isEmpty { $0.diff = diff }
                    if done, Self.editTools.contains(n.lowercased()) { fileChanges += 1 }
                }
            }
        case "compaction_start":
            items.append(TranscriptItem(.notice("Compacting the conversation")))
        case "auto_retry_start":
            items.append(TranscriptItem(.notice("Retrying a failed request")))
        case "agent_settled" where e["aborted"] as? Bool == true:
            items.append(TranscriptItem(.notice("Stopped")))
            state = .idle
            request(["type": "get_state"])
            onTurnEnd?(self)
        case "agent_settled":
            // the run is over (agent_end comes before a retry or a compaction that continues it)
            state = .idle
            request(["type": "get_state"])
            request(["type": "get_session_stats"])
            onTurnEnd?(self)
        default: break
        }
    }

    /// A resumed session's messages (rpc get_messages: pi's message shapes) as transcript items.
    static func history(_ msgs: [[String: Any]]) -> [TranscriptItem] {
        var out: [TranscriptItem] = []
        var tools: [String: Int] = [:]
        for m in msgs {
            switch m["role"] as? String {
            case "user":
                let t = text(ofContent: m["content"])
                if !t.isEmpty { out.append(TranscriptItem(.user(t))) }
            case "assistant":
                for c in m["content"] as? [[String: Any]] ?? [] {
                    switch c["type"] as? String {
                    case "text": if let t = c["text"] as? String, !t.isEmpty { out.append(TranscriptItem(.assistant(t))) }
                    case "thinking":
                        if let t = c["thinking"] as? String, !t.isEmpty {
                            var it = TranscriptItem(.thinking(t))
                            it.seconds = -1 // ended, length unknown
                            out.append(it)
                        }
                    case "toolCall":
                        let id = c["id"] as? String ?? UUID().uuidString
                        tools[id] = out.count
                        out.append(TranscriptItem(.tool(name: c["name"] as? String ?? "tool", args: compactJSON(c["arguments"]), output: "", isError: false, running: false), toolID: id))
                    default: break
                    }
                }
            case "toolResult":
                if let id = m["toolCallId"] as? String, let i = tools[id], case .tool(let n, let a, _, _, _) = out[i].kind {
                    out[i].kind = .tool(name: n, args: a, output: text(ofContent: m["content"]), isError: m["isError"] as? Bool ?? false, running: false)
                    let det = m["details"] as? [String: Any]
                    if let d = (det?["patch"] as? String) ?? (det?["diff"] as? String) { out[i].diff = d }
                }
            case "bashExecution":
                out.append(TranscriptItem(.shell(command: m["command"] as? String ?? "", output: m["output"] as? String ?? "", exitCode: m["exitCode"] as? Int, running: false)))
            default: break
            }
        }
        if !out.isEmpty { out.append(TranscriptItem(.notice("Earlier in this session"))) }
        return out
    }

    /// Answers an approval: allow once, allow for the rest of the session (Claude Code's suggested
    /// rules at session scope), or deny.
    func answer(_ requestID: String, _ d: TranscriptItem.Approval.Decision) {
        guard isRunning || process == nil, let i = items.lastIndex(where: { if case .approval(let a) = $0.kind { a.requestID == requestID && a.decision == nil } else { false } }),
              case .approval(var a) = items[i].kind else { return }
        var r: [String: Any]
        switch d {
        case .allowed, .allowedForSession:
            r = ["behavior": "allow", "updatedInput": approvalInput[requestID] ?? [:]]
            if d == .allowedForSession, let rules = approvalRules[requestID], !rules.isEmpty { r["updatedPermissions"] = rules }
        case .denied, .cancelled:
            r = ["behavior": "deny", "message": "The user denied this in Saetta."]
        }
        write(["type": "control_response", "response": ["subtype": "success", "request_id": requestID, "response": r]])
        a.decision = d
        items[i].kind = .approval(a)
        approvalInput[requestID] = nil
        approvalRules[requestID] = nil
    }

    /// Marks open approvals as no longer asked (the turn ended or Claude Code withdrew them).
    private func cancelApprovals(_ only: String? = nil) {
        for i in items.indices {
            if case .approval(var a) = items[i].kind, a.decision == nil, only == nil || a.requestID == only {
                a.decision = .cancelled
                items[i].kind = .approval(a)
                approvalInput[a.requestID] = nil
                approvalRules[a.requestID] = nil
            }
        }
    }

    private func claudeControl(_ e: [String: Any]) {
        guard let id = e["request_id"] as? String else { return }
        let r = e["request"] as? [String: Any] ?? [:]
        guard r["subtype"] as? String == "can_use_tool", let tool = r["tool_name"] as? String else {
            // a request this window does not handle: say so, so Claude Code does not wait on it
            write(["type": "control_response", "response": ["subtype": "error", "request_id": id, "error": "Not supported by Saetta.app"]])
            return
        }
        let input = r["input"] as? [String: Any] ?? [:]
        let args = (try? JSONSerialization.data(withJSONObject: input)).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        // the suggested allow rules at session scope; failing those, its "accept edits" mode
        let suggestions = r["permission_suggestions"] as? [[String: Any]] ?? []
        var rules: [[String: Any]] = suggestions
            .filter { $0["type"] as? String == "addRules" && $0["behavior"] as? String == "allow" }
            .map { var s = $0; s["destination"] = "session"; return s }
        var edits = false
        if rules.isEmpty, let m = suggestions.first(where: { $0["type"] as? String == "setMode" && $0["mode"] as? String == "acceptEdits" }) {
            var s = m; s["destination"] = "session"; rules = [s]; edits = true
        }
        approvalInput[id] = input
        approvalRules[id] = rules
        let a = TranscriptItem.Approval(requestID: id, tool: tool, args: args, description: r["description"] as? String,
                                        canRemember: !rules.isEmpty, remembersEdits: edits, decision: nil)
        items.append(TranscriptItem(.approval(a), toolID: r["tool_use_id"] as? String))
        onNeedsYou?(self)
    }

    /// Claude Code's stream-json events.
    private func claudeEvent(_ e: [String: Any]) {
        let type = e["type"] as? String ?? ""
        switch type {
        case "control_request":
            claudeControl(e)
        case "control_cancel_request":
            if let id = e["request_id"] as? String { cancelApprovals(id) }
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
                case "text": endThinking(); let it = TranscriptItem(.assistant("")); streamText[idx] = it.id; items.append(it)
                case "thinking": let it = TranscriptItem(.thinking("")); streamText[idx] = it.id; items.append(it); beginThinking(it.id)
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
                let inp = u["input_tokens"] as? Int ?? 0, cr = u["cache_read_input_tokens"] as? Int ?? 0, cw = u["cache_creation_input_tokens"] as? Int ?? 0
                let total = inp + cr + cw
                if total > 0 { contextTokens = total }
                if m["id"] as? String != lastUsageID {
                    lastUsageID = m["id"] as? String
                    stats.input += Double(inp); stats.cacheRead += Double(cr); stats.cacheWrite += Double(cw)
                    stats.output += Double(u["output_tokens"] as? Int ?? 0)
                    stats.assistantMessages += 1
                }
                stats.toolCalls = items.filter { if case .tool = $0.kind { true } else { false } }.count
            }
            endThinking()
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
                update(toolItems[id]) {
                    if case .tool(let n, let a, _, _, _) = $0.kind {
                        $0.kind = .tool(name: n, args: a, output: out, isError: isErr, running: false)
                        if Self.editTools.contains(n.lowercased()) { fileChanges += 1 }
                    }
                }
            }
        case "result":
            if (e["terminal_reason"] as? String)?.hasPrefix("aborted") == true {
                items.append(TranscriptItem(.notice("Stopped")))
            } else if e["is_error"] as? Bool == true {
                let msg = (e["result"] as? String) ?? (e["subtype"] as? String) ?? "error"
                items.append(TranscriptItem(.error(msg)))
            }
            // open cards stay: a background agent's request can outlive the main turn's result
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

    static func open(_ kind: AgentKind, folder: URL, app: String, args: [String] = []) throws {
        guard let bin = CLI.binary else { throw CLI.Failure.notFound }
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-app", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appending(path: "\(kind.rawValue)-\(UUID().uuidString.prefix(8)).command")
        func q(_ s: String) -> String { "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let script = """
        #!/bin/zsh -l
        cd \(q(folder.path)) || exit 1
        rm -f \(q(file.path))
        exec \(CLI.commandName == "saetta" ? "saetta" : q(bin.path)) start \(kind.rawValue)\(args.isEmpty ? "" : " -- " + args.map(q).joined(separator: " "))

        """
        try script.write(to: file, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: file.path)
        let cfg = NSWorkspace.OpenConfiguration()
        cfg.activates = true
        let appURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID(app)) ??
            NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.Terminal")!
        NSWorkspace.shared.open([file], withApplicationAt: appURL, configuration: cfg)
    }

    /// Runs a shell command in a new terminal window (an installer, for one).
    static func run(_ command: String, in folder: URL?, app: String) throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "saetta-app", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appending(path: "run-\(UUID().uuidString.prefix(8)).command")
        func q(_ s: String) -> String { "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let script = "#!/bin/zsh -l\n" + (folder.map { "cd \(q($0.path)) || exit 1\n" } ?? "") + "rm -f \(q(file.path))\n" + command + "\n"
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

/// Another process's working folder (an agent started from a terminal) and parent, through
/// proc_pidinfo.
enum ProcessInfoReader {
    static func parent(_ pid: Int32) -> Int32? {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size else { return nil }
        return Int32(info.pbi_ppid)
    }

    /// Whether pid is ancestor or pid itself.
    static func descends(_ pid: Int32, from ancestor: Int32) -> Bool {
        var p = pid
        for _ in 0..<8 {
            if p == ancestor { return true }
            guard let q = parent(p), q > 1 else { return false }
            p = q
        }
        return false
    }

    static func cwd(_ pid: Int32) -> String? {
        var info = proc_vnodepathinfo()
        let size = Int32(MemoryLayout<proc_vnodepathinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDVNODEPATHINFO, 0, &info, size) == size else { return nil }
        return withUnsafePointer(to: &info.pvi_cdir.vip_path) {
            $0.withMemoryRebound(to: CChar.self, capacity: Int(MAXPATHLEN)) { String(cString: $0) }
        }
    }
}

/// An image attached to a message: a copy in ~/.saetta/attachments, so the path the agent is
/// given stays valid (a screenshot's own file is often moved or deleted).
struct Attachment: Identifiable, Equatable {
    let id = UUID()
    let url: URL
    var mime: String {
        switch url.pathExtension.lowercased() {
        case "jpg", "jpeg": "image/jpeg"
        case "gif": "image/gif"
        case "webp": "image/webp"
        default: "image/png"
        }
    }
    var base64: String? { (try? Data(contentsOf: url))?.base64EncodedString() }

    nonisolated static var folder: URL { CLI.home.appending(path: ".saetta/attachments") }
    static let maxBytes = 20 << 20

    /// A copy of an image file (png, jpeg, gif, webp kept as they are; others made png).
    static func copy(_ src: URL) throws -> Attachment {
        let size = (try? src.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        if size > maxBytes { throw Failure.tooBig(src.lastPathComponent) }
        let ext = src.pathExtension.lowercased()
        if ["png", "jpg", "jpeg", "gif", "webp"].contains(ext) {
            let dst = try newURL(base: src.deletingPathExtension().lastPathComponent, ext: ext)
            try FileManager.default.copyItem(at: src, to: dst)
            return Attachment(url: dst)
        }
        guard let img = NSImage(contentsOf: src) else { throw Failure.notImage(src.lastPathComponent) }
        return try save(img, base: src.deletingPathExtension().lastPathComponent)
    }

    /// An image from the clipboard or a drag, written as png.
    static func save(_ img: NSImage, base: String = "pasted") throws -> Attachment {
        guard let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
              let png = rep.representation(using: .png, properties: [:]) else { throw Failure.notImage(base) }
        if png.count > maxBytes { throw Failure.tooBig(base) }
        let dst = try newURL(base: base, ext: "png")
        try png.write(to: dst)
        return Attachment(url: dst)
    }

    private static func newURL(base: String, ext: String) throws -> URL {
        let day = folder.appending(path: Date().formatted(.iso8601.year().month().day()))
        try FileManager.default.createDirectory(at: day, withIntermediateDirectories: true)
        let safe = base.replacingOccurrences(of: "/", with: "-").prefix(60)
        return day.appending(path: "\(safe)-\(UUID().uuidString.prefix(6)).\(ext)")
    }

    /// The message an agent receives: the text, then the attached files by path.
    static func prompt(_ text: String, _ images: [Attachment]) -> String {
        guard !images.isEmpty else { return text }
        let list = images.map { "- \($0.url.path)" }.joined(separator: "\n")
        let head = images.count == 1 ? "Attached image:" : "Attached images:"
        return (text.isEmpty ? "" : text + "\n\n") + head + "\n" + list
    }

    enum Failure: LocalizedError {
        case tooBig(String), notImage(String)
        var errorDescription: String? {
            switch self {
            case .tooBig(let n): "\(n) is over 20 MB"
            case .notImage(let n): "\(n) is not an image"
            }
        }
    }
}

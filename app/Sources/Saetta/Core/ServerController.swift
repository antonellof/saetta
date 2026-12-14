// The one saetta server on this Mac, as the app sees and runs it.
// - Sees: `saetta status --json` every 2 s and ~/.saetta/run/metrics.json twice a second (the
//   rate the server writes it, src/stats.h), plus the Mac's own sample. A server started from a
//   terminal is adopted: the app shows it and can stop it, and starts none beside it.
// - Runs: `saetta serve <pack> --port N` in manual mode (never stopped by agents that come and go),
//   logging to ~/Library/Logs/saetta/serve-app.log. Supervision as oMLX does it: health from
//   /health, stop with SIGTERM and a wait (serve saves its conversations on the way out), restart
//   after a crash with backoff 5, 10, 20 s, at most 3 times.
import Foundation
import Observation

@MainActor @Observable
final class ServerController {
    enum Phase: Equatable {
        case stopped, starting, loading, running, stopping, failed(String)
        var label: String {
            switch self {
            case .stopped: "Stopped"
            case .starting: "Starting"
            case .loading: "Loading the model"
            case .running: "Running"
            case .stopping: "Stopping"
            case .failed(let s): s
            }
        }
    }

    var status: StatusJSON?
    var metrics: Metrics?
    var system = SystemSampler.sample()
    var phase: Phase = .stopped
    var healthy = false
    var lastError: String?
    /// The pack the app started the server with (nil for an adopted server).
    var startedPack: String?
    /// Recent values for the charts, oldest first: two minutes at two a second.
    var decodeHistory: [Double] = []
    var gpuHistory: [Double] = []
    var memHistory: [Double] = []

    /// The default context of a pack (ModelsStore's list), set by AppModel.
    var defaultContext: ((String) -> Int?)?

    private var process: Process?
    private var stopRequested = false
    private var restarts = 0
    private var pollTask: Task<Void, Never>?
    private var statusTask: Task<Void, Never>?

    var port: Int { status?.server?.port ?? UserDefaults.standard.integer(forKey: "port").nonZero ?? 8080 }
    var isUp: Bool { status?.server != nil }
    var engineState: String {
        if status?.server == nil { return status?.inproc != nil ? "in-process" : "stopped" }
        return metrics?.state ?? (healthy ? "idle" : "loading")
    }
    var logURL: URL { CLI.home.appending(path: "Library/Logs/saetta/serve-app.log") }

    init() {
        startPolling()
    }

    // MARK: polling

    private func startPolling() {
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.pollFast()
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
        statusTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.pollStatus()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    private func pollFast() async {
        let url = CLI.runDir.appending(path: "metrics.json")
        let m: Metrics? = await Task.detached {
            guard let d = try? Data(contentsOf: url) else { return nil }
            return try? JSONDecoder().decode(Metrics.self, from: d)
        }.value
        // a snapshot from a server that is gone is ignored (the file outlives it)
        if let m, let s = status?.server, m.pid == s.pid { metrics = m } else if status?.inproc != nil, let m { metrics = m } else { metrics = nil }
        system = await Task.detached { SystemSampler.sample() }.value
        push(&decodeHistory, metrics?.state == "generating" ? (metrics?.tok_s ?? 0) : 0)
        push(&gpuHistory, system.gpuUtil ?? 0)
        push(&memHistory, Double(system.ramUsed) / Double(max(system.ramTotal, 1)))
    }

    private func push(_ a: inout [Double], _ v: Double) {
        a.append(v)
        if a.count > 240 { a.removeFirst(a.count - 240) }
    }

    func pollStatus() async {
        do {
            status = try await CLI.json(StatusJSON.self, ["status", "--json"])
        } catch {
            lastError = error.localizedDescription
        }
        if let s = status?.server {
            healthy = await Self.health(port: s.port)
            if phase != .stopping { phase = healthy ? .running : .loading }
        } else if phase == .running || phase == .loading {
            phase = .stopped
        } else if case .failed = phase, process == nil, status?.inproc == nil, restarts == 0 {
            phase = .stopped
        }
    }

    static func health(port: Int) async -> Bool {
        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/health")!)
        req.timeoutInterval = 1.5
        guard let (data, resp) = try? await URLSession.shared.data(for: req), (resp as? HTTPURLResponse)?.statusCode == 200 else { return false }
        return String(decoding: data, as: UTF8.self).contains("ok")
    }

    // MARK: control

    /// Starts `saetta serve` on pack (a download name or folder).
    func start(pack: String) {
        guard !isUp, process == nil else { return }
        guard let bin = CLI.binary else { phase = .failed(CLI.Failure.notFound.localizedDescription); return }
        if status?.inproc != nil {
            phase = .failed("Saetta Code is running the model in its own process. Close it first.")
            return
        }
        let d = UserDefaults.standard
        var args = ["serve", pack, "--port", String(d.integer(forKey: "port").nonZero ?? 8080)]
        if d.bool(forKey: "dspark") { args.append("--dspark") }
        var env = CLI.environment
        // the context saetta start would ask for with this pack (1M for the 1M models), unless
        // Settings names one; the server lowers it to this Mac's memory
        if let ctx = d.integer(forKey: "ctx").nonZero ?? defaultContext?(pack) { env["SAETTA_CTX"] = String(ctx) }
        if let c = d.integer(forKey: "conversations").nonZero { env["SAETTA_CONVERSATIONS"] = String(c) }
        switch d.string(forKey: "batch") ?? "default" {
        case "on": env["SAETTA_BATCH"] = "1"
        case "off": env["SAETTA_BATCH"] = "0"
        default: break
        }
        let fm = FileManager.default
        try? fm.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !fm.fileExists(atPath: logURL.path) { fm.createFile(atPath: logURL.path, contents: nil) }
        guard let log = try? FileHandle(forWritingTo: logURL) else { phase = .failed("Cannot write \(logURL.path)"); return }
        log.seekToEndOfFile()
        log.write(Data("\n--- \(Date()) saetta \(args.joined(separator: " "))\n".utf8))
        let p = Process()
        p.executableURL = bin
        p.arguments = args
        p.environment = env
        p.standardOutput = log
        p.standardError = log
        p.standardInput = FileHandle.nullDevice
        p.terminationHandler = { [weak self] proc in
            let code = proc.terminationStatus
            Task { @MainActor in self?.exited(code: code, pack: pack) }
        }
        do {
            try p.run()
        } catch {
            phase = .failed(error.localizedDescription)
            return
        }
        process = p
        startedPack = pack
        stopRequested = false
        phase = .starting
        Task { await pollStatus() }
    }

    private func exited(code: Int32, pack: String) {
        process = nil
        if stopRequested || code == 0 {
            phase = .stopped
            restarts = 0
        } else if restarts < 3 {
            let delay = [5, 10, 20][restarts]
            restarts += 1
            phase = .failed("The server exited (code \(code)); restarting in \(delay) s (\(restarts) of 3)")
            Task {
                try? await Task.sleep(for: .seconds(delay))
                if self.process == nil, !self.stopRequested, !self.isUp { self.start(pack: pack) }
            }
        } else {
            phase = .failed("The server exited (code \(code)) three times. See the log.")
        }
        Task { await pollStatus() }
    }

    /// Stops the running server, whoever started it (`saetta stop`: SIGTERM, then up to 30 s).
    func stop() async {
        stopRequested = true
        restarts = 0
        phase = .stopping
        do {
            let r = try await CLI.run(["stop"])
            if r.code != 0 { lastError = String(decoding: r.out, as: UTF8.self) }
        } catch {
            lastError = error.localizedDescription
        }
        if let p = process, p.isRunning { p.terminate() }
        await pollStatus()
        phase = isUp ? .failed("The server did not stop") : .stopped
    }

    /// Stops a process this app did not start (a Saetta Code holding the model in its own
    /// process, or an agent started in a terminal): SIGTERM, then up to 10 s for it to exit.
    /// Saetta Code restores its terminal and exits on SIGTERM; sessions sharing its model load
    /// it again on their next request. Returns whether it exited.
    @discardableResult
    func terminate(pid: Int32) async -> Bool {
        guard pid > 1, pid != getpid() else { return false }
        if kill(pid, SIGTERM) != 0 && errno == ESRCH { await pollStatus(); return true }
        for _ in 0..<50 {
            try? await Task.sleep(for: .milliseconds(200))
            if kill(pid, 0) != 0 && errno == ESRCH { break }
        }
        let gone = kill(pid, 0) != 0 && errno == ESRCH
        if !gone { lastError = "Process \(pid) did not exit after SIGTERM." }
        await pollStatus()
        return gone
    }

    /// Stops the in-process engine, then starts the server on pack.
    func stopInprocAndStart(pack: String) async {
        guard let i = status?.inproc else { start(pack: pack); return }
        phase = .stopping
        guard await terminate(pid: i.pid), status?.inproc == nil else {
            phase = .failed("Saetta Code (pid \(i.pid)) did not stop.")
            return
        }
        phase = .stopped
        start(pack: pack)
    }

    /// Stops the server and starts it on pack (agents connected to it lose their connection).
    func switchTo(pack: String) async {
        if isUp { await stop() }
        start(pack: pack)
    }
}

extension Int {
    var nonZero: Int? { self == 0 ? nil : self }
}

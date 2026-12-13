// The saetta binary the app drives: the copy bundled in Saetta.app (Contents/Helpers/saetta),
// else one on the user's PATH. Every fact the app shows comes from it or from the files it
// writes in ~/.saetta/run; the app never writes those files itself.
import Foundation

enum CLI {
    /// The bundled binary, else ~/.local/bin/saetta (the install script's), else the PATH's.
    /// Never Contents/MacOS: the volume is case-insensitive, so "saetta" there is the app itself
    /// (Saetta), which would then start itself without end. Every candidate is also checked
    /// against the app's own executable by file identity.
    static let binary: URL? = {
        let fm = FileManager.default
        func ok(_ u: URL) -> Bool { fm.isExecutableFile(atPath: u.path) && !isSelf(u) }
        let helpers = Bundle.main.bundleURL.appending(path: "Contents/Helpers/saetta")
        if ok(helpers) { return helpers }
        if let env = ProcessInfo.processInfo.environment["SAETTA_BIN"], ok(URL(filePath: env)) {
            return URL(filePath: env)
        }
        let local = fm.homeDirectoryForCurrentUser.appending(path: ".local/bin/saetta")
        if ok(local) { return local }
        for dir in loginPath.split(separator: ":") {
            let u = URL(filePath: String(dir)).appending(path: "saetta")
            if ok(u) { return u }
        }
        return nil
    }()

    /// Whether u is this app's own executable (same file, whatever the case of its name).
    static func isSelf(_ u: URL) -> Bool {
        guard let me = Bundle.main.executableURL else { return false }
        let a = try? u.resolvingSymlinksInPath().resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier
        let b = try? me.resolvingSymlinksInPath().resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier
        guard let a, let b else { return false }
        return a.isEqual(b)
    }

    /// The PATH of the user's login shell. An app started from Finder gets a minimal PATH, so
    /// agents (claude, pi, opencode) and the tools they run would not be found without it.
    static let loginPath: String = {
        let shell = ProcessInfo.processInfo.environment["SHELL"] ?? "/bin/zsh"
        let p = Process()
        p.executableURL = URL(filePath: shell)
        p.arguments = ["-l", "-c", "printf %s \"$PATH\""]
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        p.standardInput = FileHandle.nullDevice
        do { try p.run() } catch { return "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin" }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        let s = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return s.isEmpty ? "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin" : s
    }()

    /// The environment for every child: the app's, with the login shell's PATH and the bundled
    /// binary's folder first, so `saetta` in an agent's shell is this one.
    static var environment: [String: String] {
        var env = ProcessInfo.processInfo.environment
        var path = loginPath
        // folders agent installers use, often added to PATH only in ~/.zshrc, which a login
        // shell does not read: without them an agent the app shows as installed is not found
        let have = Set(path.split(separator: ":").map(String.init))
        for d in agentDirs where !have.contains(d) && FileManager.default.fileExists(atPath: d) { path += ":" + d }
        if let dir = binary?.deletingLastPathComponent().path { path = dir + ":" + path }
        env["PATH"] = path
        return env
    }

    /// Where the agents' installers put them (claude, pi: ~/.local/bin; opencode: ~/.opencode/bin).
    static var agentDirs: [String] {
        let home = home.path
        return ["\(home)/.local/bin", "\(home)/.opencode/bin", "\(home)/.bun/bin", "\(home)/.npm-global/bin", "/opt/homebrew/bin", "/usr/local/bin"]
    }

    /// How a person types the binary in their terminal: `saetta` when their login PATH has one,
    /// else the app's own by its full path. Open in Terminal runs the same text, so the command the
    /// app shows is the one it runs.
    static let commandName: String = {
        let onPath = loginPath.split(separator: ":").map { URL(filePath: String($0)).appending(path: "saetta") }
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
        if onPath != nil { return "saetta" }
        if let b = binary { return AgentSession.shellQuote(b.path) }
        return "saetta"
    }()

    static var home: URL { FileManager.default.homeDirectoryForCurrentUser }
    static var runDir: URL { home.appending(path: ".saetta/run") }

    enum Failure: LocalizedError {
        case notFound
        case failed(String)
        var errorDescription: String? {
            switch self {
            case .notFound: "The saetta binary was not found. Reinstall Saetta.app, or install saetta with its install script."
            case .failed(let s): s
            }
        }
    }

    /// Runs saetta with args and returns its stdout and exit code (stderr is returned on failure).
    static func run(_ args: [String]) async throws -> (out: Data, code: Int32, err: String) {
        guard let bin = binary else { throw Failure.notFound }
        return try await withCheckedThrowingContinuation { cont in
            DispatchQueue.global(qos: .utility).async {
                let p = Process()
                p.executableURL = bin
                p.arguments = args
                p.environment = environment
                let out = Pipe(), err = Pipe()
                p.standardOutput = out
                p.standardError = err
                p.standardInput = FileHandle.nullDevice
                do { try p.run() } catch { cont.resume(throwing: error); return }
                // read both pipes to the end before waiting, so a full pipe never blocks the child
                var errData = Data()
                let g = DispatchGroup()
                g.enter()
                DispatchQueue.global().async {
                    errData = err.fileHandleForReading.readDataToEndOfFile()
                    g.leave()
                }
                let o = out.fileHandleForReading.readDataToEndOfFile()
                g.wait()
                p.waitUntilExit()
                cont.resume(returning: (o, p.terminationStatus, String(decoding: errData, as: UTF8.self)))
            }
        }
    }

    /// Runs saetta and decodes its stdout as T (the --json commands print one line of JSON).
    static func json<T: Decodable>(_ type: T.Type, _ args: [String]) async throws -> T {
        let r = try await run(args)
        do {
            return try JSONDecoder().decode(T.self, from: r.out)
        } catch {
            let msg = r.err.trimmingCharacters(in: .whitespacesAndNewlines)
            throw Failure.failed(msg.isEmpty ? "saetta \(args.joined(separator: " ")): \(error.localizedDescription)" : msg)
        }
    }
}

/// Splits a byte stream into lines (JSON lines from download --json and code --mode rpc).
struct LineSplitter {
    private var buffer = Data()
    mutating func feed(_ data: Data) -> [Data] {
        buffer.append(data)
        var lines: [Data] = []
        while let nl = buffer.firstIndex(of: 0x0A) {
            let line = buffer[buffer.startIndex..<nl]
            if !line.isEmpty { lines.append(Data(line)) }
            buffer.removeSubrange(buffer.startIndex...nl)
        }
        return lines
    }
}

/// A LineSplitter for a pipe's readabilityHandler, which the system calls on one queue at a time.
final class PipeLines: @unchecked Sendable {
    private var splitter = LineSplitter()
    func feed(_ data: Data) -> [Data] { splitter.feed(data) }
}

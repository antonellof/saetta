// Models: the list `saetta download --list` gives (this Mac, every model, whether it fits and is
// downloaded), one download at a time through `saetta download <name> --json` (resumable: a
// cancelled download keeps its .part files and the next one continues them), packs moved to the
// Trash, and the conversation state saved on disk per pack (`saetta state --json`, `state clear`).
import AppKit
import Foundation
import Observation

@MainActor @Observable
final class ModelsStore {
    struct Progress: Equatable {
        var pack: String
        var done: UInt64 = 0
        var need: UInt64 = 0
        var rate: Double = 0
        var filesDone = 0
        var files = 0
        var eta: Double = 0
        var phase = "Listing files"
        var fraction: Double? { need > 0 ? min(1, Double(done) / Double(need)) : nil }
    }

    var list: ModelList?
    var state: StateJSON?
    var progress: Progress?
    var lastError: String?
    var loading = false
    private var download: Process?

    init() {
        Task { await refresh() }
    }

    func refresh() async {
        loading = true
        defer { loading = false }
        do {
            list = try await CLI.json(ModelList.self, ["download", "--list"])
            state = try await CLI.json(StateJSON.self, ["state", "--json"])
        } catch {
            lastError = error.localizedDescription
        }
    }

    var downloaded: [ModelList.Model] { list?.models.filter(\.downloaded) ?? [] }
    var recommended: ModelList.Model? { list?.models.first { $0.recommended } }

    /// The pack to start the server with when none is chosen: the one picked in setup, else
    /// the last one used, else the recommended one, else the first downloaded one that fits.
    var defaultPack: ModelList.Model? {
        let runnable = downloaded.filter(\.fits)
        return runnable.first(where: { $0.packArg == Self.setupChoice }) ?? runnable.first(where: \.last) ?? runnable.first(where: \.recommended) ?? runnable.first
    }

    /// The pack chosen in setup, while no pack has been loaded since (saetta writes
    /// ~/.saetta/last-pack each time one loads).
    static var setupChoice: String? {
        let d = UserDefaults.standard
        guard let p = d.string(forKey: Prefs.preferredPack), !p.isEmpty else { return nil }
        let chosen = d.double(forKey: Prefs.preferredPackDate)
        let last = CLI.home.appending(path: ".saetta/last-pack").path
        if let m = (try? FileManager.default.attributesOfItem(atPath: last))?[.modificationDate] as? Date, m.timeIntervalSince1970 > chosen { return nil }
        return p
    }

    func stateBytes(for m: ModelList.Model) -> UInt64 {
        state?.packs.filter { $0.name == m.download }.reduce(0) { $0 + $1.bytes } ?? 0
    }

    // MARK: download

    /// makeDefault: the setup's Download, which makes the pack the default once it is complete.
    func startDownload(_ m: ModelList.Model, makeDefault: Bool = false) {
        guard download == nil, let name = m.download, let bin = CLI.binary else { return }
        let p = Process()
        p.executableURL = bin
        p.arguments = ["download", name, "--json"]
        p.environment = CLI.environment
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        p.standardInput = FileHandle.nullDevice
        let splitter = PipeLines()
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            let events = splitter.feed(d).compactMap { try? JSONDecoder().decode(DownloadEvent.self, from: $0) }
            Task { @MainActor in events.forEach { self?.apply($0) } }
        }
        p.terminationHandler = { [weak self] proc in
            let code = proc.terminationStatus, reason = proc.terminationReason
            Task { @MainActor in
                guard let self else { return }
                self.download = nil
                if code != 0 && reason == .exit && self.lastError == nil { self.lastError = "The download of \(name) failed (exit \(code)). Start it again to resume." }
                if code == 0 && makeDefault { Prefs.prefer(pack: m.packArg) }
                self.progress = nil
                await self.refresh()
            }
        }
        do {
            try p.run()
            download = p
            lastError = nil
            progress = Progress(pack: name)
        } catch {
            lastError = error.localizedDescription
        }
    }

    private func apply(_ e: DownloadEvent) {
        guard progress != nil else { return }
        switch e.event {
        case "start": progress?.phase = "Listing files"
        case "progress":
            progress?.phase = "Downloading"
            progress?.done = e.done ?? 0
            progress?.need = e.need ?? 0
            progress?.rate = e.rate ?? 0
            progress?.filesDone = e.files_done ?? 0
            progress?.files = e.files ?? 0
            progress?.eta = e.eta_s ?? 0
        case "present": progress?.phase = "Already downloaded"
        case "import": progress?.phase = "Converting the GGUF into a pack"
        case "error": lastError = "Download of \(e.pack): \(e.error ?? "failed")"
        default: break
        }
    }

    /// Stops the download; the files fetched so far stay and the next download resumes them.
    func cancelDownload() {
        download?.interrupt()
    }

    var isDownloading: Bool { download != nil }

    // MARK: disk

    /// Moves a pack's folder to the Trash (recoverable from Finder).
    func moveToTrash(_ m: ModelList.Model) async {
        guard let dir = m.dir else { return }
        do {
            try FileManager.default.trashItem(at: URL(filePath: dir), resultingItemURL: nil)
        } catch {
            lastError = error.localizedDescription
        }
        await refresh()
    }

    func clearState(_ m: ModelList.Model?) async {
        var args = ["state", "clear"]
        if let m { args.append(m.packArg) }
        do {
            let r = try await CLI.run(args)
            if r.code != 0 { lastError = String(decoding: r.out, as: UTF8.self) }
        } catch {
            lastError = error.localizedDescription
        }
        await refresh()
    }

    func reveal(_ m: ModelList.Model) {
        guard let dir = m.dir else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(filePath: dir)])
    }
}

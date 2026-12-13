// The JSON the saetta binary prints (status --json, download --list, state --json, download
// --json events) and the server's ~/.saetta/run/metrics.json. Every field is optional where
// the C side may leave it out, so an older or newer binary still decodes.
import Foundation

struct StatusJSON: Decodable, Equatable {
    struct Server: Decodable, Equatable { var pid: Int32; var port: Int; var autostop: Bool }
    struct Session: Decodable, Equatable, Hashable { var pid: Int32; var agent: String }
    struct Inproc: Decodable, Equatable { var pid: Int32; var state: String; var ctx: Int; var model: String?; var dir: String? }
    var server: Server?
    var kept: Bool
    var sessions: [Session]
    var inproc: Inproc?
}

struct ModelList: Decodable {
    struct Model: Decodable, Identifiable, Hashable {
        var name: String
        var title: String?
        var dir: String?
        var download: String?
        var ctx: Int?
        var ram_gb: Int
        var disk_gb: Int
        var downloaded: Bool
        var fits: Bool
        var room: Bool
        var recommended: Bool
        var last: Bool
        var id: String { dir ?? name }
        /// What `saetta serve` and `saetta start --pack` take: the download name, else the folder.
        var packArg: String { download ?? dir ?? name }
    }
    var chip: String
    var ram_bytes: UInt64
    var models_dir: String
    var free_disk_bytes: UInt64
    var recommended: String?
    var last_pack: String?
    var last_agent: String?
    var models: [Model]
}

struct StateJSON: Decodable {
    struct Pack: Decodable, Identifiable { var ident: String; var name: String?; var states: Int; var bytes: UInt64; var newest: Int64; var id: String { ident } }
    var root: String
    var max_bytes: UInt64
    var max_age_s: Int64
    var packs: [Pack]
}

struct DownloadEvent: Decodable {
    var event: String
    var pack: String
    var dir: String?
    var done: UInt64?
    var need: UInt64?
    var rate: Double?
    var files_done: Int?
    var files: Int?
    var eta_s: Double?
    var bytes: UInt64?
    var error: String?
}

struct Metrics: Decodable, Equatable {
    struct Request: Decodable, Equatable, Identifiable {
        var end: Int64
        var api: String
        var prompt: Int
        var reused: Int
        var output: Int
        var passes: Int
        var prefill_ms: Int
        var decode_ms: Int
        var finish: String
        var id: String { "\(end)-\(prompt)-\(output)-\(prefill_ms)" }
        /// Tokens read per second while reading the prompt (the part not reused).
        var prefillRate: Double { prefill_ms > 0 ? Double(prompt - reused) / (Double(prefill_ms) / 1000) : 0 }
        var decodeRate: Double { decode_ms > 0 ? Double(output) / (Double(decode_ms) / 1000) : 0 }
    }
    struct Conversation: Decodable, Equatable { var tokens: Int; var cap: Int; var last: Int64; var active: Bool }
    var pid: Int32
    var port: Int
    var model: String
    var pack: String
    var ctx: Int
    var started: Int64
    var now: Int64
    var gpu_allocated: UInt64?
    var gpu_working_set: UInt64?
    var state: String
    var api: String?
    var prompt_total: Int
    var prompt_done: Int
    var reused: Int
    var gen: Int
    var passes: Int?
    var max_tokens: Int?
    var elapsed_s: Double
    var tok_s: Double
    var requests: Int
    var prompt_tokens: Int
    var reused_tokens: Int
    var output_tokens: Int
    var convs: Int
    var recent: [Request]
    var conversations: [Conversation]
}

enum Fmt {
    static func bytes(_ b: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(b), countStyle: .file)
    }
    /// Memory (RAM, GPU) in the units macOS shows it in: 128 GB, not 137.44 GB.
    static func memory(_ b: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(b), countStyle: .memory)
    }
    static func gb(_ n: Int) -> String { "\(n) GB" }
    /// Token counts: 950, 4.4K, 30K, 1.0M. One decimal below 10K and on millions, never the
    /// locale's thousands grouping ("4.436 of 1.0M" reads as four and a bit), and the
    /// locale's decimal mark, as the memory sizes beside them use.
    static func tokens(_ n: Int) -> String {
        if n >= 1_000_000 { return one(Double(n) / 1e6) + "M" }
        if n >= 10_000 { return "\(n / 1000)K" }
        if n >= 1000 { return one(Double(n) / 1e3) + "K" }
        return String(n)
    }
    static func rate(_ r: Double) -> String { r >= 100 ? String(Int(r.rounded())) : one(r) }
    private static func one(_ x: Double) -> String { x.formatted(.number.precision(.fractionLength(1)).grouping(.never)) }
    static func duration(_ s: Double) -> String {
        if s < 1 { return String(format: "%.0f ms", s * 1000) }
        if s < 60 { return String(format: "%.1f s", s) }
        if s < 3600 { return String(format: "%dm %02ds", Int(s) / 60, Int(s) % 60) }
        if s < 86400 { return String(format: "%dh %02dm", Int(s) / 3600, Int(s) % 3600 / 60) }
        return String(format: "%dd %dh", Int(s) / 86400, Int(s) % 86400 / 3600)
    }
}

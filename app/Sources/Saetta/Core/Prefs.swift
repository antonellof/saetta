import Foundation

/// The app's settings: their UserDefaults keys and defaults in one place. The Settings window
/// (Views/SettingsView.swift) edits them; the code that acts on them reads them here.
enum Prefs {
    // General
    static let confirmQuit = "confirmQuit"             // ask before quitting while an agent works
    static let dockBadge = "dockBadge"                 // count of sessions that finished unseen
    // Agents
    static let trustByDefault = "trustByDefault"       // Saetta Code: --approve preset on
    static func argsKey(_ kind: AgentKind) -> String { "args." + kind.rawValue }
    // Chat
    static let chatTextSize = "chatTextSize"
    static let interfaceFont = "interfaceFont"         // default, monospaced, rounded, serif
    static let textFont = "textFont"                   // a font family; "" is the system's
    static let codeFont = "codeFont"                   // a monospaced family; "" is SF Mono           // small, default, large
    static let chatWidth = "chatWidth"                 // narrow, default, full
    static let toolRuns = "toolRuns"                   // auto, folded, open
    static let thinkingOpen = "thinkingOpen"
    static let followOutput = "followOutput"
    // Notifications
    static let notifyTurn = "notifyTurn"
    static let notifyApproval = "notifyApproval"
    static let notifyExit = "notifyExit"
    static let notifyOnlyAway = "notifyOnlyAway"
    static let notifySound = "notifySound"             // "Default", "None" or a system sound name
    // Updates
    static let autoCheckUpdates = "autoCheckUpdates"
    // Setup
    static let onboarded = "onboarded"                 // the first-run setup was finished or skipped
    static let preferredPack = "preferredPack"         // the model chosen in setup (packArg); empty: automatic
    static let preferredPackDate = "preferredPackDate" // when it was chosen: a pack loaded later wins

    /// Records the model chosen in setup. It is the default only until another pack is loaded
    /// (Switch Model, `saetta start --pack`): saetta's last-pack file then names a newer choice.
    static func prefer(pack: String) {
        UserDefaults.standard.set(pack, forKey: preferredPack)
        UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: preferredPackDate)
    }

    static let defaults: [String: Any] = [
        confirmQuit: true, dockBadge: true, trustByDefault: false,
        chatTextSize: "default", chatWidth: "default", toolRuns: "auto", thinkingOpen: false, followOutput: true,
        notifyTurn: true, notifyApproval: true, notifyExit: true, notifyOnlyAway: true, notifySound: "Default",
        autoCheckUpdates: true,
    ]

    static func register() { UserDefaults.standard.register(defaults: defaults) }

    static func bool(_ k: String) -> Bool { UserDefaults.standard.bool(forKey: k) }
    static func string(_ k: String) -> String { UserDefaults.standard.string(forKey: k) ?? (defaults[k] as? String ?? "") }

    /// The user's default arguments for an agent, appended to every launch of it, in the window
    /// and in the terminal command.
    static func args(for kind: AgentKind) -> [String] { split(UserDefaults.standard.string(forKey: argsKey(kind)) ?? "") }

    /// Splits a command line into words as a POSIX shell would, without expansions: blanks
    /// separate, single quotes keep everything, double quotes keep blanks and let a backslash
    /// escape only `"`, `\`, `$` and a backtick, an unquoted backslash escapes the next character.
    /// A trailing backslash is kept; an unclosed quote runs to the end of the line.
    static func split(_ s: String) -> [String] {
        var out: [String] = [], cur = "", inWord = false
        var quote: Character?
        var escape = false, pendingSlash = false
        for c in s {
            if escape { cur.append(c); escape = false; inWord = true; continue }
            if let q = quote {
                if pendingSlash {
                    pendingSlash = false
                    if !"\"\\$`".contains(c) { cur.append("\\") }
                    cur.append(c)
                } else if c == q { quote = nil } else if c == "\\" && q == "\"" { pendingSlash = true } else { cur.append(c) }
                continue
            }
            switch c {
            case "'", "\"": quote = c; inWord = true
            case "\\": escape = true
            case " ", "\t", "\n":
                if inWord { out.append(cur); cur = ""; inWord = false }
            default: cur.append(c); inWord = true
            }
        }
        if escape || pendingSlash { cur.append("\\"); inWord = true }
        if inWord { out.append(cur) }
        return out
    }

    /// The system alert sounds, for the notification sound picker.
    static var systemSounds: [String] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: "/System/Library/Sounds")) ?? []
        return names.filter { $0.hasSuffix(".aiff") }.map { String($0.dropLast(5)) }.sorted()
    }
}

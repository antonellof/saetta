import AppKit
import SwiftTerm

/// A shell in a project's folder, shown as a tab beside its agent sessions (SwiftTerm, MIT). The
/// view lives here, not in SwiftUI, so the shell and its scrollback survive switching tabs,
/// panes and projects; it ends when its tab closes, the shell exits, or the app quits.
@MainActor @Observable
final class TerminalTab: Identifiable, LocalProcessTerminalViewDelegate {
    let id = UUID()
    let number: Int
    var title: String
    var directory: URL
    var exitCode: Int32?
    var exited = false
    @ObservationIgnored let view: LocalProcessTerminalView
    /// Called when the shell exits (the panel closes the tab).
    @ObservationIgnored var onExit: ((TerminalTab) -> Void)?

    init(folder: URL, number: Int, font: NSFont) {
        self.number = number
        directory = folder
        let shell = TerminalTab.shell
        title = (shell as NSString).lastPathComponent
        view = LocalProcessTerminalView(frame: CGRect(x: 0, y: 0, width: 800, height: 240))
        view.font = font
        view.nativeBackgroundColor = .textBackgroundColor
        view.nativeForegroundColor = .textColor
        view.caretColor = .controlAccentColor
        view.optionAsMetaKey = true
        view.processDelegate = self
        var env = CLI.environment
        env["TERM"] = "xterm-256color"
        env["COLORTERM"] = "truecolor"
        env["TERM_PROGRAM"] = "Saetta"
        if env["LANG"] == nil { env["LANG"] = "en_US.UTF-8" }
        // a login shell, as Terminal opens one: "-zsh" as argv[0]
        view.startProcess(executable: shell, args: [], environment: env.map { "\($0.key)=\($0.value)" },
                          execName: "-" + (shell as NSString).lastPathComponent, currentDirectory: folder.path)
    }

    /// The user's login shell, as Terminal uses it.
    static var shell: String {
        if let pw = getpwuid(getuid()), let s = pw.pointee.pw_shell, let path = String(validatingCString: s),
           FileManager.default.isExecutableFile(atPath: path) { return path }
        return "/bin/zsh"
    }

    var label: String { title.isEmpty ? "Terminal \(number)" : title }

    func terminate() {
        guard !exited else { return }
        view.process?.terminate()
    }

    // MARK: LocalProcessTerminalViewDelegate

    func sizeChanged(source: LocalProcessTerminalView, newCols: Int, newRows: Int) {}

    func setTerminalTitle(source: LocalProcessTerminalView, title: String) {
        self.title = title
    }

    func hostCurrentDirectoryUpdate(source: TerminalView, directory: String?) {
        guard let d = directory, let u = URL(string: d), u.isFileURL else { return }
        self.directory = u
    }

    func processTerminated(source: TerminalView, exitCode: Int32?) {
        exited = true
        self.exitCode = exitCode
        onExit?(self)
    }

    func processFailedToStart(source: TerminalView, error: LocalProcessError) {
        exited = true
        title = "Could not start \((TerminalTab.shell as NSString).lastPathComponent)"
    }
}

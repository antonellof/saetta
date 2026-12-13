import AppKit

/// A tab in a project's pane: an agent session or a terminal.
enum TabRef: Hashable {
    case agent(UUID)
    case terminal(UUID)

    var id: UUID {
        switch self {
        case .agent(let i), .terminal(let i): i
        }
    }
    var selection: Selection {
        switch self {
        case .agent(let i): .session(i)
        case .terminal(let i): .terminal(i)
        }
    }
}

/// One column of a project's window: a strip of tabs and the one that shows.
@MainActor @Observable
final class Pane: Identifiable {
    let id = UUID()
    var tabs: [TabRef] = []
    var selected: TabRef?

    var current: TabRef? { selected.flatMap { s in tabs.contains(s) ? s : nil } ?? tabs.last }
}

/// A project folder: its agent sessions and terminals as tabs, in panes side by side (Split
/// Right puts a tab in a new pane beside its own). The Files, Changes and GitHub panel and the
/// editor belong to the project.
@MainActor @Observable
final class Project: Identifiable {
    let folder: URL
    var panes: [Pane]
    var focusedPane: UUID
    var terminals: [UUID: TerminalTab] = [:]
    @ObservationIgnored private var terminalsOpened = 0

    nonisolated var id: String { folder.standardizedFileURL.path }
    var name: String { folder.lastPathComponent }

    init(folder: URL) {
        self.folder = folder
        let first = Pane()
        panes = [first]
        focusedPane = first.id
    }

    var focused: Pane { panes.first { $0.id == focusedPane } ?? panes[0] }
    var allTabs: [TabRef] { panes.flatMap(\.tabs) }

    func pane(of t: TabRef) -> Pane? { panes.first { $0.tabs.contains(t) } }

    func contains(_ t: TabRef) -> Bool { pane(of: t) != nil }

    /// Adds the tab to the focused pane (or `pane`) and shows it.
    func add(_ t: TabRef, to pane: Pane? = nil) {
        if contains(t) { show(t); return }
        let p = pane ?? focused
        if let s = p.selected, let i = p.tabs.firstIndex(of: s) { p.tabs.insert(t, at: i + 1) } else { p.tabs.append(t) }
        p.selected = t
        focusedPane = p.id
    }

    /// Puts `new` where `old` is (a restarted session keeps its place).
    func replace(_ old: TabRef, with new: TabRef) -> Bool {
        guard let p = pane(of: old), let i = p.tabs.firstIndex(of: old) else { return false }
        p.tabs[i] = new
        if p.selected == old { p.selected = new }
        return true
    }

    /// Shows the tab in its pane and focuses that pane.
    func show(_ t: TabRef) {
        guard let p = pane(of: t) else { return }
        p.selected = t
        focusedPane = p.id
    }

    /// Takes the tab out; an empty pane closes unless it is the last.
    func remove(_ t: TabRef) {
        guard let p = pane(of: t), let i = p.tabs.firstIndex(of: t) else { return }
        p.tabs.remove(at: i)
        if p.selected == t { p.selected = p.tabs.isEmpty ? nil : p.tabs[min(i, p.tabs.count - 1)] }
        if p.tabs.isEmpty && panes.count > 1 { closePane(p) }
        if case .terminal(let id) = t { terminals.removeValue(forKey: id)?.terminate() }
    }

    /// Moves the tab into a new pane to the right of its own (with one tab only, the pane is
    /// split with an empty pane the + button fills).
    @discardableResult
    func splitRight(_ t: TabRef?) -> Pane {
        let from = t.flatMap(pane(of:)) ?? focused
        let new = Pane()
        let at = (panes.firstIndex { $0.id == from.id } ?? panes.count - 1) + 1
        panes.insert(new, at: at)
        if let t, from.tabs.count > 1, let i = from.tabs.firstIndex(of: t) {
            from.tabs.remove(at: i)
            if from.selected == t { from.selected = from.tabs[min(i, from.tabs.count - 1)] }
            new.tabs = [t]
            new.selected = t
        }
        focusedPane = new.id
        return new
    }

    /// Moves a tab to another pane.
    func move(_ t: TabRef, to p: Pane) {
        guard let from = pane(of: t), from.id != p.id else { return }
        from.tabs.removeAll { $0 == t }
        if from.selected == t { from.selected = from.tabs.last }
        p.tabs.append(t)
        p.selected = t
        focusedPane = p.id
        if from.tabs.isEmpty && panes.count > 1 { closePane(from) }
    }

    /// Closes a pane; its tabs move to the pane on its left (or right).
    func closePane(_ p: Pane) {
        guard panes.count > 1, let i = panes.firstIndex(where: { $0.id == p.id }) else { return }
        panes.remove(at: i)
        let into = panes[max(0, i - 1)]
        into.tabs += p.tabs
        if into.selected == nil { into.selected = p.selected ?? into.tabs.last }
        focusedPane = into.id
    }

    /// Opens a shell in the project's folder as a tab.
    @discardableResult
    func newTerminal(font: NSFont, in pane: Pane? = nil) -> TerminalTab {
        terminalsOpened += 1
        let t = TerminalTab(folder: folder, number: terminalsOpened, font: font)
        t.onExit = { [weak self] tab in self?.remove(.terminal(tab.id)) }
        terminals[t.id] = t
        add(.terminal(t.id), to: pane)
        return t
    }

    func closeAllTerminals() {
        for t in terminals.values { t.terminate() }
        for id in Array(terminals.keys) { remove(.terminal(id)) }
    }

    func setTerminalFont(_ f: NSFont) {
        for t in terminals.values where t.view.font != f { t.view.font = f }
    }
}

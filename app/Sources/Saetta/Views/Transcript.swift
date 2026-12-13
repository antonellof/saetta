// The parts of a session's transcript, drawn the way a coding agent's terminal shows them, with
// the room a window gives: the answer as formatted text with code blocks, each run of tool calls
// as one activity line ("Read 2 files, ran a command") that opens to show every call, an edit's
// diff, a command's output in a terminal box.
import AppKit
import SwiftUI

// MARK: rows

/// The transcript as drawn: consecutive tool calls are folded into one activity row.
enum TranscriptRow: Identifiable {
    case item(TranscriptItem)
    case tools([TranscriptItem])
    var id: UUID {
        switch self {
        case .item(let i): i.id
        case .tools(let t): t[0].id
        }
    }

    static func build(_ items: [TranscriptItem]) -> [TranscriptRow] {
        var rows: [TranscriptRow] = []
        var run: [TranscriptItem] = []
        func flush() { if !run.isEmpty { rows.append(.tools(run)); run = [] } }
        for it in items {
            switch it.kind {
            case .tool: run.append(it)
            case .thinking(let t) where t.isEmpty: continue
            case .assistant(let t) where t.isEmpty: continue
            default: flush(); rows.append(.item(it))
            }
        }
        flush()
        return rows
    }
}

// MARK: tools

/// A tool call's kind, from its name in Saetta Code, pi or Claude Code.
struct ToolInfo {
    let name: String
    let args: [String: Any]

    init(name: String, args: String) {
        self.name = name
        self.args = (args.data(using: .utf8).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]) ?? [:]
    }

    enum Kind { case read, edit, write, shell, search, list, web, task, todo, other }
    var kind: Kind {
        switch name.lowercased() {
        case "read", "notebookread": .read
        case "edit", "multiedit", "notebookedit", "apply_patch": .edit
        case "write": .write
        case "bash", "shell": .shell
        case "grep", "find", "glob", "search": .search
        case "ls", "list": .list
        case "webfetch", "websearch", "fetch": .web
        case "task", "agent", "subagent": .task
        case "todowrite", "todo": .todo
        default: .other
        }
    }

    var symbol: String {
        switch kind {
        case .read: "doc.text"
        case .edit: "pencil"
        case .write: "doc.badge.plus"
        case .shell: "terminal"
        case .search: "magnifyingglass"
        case .list: "folder"
        case .web: "globe"
        case .task: "person.2"
        case .todo: "checklist"
        case .other: "wrench.and.screwdriver"
        }
    }

    var path: String? { (args["path"] ?? args["file_path"] ?? args["notebook_path"]) as? String }
    var command: String? { args["command"] as? String }

    /// What the call is about, in a few words: a file name, the command, the pattern.
    var subject: String {
        if let p = path { return (p as NSString).lastPathComponent }
        if let c = command { return c.split(separator: "\n").first.map(String.init) ?? c }
        for k in ["pattern", "query", "url", "description", "prompt"] { if let v = args[k] as? String { return v } }
        return ""
    }

    /// "Read", "Edited", "Ran" for the row; "Reading" while it runs.
    func verb(running: Bool) -> String {
        switch kind {
        case .read: running ? "Reading" : "Read"
        case .edit: running ? "Editing" : "Edited"
        case .write: running ? "Writing" : "Wrote"
        case .shell: running ? "Running" : "Ran"
        case .search: running ? "Searching" : "Searched"
        case .list: running ? "Listing" : "Listed"
        case .web: running ? "Fetching" : "Fetched"
        case .task: running ? "Delegating" : "Delegated"
        case .todo: "Updated the plan"
        case .other: name
        }
    }

    /// The lines of old and new as a diff: unchanged lines as context, so an edit that adds a
    /// docstring shows one added line, not the whole block removed and written again.
    static func lineDiff(_ old: String, _ new: String) -> String {
        let o = old.split(separator: "\n", omittingEmptySubsequences: false)
        let n = new.split(separator: "\n", omittingEmptySubsequences: false)
        var removed = Set<Int>(), inserted = Set<Int>()
        for c in n.difference(from: o) {
            switch c {
            case .remove(let off, _, _): removed.insert(off)
            case .insert(let off, _, _): inserted.insert(off)
            }
        }
        var out: [String] = []
        var i = 0, j = 0
        while i < o.count || j < n.count {
            if i < o.count && removed.contains(i) { out.append("-" + o[i]); i += 1 }
            else if j < n.count && inserted.contains(j) { out.append("+" + n[j]); j += 1 }
            else if i < o.count && j < n.count { out.append(" " + o[i]); i += 1; j += 1 }
            else if i < o.count { out.append("-" + o[i]); i += 1 }
            else { out.append("+" + n[j]); j += 1 }
        }
        return out.joined(separator: "\n")
    }

    /// The diff of an edit from its arguments, when the agent did not report one.
    var argumentDiff: String? {
        switch kind {
        case .edit:
            var pairs: [(String, String)] = []
            if let o = (args["oldText"] ?? args["old_string"]) as? String, let n = (args["newText"] ?? args["new_string"]) as? String { pairs.append((o, n)) }
            for e in args["edits"] as? [[String: Any]] ?? [] {
                if let o = (e["oldText"] ?? e["old_string"]) as? String, let n = (e["newText"] ?? e["new_string"]) as? String { pairs.append((o, n)) }
            }
            guard !pairs.isEmpty else { return nil }
            return pairs.map { Self.lineDiff($0.0, $0.1) }.joined(separator: "\n@@\n")
        case .write:
            guard let c = args["content"] as? String else { return nil }
            return c.split(separator: "\n", omittingEmptySubsequences: false).prefix(400).map { "+" + $0 }.joined(separator: "\n")
        default: return nil
        }
    }
}

/// One line for a run of tool calls ("Read 2 files, edited main.c, ran 3 commands"), open by
/// default while one runs, then folded.
struct ActivityGroup: View {
    let tools: [TranscriptItem]
    @State private var open: Bool?
    @AppStorage(Prefs.toolRuns) private var toolRuns = "auto"

    private var running: Bool { tools.contains { if case .tool(_, _, _, _, true) = $0.kind { true } else { false } } }
    private var failed: Int { tools.filter { if case .tool(_, _, _, true, false) = $0.kind { true } else { false } }.count }

    var body: some View {
        let isOpen = open ?? (toolRuns == "open" || toolRuns == "auto" && (running || tools.count == 1 && hasDiff))
        VStack(alignment: .leading, spacing: 2) {
            if tools.count > 1 {
                Button {
                    withAnimation(.snappy(duration: 0.2)) { open = !isOpen }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "chevron.right")
                            .chatFont(10, .semibold)
                            .rotationEffect(.degrees(isOpen ? 90 : 0))
                            .foregroundStyle(.tertiary)
                        Text(summary).foregroundStyle(.secondary)
                        if failed > 0 {
                            Text("\(failed) failed").foregroundStyle(.red)
                        }
                        if running { ProgressView().controlSize(.mini) }
                    }
                    .chatFont(12)
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                if isOpen {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(tools) { ToolRow(item: $0, startOpen: toolRuns == "open") }
                    }
                    .padding(.leading, 14)
                    .overlay(alignment: .leading) {
                        Rectangle().fill(.quaternary).frame(width: 1).padding(.leading, 4)
                    }
                }
            } else {
                ToolRow(item: tools[0], startOpen: toolRuns == "open" || toolRuns == "auto" && hasDiff)
            }
        }
    }

    private var hasDiff: Bool {
        tools.contains { $0.diff != nil || { if case .tool(let n, let a, _, _, _) = $0.kind { ToolInfo(name: n, args: a).argumentDiff != nil } else { false } }($0) }
    }

    private var summary: String {
        var counts: [(ToolInfo.Kind, Int, String)] = []
        for t in tools {
            guard case .tool(let n, let a, _, _, _) = t.kind else { continue }
            let info = ToolInfo(name: n, args: a)
            if let i = counts.firstIndex(where: { $0.0 == info.kind }) { counts[i].1 += 1 } else { counts.append((info.kind, 1, info.subject)) }
        }
        let parts = counts.map { k, n, subject -> String in
            func many(_ one: String, _ several: String) -> String { n == 1 ? one : "\(n) \(several)" }
            switch k {
            case .read: return "read " + many(subject.isEmpty ? "a file" : subject, "files")
            case .edit: return "edited " + many(subject.isEmpty ? "a file" : subject, "files")
            case .write: return "wrote " + many(subject.isEmpty ? "a file" : subject, "files")
            case .shell: return "ran " + many("a command", "commands")
            case .search: return "searched " + many("once", "times")
            case .list: return "listed " + many("a folder", "folders")
            case .web: return "fetched " + many("a page", "pages")
            case .task: return "delegated " + many("a task", "tasks")
            case .todo: return "updated the plan"
            case .other: return "used " + many("a tool", "tools")
            }
        }
        let s = parts.joined(separator: ", ")
        return s.prefix(1).uppercased() + s.dropFirst()
    }
}

/// One tool call: icon, verb and subject; opens to show what it did.
struct ToolRow: View {
    let item: TranscriptItem
    var startOpen = false
    @State private var open: Bool?

    var body: some View {
        if case .tool(let name, let args, let output, let isError, let running) = item.kind {
            let info = ToolInfo(name: name, args: args)
            let isOpen = open ?? startOpen
            VStack(alignment: .leading, spacing: 6) {
                Button {
                    withAnimation(.snappy(duration: 0.2)) { open = !isOpen }
                } label: {
                    HStack(spacing: 7) {
                        Group {
                            if running { ProgressView().controlSize(.mini) } else {
                                Image(systemName: isError ? "exclamationmark.triangle.fill" : info.symbol)
                                    .foregroundStyle(isError ? AnyShapeStyle(.red) : AnyShapeStyle(.secondary))
                            }
                        }
                        .frame(width: 16)
                        Text(info.verb(running: running)).foregroundStyle(.secondary)
                        if info.kind == .shell {
                            Text(info.subject).chatFont(12, design: .monospaced).lineLimit(1).truncationMode(.tail)
                        } else {
                            Text(info.subject).lineLimit(1).truncationMode(.middle)
                        }
                        if let d = item.diff ?? info.argumentDiff, info.kind == .edit || info.kind == .write {
                            DiffStat(diff: d)
                        }
                        Spacer(minLength: 0)
                    }
                    .chatFont(12)
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .help(info.path ?? info.command ?? name)
                if isOpen { detail(info, output: output, isError: isError) }
            }
            .padding(.vertical, 2)
        }
    }

    @ViewBuilder private func detail(_ info: ToolInfo, output: String, isError: Bool) -> some View {
        switch info.kind {
        case .edit, .write:
            if let d = item.diff ?? info.argumentDiff { DiffView(diff: d) }
            if isError { TerminalBox(text: output, isError: true) }
        case .shell:
            TerminalBox(command: info.command, text: output, isError: isError)
        default:
            if !output.isEmpty { TerminalBox(text: String(output.prefix(8000)), isError: isError) }
            else if !info.args.isEmpty { TerminalBox(text: Self.pretty(info.args), isError: false) }
        }
    }

    static func pretty(_ o: [String: Any]) -> String {
        guard let d = try? JSONSerialization.data(withJSONObject: o, options: [.prettyPrinted, .sortedKeys]) else { return "" }
        return String(decoding: d, as: UTF8.self)
    }
}

/// "+12 −3" and a five-block bar, as Git hosts show a file's change.
struct DiffStat: View {
    let added: Int
    let removed: Int
    var bar = false

    init(diff: String, bar: Bool = false) {
        let d = UnifiedDiff(diff)
        added = d.added
        removed = d.removed
        self.bar = bar
    }
    init(added: Int, removed: Int, bar: Bool = true) {
        self.added = added
        self.removed = removed
        self.bar = bar
    }

    var body: some View {
        HStack(spacing: 5) {
            if added > 0 { Text(verbatim: "+\(added)").foregroundStyle(Color.gitAdded) }
            if removed > 0 { Text(verbatim: "−\(removed)").foregroundStyle(Color.gitRemoved) }
            if bar {
                let total = max(added + removed, 1)
                let g = added + removed == 0 ? 0 : Int((Double(added) / Double(total) * 5).rounded())
                let r = added + removed == 0 ? 0 : min(5 - g, Int((Double(removed) / Double(total) * 5).rounded(.up)))
                HStack(spacing: 1.5) {
                    ForEach(0..<5, id: \.self) { i in
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(i < g ? Color.gitAdded : i < g + r ? Color.gitRemoved : Color.secondary.opacity(0.25))
                            .frame(width: 7, height: 7)
                    }
                }
            }
        }
        .chatFont(10, .medium).monospacedDigit()
        .fixedSize()
    }
}

extension Color {
    static let gitAdded = Color(red: 0.25, green: 0.73, blue: 0.31)
    static let gitRemoved = Color(red: 0.93, green: 0.33, blue: 0.31)
    static let gitModified = Color(red: 0.86, green: 0.62, blue: 0.16)
    static let gitRenamed = Color(red: 0.35, green: 0.55, blue: 0.95)
}

/// A unified diff drawn as Git hosts do: old and new line numbers in gutters, a +/- column,
/// tinted added and removed lines, and hunk headers on a band.
struct DiffView: View {
    let diff: String
    var maxLines = 400
    var framed = true

    var body: some View {
        let parsed = UnifiedDiff(diff)
        let lines = Array(parsed.lines.prefix(maxLines))
        let numbered = lines.contains { $0.old != nil || $0.new != nil }
        let width = CGFloat(max(2, String(lines.compactMap { max($0.old ?? 0, $0.new ?? 0) }.max() ?? 0).count)) * 7.2 + 12
        VStack(alignment: .leading, spacing: 0) {
            ForEach(lines.indices, id: \.self) { i in
                DiffLineView(line: lines[i], numbered: numbered, gutter: width)
            }
            if parsed.lines.count > maxLines {
                Text("\(parsed.lines.count - maxLines) more lines not shown")
                    .chatFont(10).foregroundStyle(.secondary).padding(8)
            }
        }
        .textSelection(.enabled)
        .clipShape(.rect(cornerRadius: framed ? 8 : 0))
        .background(framed ? AnyShapeStyle(.background.secondary) : AnyShapeStyle(.clear), in: .rect(cornerRadius: 8))
        .overlay {
            if framed { RoundedRectangle(cornerRadius: 8).strokeBorder(.quaternary) }
        }
    }
}

private struct DiffLineView: View {
    let line: UnifiedDiff.Line
    let numbered: Bool
    let gutter: CGFloat

    var body: some View {
        switch line.kind {
        case .hunk:
            Text(hunkLabel)
                .chatFont(11, design: .monospaced)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 3)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.gitRenamed.opacity(0.10))
        case .note:
            Text(line.text).chatFont(10).italic().foregroundStyle(.secondary).padding(.horizontal, 10).padding(.vertical, 2)
        default:
            HStack(alignment: .top, spacing: 0) {
                if numbered {
                    num(line.old).frame(width: gutter, alignment: .trailing)
                    num(line.new).frame(width: gutter, alignment: .trailing)
                }
                Text(sign)
                    .foregroundStyle(signColor)
                    .frame(width: 18, alignment: .center)
                Text(line.text.isEmpty ? " " : line.text.replacingOccurrences(of: "\t", with: "    "))
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.trailing, 8)
            }
            .chatFont(11.5, design: .monospaced)
            .padding(.vertical, 0.5)
            .background(rowBackground)
        }
    }

    private var hunkLabel: String {
        // "@@ -12,7 +12,9 @@ func name" -> "@@ -12,7 +12,9 @@  func name"
        guard line.text.hasPrefix("@@") else { return "⋯" }
        return line.text
    }

    private func num(_ n: Int?) -> some View {
        Text(n.map(String.init) ?? "")
            .foregroundStyle(.tertiary)
            .padding(.trailing, 6)
            .background(gutterBackground)
    }

    private var sign: String {
        switch line.kind {
        case .added: "+"
        case .removed: "−"
        case .conflict: "!"
        default: ""
        }
    }
    private var signColor: Color { line.kind == .added ? .gitAdded : line.kind == .conflict ? .orange : .gitRemoved }
    private var rowBackground: Color {
        switch line.kind {
        case .added: .gitAdded.opacity(0.13)
        case .removed: .gitRemoved.opacity(0.13)
        case .conflict: .orange.opacity(0.22)
        default: .clear
        }
    }
    private var gutterBackground: Color {
        switch line.kind {
        case .added: .gitAdded.opacity(0.10)
        case .removed: .gitRemoved.opacity(0.10)
        default: .clear
        }
    }
}

/// A command and its output, dark like a terminal in both appearances.
struct TerminalBox: View {
    var command: String? = nil
    let text: String
    var isError: Bool
    var exitCode: Int? = nil
    var maxLines = 200

    var body: some View {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        let shown = lines.count > maxLines ? ["…"] + lines.suffix(maxLines) : lines
        VStack(alignment: .leading, spacing: 4) {
            if let command {
                HStack(alignment: .top, spacing: 6) {
                    Text("$").foregroundStyle(.green)
                    Text(command).foregroundStyle(.white)
                }
            }
            if !text.isEmpty {
                Text(shown.joined(separator: "\n"))
                    .foregroundStyle(isError ? Color(red: 1, green: 0.55, blue: 0.5) : Color.white.opacity(0.78))
            }
            if let exitCode, exitCode != 0 {
                Text("exit \(exitCode)").foregroundStyle(Color(red: 1, green: 0.55, blue: 0.5))
            }
        }
        .chatFont(11.5, design: .monospaced)
        .textSelection(.enabled)
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(white: 0.11), in: .rect(cornerRadius: 8))
    }
}

// MARK: messages

/// Agent text as blocks: headings, lists, quotes, paragraphs with inline markdown, and fenced
/// code with its language and a copy button.
struct MarkdownText: View {
    @Environment(\.chatScale) private var scale
    @Environment(\.codeFontFamily) private var codeFamily
    let text: String

    enum Block: Hashable {
        case code(lang: String, body: String)
        case heading(level: Int, text: String)
        case bullet(indent: Int, marker: String, text: String)
        case quote(String)
        case paragraph(String)
        case rule
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(Self.parse(text).enumerated()), id: \.offset) { _, b in
                block(b)
            }
        }
        .textSelection(.enabled)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private func block(_ b: Block) -> some View {
        switch b {
        case .code(let lang, let body): CodeBlock(lang: lang, code: body)
        case .heading(let level, let t):
            Text(inline(t)).chatFont(level == 1 ? 15 : level == 2 ? 13 : 11.5, .bold).padding(.top, 4)
        case .bullet(let indent, let marker, let t):
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(marker).foregroundStyle(.secondary).monospacedDigit()
                Text(inline(t))
            }
            .padding(.leading, CGFloat(indent) * 14)
        case .quote(let t):
            Text(inline(t)).foregroundStyle(.secondary)
                .padding(.leading, 10)
                .overlay(alignment: .leading) { Rectangle().fill(.quaternary).frame(width: 3) }
        case .paragraph(let t): Text(inline(t)).lineSpacing(2)
        case .rule: Divider()
        }
    }

    private func inline(_ s: String) -> AttributedString {
        var a = (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s)
        for run in a.runs where run.inlinePresentationIntent?.contains(.code) == true {
            a[run.range].font = AppFonts.code(codeFamily, size: 12 * scale)
            a[run.range].backgroundColor = Color.secondary.opacity(0.12)
        }
        return a
    }

    static func parse(_ text: String) -> [Block] {
        var out: [Block] = []
        var para: [String] = []
        var code: [String]? = nil
        var lang = ""
        func flush() {
            if !para.isEmpty { out.append(.paragraph(para.joined(separator: "\n"))); para = [] }
        }
        for raw in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(raw)
            let t = line.trimmingCharacters(in: .whitespaces)
            if code != nil {
                if t.hasPrefix("```") { out.append(.code(lang: lang, body: code!.joined(separator: "\n"))); code = nil } else { code!.append(line) }
                continue
            }
            if t.hasPrefix("```") { flush(); code = []; lang = String(t.dropFirst(3)).trimmingCharacters(in: .whitespaces); continue }
            if t.isEmpty { flush(); continue }
            if t == "---" || t == "***" { flush(); out.append(.rule); continue }
            if t.hasPrefix("#") {
                let level = t.prefix { $0 == "#" }.count
                if level <= 6, t.dropFirst(level).hasPrefix(" ") { flush(); out.append(.heading(level: level, text: String(t.dropFirst(level + 1)))); continue }
            }
            let indent = (line.prefix { $0 == " " }.count) / 2
            if t.hasPrefix("- ") || t.hasPrefix("* ") || t.hasPrefix("+ ") {
                flush(); out.append(.bullet(indent: indent, marker: "•", text: String(t.dropFirst(2)))); continue
            }
            if let dot = t.firstIndex(of: "."), t[..<dot].allSatisfy(\.isNumber), !t[..<dot].isEmpty, t[t.index(after: dot)...].hasPrefix(" ") {
                flush(); out.append(.bullet(indent: indent, marker: String(t[...dot]), text: String(t[t.index(dot, offsetBy: 2)...]))); continue
            }
            if t.hasPrefix("> ") { flush(); out.append(.quote(String(t.dropFirst(2)))); continue }
            para.append(line)
        }
        if let code { out.append(.code(lang: lang, body: code.joined(separator: "\n"))) }
        flush()
        return out
    }
}

struct CodeBlock: View {
    let lang: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(lang.isEmpty ? "code" : lang).chatFont(10).foregroundStyle(.secondary)
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                } label: {
                    Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc").chatFont(10)
                }
                .buttonStyle(.borderless)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            Divider()
            ScrollView(.horizontal) {
                Text(code).chatFont(12, design: .monospaced).padding(10).textSelection(.enabled)
            }
        }
        .background(.background.secondary, in: .rect(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(.quaternary))
    }
}

/// A block of thinking: "Thinking" with a pulse while it streams, "Thought for 4s" after; opens to
/// show the text.
struct ThinkingRow: View {
    let item: TranscriptItem
    let text: String
    @State private var open = UserDefaults.standard.bool(forKey: Prefs.thinkingOpen)

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.snappy(duration: 0.2)) { open.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.right")
                        .chatFont(10, .semibold)
                        .rotationEffect(.degrees(open ? 90 : 0))
                        .foregroundStyle(.tertiary)
                    if let s = item.seconds {
                        Text(s < 0 ? "Thought" : s < 1 ? "Thought briefly" : "Thought for \(Fmt.duration(s))").foregroundStyle(.secondary)
                    } else {
                        Text("Thinking").foregroundStyle(.secondary)
                            .phaseAnimator([0.45, 1.0]) { v, p in v.opacity(p) } animation: { _ in .easeInOut(duration: 0.9) }
                    }
                }
                .chatFont(12)
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            if open {
                Text(text)
                    .chatFont(12)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .padding(.leading, 14)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

extension EnvironmentValues {
    /// The chat's text scale from Settings, Chat, Size (macOS has no Dynamic Type to do it).
    @Entry var chatScale: CGFloat = 1
    /// The font families from Settings, Chat, Fonts: "" is the system's (SF Pro, SF Mono).
    @Entry var textFontFamily: String = ""
    @Entry var codeFontFamily: String = ""
}

/// The fonts the person picked: the system's unless Settings names a family.
enum AppFonts {
    /// The design of the interface's system font (Settings, Chat, Fonts, Interface).
    static func design(_ pref: String) -> Font.Design {
        switch pref {
        case "monospaced": .monospaced
        case "rounded": .rounded
        case "serif": .serif
        default: .default
        }
    }

    // The defaults are made from NSFont, not Font.system: a system font follows the
    // interface's .fontDesign (rounded, SF Mono), and the conversation and code keep their own.
    static func text(_ family: String, size: CGFloat, weight: Font.Weight = .regular) -> Font {
        family.isEmpty ? Font(NSFont.systemFont(ofSize: size, weight: ns(weight))) : .custom(family, fixedSize: size).weight(weight)
    }
    static func code(_ family: String, size: CGFloat, weight: Font.Weight = .regular) -> Font {
        family.isEmpty ? Font(NSFont.monospacedSystemFont(ofSize: size, weight: ns(weight))) : .custom(family, fixedSize: size).weight(weight)
    }
    private static func ns(_ w: Font.Weight) -> NSFont.Weight {
        switch w {
        case .bold: .bold
        case .semibold: .semibold
        case .medium: .medium
        case .light: .light
        default: .regular
        }
    }
    /// The editor's font: the family's regular face, else SF Mono.
    static func nsCode(_ family: String, size: CGFloat) -> NSFont {
        if !family.isEmpty, let f = NSFontManager.shared.font(withFamily: family, traits: [], weight: 5, size: size) { return f }
        return .monospacedSystemFont(ofSize: size, weight: .regular)
    }
    /// Installed families, all or only the fixed-pitch ones, by name.
    static func families(monospaced: Bool) -> [String] {
        let fm = NSFontManager.shared
        return fm.availableFontFamilies.filter { f in
            guard monospaced else { return !f.hasPrefix(".") }
            return !f.hasPrefix(".") && (fm.font(withFamily: f, traits: [], weight: 5, size: 12)?.isFixedPitch ?? false)
        }
    }
}

private struct ChatFont: ViewModifier {
    @Environment(\.chatScale) private var k
    @Environment(\.textFontFamily) private var text
    @Environment(\.codeFontFamily) private var code
    let size: CGFloat, weight: Font.Weight, design: Font.Design
    func body(content: Content) -> some View {
        content.font(design == .monospaced ? AppFonts.code(code, size: size * k, weight: weight) : AppFonts.text(text, size: size * k, weight: weight))
    }
}

private struct CodeFont: ViewModifier {
    @Environment(\.codeFontFamily) private var code
    let size: CGFloat, weight: Font.Weight
    func body(content: Content) -> some View { content.font(AppFonts.code(code, size: size, weight: weight)) }
}

extension View {
    /// The code font from Settings at a fixed size (hashes, paths, commands, branch names).
    func codeFont(_ size: CGFloat, _ weight: Font.Weight = .regular) -> some View {
        modifier(CodeFont(size: size, weight: weight))
    }

    /// A font of `size` points at the default scale, scaled with the chat's text size.
    func chatFont(_ size: CGFloat, _ weight: Font.Weight = .regular, design: Font.Design = .default) -> some View {
        modifier(ChatFont(size: size, weight: weight, design: design))
    }
}

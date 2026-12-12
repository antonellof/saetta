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
            return pairs.map { o, n in
                (o.split(separator: "\n", omittingEmptySubsequences: false).map { "-" + $0 } +
                 n.split(separator: "\n", omittingEmptySubsequences: false).map { "+" + $0 }).joined(separator: "\n")
            }.joined(separator: "\n@@\n")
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

    private var running: Bool { tools.contains { if case .tool(_, _, _, _, true) = $0.kind { true } else { false } } }
    private var failed: Int { tools.filter { if case .tool(_, _, _, true, false) = $0.kind { true } else { false } }.count }

    var body: some View {
        let isOpen = open ?? (running || tools.count == 1 && hasDiff)
        VStack(alignment: .leading, spacing: 2) {
            if tools.count > 1 {
                Button {
                    withAnimation(.snappy(duration: 0.2)) { open = !isOpen }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "chevron.right")
                            .font(.caption2.weight(.semibold))
                            .rotationEffect(.degrees(isOpen ? 90 : 0))
                            .foregroundStyle(.tertiary)
                        Text(summary).foregroundStyle(.secondary)
                        if failed > 0 {
                            Text("\(failed) failed").foregroundStyle(.red)
                        }
                        if running { ProgressView().controlSize(.mini) }
                    }
                    .font(.callout)
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                if isOpen {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(tools) { ToolRow(item: $0) }
                    }
                    .padding(.leading, 14)
                    .overlay(alignment: .leading) {
                        Rectangle().fill(.quaternary).frame(width: 1).padding(.leading, 4)
                    }
                }
            } else {
                ToolRow(item: tools[0], startOpen: hasDiff)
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
                            Text(info.subject).font(.callout.monospaced()).lineLimit(1).truncationMode(.tail)
                        } else {
                            Text(info.subject).lineLimit(1).truncationMode(.middle)
                        }
                        if let d = item.diff ?? info.argumentDiff, info.kind == .edit || info.kind == .write {
                            DiffStat(diff: d)
                        }
                        Spacer(minLength: 0)
                    }
                    .font(.callout)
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

/// "+12 −3" for a diff.
struct DiffStat: View {
    let diff: String
    var body: some View {
        let lines = diff.split(separator: "\n", omittingEmptySubsequences: false)
        let add = lines.filter { $0.hasPrefix("+") && !$0.hasPrefix("+++") }.count
        let del = lines.filter { $0.hasPrefix("-") && !$0.hasPrefix("---") }.count
        HStack(spacing: 4) {
            if add > 0 { Text("+\(add)").foregroundStyle(.green) }
            if del > 0 { Text("−\(del)").foregroundStyle(.red) }
        }
        .font(.caption.monospacedDigit().weight(.medium))
    }
}

/// A unified diff, colored by line.
struct DiffView: View {
    let diff: String
    var maxLines = 400

    var body: some View {
        let all = diff.split(separator: "\n", omittingEmptySubsequences: false).filter { !$0.hasPrefix("---") && !$0.hasPrefix("+++") }
        let lines = Array(all.prefix(maxLines))
        VStack(alignment: .leading, spacing: 0) {
            ForEach(lines.indices, id: \.self) { i in
                let l = lines[i]
                Text(l.isEmpty ? " " : String(l))
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(color(l))
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 0.5)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(background(l))
            }
            if all.count > maxLines {
                Text("\(all.count - maxLines) more lines").font(.caption).foregroundStyle(.secondary).padding(8)
            }
        }
        .textSelection(.enabled)
        .padding(.vertical, 6)
        .clipShape(.rect(cornerRadius: 8))
        .background(.background.secondary, in: .rect(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(.quaternary))
    }

    private func color(_ l: Substring) -> Color {
        if l.hasPrefix("@@") { return .secondary }
        return .primary
    }

    private func background(_ l: Substring) -> Color {
        if l.hasPrefix("+") { return .green.opacity(0.14) }
        if l.hasPrefix("-") { return .red.opacity(0.14) }
        if l.hasPrefix("@@") { return .blue.opacity(0.06) }
        return .clear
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
        .font(.system(size: 11.5, design: .monospaced))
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
            Text(inline(t)).font(level == 1 ? .title3.bold() : level == 2 ? .headline : .subheadline.bold()).padding(.top, 4)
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
            a[run.range].font = .system(.body, design: .monospaced)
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
                Text(lang.isEmpty ? "code" : lang).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                } label: {
                    Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc").font(.caption)
                }
                .buttonStyle(.borderless)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            Divider()
            ScrollView(.horizontal) {
                Text(code).font(.system(size: 12, design: .monospaced)).padding(10).textSelection(.enabled)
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
    @State private var open = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.snappy(duration: 0.2)) { open.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.right")
                        .font(.caption2.weight(.semibold))
                        .rotationEffect(.degrees(open ? 90 : 0))
                        .foregroundStyle(.tertiary)
                    if let s = item.seconds {
                        Text(s < 1 ? "Thought briefly" : "Thought for \(Fmt.duration(s))").foregroundStyle(.secondary)
                    } else {
                        Text("Thinking").foregroundStyle(.secondary)
                            .phaseAnimator([0.45, 1.0]) { v, p in v.opacity(p) } animation: { _ in .easeInOut(duration: 0.9) }
                    }
                }
                .font(.callout)
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            if open {
                Text(text)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .padding(.leading, 14)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

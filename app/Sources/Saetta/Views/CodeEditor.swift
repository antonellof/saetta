// The text editor of the editor tabs: an NSTextView (TextKit 1, for the line-number ruler) with
// a monospaced font, no smart quotes or autocorrection, the system find bar (Command-F), undo,
// optional line wrapping, and syntax colors from a small per-language tokenizer (comments,
// strings, numbers, keywords). It reports the cursor's line and column for the status bar.
import AppKit
import SwiftUI

struct CodeEditor: NSViewRepresentable {
    @Binding var text: String
    /// Changes when the text was read from disk again: only then is the view's text replaced.
    var reloadToken: Int
    var language: Syntax.Language
    var wrap: Bool
    var fontSize: CGFloat
    var fontFamily: String = UserDefaults.standard.string(forKey: Prefs.codeFont) ?? ""
    var editable = true
    var onCursor: (Int, Int) -> Void = { _, _ in }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> EditorContainer {
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.automaticallyAdjustsContentInsets = false
        scroll.contentInsets = NSEdgeInsetsZero

        let tv = NSTextView(usingTextLayoutManager: false)
        tv.isRichText = false
        tv.importsGraphics = false
        tv.allowsUndo = true
        tv.usesFindBar = true
        tv.isIncrementalSearchingEnabled = true
        tv.isAutomaticQuoteSubstitutionEnabled = false
        tv.isAutomaticDashSubstitutionEnabled = false
        tv.isAutomaticTextReplacementEnabled = false
        tv.isAutomaticSpellingCorrectionEnabled = false
        tv.isContinuousSpellCheckingEnabled = false
        tv.isGrammarCheckingEnabled = false
        tv.smartInsertDeleteEnabled = false
        tv.drawsBackground = false
        tv.textContainerInset = NSSize(width: 6, height: 8)
        tv.isVerticallyResizable = true
        tv.autoresizingMask = [.width]
        tv.delegate = context.coordinator
        tv.string = text
        scroll.documentView = tv

        let container = EditorContainer(scroll: scroll, textView: tv)
        context.coordinator.textView = tv
        context.coordinator.gutter = container.gutter
        container.gutter.index = context.coordinator.lines
        context.coordinator.lines.reset(tv.string as NSString)
        NotificationCenter.default.addObserver(context.coordinator, selector: #selector(Coordinator.undid), name: .NSUndoManagerDidUndoChange, object: context.coordinator.undo)
        NotificationCenter.default.addObserver(context.coordinator, selector: #selector(Coordinator.undid), name: .NSUndoManagerDidRedoChange, object: context.coordinator.undo)
        context.coordinator.token = reloadToken
        apply(tv, context.coordinator, force: true)
        return container
    }

    func updateNSView(_ container: EditorContainer, context: Context) {
        guard let tv = context.coordinator.textView else { return }
        let c = context.coordinator
        c.parent = self
        if c.token != reloadToken {
            // read from disk again: new text, and an undo history that no longer applies
            c.token = reloadToken
            c.updating = true
            let sel = tv.selectedRange()
            tv.string = text
            c.lines.reset(tv.string as NSString)
            tv.setSelectedRange(NSRange(location: min(sel.location, (text as NSString).length), length: 0))
            c.undo.removeAllActions()
            c.updating = false
            c.highlight(force: true)
        }
        apply(tv, context.coordinator, force: false)
    }

    private func apply(_ tv: NSTextView, _ c: Coordinator, force: Bool) {
        tv.isEditable = editable
        let font = AppFonts.nsCode(fontFamily, size: fontSize)
        let changed = force || tv.font != font || c.wrap != wrap || c.language != language
        guard changed else { return }
        tv.font = font
        tv.typingAttributes = [.font: font, .foregroundColor: NSColor.textColor]
        let p = NSMutableParagraphStyle()
        p.tabStops = []
        p.defaultTabInterval = font.advancement(forGlyph: font.glyph(withName: "space")).width * 4
        tv.defaultParagraphStyle = p
        c.wrap = wrap
        c.language = language
        if let tc = tv.textContainer {
            if wrap {
                tv.isHorizontallyResizable = false
                tc.widthTracksTextView = true
                tc.containerSize = NSSize(width: tv.bounds.width, height: .greatestFiniteMagnitude)
                tv.enclosingScrollView?.hasHorizontalScroller = false
            } else {
                tv.isHorizontallyResizable = true
                tc.widthTracksTextView = false
                tc.containerSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: .greatestFiniteMagnitude)
                tv.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: .greatestFiniteMagnitude)
                tv.enclosingScrollView?.hasHorizontalScroller = true
            }
        }
        c.highlight(force: true)
        c.gutter?.needsDisplay = true
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: CodeEditor
        weak var textView: NSTextView?
        weak var gutter: LineGutter?
        /// This editor's own undo history (not the window's): it goes with the view.
        let undo = UndoManager()
        let lines = LineIndex()
        var token = 0
        var updating = false
        var wrap = false
        var language: Syntax.Language = .plain
        private var pending: DispatchWorkItem?

        init(_ p: CodeEditor) { parent = p }

        func textDidChange(_ n: Notification) {
            guard let tv = textView else { return }
            parent.text = tv.string
            pending?.cancel()
            let w = DispatchWorkItem { [weak self] in self?.highlight(force: false) }
            pending = w
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15, execute: w)
            gutter?.needsDisplay = true
        }

        func undoManager(for view: NSTextView) -> UndoManager? { undo }

        func textView(_ tv: NSTextView, shouldChangeTextIn range: NSRange, replacementString: String?) -> Bool {
            if let r = replacementString { lines.edit(range, r, in: tv.string as NSString) }
            return true
        }

        /// Undo and redo change the text without asking first: count again.
        @objc func undid() {
            guard let tv = textView else { return }
            lines.reset(tv.string as NSString)
            gutter?.needsDisplay = true
        }

        func textViewDidChangeSelection(_ n: Notification) {
            guard let tv = textView, !updating else { return }
            let s = tv.string as NSString
            let loc = min(tv.selectedRange().location, s.length)
            let (line, lineStart) = lines.line(at: loc, in: s)
            let col = loc - lineStart + 1
            DispatchQueue.main.async { [parent] in parent.onCursor(line, col) }
        }

        func highlight(force: Bool) {
            guard let tv = textView, let storage = tv.textStorage else { return }
            // a large file is colored once, when it opens, not again while typing
            if storage.length > 400_000 && !force { return }
            let font = AppFonts.nsCode(parent.fontFamily, size: parent.fontSize)
            let full = NSRange(location: 0, length: storage.length)
            storage.beginEditing()
            storage.setAttributes([.font: font, .foregroundColor: NSColor.textColor], range: full)
            if storage.length <= 400_000 {
                for t in Syntax.tokens(storage.string, language: language) {
                    storage.addAttribute(.foregroundColor, value: t.kind.color, range: t.range)
                }
            }
            storage.endEditing()
        }
    }
}

/// The scroll view with the line-number gutter at its left, as two views side by side: the
/// gutter does not scroll sideways with long lines.
final class EditorContainer: NSView {
    let scroll: NSScrollView
    let gutter: LineGutter

    init(scroll: NSScrollView, textView: NSTextView) {
        self.scroll = scroll
        gutter = LineGutter(textView: textView, clip: scroll.contentView)
        super.init(frame: .zero)
        addSubview(gutter)
        addSubview(scroll)
    }

    required init?(coder: NSCoder) { fatalError() }

    override func layout() {
        super.layout()
        let w = gutter.width
        gutter.frame = NSRect(x: 0, y: 0, width: w, height: bounds.height)
        scroll.frame = NSRect(x: w, y: 0, width: max(0, bounds.width - w), height: bounds.height)
        gutter.needsDisplay = true
    }
}

/// Line numbers for the visible lines, following the text's vertical scroll.
final class LineGutter: NSView {
    private weak var textView: NSTextView?
    private weak var clip: NSClipView?
    private(set) var width: CGFloat = 44
    weak var index: LineIndex?

    init(textView: NSTextView, clip: NSClipView) {
        self.textView = textView
        self.clip = clip
        super.init(frame: .zero)
        clip.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(self, selector: #selector(redraw), name: NSView.boundsDidChangeNotification, object: clip)
        NotificationCenter.default.addObserver(self, selector: #selector(redraw), name: NSView.frameDidChangeNotification, object: textView)
    }

    required init?(coder: NSCoder) { fatalError() }
    override var isFlipped: Bool { true }

    @objc private func redraw() { needsDisplay = true }

    override func draw(_ dirtyRect: NSRect) {
        guard let tv = textView, let lm = tv.layoutManager, let tc = tv.textContainer, let clip else { return }
        let s = tv.string as NSString
        let fontSize = max((tv.font?.pointSize ?? 12) - 1, 9)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: fontSize, weight: .regular),
            .foregroundColor: NSColor.tertiaryLabelColor,
        ]
        // width for the largest line number
        let total = index?.total ?? 1
        let need = ceil(CGFloat(max(3, String(total).count)) * fontSize * 0.62 + 18)
        if abs(need - width) > 0.5 { width = need; superview?.needsLayout = true }

        let inset = tv.textContainerInset.height
        _ = clip
        let origin = tv.textContainerOrigin
        let visible = tv.visibleRect.offsetBy(dx: -origin.x, dy: -origin.y)
        let glyphs = lm.glyphRange(forBoundingRect: visible, in: tc)
        let first = lm.characterRange(forGlyphRange: glyphs, actualGlyphRange: nil).location
        var (line, i) = index?.line(at: first, in: s) ?? (1, 0)
        if i < first { i = NSMaxRange(s.lineRange(for: NSRange(location: i, length: 0))); line += 1 } // first is mid-line (wrapped)
        func label(_ n: Int, _ frag: NSRect) {
            let t = "\(n)" as NSString
            let size = t.size(withAttributes: attrs)
            let y = convert(NSPoint(x: 0, y: frag.minY + inset), from: tv).y
            t.draw(at: NSPoint(x: width - size.width - 10, y: y + (frag.height - size.height) / 2), withAttributes: attrs)
        }
        var loc = i
        while loc < s.length {
            let r = s.lineRange(for: NSRange(location: loc, length: 0))
            let g = lm.glyphIndexForCharacter(at: r.location)
            let frag = lm.lineFragmentRect(forGlyphAt: g, effectiveRange: nil)
            if frag.minY > visible.maxY { return }
            label(line, frag)
            line += 1
            loc = NSMaxRange(r)
        }
        // the empty last line (after a final newline, or an empty file)
        let extra = lm.extraLineFragmentRect
        if extra.height > 0 { label(line, extra) }
        else if s.length == 0 { label(1, NSRect(x: 0, y: 0, width: 0, height: tv.font?.boundingRectForFont.height ?? 14)) }
    }
}

/// Line numbers without scanning from the top of the file at each keystroke or scroll: the
/// line count, kept up to date by edits, and an anchor (a position and its line) that moves to
/// where it is asked, counting only the newlines in between.
final class LineIndex {
    private(set) var total = 1
    private var anchor = 0
    private var anchorLine = 1

    func reset(_ s: NSString) {
        total = Self.newlines(s, NSRange(location: 0, length: s.length)) + 1
        anchor = 0
        anchorLine = 1
    }

    /// The line holding `loc`, and where that line starts.
    func line(at loc: Int, in s: NSString) -> (line: Int, start: Int) {
        let loc = max(0, min(loc, s.length))
        if anchor > s.length { anchor = 0; anchorLine = 1 }
        if loc >= anchor { anchorLine += Self.newlines(s, NSRange(location: anchor, length: loc - anchor)) }
        else { anchorLine -= Self.newlines(s, NSRange(location: loc, length: anchor - loc)) }
        anchor = loc
        let nl = loc == 0 ? NSRange(location: NSNotFound, length: 0) : s.range(of: "\n", options: [.literal, .backwards], range: NSRange(location: 0, length: loc))
        return (anchorLine, nl.location == NSNotFound ? 0 : nl.location + 1)
    }

    /// `range` of `s` (the text before the edit) becomes `replacement`.
    func edit(_ range: NSRange, _ replacement: String, in s: NSString) {
        let removed = Self.newlines(s, range)
        let added = replacement.utf16.reduce(0) { $1 == 10 ? $0 + 1 : $0 }
        total += added - removed
        if NSMaxRange(range) <= anchor {
            anchorLine += added - removed
            anchor += (replacement as NSString).length - range.length
        } else if range.location < anchor {
            anchor = 0
            anchorLine = 1
        }
    }

    static func newlines(_ s: NSString, _ r: NSRange) -> Int {
        var n = 0
        var from = r.location
        let end = NSMaxRange(r)
        while from < end {
            let f = s.range(of: "\n", options: .literal, range: NSRange(location: from, length: end - from))
            if f.location == NSNotFound { break }
            n += 1
            from = f.location + 1
        }
        return n
    }
}

/// A small tokenizer for syntax colors: line and block comments, strings, numbers and keywords,
/// per language family. Not a parser: it colors, it does not understand.
enum Syntax {
    enum Language: String {
        case c, swift, js, python, shell, rust, go, zig, ruby, lua, sql, json, yaml, toml, make, markdown, html, css, plain
        var title: String {
            switch self {
            case .c: "C"
            case .js: "JavaScript"
            case .python: "Python"
            case .shell: "Shell"
            case .json: "JSON"
            case .yaml: "YAML"
            case .toml: "TOML"
            case .make: "Makefile"
            case .html: "HTML"
            case .css: "CSS"
            case .sql: "SQL"
            case .plain: "Plain Text"
            default: rawValue.capitalized
            }
        }
    }

    static func language(for url: URL) -> Language {
        let name = url.lastPathComponent.lowercased()
        if name == "makefile" || name == "gnumakefile" { return .make }
        if name == "dockerfile" || name.hasPrefix(".zsh") || name.hasPrefix(".bash") { return .shell }
        switch url.pathExtension.lowercased() {
        case "c", "h", "m", "mm", "cc", "cpp", "hpp", "cxx", "metal", "java", "kt", "cs", "glsl": return .c
        case "swift": return .swift
        case "js", "jsx", "ts", "tsx", "mjs", "cjs": return .js
        case "py", "pyi": return .python
        case "sh", "bash", "zsh", "fish": return .shell
        case "rs": return .rust
        case "go": return .go
        case "zig": return .zig
        case "rb": return .ruby
        case "lua": return .lua
        case "sql": return .sql
        case "json", "jsonl": return .json
        case "yml", "yaml": return .yaml
        case "toml": return .toml
        case "mk": return .make
        case "md", "markdown", "mdx": return .markdown
        case "html", "htm", "xml", "svg", "plist": return .html
        case "css", "scss": return .css
        default: return .plain
        }
    }

    enum Kind {
        case comment, string, number, keyword
        var color: NSColor {
            switch self {
            case .comment: .systemGray
            case .string: .systemRed
            case .number: .systemOrange
            case .keyword: .systemPink
            }
        }
    }
    struct Token: Equatable { let kind: Kind; let range: NSRange }

    private struct Rules {
        var line: [String] = []
        var block: (String, String)?
        var quotes: Set<UInt16> = [34, 39] // " '
        var keywords: Set<String> = []
    }

    private static func rules(_ l: Language) -> Rules {
        let cKeys: Set<String> = ["if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue", "return", "goto", "struct", "union", "enum", "typedef", "static", "const", "extern", "inline", "void", "int", "char", "float", "double", "long", "short", "unsigned", "signed", "bool", "true", "false", "sizeof", "include", "define", "ifdef", "ifndef", "endif", "pragma", "class", "public", "private", "protected", "new", "delete", "this", "namespace", "template", "kernel", "device", "constant", "threadgroup", "nullptr", "NULL", "auto", "volatile", "restrict", "import", "package", "final", "override"]
        switch l {
        case .c: return Rules(line: ["//"], block: ("/*", "*/"), keywords: cKeys)
        case .swift: return Rules(line: ["//"], block: ("/*", "*/"), quotes: [34], keywords: ["if", "else", "for", "in", "while", "repeat", "switch", "case", "default", "break", "continue", "return", "func", "var", "let", "struct", "class", "enum", "protocol", "extension", "import", "init", "deinit", "self", "Self", "super", "true", "false", "nil", "guard", "defer", "throw", "throws", "try", "catch", "async", "await", "static", "private", "fileprivate", "internal", "public", "open", "final", "override", "mutating", "some", "any", "where", "typealias", "associatedtype", "inout", "lazy", "weak", "unowned", "is", "as", "do", "nonisolated", "actor", "get", "set", "didSet", "willSet"])
        case .js: return Rules(line: ["//"], block: ("/*", "*/"), quotes: [34, 39, 96], keywords: ["if", "else", "for", "of", "in", "while", "do", "switch", "case", "default", "break", "continue", "return", "function", "var", "let", "const", "class", "extends", "import", "export", "from", "new", "this", "true", "false", "null", "undefined", "try", "catch", "finally", "throw", "async", "await", "typeof", "instanceof", "interface", "type", "enum", "implements", "public", "private", "readonly", "static", "yield"])
        case .python: return Rules(line: ["#"], keywords: ["if", "elif", "else", "for", "in", "while", "break", "continue", "return", "def", "class", "import", "from", "as", "with", "try", "except", "finally", "raise", "pass", "lambda", "yield", "True", "False", "None", "and", "or", "not", "is", "global", "nonlocal", "async", "await", "self"])
        case .shell: return Rules(line: ["#"], keywords: ["if", "then", "else", "elif", "fi", "for", "in", "do", "done", "while", "until", "case", "esac", "function", "return", "export", "local", "set", "unset", "echo", "exit", "source", "readonly"])
        case .rust: return Rules(line: ["//"], block: ("/*", "*/"), quotes: [34], keywords: ["fn", "let", "mut", "if", "else", "for", "in", "while", "loop", "match", "return", "struct", "enum", "impl", "trait", "pub", "use", "mod", "crate", "self", "Self", "super", "true", "false", "const", "static", "unsafe", "where", "as", "ref", "move", "async", "await", "dyn", "type"])
        case .go: return Rules(line: ["//"], block: ("/*", "*/"), quotes: [34, 39, 96], keywords: ["func", "var", "const", "type", "struct", "interface", "if", "else", "for", "range", "switch", "case", "default", "break", "continue", "return", "go", "defer", "select", "chan", "map", "package", "import", "true", "false", "nil"])
        case .zig: return Rules(line: ["//"], quotes: [34, 39], keywords: ["fn", "const", "var", "pub", "if", "else", "for", "while", "switch", "return", "struct", "enum", "union", "error", "try", "catch", "defer", "errdefer", "comptime", "inline", "true", "false", "null", "undefined", "orelse", "and", "or", "test", "usingnamespace"])
        case .ruby: return Rules(line: ["#"], keywords: ["def", "end", "if", "elsif", "else", "unless", "while", "until", "for", "in", "do", "return", "class", "module", "self", "true", "false", "nil", "require", "begin", "rescue", "ensure", "yield", "then", "case", "when"])
        case .lua: return Rules(line: ["--"], keywords: ["function", "local", "if", "then", "else", "elseif", "end", "for", "in", "do", "while", "repeat", "until", "return", "true", "false", "nil", "and", "or", "not", "break"])
        case .sql: return Rules(line: ["--"], block: ("/*", "*/"), keywords: ["select", "from", "where", "insert", "into", "values", "update", "set", "delete", "create", "table", "drop", "alter", "join", "left", "right", "inner", "outer", "on", "group", "by", "order", "having", "limit", "as", "and", "or", "not", "null", "is", "in", "primary", "key", "index", "SELECT", "FROM", "WHERE", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE", "CREATE", "TABLE", "JOIN", "ON", "GROUP", "BY", "ORDER", "AND", "OR", "NOT", "NULL", "AS", "LIMIT"])
        case .json: return Rules(quotes: [34], keywords: ["true", "false", "null"])
        case .yaml, .toml: return Rules(line: ["#"], keywords: ["true", "false", "null", "yes", "no"])
        case .make: return Rules(line: ["#"], quotes: [], keywords: ["ifeq", "ifneq", "ifdef", "ifndef", "else", "endif", "include", "define", "endef", "export"])
        case .html: return Rules(block: ("<!--", "-->"), quotes: [34])
        case .css: return Rules(block: ("/*", "*/"), quotes: [34, 39])
        case .markdown, .plain: return Rules(quotes: [])
        }
    }

    static func tokens(_ text: String, language: Language) -> [Token] {
        let r = rules(language)
        if r.line.isEmpty && r.block == nil && r.quotes.isEmpty && r.keywords.isEmpty { return [] }
        let s = Array(text.utf16)
        let n = s.count
        let lines = r.line.map { Array($0.utf16) }
        let block = r.block.map { (Array($0.0.utf16), Array($0.1.utf16)) }
        var out: [Token] = []
        func at(_ i: Int, _ p: [UInt16]) -> Bool {
            guard i + p.count <= n else { return false }
            for k in 0..<p.count where s[i + k] != p[k] { return false }
            return true
        }
        func isIdent(_ c: UInt16) -> Bool { (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c == 95 || c == 36 }
        var i = 0
        while i < n {
            let c = s[i]
            if let b = block, at(i, b.0) {
                var j = i + b.0.count
                while j < n && !at(j, b.1) { j += 1 }
                j = min(n, j + b.1.count)
                out.append(Token(kind: .comment, range: NSRange(location: i, length: j - i)))
                i = j
                continue
            }
            if lines.contains(where: { at(i, $0) }) {
                var j = i
                while j < n && s[j] != 10 { j += 1 }
                out.append(Token(kind: .comment, range: NSRange(location: i, length: j - i)))
                i = j
                continue
            }
            if r.quotes.contains(c) {
                var j = i + 1
                while j < n && s[j] != c {
                    if s[j] == 92 { j += 1 } // backslash
                    else if s[j] == 10 && c != 96 { break }
                    j += 1
                }
                j = min(n, j + 1)
                out.append(Token(kind: .string, range: NSRange(location: i, length: j - i)))
                i = j
                continue
            }
            if c >= 48 && c <= 57 && (i == 0 || !isIdent(s[i - 1])) {
                var j = i
                while j < n && (isIdent(s[j]) || s[j] == 46) { j += 1 }
                out.append(Token(kind: .number, range: NSRange(location: i, length: j - i)))
                i = j
                continue
            }
            if isIdent(c) {
                var j = i
                while j < n && isIdent(s[j]) { j += 1 }
                if !r.keywords.isEmpty, j - i <= 16, (i == 0 || (s[i - 1] != 46)) {
                    let w = String(utf16CodeUnits: Array(s[i..<j]), count: j - i)
                    if r.keywords.contains(w) { out.append(Token(kind: .keyword, range: NSRange(location: i, length: j - i))) }
                }
                i = j
                continue
            }
            i += 1
        }
        return out
    }
}

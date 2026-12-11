import SwiftUI

/// One agent session drawn natively: the transcript on a plain background, and the input bar
/// floating above it on Liquid Glass (the one custom glass element: an interactive control).
struct SessionView: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession
    @State private var draft = ""
    @State private var showLog = false
    @FocusState private var focused: Bool

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    header
                    ForEach(session.items) { item in
                        ItemView(item: item)
                            .id(item.id)
                    }
                    if session.state == .working {
                        HStack(spacing: 6) {
                            ProgressView().controlSize(.small)
                            Text("Working").foregroundStyle(.secondary)
                        }
                    }
                    Color.clear.frame(height: 1).id("end")
                }
                .padding(.horizontal, 24)
                .padding(.vertical, 16)
                .frame(maxWidth: 900, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: session.items.last) { _, _ in
                withAnimation(.easeOut(duration: 0.15)) { proxy.scrollTo("end", anchor: .bottom) }
            }
            .safeAreaInset(edge: .bottom) { inputBar }
        }
        .navigationTitle(session.title)
        .navigationSubtitle(session.kind.title + " · " + session.state.label)
        .toolbar {
            ToolbarItemGroup {
                if session.kind != .claude {
                    Button { session.compact() } label: { Label("Compact", systemImage: "rectangle.compress.vertical") }
                        .help("Summarize the conversation so far to free context")
                        .disabled(!session.isRunning || session.state == .working)
                }
                Button { showLog = true } label: { Label("Details", systemImage: "info.circle") }
                Button(role: .destructive) { app.close(session) } label: { Label("Close", systemImage: "xmark") }
                    .help("End the session (its history stays in its session file)")
            }
        }
        .sheet(isPresented: $showLog) { SessionDetails(session: session) }
        .onAppear { focused = true }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(session.folder.path).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
            HStack(spacing: 12) {
                if let m = session.model { Text(m) }
                if let t = session.contextTokens {
                    Text(session.contextWindow.map { "\(Fmt.tokens(t)) of \(Fmt.tokens($0)) tokens" } ?? "\(Fmt.tokens(t)) tokens")
                        .monospacedDigit()
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .padding(.bottom, 4)
    }

    private var inputBar: some View {
        GlassEffectContainer(spacing: 8) {
            HStack(alignment: .bottom, spacing: 8) {
                TextField(placeholder, text: $draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .lineLimit(1...8)
                    .focused($focused)
                    .onSubmit(send)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 18))
                    .disabled(!session.isRunning)
                if session.state == .working {
                    Button(action: session.abort) {
                        Image(systemName: "stop.fill").frame(width: 22, height: 22)
                    }
                    .buttonStyle(.glass)
                    .help("Stop the turn (Escape)")
                    .keyboardShortcut(.escape, modifiers: [])
                } else {
                    Button(action: send) {
                        Image(systemName: "arrow.up").frame(width: 22, height: 22)
                    }
                    .buttonStyle(.glassProminent)
                    .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !session.isRunning)
                    .help("Send (Return)")
                }
            }
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 14)
        .frame(maxWidth: 900)
    }

    private var placeholder: String {
        switch session.state {
        case .working: session.kind == .claude ? "Wait for the turn to end" : "Steer the agent"
        case .exited: "The session has ended"
        default: "Ask \(session.kind.title)"
        }
    }

    private func send() {
        guard !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        if session.kind == .claude && session.state == .working { return }
        session.send(draft)
        draft = ""
    }
}

struct ItemView: View {
    let item: TranscriptItem
    @State private var expanded = false

    var body: some View {
        switch item.kind {
        case .user(let t):
            Text(t)
                .textSelection(.enabled)
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(.tint.opacity(0.12), in: .rect(cornerRadius: 12))
                .frame(maxWidth: .infinity, alignment: .trailing)
        case .assistant(let t):
            Text(markdown(t))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        case .thinking(let t):
            DisclosureGroup(isExpanded: $expanded) {
                Text(t).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } label: {
                Label("Thinking", systemImage: "brain").font(.callout).foregroundStyle(.secondary)
            }
        case .tool(let name, let args, let output, let isError, let running):
            DisclosureGroup(isExpanded: $expanded) {
                VStack(alignment: .leading, spacing: 6) {
                    if !args.isEmpty { code(args) }
                    if !output.isEmpty { code(String(output.prefix(20_000))) }
                }
            } label: {
                HStack(spacing: 6) {
                    if running { ProgressView().controlSize(.mini) } else {
                        Image(systemName: isError ? "exclamationmark.triangle.fill" : "checkmark.circle")
                            .foregroundStyle(isError ? .red : .secondary)
                    }
                    Text(name).font(.callout.monospaced())
                    Text(summary(args)).font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
            }
        case .notice(let t):
            Label(t, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary)
        case .error(let t):
            Label(t, systemImage: "exclamationmark.octagon").foregroundStyle(.red).textSelection(.enabled)
        }
    }

    private func code(_ s: String) -> some View {
        ScrollView(.horizontal) {
            Text(s).font(.caption.monospaced()).textSelection(.enabled).padding(8)
        }
        .background(.background.secondary, in: .rect(cornerRadius: 8))
    }

    /// The tool's main argument (path, command, pattern) for its one-line label.
    private func summary(_ args: String) -> String {
        guard let d = args.data(using: .utf8), let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else { return args }
        for k in ["path", "file_path", "command", "pattern", "url", "description"] { if let v = o[k] as? String { return v } }
        return args
    }

    private func markdown(_ s: String) -> AttributedString {
        (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s)
    }
}

struct SessionDetails: View {
    let session: AgentSession
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        Form {
            LabeledContent("Agent", value: session.kind.title)
            LabeledContent("Folder", value: session.folder.path)
            if let f = session.sessionFile { LabeledContent("Session", value: f).textSelection(.enabled) }
            if let p = session.processID { LabeledContent("Process", value: "\(p)") }
            SwiftUI.Section("Log") {
                ScrollView {
                    Text(session.log.isEmpty ? "Nothing logged." : session.log)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 200)
            }
        }
        .formStyle(.grouped)
        .frame(width: 560)
        .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
    }
}

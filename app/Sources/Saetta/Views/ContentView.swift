import SwiftUI

struct ContentView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openSettings) private var openSettings
    @AppStorage(Prefs.textFont) private var textFamily = ""
    @AppStorage(Prefs.codeFont) private var codeFamily = ""
    @AppStorage(Prefs.interfaceFont) private var interface = "default"

    var body: some View {
        @Bindable var app = app
        NavigationSplitView {
            List(selection: $app.selection) {
                ForEach(Section.allCases) { s in
                    Label(s.title, systemImage: s.symbol)
                        .tag(Selection.section(s))
                }
                SwiftUI.Section {
                    Button { app.showNewSession = true } label: {
                        Label { Text("New Session") } icon: {
                            Image(systemName: "plus").font(.system(size: 12, weight: .semibold))
                                .frame(width: 24, height: 24)
                                .background(.tint.opacity(0.18), in: .rect(cornerRadius: 6, style: .continuous))
                                .foregroundStyle(.tint)
                        }
                        .contentShape(.rect)
                    }
                    .buttonStyle(.plain)
                    .help("Start a coding agent in a folder (⌘N)")
                    if !app.sessions.isEmpty {
                        ForEach(app.sessions) { s in
                            SessionRow(session: s)
                                .tag(Selection.session(s.id))
                                .contextMenu {
                                    Button("Rename…") { app.renamingSession = s.id }
                                    Button("Reveal Folder in Finder") { NSWorkspace.shared.activateFileViewerSelecting([s.folder]) }
                                    Divider()
                                    Button("Close Session", role: .destructive) { app.close(s) }
                                }
                        }
                    }
                } header: {
                    Text("Sessions")
                }
            }
            .navigationSplitViewColumnWidth(min: 200, ideal: 230)
            .safeAreaInset(edge: .bottom) {
                HStack(spacing: 6) {
                    ServerFooter()
                    Button { openSettings() } label: {
                        Image(systemName: "gearshape").font(.system(size: 15)).frame(width: 26, height: 26).contentShape(.rect)
                    }
                    .buttonStyle(.borderless)
                    .help("Settings (⌘,)")
                    .accessibilityLabel("Settings")
                }
                .padding(10)
            }
        } detail: {
            detail
        }
        .task {
            // development: SAETTA_APP_SETTINGS=<pane> opens Settings on that pane
            if let pane = ProcessInfo.processInfo.environment["SAETTA_APP_SETTINGS"] {
                UserDefaults.standard.set(pane, forKey: "settingsPane")
                openSettings()
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    app.showNewSession = true
                } label: {
                    Label("New Session", systemImage: "plus")
                }
                .help("Start a coding agent in a folder (⌘N)")
            }
        }
        .fontDesign(AppFonts.design(interface))
        .environment(\.textFontFamily, textFamily)
        .environment(\.codeFontFamily, codeFamily)
        .onChange(of: app.server.healthy) { app.launchQueued() }
        .onChange(of: app.server.phase) { app.launchQueued() }
        .onChange(of: app.server.status?.inproc?.state) { app.launchQueued() }
        .sheet(isPresented: $app.showNewSession) {
            NewSessionSheet()
        }
        .sheet(isPresented: $app.showOnboarding) {
            OnboardingView(start: app.onboardingStep)
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard let u = urls.first, u.hasDirectoryPath else { return false }
            app.pendingFolder = u
            app.showNewSession = true
            return true
        }
    }

    @ViewBuilder private var detail: some View {
        switch app.selection {
        case .section(.overview), .none: ServerView()
        case .section(.models): ModelsView()
        case .section(.monitor): MonitorView()
        case .section(.agents): AgentsView()
        case .session(let id):
            if let s = app.session(id) { SessionView(session: s).id(s.id) } else { AgentsView() }
        }
    }
}

struct SessionRow: View {
    @Environment(AppModel.self) private var app
    let session: AgentSession
    @State private var draft = ""
    @FocusState private var editing: Bool

    var body: some View {
        HStack(spacing: 9) {
            AgentIcon(kind: session.kind, size: 24, working: session.state == .working)
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 5) {
                    if app.renamingSession == session.id {
                        TextField("Session name", text: $draft)
                            .textFieldStyle(.roundedBorder)
                            .focused($editing)
                            .onSubmit(commit)
                            .onExitCommand { app.renamingSession = nil }
                            .onAppear { draft = session.title; editing = true }
                            .onChange(of: editing) { if !editing { commit() } }
                    } else {
                        Text(session.title).lineLimit(1).truncationMode(.tail)
                    }
                    if app.unseen.contains(session.id) {
                        Circle().fill(.tint).frame(width: 7, height: 7)
                            .accessibilityLabel("New since you last looked")
                    }
                }
                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(session.pendingApproval != nil ? AnyShapeStyle(.orange) : AnyShapeStyle(.secondary))
                    .lineLimit(1)
            }
        }
        .padding(.vertical, 2)
        .help("\(session.kind.title) in \(Pasteboard.tilde(session.folder.path))")
    }

    /// The folder when the name is not the folder's, then the state.
    private var subtitle: String {
        (session.hasOwnName ? session.folder.lastPathComponent + " · " : "") + session.statusLabel
    }

    private func commit() {
        guard app.renamingSession == session.id else { return }
        session.rename(draft)
        app.renamingSession = nil
    }
}

/// An agent's mark: a rounded tile in the agent's color, the way a dock shows apps.
struct AgentIcon: View {
    let kind: AgentKind
    var size: CGFloat = 24
    var working = false

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.26, style: .continuous)
                .fill(background)
            glyph
        }
        .frame(width: size, height: size)
        .overlay(alignment: .bottomTrailing) {
            if working {
                Circle().fill(.green)
                    .frame(width: size * 0.34, height: size * 0.34)
                    .overlay(Circle().strokeBorder(.background, lineWidth: 1.5))
                    .offset(x: size * 0.1, y: size * 0.1)
                    .symbolEffect(.pulse)
                    .accessibilityLabel("Working")
            }
        }
        .accessibilityLabel(kind.title)
    }

    private var background: AnyShapeStyle {
        switch kind {
        case .code: AnyShapeStyle(LinearGradient(colors: [Color(red: 1, green: 0.78, blue: 0.2), Color(red: 0.98, green: 0.5, blue: 0.1)], startPoint: .top, endPoint: .bottom))
        case .claude: AnyShapeStyle(Color(red: 0.85, green: 0.47, blue: 0.34))
        case .pi: AnyShapeStyle(Color(white: 0.12))
        case .opencode: AnyShapeStyle(Color(white: 0.92))
        }
    }

    @ViewBuilder private var glyph: some View {
        switch kind {
        case .code:
            Image(systemName: "bolt.fill").font(.system(size: size * 0.55, weight: .bold)).foregroundStyle(.white)
        case .claude:
            Starburst(rays: 10).fill(.white).frame(width: size * 0.72, height: size * 0.72)
        case .pi:
            Text(verbatim: "π").font(.system(size: size * 0.7, weight: .semibold, design: .serif)).foregroundStyle(.white)
                .offset(y: -size * 0.04)
        case .opencode:
            Text(verbatim: "oc").font(.system(size: size * 0.46, weight: .heavy, design: .monospaced)).foregroundStyle(.black)
        }
    }
}

/// Thin tapered rays from the center, a sunburst.
struct Starburst: Shape {
    var rays: Int
    func path(in r: CGRect) -> Path {
        var p = Path()
        let c = CGPoint(x: r.midX, y: r.midY)
        let outer = min(r.width, r.height) / 2
        for i in 0..<rays {
            let a = Double(i) / Double(rays) * 2 * .pi
            let len = outer * (i % 2 == 0 ? 1 : 0.78)
            let w = 0.24
            let tip = CGPoint(x: c.x + cos(a) * len, y: c.y + sin(a) * len)
            let l = CGPoint(x: c.x + cos(a - w) * outer * 0.18, y: c.y + sin(a - w) * outer * 0.18)
            let rr = CGPoint(x: c.x + cos(a + w) * outer * 0.18, y: c.y + sin(a + w) * outer * 0.18)
            p.move(to: c); p.addLine(to: l); p.addLine(to: tip); p.addLine(to: rr); p.closeSubpath()
        }
        return p
    }
}

/// The engine's state at the foot of the sidebar: a status line, off glass (not a control).
struct ServerFooter: View {
    @Environment(AppModel.self) private var app
    var body: some View {
        HStack(spacing: 8) {
            StateDot(state: app.server.engineState)
            VStack(alignment: .leading, spacing: 0) {
                Text(app.server.isUp ? (app.server.metrics?.model ?? app.server.phase.label) : app.server.phase.label)
                    .font(.callout)
                    .lineLimit(1)
                Text(footerDetail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
        }
    }

    private var footerDetail: String {
        guard let m = app.server.metrics, app.server.isUp else { return app.server.isUp ? "port \(app.server.port)" : "No server running" }
        switch m.state {
        case "generating": return "\(Fmt.rate(m.tok_s)) tok/s"
        case "reading": return "Reading \(Fmt.tokens(m.prompt_done)) of \(Fmt.tokens(m.prompt_total))"
        default: return "Idle · port \(m.port)"
        }
    }
}

/// Color only for state: idle, reading, generating, stopped.
struct StateDot: View {
    let state: String
    var color: Color {
        switch state {
        case "generating": .green
        case "reading": .orange
        case "idle", "in-process": .blue
        case "loading": .yellow
        default: .secondary
        }
    }
    var body: some View {
        Circle()
            .fill(color)
            .frame(width: 8, height: 8)
            .accessibilityLabel(Text("Engine \(state)"))
    }
}

import SwiftUI

struct ContentView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        @Bindable var app = app
        NavigationSplitView {
            List(selection: $app.selection) {
                ForEach(Section.allCases) { s in
                    Label(s.title, systemImage: s.symbol)
                        .tag(Selection.section(s))
                }
                if !app.sessions.isEmpty {
                    SwiftUI.Section("Sessions") {
                        ForEach(app.sessions) { s in
                            SessionRow(session: s)
                                .tag(Selection.session(s.id))
                                .contextMenu {
                                    Button("Reveal Folder in Finder") { NSWorkspace.shared.activateFileViewerSelecting([s.folder]) }
                                    Divider()
                                    Button("Close Session", role: .destructive) { app.close(s) }
                                }
                        }
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 200, ideal: 230)
            .safeAreaInset(edge: .bottom) {
                ServerFooter()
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
    var body: some View {
        Label {
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 5) {
                    Text(session.title).lineLimit(1)
                    if app.unseen.contains(session.id) {
                        Circle().fill(.tint).frame(width: 7, height: 7)
                            .accessibilityLabel("New since you last looked")
                    }
                }
                Text(session.kind.title + " · " + session.statusLabel)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        } icon: {
            Image(systemName: session.kind.symbol)
                .symbolEffect(.pulse, isActive: session.state == .working)
        }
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

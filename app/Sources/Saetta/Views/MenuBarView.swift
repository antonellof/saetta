import SwiftUI

/// The menu bar popover: the engine's state and speed, the model, the sessions, and buttons for
/// the server and the window.
struct MenuBarView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openWindow) private var openWindow
    @AppStorage(Prefs.interfaceFont) private var interface = "default"

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                StateDot(state: app.server.engineState)
                Text(app.server.metrics?.model ?? app.server.phase.label).font(.headline)
                Spacer()
                if app.server.metrics?.state == "generating" {
                    Text("\(Fmt.rate(app.server.metrics?.tok_s ?? 0)) tok/s").monospacedDigit()
                }
            }
            if let m = app.server.metrics {
                Text("\(m.requests) requests · \(Fmt.tokens(m.output_tokens)) tokens out · port \(m.port)")
                    .font(.caption).foregroundStyle(.secondary)
            }
            let n = app.sessions.filter(\.isRunning).count
            if n + app.externalSessions.count > 0 {
                Divider()
                ForEach(app.sessions.filter(\.isRunning)) { s in
                    Button {
                        openWindow(id: "main")
                        NSApp.activate()
                        app.selection = .session(s.id)
                    } label: {
                        SessionRow(session: s).frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .buttonStyle(.plain)
                }
                ForEach(app.externalSessions, id: \.self) { s in
                    Label("\(AgentKind(rawValue: s.agent)?.title ?? s.agent), from a terminal", systemImage: "terminal")
                        .font(.callout)
                }
            }
            Divider()
            HStack {
                if app.server.isUp {
                    Button("Stop Server") { app.stopServerAsking() }
                } else {
                    Button("Start Server") { if let p = app.models.defaultPack { app.server.start(pack: p.packArg) } }
                        .disabled(app.models.defaultPack == nil)
                }
                Spacer()
                if app.server.isUp && app.server.healthy {
                    Button("New Session…") {
                        openWindow(id: "main")
                        NSApp.activate()
                        app.showNewSession = true
                    }
                    .help("Run an agent on the model")
                }
                Button("Open Saetta") {
                    openWindow(id: "main")
                    NSApp.activate()
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(14)
        .frame(width: 320)
        .fontDesign(AppFonts.design(interface))
    }
}

import SwiftUI

/// The server: its state, the model it runs, and start, stop or switch. With no model
/// downloaded, it leads to the download of the one that fits this Mac.
struct ServerView: View {
    @Environment(AppModel.self) private var app
    @State private var pick: String = ""
    @State private var confirmSwitch = false

    var body: some View {
        Form {
            SwiftUI.Section {
                LabeledContent("State") {
                    HStack(spacing: 6) {
                        StateDot(state: app.server.engineState)
                        Text(stateText)
                    }
                }
                if let m = app.server.metrics, app.server.isUp {
                    LabeledContent("Model", value: m.model)
                    LabeledContent("Pack", value: m.pack)
                    LabeledContent("Context", value: "\(Fmt.tokens(m.ctx)) tokens")
                    LabeledContent("Address", value: "http://127.0.0.1:\(m.port)")
                    LabeledContent("Up for", value: Fmt.duration(Double(m.now - m.started)))
                    if let a = m.gpu_allocated, let w = m.gpu_working_set {
                        LabeledContent("GPU memory", value: "\(Fmt.bytes(a)) of \(Fmt.bytes(w))")
                    }
                }
                if let s = app.server.status?.server {
                    LabeledContent("Started by", value: s.autostop ? "saetta start (stops after its last session)" : app.server.startedPack != nil ? "this app" : "saetta serve")
                }
                if let i = app.server.status?.inproc {
                    LabeledContent("In-process engine", value: "Saetta Code (pid \(i.pid)) runs \(i.model ?? "a model") itself, \(i.state)")
                }
            } header: {
                Text("Server")
            } footer: {
                if case .failed(let msg) = app.server.phase { Text(msg).foregroundStyle(.red) }
            }

            SwiftUI.Section("Model") {
                if app.models.downloaded.isEmpty {
                    emptyState
                } else {
                    Picker("Run", selection: $pick) {
                        ForEach(app.models.downloaded) { m in
                            Text(m.name + (m.fits ? "" : " (needs \(m.ram_gb) GB)")).tag(m.packArg)
                                .disabled(!m.fits)
                        }
                    }
                    HStack {
                        Spacer()
                        if app.server.isUp {
                            Button("Stop Server", role: .destructive) { Task { await app.server.stop() } }
                            Button("Switch Model") { confirmSwitch = true }
                                .disabled(pick.isEmpty || isCurrent(pick))
                                .buttonStyle(.borderedProminent)
                        } else {
                            Button("Start Server") { app.server.start(pack: pick) }
                                .disabled(pick.isEmpty || app.server.phase == .starting)
                                .buttonStyle(.borderedProminent)
                        }
                    }
                }
            }

            SwiftUI.Section("Agents on this server") {
                let ours = app.sessions.filter(\.isRunning)
                if ours.isEmpty && app.externalSessions.isEmpty {
                    Text("None yet. Start one with ⌘N, or run saetta start in a terminal.")
                        .foregroundStyle(.secondary)
                }
                ForEach(ours) { s in
                    LabeledContent(s.kind.title, value: "\(s.title) · \(s.state.label)")
                }
                ForEach(app.externalSessions, id: \.self) { s in
                    LabeledContent(AgentKind(rawValue: s.agent)?.title ?? s.agent, value: "from a terminal, pid \(s.pid)")
                }
            }
        }
        .formStyle(.grouped)
        .navigationTitle("Server")
        .onAppear { choosePick() }
        .onChange(of: app.models.list?.models.count) { choosePick() }
        .onChange(of: app.server.metrics?.pack) { choosePick() }
        .confirmationDialog("Switch the model?", isPresented: $confirmSwitch) {
            Button("Switch to \(pick)") { Task { await app.server.switchTo(pack: pick) } }
        } message: {
            Text(switchMessage)
        }
    }

    private var stateText: String {
        guard app.server.isUp else { return app.server.phase.label }
        switch app.server.engineState {
        case "generating": return "Answering, \(Fmt.rate(app.server.metrics?.tok_s ?? 0)) tok/s"
        case "reading": return "Reading a prompt"
        case "idle": return "Ready"
        default: return app.server.phase.label
        }
    }

    private var switchMessage: String {
        let n = app.sessions.filter(\.isRunning).count + app.externalSessions.count
        return n == 0 ? "The server restarts with the other model." :
            "The server restarts with the other model. \(n) agent session\(n == 1 ? "" : "s") using it will lose the connection."
    }

    /// The running server's pack when there is one, else the one to start next.
    private func choosePick() {
        if let m = app.server.metrics, app.server.isUp,
           let cur = app.models.downloaded.first(where: { $0.dir?.hasSuffix("/" + m.pack) ?? false }) {
            pick = cur.packArg
        } else if pick.isEmpty {
            pick = app.models.defaultPack?.packArg ?? ""
        }
    }

    private func isCurrent(_ p: String) -> Bool {
        guard let m = app.server.metrics else { return false }
        return app.models.list?.models.first { $0.packArg == p }?.dir?.hasSuffix("/" + m.pack) ?? false
    }

    @ViewBuilder private var emptyState: some View {
        if let r = app.models.recommended {
            VStack(alignment: .leading, spacing: 8) {
                Text("No model is downloaded yet.")
                Text("\(r.title ?? r.name) fits this Mac: \(r.disk_gb) GB on disk, runs from \(r.ram_gb) GB of memory.")
                    .foregroundStyle(.secondary)
                Button("Download \(r.name)") {
                    app.models.startDownload(r)
                    app.selection = .section(.models)
                }
                .buttonStyle(.borderedProminent)
                .disabled(app.models.isDownloading)
            }
        } else if app.models.loading {
            ProgressView()
        } else {
            Text(app.models.lastError ?? "No model fits this Mac's memory.")
                .foregroundStyle(.secondary)
        }
    }
}

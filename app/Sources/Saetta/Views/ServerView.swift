import SwiftUI
import AppKit

/// The server: its state, the model it runs, and start, stop or switch. With no model
/// downloaded, it leads to the download of the one that fits this Mac.
struct ServerView: View {
    @Environment(AppModel.self) private var app
    @State private var pick: String = ""
    @State private var confirmSwitch = false
    @State private var stopping: Set<Int32> = []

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
                        LabeledContent("GPU memory", value: "\(Fmt.memory(a)) of \(Fmt.memory(w))")
                    }
                }
                if app.server.phase == .starting || (app.server.isUp && !app.server.healthy) {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Loading the model into memory. Agents can start as soon as it answers.")
                            .foregroundStyle(.secondary)
                    }
                }
                if let s = app.server.status?.server {
                    LabeledContent("Started by", value: s.autostop ? "saetta start (stops after its last session)" : app.server.startedPack != nil ? "this app" : "saetta serve")
                }
                if let i = app.server.status?.inproc {
                    LabeledContent("In-process engine") {
                        HStack(spacing: 10) {
                            Text("Saetta Code (pid \(String(i.pid))) runs \(i.model ?? "a model"), \(i.state)")
                            stopButton(pid: i.pid, help: "Stop this Saetta Code (SIGTERM) and free the model's memory")
                        }
                    }
                }
            } footer: {
                // while the server is down the State row already shows the failure
                if app.server.isUp, case .failed(let msg) = app.server.phase { Text(msg).foregroundStyle(.red) }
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
                            Button("Stop Server", role: .destructive) { app.stopServerAsking() }
                            Button("Switch Model") { confirmSwitch = true }
                                .disabled(pick.isEmpty || isCurrent(pick))
                                .buttonStyle(.borderedProminent)
                        } else {
                            Button("Start Server") { startServer() }
                                .disabled(pick.isEmpty || app.server.phase == .starting)
                                .buttonStyle(.borderedProminent)
                        }
                    }
                }
            }

            SwiftUI.Section {
                let ours = app.sessions.filter(\.isRunning)
                ForEach(ours) { s in
                    Button {
                        app.selection = .session(s.id)
                    } label: {
                        LabeledContent(s.kind.title, value: "\(s.title) · \(s.statusLabel)").contentShape(.rect)
                    }
                    .buttonStyle(.plain)
                    .help("Show this session")
                }
                ForEach(app.externalSessions, id: \.self) { s in
                    LabeledContent(AgentKind(rawValue: s.agent)?.title ?? s.agent) {
                        HStack(spacing: 10) {
                            Text("from a terminal, pid \(String(s.pid))")
                            stopButton(pid: s.pid, help: "Stop this agent (SIGTERM)")
                        }
                    }
                }
                if app.server.isUp || app.server.phase == .starting || app.server.phase == .loading {
                    AgentLauncher(ready: app.server.isUp && app.server.healthy,
                                  first: ours.isEmpty && app.externalSessions.isEmpty)
                } else if ours.isEmpty && app.externalSessions.isEmpty {
                    Text("Start the server, then run an agent on it here. ⌘N starts a session from any state: it starts the server first when none runs.")
                        .foregroundStyle(.secondary)
                }
            } header: {
                Text("Agents on this server")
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
        if !app.server.isUp, app.server.phase == .stopped || app.server.phase == .stopping, app.server.status?.inproc != nil {
            return "Saetta Code runs the model in its own process"
        }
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

    /// Starts the server; when a Saetta Code holds the model in its own process, asks to stop it first.
    private func startServer() {
        guard let i = app.server.status?.inproc else { app.server.start(pack: pick); return }
        let a = NSAlert()
        a.messageText = "Stop Saetta Code and start the server?"
        a.informativeText = "Saetta Code (pid \(String(i.pid))) runs \(i.model ?? "a model") in its own process, so a server cannot load one beside it. Stopping it ends its turn in progress; sessions sharing its model move to the server."
        a.addButton(withTitle: "Stop and Start")
        a.addButton(withTitle: "Cancel")
        a.buttons.first?.hasDestructiveAction = true
        guard a.runModal() == .alertFirstButtonReturn else { return }
        Task { await app.server.stopInprocAndStart(pack: pick) }
    }

    /// A small Stop button for a process this app did not start, asking first.
    private func stopButton(pid: Int32, help: String) -> some View {
        Button(stopping.contains(pid) ? "Stopping" : "Stop", role: .destructive) {
            let a = NSAlert()
            a.messageText = "Stop process \(String(pid))?"
            a.informativeText = "It gets SIGTERM and exits; a turn in progress stops."
            a.addButton(withTitle: "Stop")
            a.addButton(withTitle: "Cancel")
            a.buttons.first?.hasDestructiveAction = true
            guard a.runModal() == .alertFirstButtonReturn else { return }
            stopping.insert(pid)
            Task {
                await app.server.terminate(pid: pid)
                stopping.remove(pid)
            }
        }
        .controlSize(.small)
        .disabled(stopping.contains(pid))
        .help(help)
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

/// The step after starting the server: one button per agent, each opening the new-session sheet
/// with that agent picked. The agent used last is the prominent one.
private struct AgentLauncher: View {
    @Environment(AppModel.self) private var app
    @AppStorage("lastAgent") private var lastAgent = AgentKind.code.rawValue
    let ready: Bool
    let first: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(ready ? (first ? "The model is ready. Run an agent on it:" : "Run another agent:")
                        : "Pick an agent now: it opens as soon as the model is loaded.",
                  systemImage: ready ? "checkmark.circle.fill" : "hourglass")
                .foregroundStyle(ready ? AnyShapeStyle(.green) : AnyShapeStyle(.secondary))
                .font(.callout.weight(first && ready ? .semibold : .regular))
            HStack(spacing: 8) {
                ForEach(AgentKind.allCases) { k in
                    let button = Button { app.proposeAgent(k) } label: {
                        HStack(spacing: 6) { AgentIcon(kind: k, size: 18); Text(k.title) }.padding(.horizontal, 2)
                    }
                    .controlSize(.large)
                    .disabled(!k.installed)
                    .help(k.installed ? "Start \(k.title): \(k.blurb)" : "\(k.title) is not installed: Agents shows its installer")
                    if k.rawValue == lastAgent && k.installed {
                        button.buttonStyle(.borderedProminent)
                    } else {
                        button.buttonStyle(.bordered)
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }
}

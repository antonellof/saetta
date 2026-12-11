import SwiftUI

/// Settings (⌘,): each one maps to an option the server already has (docs/http-api.md, Server
/// options). They take effect the next time the server starts.
struct SettingsView: View {
    @Environment(AppModel.self) private var app
    @AppStorage("port") private var port = 8080
    @AppStorage("ctx") private var ctx = 0
    @AppStorage("conversations") private var conversations = 0
    @AppStorage("batch") private var batch = "default"
    @AppStorage("dspark") private var dspark = false
    @AppStorage("stopServerOnQuit") private var stopServerOnQuit = false
    @AppStorage("terminalApp") private var terminalApp = "Terminal"

    var body: some View {
        TabView {
            Tab("Server", systemImage: "bolt.horizontal") { server }
            Tab("General", systemImage: "gearshape") { general }
            Tab("Updates", systemImage: "arrow.down.circle") { updates }
        }
        .frame(width: 520)
        .scenePadding()
    }

    private var server: some View {
        Form {
            TextField("Port", value: $port, format: .number.grouping(.never))
            Picker("Context", selection: $ctx) {
                Text("The model's default").tag(0)
                ForEach([32768, 65536, 131072, 262144, 1048576], id: \.self) { Text("\(Fmt.tokens($0)) tokens").tag($0) }
            }
            Picker("Conversations kept", selection: $conversations) {
                Text("Default (4)").tag(0)
                ForEach(1...8, id: \.self) { Text("\($0)").tag($0) }
            }
            Picker("Batched decoding", selection: $batch) {
                Text("Default (on for Qwen4-35B-A3B)").tag("default")
                Text("On").tag("on")
                Text("Off").tag("off")
            }
            Toggle("DSpark drafter for Inkling 2 Mini", isOn: $dspark)
            Text("The server listens on 127.0.0.1 only. Changes apply the next time it starts.")
                .font(.callout).foregroundStyle(.secondary)
        }
        .formStyle(.grouped)
    }

    private var general: some View {
        Form {
            Toggle("Open Saetta at login", isOn: Binding(get: { app.launchAtLogin }, set: { app.launchAtLogin = $0 }))
            Toggle("Stop the server when Saetta quits", isOn: $stopServerOnQuit)
            Picker("Terminal for agents", selection: $terminalApp) {
                ForEach(TerminalLauncher.available(), id: \.self) { Text($0).tag($0) }
            }
            LabeledContent("saetta binary", value: CLI.binary?.path ?? "not found")
                .textSelection(.enabled)
        }
        .formStyle(.grouped)
    }

    private var updates: some View {
        Form {
            LabeledContent("This version", value: app.updater.current)
            if let l = app.updater.latest { LabeledContent("Latest release", value: l) }
            HStack {
                Button("Check for Updates") { Task { await app.updater.check() } }
                    .disabled(app.updater.checking)
                if app.updater.updateAvailable {
                    Button("Download and Open") { Task { await app.updater.downloadAndOpen() } }
                        .buttonStyle(.borderedProminent)
                }
            }
            if let m = app.updater.message { Text(m).foregroundStyle(.secondary) }
        }
        .formStyle(.grouped)
    }
}

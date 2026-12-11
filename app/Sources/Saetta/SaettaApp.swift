// Saetta.app: one window (sidebar: Server, Models, Monitor, Agents and each agent session), a
// menu bar item, and Settings. Built from the system's components so Liquid Glass comes from
// them (docs: Adopting Liquid Glass): glass only on the controls layer, never on content.
import AppKit
import SwiftUI

@main
struct SaettaApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var app = AppModel.shared

    init() {
        // The app is never a CLI: started with a command (status, download, ...) it was mistaken
        // for the saetta binary, so it exits before it could start more of itself.
        if let a = CommandLine.arguments.dropFirst().first, !a.hasPrefix("-") {
            FileHandle.standardError.write(Data("Saetta.app is not the saetta command; use Contents/Helpers/saetta\n".utf8))
            exit(64)
        }
    }

    var body: some Scene {
        Window("Saetta", id: "main") {
            ContentView()
                .environment(app)
                .frame(minWidth: 860, minHeight: 560)
        }
        .defaultSize(width: 1100, height: 720)
        .commands { AppCommands(app: app) }

        MenuBarExtra {
            MenuBarView()
                .environment(app)
        } label: {
            MenuBarLabel(state: app.server.engineState)
        }
        .menuBarExtraStyle(.window)

        Settings {
            SettingsView()
                .environment(app)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    /// Quitting stops the agent sessions the app runs; the server keeps running unless the
    /// user chose otherwise in Settings (it is a separate process, shared with the terminal).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            let app = AppModel.shared
            app.sessions.forEach { $0.stop() }
            if UserDefaults.standard.bool(forKey: "stopServerOnQuit"), app.server.isUp {
                Task {
                    await app.server.stop()
                    NSApp.reply(toApplicationShouldTerminate: true)
                }
                return .terminateLater
            }
            return .terminateNow
        }
    }
}

/// The bolt as a template image, so the system tints it; the engine's state is a small dot.
struct MenuBarLabel: View {
    let state: String
    var body: some View {
        switch state {
        case "generating": Image(systemName: "bolt.fill")
        case "reading": Image(systemName: "bolt.badge.clock.fill")
        case "stopped": Image(systemName: "bolt.slash")
        default: Image(systemName: "bolt")
        }
    }
}

struct AppCommands: Commands {
    let app: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(after: .newItem) {
            Button("New Agent Session…") {
                openWindow(id: "main")
                app.showNewSession = true
            }
            .keyboardShortcut("n")
        }
        CommandGroup(after: .sidebar) {
            ForEach(Array(Section.allCases.enumerated()), id: \.element) { i, s in
                Button(s.title) {
                    openWindow(id: "main")
                    app.selection = .section(s)
                }
                .keyboardShortcut(KeyEquivalent(Character(String(i + 1))))
            }
        }
        CommandMenu("Server") {
            Button("Start") {
                if let p = app.models.defaultPack { app.server.start(pack: p.packArg) }
            }
            .disabled(app.server.isUp || app.models.defaultPack == nil)
            Button("Stop") { Task { await app.server.stop() } }
                .disabled(!app.server.isUp)
            Divider()
            Button("Show Server Log") { NSWorkspace.shared.open(app.server.logURL) }
        }
    }
}

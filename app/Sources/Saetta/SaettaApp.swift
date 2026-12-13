// Saetta.app: one window (sidebar: Server, Models, Monitor, Agents and each agent session), a
// menu bar item, and Settings. Built from the system's components so Liquid Glass comes from
// them (docs: Adopting Liquid Glass): glass only on the controls layer, never on content.
import AppKit
import SwiftUI
import UserNotifications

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

final class AppDelegate: NSObject, NSApplicationDelegate, UNUserNotificationCenterDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        UNUserNotificationCenter.current().delegate = self
        // a write to an agent that just exited fails with EPIPE instead of killing the app
        signal(SIGPIPE, SIG_IGN)
    }

    /// Banners show while Saetta is in front too: Settings decides when to post them.
    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, willPresent notification: UNNotification) async -> UNNotificationPresentationOptions {
        [.banner, .list, .sound]
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    /// Quitting stops the agent sessions the app runs; the server keeps running unless the
    /// user chose otherwise in Settings (it is a separate process, shared with the terminal).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            let app = AppModel.shared
            let unsaved = app.unsavedFiles
            if !unsaved.isEmpty {
                let a = NSAlert()
                a.messageText = unsaved.count == 1 ? "Save the changes to \(unsaved[0].name)?" : "Save the changes to \(unsaved.count) files?"
                a.informativeText = "Your edits are lost if you don't save them."
                a.addButton(withTitle: "Save")
                a.addButton(withTitle: "Cancel")
                a.addButton(withTitle: "Don't Save")
                switch a.runModal() {
                case .alertFirstButtonReturn:
                    let failed = unsaved.filter { !$0.save() }
                    if !failed.isEmpty {
                        let b = NSAlert()
                        b.messageText = failed.count == 1 ? "\(failed[0].name) was not saved" : "\(failed.count) files were not saved"
                        b.informativeText = failed.map { f in
                            "\(f.relativePath): " + (f.changedOnDisk ? "it changed on disk; choose Reload or Keep Mine in its tab" : f.needsUTF8 ? "it needs saving as UTF-8" : f.error ?? "write error")
                        }.joined(separator: "\n") + "\n\nSaetta stays open."
                        b.runModal()
                        return .terminateCancel
                    }
                case .alertThirdButtonReturn: break
                default: return .terminateCancel
                }
            }
            let working = app.sessions.filter { $0.state == .working }
            if !working.isEmpty && Prefs.bool(Prefs.confirmQuit) {
                let a = NSAlert()
                a.messageText = working.count == 1 ? "An agent is still working" : "\(working.count) agents are still working"
                a.informativeText = "Quitting stops " + (working.count == 1 ? "it" : "them") + " in the middle of the turn. The agents save their conversations: the --continue command on the Agents page resumes the latest in your terminal."
                a.addButton(withTitle: "Quit")
                a.addButton(withTitle: "Cancel")
                a.showsSuppressionButton = true
                a.suppressionButton?.title = "Don't ask again"
                let r = a.runModal()
                if a.suppressionButton?.state == .on { UserDefaults.standard.set(false, forKey: Prefs.confirmQuit) }
                if r != .alertFirstButtonReturn { return .terminateCancel }
            }
            app.sessions.forEach { $0.stopNow() }
            app.closeAllTerminals()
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
        CommandGroup(after: .appInfo) {
            Button("Quick Setup…") {
                openWindow(id: "main")
                app.onboardingStep = .welcome
                app.showOnboarding = true
            }
            .disabled(app.showOnboarding || app.showNewSession)
        }
        CommandGroup(after: .newItem) {
            Button("New Agent Session…") {
                openWindow(id: "main")
                app.showNewSession = true
            }
            .keyboardShortcut("n")
            .disabled(app.showOnboarding)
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
            Button("Stop") { app.stopServerAsking() }
                .disabled(!app.server.isUp)
            Divider()
            Button("Show Server Log") { NSWorkspace.shared.open(app.server.logURL) }
        }
    }
}

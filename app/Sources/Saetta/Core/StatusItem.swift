import AppKit
import SwiftUI

/// The menu bar item: the bolt and the popover (MenuBarView). AppKit's NSStatusItem rather than
/// SwiftUI's MenuBarExtra, whose label image changed inside the main window's layout pass while
/// the engine switched between reading and answering: AppKit raised an exception there (a crash
/// on dragging a split divider, macOS 26.7). The image changes here in a run loop callback of the
/// default mode, never inside a layout or a divider drag.
@MainActor
final class StatusItemController: NSObject, NSPopoverDelegate {
    private let app: AppModel
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    private let popover = NSPopover()
    private var shown = ""

    init(app: AppModel) {
        self.app = app
        super.init()
        popover.behavior = .transient
        popover.delegate = self
        popover.contentViewController = NSHostingController(rootView: MenuBarView().environment(app))
        item.button?.target = self
        item.button?.action = #selector(toggle)
        app.closeMenuBar = { [weak self] in self?.popover.performClose(nil) }
        follow()
    }

    @objc private func toggle() {
        guard let b = item.button else { return }
        if popover.isShown { popover.performClose(nil) } else {
            popover.show(relativeTo: b.bounds, of: b, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
        }
    }

    /// The image follows the engine's state: read it, then wait for its next change.
    private func follow() {
        let state = withObservationTracking { app.server.engineState } onChange: { [weak self] in
            RunLoop.main.perform(inModes: [.default]) { MainActor.assumeIsolated { self?.follow() } }
        }
        guard state != shown, let b = item.button else { return }
        shown = state
        let name = switch state {
        case "generating": "bolt.fill"
        case "reading": "bolt.badge.clock.fill"
        case "stopped": "bolt.slash"
        default: "bolt"
        }
        let img = NSImage(systemSymbolName: name, accessibilityDescription: "Saetta")
        img?.isTemplate = true
        b.image = img
    }
}

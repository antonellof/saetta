import SwiftTerm
import SwiftUI

/// A terminal tab's content: the tab's own terminal view (it outlives this SwiftUI view, so the
/// shell and its scrollback stay when the tab is hidden), given the keyboard when it shows.
struct TerminalHost: NSViewRepresentable {
    let tab: TerminalTab
    var focus = true

    func makeNSView(context: Context) -> NSView {
        let box = NSView()
        attach(to: box)
        return box
    }

    func updateNSView(_ box: NSView, context: Context) {
        if tab.view.superview !== box { attach(to: box) }
    }

    private func attach(to box: NSView) {
        box.subviews.forEach { $0.removeFromSuperview() }
        let v = tab.view
        v.removeFromSuperview()
        v.translatesAutoresizingMaskIntoConstraints = false
        box.addSubview(v)
        NSLayoutConstraint.activate([
            v.leadingAnchor.constraint(equalTo: box.leadingAnchor, constant: 8),
            v.trailingAnchor.constraint(equalTo: box.trailingAnchor),
            v.topAnchor.constraint(equalTo: box.topAnchor, constant: 4),
            v.bottomAnchor.constraint(equalTo: box.bottomAnchor),
        ])
        if focus { DispatchQueue.main.async { v.window?.makeFirstResponder(v) } }
    }
}

/// A terminal tab in a pane.
struct TerminalTabView: View {
    let tab: TerminalTab
    var focus = true

    var body: some View {
        TerminalHost(tab: tab, focus: focus)
            .id(tab.id)
            .background(Color(nsColor: .textBackgroundColor))
    }
}

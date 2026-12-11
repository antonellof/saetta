// Draws Saetta.app's icon: the bolt on a deep violet squircle, at every size an .iconset needs.
// usage: swift make_icon.swift <out.iconset>
import AppKit

let out = URL(filePath: CommandLine.arguments[1])
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
for (base, scales) in [(16, [1, 2]), (32, [1, 2]), (128, [1, 2]), (256, [1, 2]), (512, [1, 2])] {
    for s in scales {
        let px = base * s
        let img = NSImage(size: NSSize(width: px, height: px), flipped: false) { r in
            let inset = r.insetBy(dx: r.width * 0.09, dy: r.height * 0.09)
            let path = NSBezierPath(roundedRect: inset, xRadius: inset.width * 0.225, yRadius: inset.width * 0.225)
            NSGradient(colors: [NSColor(red: 0.42, green: 0.25, blue: 0.98, alpha: 1), NSColor(red: 0.16, green: 0.07, blue: 0.45, alpha: 1)])!
                .draw(in: path, angle: -90)
            let cfg = NSImage.SymbolConfiguration(pointSize: inset.width * 0.55, weight: .bold)
                .applying(.init(paletteColors: [NSColor(red: 1, green: 0.84, blue: 0.3, alpha: 1)]))
            if let bolt = NSImage(systemSymbolName: "bolt.fill", accessibilityDescription: nil)?.withSymbolConfiguration(cfg) {
                let b = bolt.size
                bolt.draw(in: NSRect(x: r.midX - b.width / 2, y: r.midY - b.height / 2, width: b.width, height: b.height))
            }
            return true
        }
        let rep = NSBitmapImageRep(data: img.tiffRepresentation!)!
        let name = s == 1 ? "icon_\(base)x\(base).png" : "icon_\(base)x\(base)@2x.png"
        try rep.representation(using: .png, properties: [:])!.write(to: out.appending(path: name))
    }
}

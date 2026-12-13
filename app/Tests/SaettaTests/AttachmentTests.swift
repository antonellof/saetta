import AppKit
import Foundation
import Testing
@testable import Saetta

@MainActor struct AttachmentTests {
    private func png() throws -> URL {
        let img = NSImage(size: NSSize(width: 4, height: 4))
        img.lockFocus(); NSColor.red.setFill(); NSRect(x: 0, y: 0, width: 4, height: 4).fill(); img.unlockFocus()
        let a = try Attachment.save(img, base: "test")
        return a.url
    }

    @Test func promptListsThePaths() throws {
        let u = try png()
        defer { try? FileManager.default.removeItem(at: u) }
        let a = try Attachment.copy(u)
        defer { try? FileManager.default.removeItem(at: a.url) }
        #expect(a.url != u && FileManager.default.fileExists(atPath: a.url.path))
        #expect(a.mime == "image/png")
        #expect(Attachment.prompt("Fix the layout", [a]) == "Fix the layout\n\nAttached image:\n- \(a.url.path)")
        #expect(Attachment.prompt("", [a]).hasPrefix("Attached image:"))
    }

    @Test func imagesGoToAModelThatReadsThem() throws {
        let u = try png()
        defer { try? FileManager.default.removeItem(at: u) }
        let a = Attachment(url: u)
        let s = AgentSession(replaying: .pi)
        s.send("look", images: [a])
        let first = try #require(s.written.last)
        #expect(first["images"] == nil) // text-only model: paths only
        #expect((first["message"] as? String)?.contains(u.path) == true)
        #expect(s.items.last?.images == [u])
        s.ingest(Data(#"{"type":"response","command":"set_model","success":true,"data":{"id":"v","name":"V","provider":"x","input":["text","image"]}}"#.utf8) + [0x0A])
        #expect(s.modelTakesImages)
        s.state = .idle
        s.send("again", images: [a])
        let second = try #require(s.written.last)
        let imgs = try #require(second["images"] as? [[String: Any]])
        #expect(imgs.first?["mimeType"] as? String == "image/png")
        #expect((imgs.first?["data"] as? String)?.isEmpty == false)
    }
}

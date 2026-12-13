import Foundation
import Testing
@testable import Saetta

@MainActor struct SessionNameTests {
    @Test func namesFromTheFirstTaskAndRename() {
        let s = AgentSession(replaying: .pi, folder: URL(filePath: "/tmp/proj"))
        #expect(s.title == "proj" && !s.hasOwnName)
        s.send("/compact")
        #expect(s.title == "proj") // a command does not name the session
        s.send("Fix issue #133: CUDA decode is memory-bound on the GTX card\nmore detail")
        #expect(s.title == "Fix issue #133: CUDA decode is…")
        s.send("Another task")
        #expect(s.title == "Fix issue #133: CUDA decode is…") // only the first names it
        s.rename("  CUDA decode  ")
        #expect(s.title == "CUDA decode")
        s.rename("")
        #expect(s.title == "Fix issue #133: CUDA decode is…") // an empty name goes back to the task's
        #expect(AgentSession.name(fromTask: "short task") == "short task")
        #expect(AgentSession.name(fromTask: "  \n") == nil)
    }
}

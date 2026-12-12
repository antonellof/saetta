import Foundation
import Testing
@testable import Saetta

@Suite struct GitHubTests {
    static let prJSON = """
    {"number":7,"title":"Faster prefill","author":{"login":"octo","id":"x","is_bot":false},"state":"OPEN","url":"https://github.com/o/r/pull/7",
     "updatedAt":"2026-01-02T10:00:00Z","createdAt":"2026-01-01T10:00:00Z","labels":[{"id":"L","name":"perf","color":"a2eeef","description":""}],
     "isDraft":false,"headRefName":"prefill","baseRefName":"main","reviewDecision":"CHANGES_REQUESTED","additions":10,"deletions":2,
     "statusCheckRollup":[
       {"__typename":"CheckRun","name":"build","workflowName":"CI","status":"COMPLETED","conclusion":"SUCCESS","detailsUrl":"https://e/1"},
       {"__typename":"CheckRun","name":"test","workflowName":"CI","status":"IN_PROGRESS","conclusion":"","detailsUrl":"https://e/2"},
       {"__typename":"StatusContext","context":"ci/legacy","state":"SUCCESS","targetUrl":"https://e/3"}],
     "comments":[{"author":{"login":"b"},"body":"second","createdAt":"2026-01-01T12:00:00Z"}],
     "reviews":[{"author":{"login":"c"},"state":"CHANGES_REQUESTED","body":"first","submittedAt":"2026-01-01T11:00:00Z"},
                {"author":{"login":"d"},"state":"COMMENTED","body":"","submittedAt":"2026-01-01T13:00:00Z"}],
     "files":[{"path":"src/a.c","additions":8,"deletions":2},{"path":"b.c","additions":2,"deletions":0}]}
    """

    @Test func decodesAPullRequest() throws {
        let i = try JSONDecoder().decode(GHItem.self, from: Data(Self.prJSON.utf8))
        #expect(i.isPR && i.number == 7 && i.author?.login == "octo")
        #expect(i.labels?.first?.name == "perf")
        #expect(i.files?.count == 2)
        // one check still running and none failing: the set is running
        #expect(i.checks == .pending)
        #expect(i.agentPrompt.contains("gh pr diff 7"))
    }

    @Test func decodesAnIssueAndItsListShape() throws {
        let j = #"[{"number":3,"title":"Crash","author":{"login":"a"},"state":"CLOSED","stateReason":"NOT_PLANNED","url":"u","updatedAt":null,"createdAt":null,"labels":[],"comments":[]}]"#
        let v = try JSONDecoder().decode([GHItem].self, from: Data(j.utf8))
        #expect(v.count == 1 && !v[0].isPR && v[0].stateReason == "NOT_PLANNED")
        #expect(v[0].agentPrompt.hasPrefix("Fix issue #3: Crash"))
    }

    @Test func oneFailureFailsTheChecks() {
        func run(_ status: String?, _ conclusion: String?, state: String? = nil) -> GHItem.Check {
            .init(__typename: nil, name: "x", context: nil, workflowName: nil, status: status, conclusion: conclusion, state: state, detailsUrl: nil, targetUrl: nil)
        }
        #expect(GHChecks.summary([]) == GHChecks.none)
        #expect(GHChecks.summary([run("COMPLETED", "SUCCESS"), run("COMPLETED", "SKIPPED")]) == .passing)
        #expect(GHChecks.summary([run("COMPLETED", "SUCCESS"), run("QUEUED", nil), run("COMPLETED", "TIMED_OUT")]) == .failing)
        #expect(GHChecks.summary([run(nil, nil, state: "PENDING")]) == .pending)
        #expect(GHChecks.summary([run(nil, nil, state: "ERROR")]) == .failing)
    }

    @Test func splitsAPullRequestDiffByFile() {
        let d = """
        diff --git a/src/a.c b/src/a.c
        index 1..2 100644
        --- a/src/a.c
        +++ b/src/a.c
        @@ -1 +1 @@
        -x
        +y
        diff --git a/a.c b/a.c
        @@ -1 +1 @@
        -p
        +q
        """
        let a = GitHubDetail.fileDiff(d, "src/a.c")
        #expect(a.contains("+y") && !a.contains("+q"))
        // "a.c" must not also match "src/a.c"
        let b = GitHubDetail.fileDiff(d, "a.c")
        #expect(b.contains("+q") && !b.contains("+y"))
    }

    @Test func conversationIsInTimeOrderWithoutEmptyComments() throws {
        let i = try JSONDecoder().decode(GHItem.self, from: Data(Self.prJSON.utf8))
        let t = GitHubDetail.timeline(i)
        // the empty COMMENTED review is the line GitHub draws for inline comments: left out
        #expect(t.map(\.body) == ["first", "second"])
        #expect(t[0].review == "CHANGES_REQUESTED")
    }

    @Test func hidesHTMLCommentsLikeGitHub() {
        #expect(GHItem.visible("<!-- template -->\r\nFixes #1\n\n\n\n<!-- a\nb -->Done") == "Fixes #1\n\nDone")
        #expect(GHItem.visible("text <!-- never closed") == "text")
    }

    @Test func pushErrorKeepsTheReason() {
        let err = "To github.com:o/r.git\n ! [rejected]        f -> f (non-fast-forward)\nerror: failed to push some refs\n"
        #expect(GH.reason(err).contains("non-fast-forward"))
        #expect(GH.reason("fatal: no remote\n") == "fatal: no remote")
    }

    @Test func agentPromptNamesTheRepository() throws {
        let i = try JSONDecoder().decode(GHItem.self, from: Data(Self.prJSON.utf8))
        #expect(i.repoName == "o/r")
        #expect(i.agentPrompt.contains("gh pr diff 7 -R o/r"))
    }

    @Test func editCardIsALineDiff() {
        let d = ToolInfo.lineDiff("def f():\n    return 1", "def f():\n    \"\"\"Doc.\"\"\"\n    return 1")
        #expect(d == " def f():\n+    \"\"\"Doc.\"\"\"\n     return 1")
        #expect(ToolInfo.lineDiff("a", "b") == "-a\n+b")
    }

    @MainActor @Test func setupChoiceLastsUntilAnotherPackLoads() throws {
        let d = UserDefaults.standard
        defer { d.removeObject(forKey: Prefs.preferredPack); d.removeObject(forKey: Prefs.preferredPackDate) }
        Prefs.prefer(pack: "demo-pack")
        #expect(ModelsStore.setupChoice == "demo-pack") // chosen after the last load
        let last = CLI.home.appending(path: ".saetta/last-pack").path
        if FileManager.default.fileExists(atPath: last) {
            d.set(0.0, forKey: Prefs.preferredPackDate) // chosen before saetta loaded a pack
            #expect(ModelsStore.setupChoice == nil)
        }
    }

    @Test func durationsAndMemory() {
        #expect(Fmt.duration(5953) == "1h 39m")
        #expect(Fmt.duration(125) == "2m 05s")
        #expect(Fmt.duration(90061) == "1d 1h")
        // memory in the units macOS uses: 128 GiB reads as 128 GB, not 137.44 GB
        #expect(Fmt.memory(128 << 30).hasPrefix("128"))
    }
}

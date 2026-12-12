// The session folder's GitHub repository, for the GitHub pane: its pull requests and issues,
// the pull request of the current branch, and the actions a maintainer takes on them (comment,
// review, merge, close, reopen, check out, create). Everything goes through the GitHub CLI
// (`gh`) with the person's own sign-in: the app keeps no token and talks to no server itself.
import Foundation
import Observation

/// One pull request or issue as `gh ... --json` returns it; the fields a kind lacks stay nil.
struct GHItem: Decodable, Identifiable, Hashable {
    struct Actor: Decodable, Hashable { let login: String }
    struct Label: Decodable, Hashable { let name: String; let color: String? }
    struct Comment: Decodable, Hashable {
        let author: Actor?
        let body: String
        let createdAt: String?
    }
    struct Review: Decodable, Hashable {
        let author: Actor?
        let state: String // APPROVED CHANGES_REQUESTED COMMENTED DISMISSED PENDING
        let body: String
        let submittedAt: String?
    }
    struct FileStat: Decodable, Hashable { let path: String; let additions: Int; let deletions: Int }
    /// A check run (GitHub Actions and apps) or a commit status (older integrations).
    struct Check: Decodable, Hashable {
        let __typename: String?
        let name: String?
        let context: String?
        let workflowName: String?
        let status: String?
        let conclusion: String?
        let state: String?
        let detailsUrl: String?
        let targetUrl: String?

        var title: String { name ?? context ?? "check" }
        var link: URL? { (detailsUrl ?? targetUrl).flatMap(URL.init(string:)) }
        var outcome: GHChecks {
            if let s = state { // StatusContext
                switch s {
                case "SUCCESS": return .passing
                case "PENDING", "EXPECTED": return .pending
                default: return .failing
                }
            }
            if status != nil && status != "COMPLETED" { return .pending }
            switch conclusion ?? "" {
            case "SUCCESS", "NEUTRAL", "SKIPPED": return .passing
            case "": return .pending
            default: return .failing // FAILURE TIMED_OUT CANCELLED ACTION_REQUIRED STARTUP_FAILURE STALE
            }
        }
    }

    let number: Int
    let title: String
    let author: Actor?
    let state: String // OPEN CLOSED MERGED
    let url: String
    let updatedAt: String?
    let createdAt: String?
    var labels: [Label]? = nil
    var body: String? = nil
    var comments: [Comment]? = nil
    var assignees: [Actor]? = nil
    // pull requests only
    var isDraft: Bool? = nil
    var headRefName: String? = nil
    var headRefOid: String? = nil
    var baseRefName: String? = nil
    var reviewDecision: String? = nil
    var statusCheckRollup: [Check]? = nil
    var additions: Int? = nil
    var deletions: Int? = nil
    var reviews: [Review]? = nil
    var files: [FileStat]? = nil
    var mergeable: String? = nil
    var mergeStateStatus: String? = nil
    var stateReason: String? = nil

    var id: Int { number }
    var isPR: Bool { headRefName != nil }
    var checks: GHChecks { GHChecks.summary(statusCheckRollup ?? []) }
}

enum GHChecks: Int, Comparable {
    case none, passing, pending, failing
    static func < (a: GHChecks, b: GHChecks) -> Bool { a.rawValue < b.rawValue }
    /// The worst outcome among the checks: one failure fails the set.
    static func summary(_ cs: [GHItem.Check]) -> GHChecks { cs.map(\.outcome).max() ?? .none }
}

enum GHKind: String { case pr, issue }

@MainActor @Observable
final class GitHubRepo {
    enum Phase: Equatable {
        case loading
        case noCLI
        case signedOut
        case notGitHub(String)
        /// gh answered with an error that is not about the folder (network, rate limit, outage).
        case failed(String)
        case ready
    }
    enum Filter: String, CaseIterable { case open, closed, all }

    let folder: URL
    var phase: Phase = .loading
    var name = "" // owner/repo
    var webURL: URL?
    var defaultBranch = "main"
    var canPush = false
    var hasIssues = true
    var branch: String?
    /// The pull request whose head is the folder's current branch, if any.
    var currentPR: GHItem?
    var prs: [GHItem] = []
    var issues: [GHItem] = []
    var filter: Filter = .open
    var loading = false
    var error: String?
    var details: [String: GHItem] = [:] // "pr:12" -> the item with body, comments, reviews, files
    var diffs: [Int: String] = [:]
    var diffErrors: [Int: String] = [:]
    private var again = false
    /// A development switch: SAETTA_APP_GH_REPO=owner/repo reads that repository instead
    /// of the folder's (to see the pane on a repository with pull requests). Read only.
    private let override = ProcessInfo.processInfo.environment["SAETTA_APP_GH_REPO"]

    init(folder: URL) { self.folder = folder }

    nonisolated static let listFields = "number,title,author,state,url,updatedAt,createdAt,labels"
    nonisolated static let prListFields = listFields + ",isDraft,headRefName,baseRefName,reviewDecision,statusCheckRollup,additions,deletions"
    nonisolated static let issueDetailFields = listFields + ",body,comments,assignees,stateReason"
    nonisolated static let prDetailFields = prListFields + ",body,comments,assignees,reviews,files,mergeable,mergeStateStatus,headRefOid"

    // MARK: reading

    /// Reads the repository again; a call while a read runs makes it run once more after, so
    /// a filter change or an action is never answered with data read before it.
    func refresh() async {
        if loading { again = true; return }
        loading = true
        defer { loading = false }
        repeat {
            again = false
            await readOnce()
        } while again
    }

    private func readOnce() async {
        let dir = folder, over = override
        guard GH.binary != nil else { phase = .noCLI; return }
        if name.isEmpty || phase != .ready {
            let r = await Task.detached { GH.run(dir, ["repo", "view"] + (over.map { [$0] } ?? []) + ["--json", "nameWithOwner,url,defaultBranchRef,viewerPermission,hasIssuesEnabled"]) }.value
            if r.code != 0 {
                let e = r.err.lowercased()
                if e.contains("auth login") || e.contains("not logged") || e.contains("authentication") { phase = .signedOut }
                else if ["no git remote", "none of the git remotes", "not a git repository", "could not resolve to a repository", "no such remote"].contains(where: e.contains) { phase = .notGitHub(GH.firstLine(r.err)) }
                else { phase = .failed(GH.firstLine(r.err)) }
                return
            }
            struct Repo: Decodable {
                struct Ref: Decodable { let name: String }
                let nameWithOwner: String; let url: String; let defaultBranchRef: Ref?
                let viewerPermission: String?; let hasIssuesEnabled: Bool?
            }
            guard let repo = try? JSONDecoder().decode(Repo.self, from: Data(r.out.utf8)) else { phase = .notGitHub("Unexpected answer from gh"); return }
            name = repo.nameWithOwner
            webURL = URL(string: repo.url)
            defaultBranch = repo.defaultBranchRef?.name ?? "main"
            canPush = ["ADMIN", "MAINTAIN", "WRITE"].contains(repo.viewerPermission ?? "")
            hasIssues = repo.hasIssuesEnabled ?? true
        }
        let repo = name, state = filter.rawValue, prFields = Self.prListFields, issueFields = Self.issueDetailFields
        async let prList = Task.detached { GH.run(dir, ["pr", "list", "-R", repo, "--state", state, "--limit", "60", "--json", prFields]) }.value
        async let issueList = Task.detached { GH.run(dir, ["issue", "list", "-R", repo, "--state", state, "--limit", "60", "--json", issueFields]) }.value
        async let local = Task.detached { () -> String? in
            let b = GitChanges.git(dir, ["branch", "--show-current"]).out.trimmingCharacters(in: .whitespacesAndNewlines)
            return b.isEmpty ? nil : b
        }.value
        let (p, i, l) = await (prList, issueList, local)
        var problems: [String] = []
        func decode(_ r: GH.Output) -> [GHItem]? {
            guard r.code == 0 else { problems.append(GH.firstLine(r.err)); return nil }
            do { return try JSONDecoder().decode([GHItem].self, from: Data(r.out.utf8)) }
            catch { problems.append("Could not read gh's answer: \(error.localizedDescription)"); return nil }
        }
        if let v = decode(p) { prs = v }
        if !hasIssues { issues = [] } else if let v = decode(i) { issues = v }
        branch = over == nil ? l : nil
        await findCurrentPR()
        error = problems.first
        phase = .ready
    }

    /// The open pull request from the current branch. Asked of `gh pr view` with no number in
    /// the folder: gh follows the branch's push remote and owner, where a match on the branch
    /// name alone would find strangers' fork pull requests named patch-1 or fix-typo.
    private func findCurrentPR() async {
        guard override == nil, let b = branch, b != defaultBranch else { currentPR = nil; return }
        let dir = folder, fields = Self.prListFields
        let r = await Task.detached { GH.run(dir, ["pr", "view", "--json", fields]) }.value
        let v = r.code == 0 ? try? JSONDecoder().decode(GHItem.self, from: Data(r.out.utf8)) : nil
        currentPR = v?.state == "OPEN" && v?.headRefName == b ? v : nil
    }

    /// The folder's branch now (the agent or a checkout may have moved it since the last read).
    func readBranch() async {
        guard override == nil else { return }
        let dir = folder
        let b = await Task.detached { GitChanges.git(dir, ["branch", "--show-current"]).out.trimmingCharacters(in: .whitespacesAndNewlines) }.value
        branch = b.isEmpty ? nil : b
    }

    func key(_ kind: GHKind, _ n: Int) -> String { "\(kind.rawValue):\(n)" }

    func loadDetail(_ kind: GHKind, _ n: Int) async {
        let dir = folder, repo = name
        let fields = kind == .pr ? Self.prDetailFields : Self.issueDetailFields
        let r = await Task.detached { GH.run(dir, [kind.rawValue, "view", String(n), "-R", repo, "--json", fields]) }.value
        if r.code == 0, let v = try? JSONDecoder().decode(GHItem.self, from: Data(r.out.utf8)) {
            // new commits: the cached diff is of the old head
            if kind == .pr, let old = details[key(kind, n)], old.headRefOid != v.headRefOid { diffs[n] = nil }
            details[key(kind, n)] = v
            // the lists show the same item: keep its row in step with what was just read
            if kind == .pr, let i = prs.firstIndex(where: { $0.number == n }) { prs[i] = v }
            if kind == .issue, let i = issues.firstIndex(where: { $0.number == n }) { issues[i] = v }
            if currentPR?.number == n && kind == .pr { currentPR = v.state == "OPEN" ? v : nil }
        } else if r.code != 0 {
            error = GH.firstLine(r.err)
        }
    }

    func loadDiff(_ n: Int) async {
        let dir = folder, repo = name
        let r = await Task.detached { GH.run(dir, ["pr", "diff", String(n), "-R", repo, "--color", "never"]) }.value
        if r.code == 0 { diffs[n] = r.out; diffErrors[n] = nil }
        else { diffs[n] = ""; diffErrors[n] = GH.firstLine(r.err) } // GitHub refuses diffs over its size limit
    }

    // MARK: actions (each one the person asked for in the pane)

    enum Action {
        case comment(String)
        case approve(String)
        case requestChanges(String)
        case merge(method: String, deleteBranch: Bool) // merge squash rebase
        case close(reason: String?) // issues: "completed" or "not planned"
        case reopen
        case ready
        case checkout
    }

    /// Runs one action; nil on success, else gh's message.
    func perform(_ a: Action, on kind: GHKind, _ n: Int) async -> String? {
        if override != nil { return "Read only: this pane shows \(name) for development." }
        let dir = folder, repo = name
        var args = [kind.rawValue]
        var body: String?
        switch a {
        case .comment(let t): args += ["comment", String(n)]; body = t
        case .approve(let t): args += ["review", String(n), "--approve"]; body = t.isEmpty ? nil : t
        case .requestChanges(let t): args += ["review", String(n), "--request-changes"]; body = t
        case .merge(let m, let del): args += ["merge", String(n), "--\(m)"] + (del ? ["--delete-branch"] : [])
        case .close(let reason): args += ["close", String(n)] + (reason.map { ["--reason", $0] } ?? [])
        case .reopen: args += ["reopen", String(n)]
        case .ready: args += ["ready", String(n)]
        case .checkout: args += ["checkout", String(n)]
        }
        // checkout works on the folder's own clone, so it runs without -R
        if case .checkout = a {} else { args += ["-R", repo] }
        // writes are API calls, bounded so a stalled connection cannot hold the pane; checkout
        // runs git under gh, which stopping gh would not stop, so it runs to the end
        let limit: Double? = if case .checkout = a { nil } else { 180 }
        let r = await Task.detached { GH.run(dir, args, body: body, timeout: limit) }.value
        if r.code != 0 { return GH.firstLine(r.err.isEmpty ? r.out : r.err) }
        if case .checkout = a { await readBranch() }
        await loadDetail(kind, n)
        Task { await refresh() }
        return nil
    }

    /// Creates an issue; returns its number, or the error.
    func createIssue(title: String, body: String) async -> Result<Int, GH.Failure> {
        if override != nil { return .failure(.init("Read only: this pane shows \(name) for development.")) }
        let dir = folder, repo = name
        let r = await Task.detached { GH.run(dir, ["issue", "create", "-R", repo, "--title", title], body: body.isEmpty ? " " : body, timeout: 180) }.value
        return Self.created(r)
    }

    /// Opens a pull request from `from`, the branch the form showed. The folder must still be on
    /// it (the agent may have switched branches while the form was open), and it is never the
    /// base or the default branch, so this never pushes main. The branch is pushed first, always
    /// (a no-op when GitHub has it): an upstream alone does not mean GitHub has the agent's last
    /// commits. When origin is another repository than the base (a fork), the head is named
    /// owner:branch, with the owner as GitHub reports it (it follows transfers and renames).
    func createPR(from: String, title: String, body: String, base: String, draft: Bool) async -> Result<Int, GH.Failure> {
        if override != nil { return .failure(.init("Read only: this pane shows \(name) for development.")) }
        await readBranch()
        guard let b = branch, b == from else { return .failure(.init("The folder is no longer on \(from) (now \(branch ?? "no branch")). Nothing was pushed.")) }
        guard b != base, b != defaultBranch else { return .failure(.init("\(b) is the base branch: switch to a feature branch first. Nothing was pushed.")) }
        let dir = folder, repo = name
        let p = await Task.detached { GH.git(dir, ["push", "-u", "origin", "\(b):refs/heads/\(b)"], timeout: 300) }.value
        if p.code != 0 { return .failure(.init("git push to origin failed: " + GH.reason(p.err))) }
        let headRepo = await Task.detached { () -> String? in
            let url = GH.git(dir, ["remote", "get-url", "origin"], timeout: 30).out.trimmingCharacters(in: .whitespacesAndNewlines)
            let r = GH.run(dir, ["repo", "view", url, "--json", "nameWithOwner", "--jq", ".nameWithOwner"])
            return r.code == 0 ? r.out.trimmingCharacters(in: .whitespacesAndNewlines) : nil
        }.value
        let head = headRepo.flatMap { $0.lowercased() != repo.lowercased() ? $0.split(separator: "/").first.map { "\($0):\(b)" } : nil } ?? b
        let r = await Task.detached {
            GH.run(dir, ["pr", "create", "-R", repo, "--title", title, "--base", base, "--head", head] + (draft ? ["--draft"] : []), body: body.isEmpty ? " " : body, timeout: 180)
        }.value
        let out = Self.created(r)
        await refresh()
        return out
    }

    /// The new item's number from the URL gh prints.
    private static func created(_ r: GH.Output) -> Result<Int, GH.Failure> {
        guard r.code == 0 else { return .failure(.init(GH.firstLine(r.err))) }
        let url = r.out.split(separator: "\n").last { $0.hasPrefix("https://") } ?? ""
        return .success(Int(url.split(separator: "/").last ?? "") ?? 0)
    }

    /// The commits on the current branch not yet in the base, oldest first, to fill a new pull
    /// request's title and description.
    func commitsAhead(of base: String) async -> [String] {
        let dir = folder
        return await Task.detached {
            for ref in ["origin/\(base)", base] {
                let r = GitChanges.git(dir, ["log", "--reverse", "--format=%s", "\(ref)..HEAD"])
                if r.code == 0 { return r.out.split(separator: "\n").map(String.init) }
            }
            return []
        }.value
    }
}

/// The GitHub CLI, found on the login shell's PATH.
enum GH {
    struct Output: Sendable { let out: String; let err: String; let code: Int32 }
    struct Failure: Error, Sendable { let message: String; init(_ m: String) { message = m } }

    /// Looked up again on each use until found, so "Check Again" sees a gh installed after launch.
    nonisolated(unsafe) private static var found: URL?
    private static let lock = NSLock()
    static var binary: URL? {
        lock.lock(); defer { lock.unlock() }
        if let found { return found }
        let dirs = CLI.loginPath.split(separator: ":").map(String.init) + ["/opt/homebrew/bin", "/usr/local/bin"]
        found = dirs.map { URL(filePath: $0).appending(path: "gh") }.first { FileManager.default.isExecutableFile(atPath: $0.path) }
        return found
    }

    /// The line of git's or gh's error output that says why: a rejected push names the
    /// remote on its first line and the reason after.
    static func reason(_ err: String) -> String {
        let lines = err.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        return lines.first { $0.hasPrefix("!") || $0.hasPrefix("error:") || $0.hasPrefix("fatal:") || $0.contains("rejected") } ?? firstLine(err)
    }

    /// git with the login shell's PATH (pre-push hooks need Homebrew's tools) and its errors kept.
    nonisolated static func git(_ dir: URL, _ args: [String], timeout: Double?) -> Output {
        exec(URL(filePath: "/usr/bin/git"), dir, ["-c", "color.ui=never"] + args, body: nil, timeout: timeout)
    }

    static func firstLine(_ s: String) -> String {
        let l = s.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.first { !$0.isEmpty } ?? ""
        return l.isEmpty ? "gh failed" : l
    }

    /// Runs gh in dir. A body goes through a temporary file (--body-file), stderr through
    /// another, so no pipe can fill while the output is read. Stops it after 60 seconds.
    nonisolated static func run(_ dir: URL, _ args: [String], body: String? = nil, timeout: Double? = 60) -> Output {
        guard let gh = binary else { return Output(out: "", err: "gh not found", code: 127) }
        return exec(gh, dir, args, body: body, timeout: timeout)
    }

    nonisolated private static func exec(_ tool: URL, _ dir: URL, _ args: [String], body: String?, timeout: Double?) -> Output {
        let tmp = FileManager.default.temporaryDirectory
        let errURL = tmp.appending(path: "saetta-gh-\(UUID().uuidString).err")
        FileManager.default.createFile(atPath: errURL.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: errURL) }
        var full = args
        var bodyURL: URL?
        if let body {
            let u = tmp.appending(path: "saetta-gh-\(UUID().uuidString).md")
            try? Data(body.utf8).write(to: u)
            bodyURL = u
            full += ["--body-file", u.path]
        }
        defer { if let bodyURL { try? FileManager.default.removeItem(at: bodyURL) } }
        let p = Process()
        p.executableURL = tool
        p.arguments = full
        p.currentDirectoryURL = dir
        var env = CLI.environment
        env["GH_PROMPT_DISABLED"] = "1"
        env["GH_NO_UPDATE_NOTIFIER"] = "1"
        env["NO_COLOR"] = "1"
        env["GH_PAGER"] = "cat"
        p.environment = env
        let out = Pipe()
        p.standardOutput = out
        p.standardError = try? FileHandle(forWritingTo: errURL)
        p.standardInput = FileHandle.nullDevice
        do { try p.run() } catch { return Output(out: "", err: error.localizedDescription, code: 127) }
        // reads only: a write runs to the end, since stopping gh would not stop its git child
        let timer = DispatchWorkItem { if p.isRunning { p.terminate() } }
        if let timeout { DispatchQueue.global().asyncAfter(deadline: .now() + timeout, execute: timer) }
        let d = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        timer.cancel()
        let e = (try? String(contentsOf: errURL, encoding: .utf8)) ?? ""
        return Output(out: String(decoding: d, as: UTF8.self), err: e, code: p.terminationStatus)
    }
}

extension GHItem {
    /// Markdown as GitHub shows it: without HTML comments (pull request templates are full
    /// of them) and with Windows line ends made plain.
    static func visible(_ md: String) -> String {
        var s = md.replacingOccurrences(of: "\r\n", with: "\n")
        while let a = s.range(of: "<!--") {
            let b = s.range(of: "-->", range: a.upperBound..<s.endIndex)
            s.removeSubrange(a.lowerBound..<(b?.upperBound ?? s.endIndex))
        }
        return s.replacingOccurrences(of: "\n{3,}", with: "\n\n", options: .regularExpression).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// "3 h ago" from GitHub's ISO 8601 time.
    static func ago(_ iso: String?) -> String {
        guard let iso, let d = ISO8601DateFormatter().date(from: iso) else { return "" }
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .abbreviated
        return f.localizedString(for: d, relativeTo: .now)
    }

    /// owner/repo, from the item's URL.
    var repoName: String { URL(string: url).map { $0.pathComponents.dropFirst().prefix(2).joined(separator: "/") } ?? "" }

    /// What to hand the agent: the item as a task, with its link.
    var agentPrompt: String {
        let text = Self.visible(body ?? "")
        if isPR {
            return "Review pull request #\(number) (\(headRefName ?? "") into \(baseRefName ?? "")): \(title)\n\(url)\n\n"
                + (text.isEmpty ? "" : text + "\n\n")
                + "Read its diff with `gh pr diff \(number) -R \(repoName)` and report problems with file and line."
        }
        return "Fix issue #\(number): \(title)\n\(url)\n\n" + (text.isEmpty ? "" : text + "\n\n")
            + "Find the cause in this repository, make the change, and say what you changed."
    }
}

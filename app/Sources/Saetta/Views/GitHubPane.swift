import SwiftUI

/// The folder's GitHub repository beside the session: pull requests and issues, the pull
/// request of the branch the agent works on, and the maintainer's actions on each (review,
/// comment, merge, close, check out, hand to the agent). Runs on the GitHub CLI's sign-in.
struct GitHubPane: View {
    let github: GitHubRepo
    let session: AgentSession
    @AppStorage("githubTab") private var tab = "pr"
    @AppStorage("terminalApp") private var terminalApp = "Terminal"
    @State private var query = ""
    @State private var open: Ref?
    @State private var newIssue = false
    @State private var newPR = false

    struct Ref: Hashable { let kind: GHKind; let number: Int }

    var body: some View {
        Group {
            switch github.phase {
            case .loading:
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            case .noCLI:
                setup(title: "GitHub CLI not found", icon: "terminal",
                      text: "Pull requests and issues come from the GitHub CLI. Install it, then sign in:",
                      command: "brew install gh && gh auth login")
            case .signedOut:
                setup(title: "Sign in to GitHub", icon: "person.crop.circle.badge.questionmark",
                      text: "The GitHub CLI is installed but not signed in. Sign in once in your terminal:",
                      command: "gh auth login")
            case .notGitHub(let why):
                ContentUnavailableView {
                    Label("No GitHub repository", systemImage: "arrow.triangle.pull")
                } description: {
                    Text("This folder has no remote on GitHub.\n") + Text(why).font(.caption)
                } actions: {
                    Button("Try Again") { Task { github.phase = .loading; await github.refresh() } }
                }
            case .failed(let why):
                ContentUnavailableView {
                    Label("GitHub did not answer", systemImage: "wifi.exclamationmark")
                } description: {
                    Text(why)
                } actions: {
                    Button("Try Again") { Task { github.phase = .loading; await github.refresh() } }
                }
            case .ready:
                if let open {
                    GitHubDetail(github: github, session: session, kind: open.kind, number: open.number) { self.open = nil }
                        .id(open)
                } else {
                    list
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .task(id: session.folder) {
            // the pane follows the repository while it is shown: once a minute, and when the
            // app comes forward (people merge and comment on github.com)
            while !Task.isCancelled {
                await github.refresh()
                try? await Task.sleep(for: .seconds(60))
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            Task { await github.refresh() }
        }
        .onAppear {
            // SAETTA_APP_GH_OPEN=pr:12 or issue:3 opens that item (development)
            if let o = ProcessInfo.processInfo.environment["SAETTA_APP_GH_OPEN"], open == nil {
                let p = o.split(separator: ":")
                if p.count >= 2, let k = GHKind(rawValue: String(p[0])), let n = Int(p[1]) { open = Ref(kind: k, number: n) }
            }
        }
        .sheet(isPresented: $newIssue) {
            NewIssueSheet(github: github) { n in tab = "issue"; open = Ref(kind: .issue, number: n) }
        }
        .sheet(isPresented: $newPR) {
            NewPRSheet(github: github) { n in tab = "pr"; open = Ref(kind: .pr, number: n) }
        }
    }

    private func setup(title: String, icon: String, text: String, command: String) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(title, systemImage: icon).font(.headline)
            Text(text).font(.callout).foregroundStyle(.secondary)
            CommandBox(command: command)
            HStack {
                Button("Open in \(terminalApp)") { try? TerminalLauncher.run(command, in: session.folder, app: terminalApp) }
                Spacer()
                Button("Check Again") { Task { github.phase = .loading; await github.refresh() } }
            }
        }
        .padding(16)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    // MARK: list

    private var items: [GHItem] {
        let all = tab == "pr" ? github.prs : github.issues
        let q = query.trimmingCharacters(in: .whitespaces).lowercased()
        guard !q.isEmpty else { return all }
        let n = Int(q.hasPrefix("#") ? String(q.dropFirst()) : q)
        return all.filter { i in
            i.number == n || i.title.lowercased().contains(q) || (i.author?.login.lowercased().contains(q) ?? false)
                || (i.labels ?? []).contains { $0.name.lowercased().contains(q) } || (i.headRefName?.lowercased().contains(q) ?? false)
        }
    }

    private var list: some View {
        VStack(spacing: 0) {
            header
            if let b = github.branch, b != github.defaultBranch { branchCard(b) }
            VStack(spacing: 8) {
                Picker("Show", selection: $tab) {
                    Text(github.prs.isEmpty ? "Pull Requests" : "Pull Requests \(github.prs.count)").tag("pr")
                    Text(github.issues.isEmpty ? "Issues" : "Issues \(github.issues.count)").tag("issue")
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                HStack(spacing: 6) {
                    TextField("Filter by title, #number, author, label", text: $query)
                        .textFieldStyle(.roundedBorder)
                    Picker("State", selection: Binding(get: { github.filter }, set: { v in github.filter = v; Task { await github.refresh() } })) {
                        Text("Open").tag(GitHubRepo.Filter.open)
                        Text("Closed").tag(GitHubRepo.Filter.closed)
                        Text("All").tag(GitHubRepo.Filter.all)
                    }
                    .labelsHidden()
                    .fixedSize()
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            if let e = github.error {
                Label(e, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption).foregroundStyle(.orange).lineLimit(2)
                    .padding(.horizontal, 12).padding(.bottom, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            Divider()
            if tab == "issue" && !github.hasIssues {
                ContentUnavailableView("Issues are off", systemImage: "smallcircle.filled.circle",
                                       description: Text("This repository has issues turned off on GitHub."))
            } else if items.isEmpty {
                ContentUnavailableView(emptyTitle, systemImage: tab == "pr" ? "arrow.triangle.pull" : "smallcircle.filled.circle",
                                       description: Text(query.isEmpty ? emptyHint : "Nothing matches \u{201C}\(query)\u{201D}."))
            } else {
                List(items) { i in
                    Button { open = Ref(kind: tab == "pr" ? .pr : .issue, number: i.number) } label: { GHRow(item: i) }
                        .buttonStyle(.plain)
                        .contextMenu { rowMenu(i) }
                }
                .listStyle(.plain)
                .scrollContentBackground(.hidden)
            }
        }
    }

    private var emptyTitle: String {
        let what = tab == "pr" ? "pull requests" : "issues"
        return switch github.filter { case .open: "No open \(what)"; case .closed: "No closed \(what)"; case .all: "No \(what)" }
    }
    private var emptyHint: String {
        tab == "pr" ? "Pull requests on \(github.name) show here, with their checks and reviews."
            : "Issues on \(github.name) show here. Hand one to the agent from its page."
    }

    private var header: some View {
        HStack(spacing: 6) {
            Image(systemName: "arrow.triangle.pull").foregroundStyle(.secondary)
            Button(github.name) { if let u = github.webURL { NSWorkspace.shared.open(u) } }
                .buttonStyle(.plain)
                .font(.headline)
                .lineLimit(1)
                .help("Open \(github.name) on GitHub")
            Spacer()
            Button {
                Task { await github.refresh() }
            } label: {
                if github.loading { ProgressView().controlSize(.mini) } else { Image(systemName: "arrow.clockwise") }
            }
            .buttonStyle(.borderless)
            .help("Refresh")
            Menu {
                Button("New Issue…") { newIssue = true }.disabled(!github.hasIssues)
                Button("Create Pull Request…") { newPR = true }
                    .disabled(github.branch == nil || github.branch == github.defaultBranch || github.currentPR != nil)
                Divider()
                if let u = github.webURL {
                    Button("Open Repository on GitHub") { NSWorkspace.shared.open(u) }
                    Button("Open Pull Requests on GitHub") { NSWorkspace.shared.open(u.appending(path: "pulls")) }
                    Button("Open Issues on GitHub") { NSWorkspace.shared.open(u.appending(path: "issues")) }
                }
            } label: {
                Image(systemName: "plus")
            }
            .menuStyle(.button)
            .buttonStyle(.borderless)
            .fixedSize()
            .help("New issue or pull request")
        }
        .padding(.horizontal, 12)
        .padding(.top, 10)
        .padding(.bottom, 4)
    }

    /// The branch the folder is on, and its pull request or a way to open one.
    private func branchCard(_ b: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Image(systemName: "arrow.triangle.branch").font(.caption)
                Text(b).font(.caption.monospaced()).lineLimit(1).truncationMode(.middle)
                Spacer()
            }
            .foregroundStyle(.secondary)
            if let pr = github.currentPR {
                Button { open = Ref(kind: .pr, number: pr.number) } label: { GHRow(item: pr, compact: true) }
                    .buttonStyle(.plain)
            } else {
                HStack {
                    Text("No pull request for this branch").font(.callout)
                    Spacer()
                    Button("Create…") { newPR = true }.controlSize(.small)
                }
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 10))
        .padding(.horizontal, 12)
        .padding(.top, 4)
    }

    @ViewBuilder private func rowMenu(_ i: GHItem) -> some View {
        Button("Open") { open = Ref(kind: i.isPR ? .pr : .issue, number: i.number) }
        Button("Open on GitHub") { if let u = URL(string: i.url) { NSWorkspace.shared.open(u) } }
        if session.isRunning {
            Button(i.isPR ? "Ask Agent to Review" : "Ask Agent to Fix") { session.composerInsert = i.agentPrompt }
        }
        Divider()
        Button("Copy Link") { Pasteboard.copy(i.url) }
        Button("Copy Number") { Pasteboard.copy("#\(i.number)") }
        if i.isPR, let h = i.headRefName { Button("Copy Branch Name") { Pasteboard.copy(h) } }
    }
}

// MARK: rows and marks

struct GHRow: View {
    let item: GHItem
    var compact = false
    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            GHStateIcon(item: item).padding(.top, 1)
            VStack(alignment: .leading, spacing: 3) {
                Text(item.title).font(.callout.weight(.medium)).lineLimit(compact ? 1 : 2)
                HStack(spacing: 4) {
                    Text(verbatim: "#\(item.number)").monospacedDigit()
                    if let a = item.author { Text("· \(a.login)") }
                    Text("· \(GHItem.ago(item.updatedAt))")
                    if item.isDraft == true { Text("· Draft") }
                }
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                if !compact, let ls = item.labels, !ls.isEmpty {
                    FlowRow(spacing: 4) { ForEach(ls, id: \.self) { GHLabelChip(label: $0) } }
                }
            }
            Spacer(minLength: 4)
            VStack(alignment: .trailing, spacing: 4) {
                if item.isPR { GHChecksIcon(checks: item.checks) }
                if let d = item.reviewDecision { GHReviewIcon(decision: d) }
                if let n = item.comments?.count, n > 0 {
                    Label("\(n)", systemImage: "bubble.left").labelStyle(.titleAndIcon).font(.caption2).foregroundStyle(.secondary)
                }
            }
        }
        .padding(.vertical, 3)
        .contentShape(.rect)
        .help(item.title)
    }
}

struct GHStateIcon: View {
    let item: GHItem
    var body: some View {
        Image(systemName: symbol).foregroundStyle(color).font(.system(size: 13, weight: .semibold)).frame(width: 16)
            .help(label)
    }
    private var symbol: String {
        if item.isPR { return item.state == "MERGED" ? "arrow.triangle.merge" : item.state == "CLOSED" ? "xmark.circle" : "arrow.triangle.pull" }
        return item.state == "OPEN" ? "smallcircle.filled.circle" : item.stateReason == "NOT_PLANNED" ? "slash.circle" : item.stateReason == "DUPLICATE" ? "square.on.square" : "checkmark.circle"
    }
    var color: Color { GHStateIcon.color(item) }
    static func color(_ i: GHItem) -> Color {
        switch i.state {
        case "OPEN": i.isDraft == true ? .secondary : .gitAdded
        case "MERGED": .purple
        default: i.isPR ? .gitRemoved : (i.stateReason == "NOT_PLANNED" || i.stateReason == "DUPLICATE" ? .secondary : .purple)
        }
    }
    private var label: String {
        switch item.state {
        case "OPEN": item.isDraft == true ? "Draft" : "Open"
        case "MERGED": "Merged"
        default: item.isPR ? "Closed" : item.stateReason == "NOT_PLANNED" ? "Closed as not planned" : item.stateReason == "DUPLICATE" ? "Closed as duplicate" : "Closed as completed"
        }
    }
    var title: String { label }
}

struct GHChecksIcon: View {
    let checks: GHChecks
    var body: some View {
        switch checks {
        case .none: EmptyView()
        case .passing: Image(systemName: "checkmark").foregroundStyle(Color.gitAdded).help("Checks passing")
        case .pending: Image(systemName: "circle.dotted").foregroundStyle(Color.gitModified).help("Checks running")
        case .failing: Image(systemName: "xmark").foregroundStyle(Color.gitRemoved).help("Checks failing")
        }
    }
}

struct GHReviewIcon: View {
    let decision: String
    var body: some View {
        switch decision {
        case "APPROVED": Image(systemName: "checkmark.seal.fill").foregroundStyle(Color.gitAdded).font(.caption).help("Approved")
        case "CHANGES_REQUESTED": Image(systemName: "exclamationmark.bubble.fill").foregroundStyle(Color.gitRemoved).font(.caption).help("Changes requested")
        case "REVIEW_REQUIRED": Image(systemName: "eye").foregroundStyle(.secondary).font(.caption).help("Review required")
        default: EmptyView()
        }
    }
}

struct GHLabelChip: View {
    let label: GHItem.Label
    var body: some View {
        let c = Color(hex: label.color ?? "888888")
        Text(label.name)
            .font(.caption2.weight(.medium))
            .lineLimit(1)
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(c.opacity(0.22), in: .capsule)
            .overlay(Capsule().strokeBorder(c.opacity(0.6), lineWidth: 0.5))
    }
}

extension Color {
    /// A GitHub label color ("a2eeef").
    init(hex: String) {
        let v = UInt32(hex, radix: 16) ?? 0x888888
        self.init(red: Double((v >> 16) & 0xff) / 255, green: Double((v >> 8) & 0xff) / 255, blue: Double(v & 0xff) / 255)
    }
}

// MARK: detail

struct GitHubDetail: View {
    let github: GitHubRepo
    let session: AgentSession
    let kind: GHKind
    let number: Int
    let back: () -> Void
    @State private var reply = ""
    @State private var busy = false
    @State private var message: (text: String, ok: Bool)?
    @State private var confirm: Pending?
    @State private var showFiles = false
    @State private var openFiles: Set<String> = []

    enum Pending: Identifiable {
        case merge(String), close, checkout
        var id: String { switch self { case .merge(let m): "merge-\(m)"; case .close: "close"; case .checkout: "checkout" } }
    }

    private var item: GHItem? {
        github.details[github.key(kind, number)] ?? (kind == .pr ? github.prs : github.issues).first { $0.number == number }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                Button(action: back) {
                    Label(kind == .pr ? "Pull Requests" : "Issues", systemImage: "chevron.left")
                }
                .buttonStyle(.borderless)
                .keyboardShortcut("[", modifiers: .command)
                Spacer()
                if busy { ProgressView().controlSize(.mini) }
                if let i = item {
                    Menu {
                        Button("Open on GitHub") { if let u = URL(string: i.url) { NSWorkspace.shared.open(u) } }
                        Button("Copy Link") { Pasteboard.copy(i.url) }
                        if kind == .pr {
                            Button("Copy Checkout Command") { Pasteboard.copy("gh pr checkout \(number)") }
                        }
                        Divider()
                        Button("Reload") { github.diffs[number] = nil; Task { await github.loadDetail(kind, number); if showFiles { await github.loadDiff(number) } } }
                    } label: { Image(systemName: "ellipsis.circle") }
                        .menuStyle(.button).buttonStyle(.borderless).fixedSize()
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            Divider()
            if let i = item {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        summary(i)
                        actions(i)
                        if let m = message {
                            Label(m.text, systemImage: m.ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                                .font(.caption).foregroundStyle(m.ok ? Color.gitAdded : .orange)
                                .textSelection(.enabled)
                        }
                        if kind == .pr {
                            checks(i)
                            files(i)
                        }
                        description(i)
                        conversation(i)
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                Divider()
                composer(i)
            } else {
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .task {
            await github.loadDetail(kind, number)
            // SAETTA_APP_GH_OPEN=pr:12:files also opens its files and the first diff (development)
            if ProcessInfo.processInfo.environment["SAETTA_APP_GH_OPEN"]?.hasSuffix(":files") == true, let f = item?.files?.first {
                showFiles = true
                openFiles.insert(f.path)
            }
        }
        .confirmationDialog(confirmTitle, isPresented: Binding(get: { confirm != nil }, set: { if !$0 { confirm = nil } }), presenting: confirm) { p in
            switch p {
            case .merge(let m):
                Button(mergeTitle(m)) { run(.merge(method: m, deleteBranch: false)) }
                Button("\(mergeTitle(m)), Delete Branch") { run(.merge(method: m, deleteBranch: true)) }
            case .close:
                Button("Close Pull Request", role: .destructive) { run(.close(reason: nil)) }
            case .checkout:
                Button("Check Out") { run(.checkout) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { p in
            switch p {
            case .merge: Text("Merges #\(number) (\(item?.headRefName ?? "")) into \(item?.baseRefName ?? "its base") on GitHub. Deleting the branch removes it from GitHub.")
            case .close: Text("Closes #\(number) without merging. It can be reopened.")
            case .checkout:
                Text("Switches this session's folder to \(item?.headRefName ?? "the branch") of #\(number). Uncommitted changes in the folder move with it, and the agent then works on that branch."
                     + (session.state == .working ? " The agent is working now: its next edits land on the new branch." : ""))
            }
        }
    }

    private var confirmTitle: String {
        switch confirm {
        case .merge: "Merge pull request #\(number)?"
        case .close: "Close pull request #\(number)?"
        case .checkout: "Check out pull request #\(number)?"
        case nil: ""
        }
    }
    private func mergeTitle(_ m: String) -> String {
        switch m { case "squash": "Squash and Merge"; case "rebase": "Rebase and Merge"; default: "Create a Merge Commit" }
    }

    private func summary(_ i: GHItem) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            (Text(i.title).font(.title3.weight(.semibold))
                + Text(verbatim: "  #\(i.number)").font(.title3).foregroundStyle(.secondary))
                .textSelection(.enabled)
            HStack(spacing: 6) {
                let st = GHStateIcon(item: i)
                Label(st.title, systemImage: "circle.fill").labelStyle(.titleOnly)
                    .font(.caption.weight(.semibold)).foregroundStyle(.white)
                    .padding(.horizontal, 8).padding(.vertical, 2)
                    .background(GHStateIcon.color(i), in: .capsule)
                Text("\(i.author?.login ?? "someone") opened \(GHItem.ago(i.createdAt))")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            if i.isPR {
                HStack(spacing: 4) {
                    Text(i.headRefName ?? "").font(.caption.monospaced()).lineLimit(1).truncationMode(.middle)
                    Image(systemName: "arrow.right").font(.caption2)
                    Text(i.baseRefName ?? "").font(.caption.monospaced()).lineLimit(1)
                    Spacer(minLength: 6)
                    if let a = i.additions, let d = i.deletions { DiffStat(added: a, removed: d).layoutPriority(1) }
                }
                .foregroundStyle(.secondary)
                if i.state == "OPEN", let m = mergeNote(i) {
                    Label(m.text, systemImage: m.icon).font(.caption).foregroundStyle(m.color)
                }
            }
            if let ls = i.labels, !ls.isEmpty {
                FlowRow(spacing: 4) { ForEach(ls, id: \.self) { GHLabelChip(label: $0) } }
            }
            if let a = i.assignees, !a.isEmpty {
                Text("Assigned to " + a.map(\.login).joined(separator: ", ")).font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func mergeNote(_ i: GHItem) -> (text: String, icon: String, color: Color)? {
        if i.mergeable == "CONFLICTING" { return ("Has conflicts with \(i.baseRefName ?? "the base")", "exclamationmark.triangle.fill", .gitRemoved) }
        switch i.mergeStateStatus {
        case "CLEAN": return ("Ready to merge", "checkmark.circle.fill", .gitAdded)
        case "BLOCKED": return ("Merging is blocked (required reviews or checks)", "lock.fill", .gitModified)
        case "BEHIND": return ("Behind \(i.baseRefName ?? "the base"): update the branch first", "arrow.down.circle", .gitModified)
        case "UNSTABLE": return ("Mergeable, with failing checks", "exclamationmark.circle", .gitModified)
        case "DRAFT": return ("Draft: mark it ready to merge", "pencil.circle", .secondary)
        default: return nil
        }
    }

    @ViewBuilder private func actions(_ i: GHItem) -> some View {
        let open = i.state == "OPEN"
        FlowRow(spacing: 6) {
            if session.isRunning && open {
                Button {
                    session.composerInsert = i.agentPrompt
                } label: {
                    Label(i.isPR ? "Ask Agent to Review" : "Ask Agent to Fix", systemImage: "sparkles")
                }
                .buttonStyle(.borderedProminent)
                .help("Put this \(i.isPR ? "pull request" : "issue") in the composer, to read and send")
            }
            if i.isPR && open {
                Button("Check Out") { confirm = .checkout }
                    .help("Switch this folder to the pull request's branch (gh pr checkout)")
                if i.isDraft == true {
                    Button("Ready for Review") { run(.ready) }
                } else if github.canPush {
                    Menu("Merge") {
                        Button("Squash and Merge") { confirm = .merge("squash") }
                        Button("Create a Merge Commit") { confirm = .merge("merge") }
                        Button("Rebase and Merge") { confirm = .merge("rebase") }
                    }
                    .fixedSize()
                    .disabled(i.mergeable == "CONFLICTING")
                }
                Button("Close") { confirm = .close }
            } else if !i.isPR && open {
                Menu("Close") {
                    Button("Close as Completed") { run(.close(reason: "completed")) }
                    Button("Close as Not Planned") { run(.close(reason: "not planned")) }
                }
                .fixedSize()
            } else if i.state == "CLOSED" {
                Button("Reopen") { run(.reopen) }
            }
        }
        .controlSize(.small)
        .disabled(busy)
    }

    @ViewBuilder private func checks(_ i: GHItem) -> some View {
        let cs = i.statusCheckRollup ?? []
        if !cs.isEmpty {
            let failing = cs.filter { $0.outcome == .failing }.count
            let pending = cs.filter { $0.outcome == .pending }.count
            let passing = cs.count - failing - pending
            DisclosureGroup {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(cs.sorted { $0.outcome > $1.outcome }, id: \.self) { c in
                        Button {
                            if let u = c.link { NSWorkspace.shared.open(u) }
                        } label: {
                            HStack(spacing: 6) {
                                GHChecksIcon(checks: c.outcome).font(.caption).frame(width: 14)
                                Text(c.title).font(.caption).lineLimit(1)
                                if let w = c.workflowName, !w.isEmpty { Text(w).font(.caption).foregroundStyle(.tertiary).lineLimit(1) }
                                Spacer()
                                if c.link != nil { Image(systemName: "arrow.up.right.square").font(.caption2).foregroundStyle(.tertiary) }
                            }
                            .contentShape(.rect)
                        }
                        .buttonStyle(.plain)
                        .help(c.link == nil ? c.title : "Open the check's details")
                    }
                }
                .padding(.top, 4)
            } label: {
                HStack(spacing: 6) {
                    GHChecksIcon(checks: i.checks)
                    Text("Checks").font(.callout.weight(.semibold))
                    Text([failing > 0 ? "\(failing) failing" : nil, pending > 0 ? "\(pending) running" : nil, passing > 0 ? "\(passing) passing" : nil]
                        .compactMap { $0 }.joined(separator: ", "))
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    @ViewBuilder private func description(_ i: GHItem) -> some View {
        let b = GHItem.visible(i.body ?? "")
        VStack(alignment: .leading, spacing: 6) {
            if b.isEmpty {
                Text("No description").font(.callout).foregroundStyle(.secondary).italic()
            } else {
                MarkdownText(text: b).textSelection(.enabled)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.35), in: .rect(cornerRadius: 10))
    }

    @ViewBuilder private func files(_ i: GHItem) -> some View {
        if let fs = i.files, !fs.isEmpty {
            DisclosureGroup(isExpanded: $showFiles) {
                VStack(alignment: .leading, spacing: 2) {
                    if github.diffs[number] == nil { ProgressView().controlSize(.small).padding(6) }
                    ForEach(fs, id: \.self) { f in
                        DisclosureGroup(isExpanded: Binding(get: { openFiles.contains(f.path) }, set: { v in if v { openFiles.insert(f.path) } else { openFiles.remove(f.path) } })) {
                            let d = Self.fileDiff(github.diffs[number] ?? "", f.path)
                            if d.isEmpty {
                                Text(github.diffs[number] == nil ? "Loading…" : github.diffErrors[number].map { "GitHub did not return the diff: \($0)" } ?? "No text diff")
                                    .font(.caption).foregroundStyle(.secondary).padding(6)
                            } else {
                                ScrollView(.horizontal) { DiffView(diff: d, maxLines: 1500, framed: true) }
                            }
                        } label: {
                            HStack(spacing: 6) {
                                Text((f.path as NSString).lastPathComponent).font(.caption).lineLimit(1)
                                Text((f.path as NSString).deletingLastPathComponent).font(.caption2).foregroundStyle(.tertiary).lineLimit(1).truncationMode(.head)
                                Spacer(minLength: 4)
                                DiffStat(added: f.additions, removed: f.deletions)
                            }
                            .help(f.path)
                        }
                    }
                }
                .padding(.top, 4)
            } label: {
                HStack(spacing: 6) {
                    Text("Files changed").font(.callout.weight(.semibold))
                    Text("\(fs.count)").font(.caption).foregroundStyle(.secondary)
                }
            }
            // keyed on the cache too: a diff dropped for new commits loads again while open
            .task(id: "\(showFiles) \(github.diffs[number] == nil)") { if showFiles && github.diffs[number] == nil { await github.loadDiff(number) } }
        }
    }

    /// One file's part of `gh pr diff`.
    static func fileDiff(_ all: String, _ path: String) -> String {
        var out: [Substring] = []
        var inFile = false
        for l in all.split(separator: "\n", omittingEmptySubsequences: false) {
            if l.hasPrefix("diff --git ") { inFile = l.hasSuffix(" b/\(path)") }
            if inFile { out.append(l) }
        }
        return out.joined(separator: "\n")
    }

    /// Comments and reviews in time order, as on the pull request's page.
    @ViewBuilder private func conversation(_ i: GHItem) -> some View {
        let entries = Self.timeline(i)
        if !entries.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                Text("Conversation").font(.callout.weight(.semibold))
                ForEach(entries.indices, id: \.self) { n in
                    let e = entries[n]
                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 6) {
                            Text(e.author).font(.caption.weight(.semibold))
                            if let r = e.review { reviewChip(r) }
                            Text(GHItem.ago(e.when)).font(.caption).foregroundStyle(.secondary)
                            Spacer()
                        }
                        if !e.body.isEmpty { MarkdownText(text: GHItem.visible(e.body)).textSelection(.enabled) }
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.quaternary.opacity(0.25), in: .rect(cornerRadius: 8))
                }
            }
        }
    }

    struct Entry { let author: String; let when: String?; let body: String; let review: String? }
    static func timeline(_ i: GHItem) -> [Entry] {
        var e = (i.comments ?? []).map { Entry(author: $0.author?.login ?? "ghost", when: $0.createdAt, body: $0.body.trimmingCharacters(in: .whitespacesAndNewlines), review: nil) }
        e += (i.reviews ?? []).filter { $0.state != "PENDING" && !($0.state == "COMMENTED" && $0.body.isEmpty) }
            .map { Entry(author: $0.author?.login ?? "ghost", when: $0.submittedAt, body: $0.body.trimmingCharacters(in: .whitespacesAndNewlines), review: $0.state) }
        return e.sorted { ($0.when ?? "") < ($1.when ?? "") } // ISO 8601 sorts as text
    }

    private func reviewChip(_ s: String) -> some View {
        let (t, c): (String, Color) = switch s {
        case "APPROVED": ("approved", .gitAdded)
        case "CHANGES_REQUESTED": ("requested changes", .gitRemoved)
        case "DISMISSED": ("review dismissed", .secondary)
        default: ("reviewed", .secondary)
        }
        return Text(t).font(.caption2.weight(.semibold)).foregroundStyle(c)
            .padding(.horizontal, 5).padding(.vertical, 1)
            .background(c.opacity(0.15), in: .capsule)
    }

    private func composer(_ i: GHItem) -> some View {
        VStack(alignment: .trailing, spacing: 6) {
            TextField(i.isPR ? "Comment, or write a review" : "Comment", text: $reply, axis: .vertical)
                .lineLimit(2...8)
                .textFieldStyle(.plain)
                .padding(8)
                .background(.background, in: .rect(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(.quaternary))
                // ⌘↩ posts only from this field: a window-wide shortcut would post the comment
                // while the person types in the session's composer or an editor tab
                .onKeyPress(.return, phases: .down) { k in
                    guard k.modifiers.contains(.command), !text.isEmpty, !busy else { return .ignored }
                    run(.comment(text), clear: true)
                    return .handled
                }
            HStack(spacing: 6) {
                if i.isPR && i.state == "OPEN" {
                    Menu("Review") {
                        Button("Approve") { run(.approve(text), clear: true) }
                        Button("Request Changes") { run(.requestChanges(text), clear: true) }.disabled(text.isEmpty)
                    }
                    .fixedSize()
                    .help("Submit a review with the text above (it is required to request changes)")
                }
                if !i.isPR && i.state == "OPEN" {
                    Button("Close with Comment") {
                        let t = text
                        busy = true
                        message = nil
                        Task {
                            if let e = await github.perform(.comment(t), on: kind, number) { busy = false; message = (e, false); return }
                            reply = ""
                            let e = await github.perform(.close(reason: "completed"), on: kind, number)
                            busy = false
                            message = e.map { ($0, false) } ?? ("Commented and closed", true)
                        }
                    }
                    .disabled(text.isEmpty)
                }
                Spacer()
                Button("Comment") { run(.comment(text), clear: true) }
                    .help("Post the comment (⌘↩ in the field)")
                    .buttonStyle(.borderedProminent)
                    .disabled(text.isEmpty)
            }
            .controlSize(.small)
            .disabled(busy)
        }
        .padding(10)
    }

    private var text: String { reply.trimmingCharacters(in: .whitespacesAndNewlines) }

    private func run(_ a: GitHubRepo.Action, clear: Bool = false) {
        busy = true
        message = nil
        Task {
            let e = await github.perform(a, on: kind, number)
            busy = false
            if let e { message = (e, false); return }
            if clear { reply = "" }
            message = (done(a), true)
        }
    }

    private func done(_ a: GitHubRepo.Action) -> String {
        switch a {
        case .comment: "Comment posted"
        case .approve: "Approved"
        case .requestChanges: "Changes requested"
        case .merge: "Merged"
        case .close: "Closed"
        case .reopen: "Reopened"
        case .ready: "Marked ready for review"
        case .checkout: "Checked out \(item?.headRefName ?? "the branch")"
        }
    }
}

// MARK: new issue and pull request

private struct NewIssueSheet: View {
    let github: GitHubRepo
    let created: (Int) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var title = ""
    @State private var body_ = ""
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        Form {
            SwiftUI.Section {
                TextField("Title", text: $title)
                TextField("Description (Markdown)", text: $body_, axis: .vertical).lineLimit(6...14)
            } header: {
                Text("New issue on \(github.name)")
            } footer: {
                if let error { Text(error).foregroundStyle(.red) }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520)
        .interactiveDismissDisabled(busy)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() }.disabled(busy) }
            ToolbarItem(placement: .confirmationAction) {
                Button(busy ? "Creating…" : "Create Issue") {
                    busy = true
                    Task {
                        let r = await github.createIssue(title: title.trimmingCharacters(in: .whitespaces), body: body_)
                        busy = false
                        switch r {
                        case .success(let n): await github.refresh(); dismiss(); if n > 0 { created(n) }
                        case .failure(let f): error = f.message
                        }
                    }
                }
                .disabled(busy || title.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
    }
}

private struct NewPRSheet: View {
    let github: GitHubRepo
    let created: (Int) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var title = ""
    @State private var body_ = ""
    @State private var base = ""
    @State private var draft = false
    /// The branch this form is for, fixed when it opens: Create refuses if the folder moved.
    @State private var from = ""
    @State private var commits: [String] = []
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        Form {
            SwiftUI.Section {
                LabeledContent("From") { Text(from.isEmpty ? "no branch" : from).font(.body.monospaced()) }
                TextField("Into", text: $base).font(.body.monospaced())
                TextField("Title", text: $title)
                TextField("Description (Markdown)", text: $body_, axis: .vertical).lineLimit(6...14)
                Toggle("Open as a draft", isOn: $draft)
            } header: {
                Text("New pull request on \(github.name)")
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    if from == github.defaultBranch || from == base {
                        Text("The folder is on \(from), the base branch. Switch to a feature branch to open a pull request.").foregroundStyle(.orange)
                    } else {
                        Text("The branch is pushed to origin first, so the pull request has every commit (git push -u origin \(from)).")
                    }
                    Text(commits.isEmpty ? "No commits ahead of \(base) found." : "\(commits.count) \(commits.count == 1 ? "commit" : "commits") ahead of \(base).")
                    if let error { Text(error).foregroundStyle(.red) }
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .frame(width: 560)
        .interactiveDismissDisabled(busy)
        .task {
            await github.readBranch()
            from = github.branch ?? ""
            base = github.defaultBranch
            commits = await github.commitsAhead(of: base)
            // the commits fill the form as `gh pr create --fill` does
            if title.isEmpty { title = commits.count == 1 ? commits[0] : (commits.first ?? from) }
            if body_.isEmpty && commits.count > 1 { body_ = commits.map { "- " + $0 }.joined(separator: "\n") }
        }
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() }.disabled(busy) }
            ToolbarItem(placement: .confirmationAction) {
                Button(busy ? "Creating…" : "Create Pull Request") {
                    busy = true
                    Task {
                        let r = await github.createPR(from: from, title: title.trimmingCharacters(in: .whitespaces), body: body_, base: base, draft: draft)
                        busy = false
                        switch r {
                        case .success(let n): dismiss(); if n > 0 { created(n) }
                        case .failure(let f): error = f.message
                        }
                    }
                }
                .disabled(busy || title.trimmingCharacters(in: .whitespaces).isEmpty || base.isEmpty || from.isEmpty || from == base || from == github.defaultBranch)
            }
        }
    }
}

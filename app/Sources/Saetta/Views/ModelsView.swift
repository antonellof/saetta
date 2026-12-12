import SwiftUI

/// Every model saetta runs, as cards in three groups: on this Mac (the running one and the
/// default marked, Run or Switch, Make Default, and a menu for Finder, saved conversations and
/// the Trash), to download (progress in the card), and does not fit (folded). Saved
/// conversations per pack below.
struct ModelsView: View {
    @Environment(AppModel.self) private var app
    @AppStorage(Prefs.preferredPackDate) private var preferredDate = 0.0
    @State private var trashing: ModelList.Model?
    @State private var switching: ModelList.Model?
    @State private var clearing = false
    @State private var showUnfit = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                if let l = app.models.list {
                    HStack(spacing: 22) {
                        fact("Chip", l.chip)
                        fact("Memory", Fmt.memory(l.ram_bytes))
                        fact("Free disk", Fmt.bytes(l.free_disk_bytes))
                        fact("Models folder", (l.models_dir as NSString).abbreviatingWithTildeInPath)
                        Spacer()
                    }
                    group("On this Mac", l.models.filter { $0.downloaded && $0.fits },
                          empty: "No model downloaded yet. The recommended one is first below.")
                    group("Download", l.models.filter { !$0.downloaded && $0.fits && $0.room }, empty: nil)
                    let unfit = l.models.filter { !$0.fits || (!$0.downloaded && !$0.room) }
                    if !unfit.isEmpty {
                        DisclosureGroup(isExpanded: $showUnfit) {
                            VStack(spacing: 8) { ForEach(unfit) { card($0) } }.padding(.top, 8)
                        } label: {
                            Text("Does not fit this Mac (\(unfit.count))").font(.headline)
                        }
                    }
                    if let st = app.models.state, !st.packs.isEmpty { savedConversations(st) }
                } else if app.models.loading {
                    ProgressView().frame(maxWidth: .infinity)
                }
            }
            .padding(24)
            .frame(maxWidth: 900, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle("Models")
        .toolbar {
            ToolbarItem {
                Button { Task { await app.models.refresh() } } label: { Label("Refresh", systemImage: "arrow.clockwise") }
            }
        }
        .safeAreaInset(edge: .bottom) {
            if let e = app.models.lastError {
                Label(e, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange).font(.callout).padding(8)
            }
        }
        .confirmationDialog("Move \(trashing?.name ?? "") to the Trash?", isPresented: Binding(get: { trashing != nil }, set: { if !$0 { trashing = nil } }), presenting: trashing) { m in
            Button("Move to Trash", role: .destructive) { Task { await app.models.moveToTrash(m) } }
        } message: { m in
            Text("\(m.dir ?? m.name) goes to the Trash; you can put it back from there until you empty it.")
        }
        .confirmationDialog("Switch to \(switching?.name ?? "")?", isPresented: Binding(get: { switching != nil }, set: { if !$0 { switching = nil } }), presenting: switching) { m in
            Button("Switch") { Task { await app.server.switchTo(pack: m.packArg) } }
        } message: { _ in
            Text("The server restarts with this model. \(users) agent session\(users == 1 ? "" : "s") using it will lose the connection.")
        }
        .confirmationDialog("Clear every saved conversation?", isPresented: $clearing) {
            Button("Clear", role: .destructive) { Task { await app.models.clearState(nil) } }
        } message: {
            Text("Sessions still resume afterwards; their next turn reads the whole conversation again.")
        }
    }

    private var users: Int { app.sessions.filter(\.isRunning).count + app.externalSessions.count }

    private func fact(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.callout.weight(.medium)).lineLimit(1)
        }
    }

    @ViewBuilder private func group(_ title: String, _ ms: [ModelList.Model], empty: String?) -> some View {
        if !ms.isEmpty || empty != nil {
            VStack(alignment: .leading, spacing: 8) {
                Text(title).font(.headline)
                if ms.isEmpty, let empty { Text(empty).foregroundStyle(.secondary) }
                ForEach(ms) { card($0) }
            }
        }
    }

    /// Whether the server runs this pack now.
    private func running(_ m: ModelList.Model) -> Bool {
        guard app.server.isUp, let p = app.server.metrics?.pack else { return false }
        return m.dir?.hasSuffix("/" + p) ?? false
    }

    private func card(_ m: ModelList.Model) -> some View {
        let downloading = app.models.progress?.pack == m.download
        let isRunning = running(m)
        let isDefault = { _ = preferredDate; return m.downloaded && app.models.defaultPack?.id == m.id }()
        let saved = app.models.stateBytes(for: m)
        return HStack(alignment: .center, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(m.download ?? m.name).font(.headline)
                    if isRunning { Pill(text: "Running", color: .gitAdded) }
                    if isDefault { Pill(text: "Default", color: .accentColor) }
                    if m.recommended { Pill(text: "Recommended", color: .purple) }
                }
                if let t = m.title, !t.isEmpty {
                    Text(t).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Text(details(m, saved: saved)).font(.caption).foregroundStyle(.tertiary)
                if downloading, let p = app.models.progress {
                    ProgressView(value: p.fraction ?? 0).progressViewStyle(.linear).padding(.top, 2)
                    Text(progressText(p)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 10)
            actions(m, downloading: downloading, isRunning: isRunning, isDefault: isDefault)
        }
        .padding(14)
        .background(isRunning ? Color.gitAdded.opacity(0.07) : Color.secondary.opacity(0.06), in: .rect(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(isRunning ? Color.gitAdded.opacity(0.35) : .clear))
        .opacity(m.fits ? 1 : 0.6)
        .contextMenu { if m.downloaded { menuItems(m, isRunning: isRunning) } }
    }

    private func details(_ m: ModelList.Model, saved: UInt64) -> String {
        var parts = [m.downloaded ? "\(Fmt.gb(m.disk_gb)) on disk" : "\(Fmt.gb(m.disk_gb)) download", "needs \(Fmt.gb(m.ram_gb)) of memory"]
        if let c = m.ctx, c > 0 { parts.append("\(Fmt.tokens(c)) context") }
        if saved > 0 { parts.append("\(Fmt.bytes(saved)) of saved conversations") }
        if !m.fits { parts.append("this Mac has too little memory") }
        else if !m.downloaded && !m.room { parts.append("not enough free disk") }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder private func actions(_ m: ModelList.Model, downloading: Bool, isRunning: Bool, isDefault: Bool) -> some View {
        HStack(spacing: 6) {
            if downloading {
                Button("Stop") { app.models.cancelDownload() }
                    .help("The files fetched so far stay; downloading again resumes them")
            } else if m.downloaded && m.fits {
                if !isDefault {
                    Button("Make Default") { Prefs.prefer(pack: m.packArg); preferredDate = Date().timeIntervalSince1970 }
                        .help("Start the server with this model when none is chosen (until you load another)")
                }
                if isRunning {
                    Button("Show Server") { app.selection = .section(.overview) }
                } else if app.server.isUp {
                    Button("Switch") {
                        if users > 0 { switching = m } else { Task { await app.server.switchTo(pack: m.packArg) } }
                    }
                    .buttonStyle(.borderedProminent)
                    .help("Restart the server with this model")
                } else {
                    Button("Run") {
                        app.server.start(pack: m.packArg)
                        app.selection = .section(.overview)
                    }
                    .buttonStyle(.borderedProminent)
                }
            } else if m.download != nil && !m.downloaded {
                Button("Download") { app.models.startDownload(m) }
                    .disabled(app.models.isDownloading || !m.fits || !m.room)
                    .help(app.models.isDownloading ? "One download at a time" : m.fits ? "Download \(Fmt.gb(m.disk_gb))" : "This Mac has too little memory for it")
            }
            if m.downloaded {
                Menu {
                    menuItems(m, isRunning: isRunning)
                } label: {
                    Image(systemName: "ellipsis")
                }
                .menuStyle(.button)
                .menuIndicator(.hidden)
                .fixedSize()
            }
        }
    }

    @ViewBuilder private func menuItems(_ m: ModelList.Model, isRunning: Bool) -> some View {
        Button("Show in Finder") { app.models.reveal(m) }
        Button("Clear Saved Conversations") { Task { await app.models.clearState(m) } }
            .disabled(app.models.stateBytes(for: m) == 0)
        Divider()
        Button("Move to Trash…", role: .destructive) { trashing = m }
            .disabled(isRunning)
    }

    private func savedConversations(_ st: StateJSON) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Conversations saved on disk").font(.headline)
            VStack(spacing: 0) {
                ForEach(st.packs) { p in
                    HStack {
                        Text(p.name ?? "pack \(p.ident)")
                        Spacer()
                        Text("\(p.states) saved, \(Fmt.bytes(p.bytes))").foregroundStyle(.secondary).monospacedDigit()
                    }
                    .padding(.vertical, 6)
                    if p.id != st.packs.last?.id { Divider() }
                }
            }
            .padding(.horizontal, 14).padding(.vertical, 4)
            .background(Color.secondary.opacity(0.06), in: .rect(cornerRadius: 12))
            HStack(alignment: .top) {
                Text("Saved so a resumed session or a restarted server reads only what is new. Up to \(Fmt.bytes(st.max_bytes)); unused ones go after \(st.max_age_s / 86400) days.")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Clear All…") { clearing = true }
            }
        }
    }

    private func progressText(_ p: ModelsStore.Progress) -> String {
        guard p.need > 0 else { return p.phase }
        return "\(Fmt.bytes(p.done)) of \(Fmt.bytes(p.need)) · \(Fmt.bytes(UInt64(p.rate)))/s · \(p.filesDone)/\(p.files) files · \(Fmt.duration(p.eta)) left"
    }
}

private struct Pill: View {
    let text: String, color: Color
    var body: some View {
        Text(text).font(.caption2.weight(.semibold)).foregroundStyle(color)
            .padding(.horizontal, 6).padding(.vertical, 1)
            .background(color.opacity(0.15), in: .capsule)
    }
}

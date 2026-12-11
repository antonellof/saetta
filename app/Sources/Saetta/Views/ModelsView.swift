import SwiftUI

/// Every model saetta runs, in the guided start's order, in three groups: on this Mac, to
/// download, does not fit. Downloads show their progress inline in the row.
struct ModelsView: View {
    @Environment(AppModel.self) private var app
    @State private var trashing: ModelList.Model?
    @State private var clearing = false

    var body: some View {
        List {
            if let l = app.models.list {
                SwiftUI.Section {
                } header: {
                    Text("\(l.chip), \(Fmt.bytes(l.ram_bytes)) memory, \(Fmt.bytes(l.free_disk_bytes)) free in \(abbreviate(l.models_dir))")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .textCase(nil)
                }
                group("On this Mac", l.models.filter { $0.downloaded && $0.fits })
                group("Download", l.models.filter { !$0.downloaded && $0.fits && $0.room })
                group("Does not fit this Mac", l.models.filter { !$0.fits || (!$0.downloaded && !$0.room) })
                if let st = app.models.state, !st.packs.isEmpty {
                    SwiftUI.Section {
                        ForEach(st.packs) { p in
                            LabeledContent(p.name ?? "pack \(p.ident)", value: "\(p.states) saved, \(Fmt.bytes(p.bytes))")
                        }
                        Button("Clear All Saved Conversations…") { clearing = true }
                    } header: {
                        Text("Conversations saved on disk")
                    } footer: {
                        Text("Saved so a resumed session or a restarted server reads only what is new. Up to \(Fmt.bytes(st.max_bytes)); unused ones go after \(st.max_age_s / 86400) days.")
                    }
                }
            } else if app.models.loading {
                ProgressView().frame(maxWidth: .infinity)
            }
        }
        .navigationTitle("Models")
        .toolbar {
            ToolbarItem {
                Button { Task { await app.models.refresh() } } label: { Label("Refresh", systemImage: "arrow.clockwise") }
            }
        }
        .safeAreaInset(edge: .bottom) {
            if let e = app.models.lastError {
                Text(e).foregroundStyle(.red).font(.callout).padding(8)
            }
        }
        .confirmationDialog("Move \(trashing?.name ?? "") to the Trash?", isPresented: Binding(get: { trashing != nil }, set: { if !$0 { trashing = nil } }), presenting: trashing) { m in
            Button("Move to Trash", role: .destructive) { Task { await app.models.moveToTrash(m) } }
        } message: { m in
            Text("\(m.dir ?? m.name) goes to the Trash; you can put it back from there until you empty it.")
        }
        .confirmationDialog("Clear every saved conversation?", isPresented: $clearing) {
            Button("Clear", role: .destructive) { Task { await app.models.clearState(nil) } }
        } message: {
            Text("Sessions still resume afterwards; their next turn reads the whole conversation again.")
        }
    }

    @ViewBuilder private func group(_ title: String, _ ms: [ModelList.Model]) -> some View {
        if !ms.isEmpty {
            SwiftUI.Section(title) {
                ForEach(ms) { m in row(m) }
            }
        }
    }

    private func abbreviate(_ p: String) -> String { (p as NSString).abbreviatingWithTildeInPath }

    @ViewBuilder private func row(_ m: ModelList.Model) -> some View {
        let downloading = app.models.progress?.pack == m.download
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(m.name).font(.body.weight(.medium))
                    if m.recommended { Text("Recommended").font(.caption).foregroundStyle(.tint) }
                    if m.last { Text("Last used").font(.caption).foregroundStyle(.secondary) }
                }
                Text(m.title ?? "").font(.callout).foregroundStyle(.secondary).lineLimit(2)
                if downloading, let p = app.models.progress {
                    ProgressView(value: p.fraction ?? 0)
                        .progressViewStyle(.linear)
                    Text(progressText(p)).font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            Spacer()
            Text(m.downloaded ? "needs \(m.ram_gb) GB memory" : "\(m.disk_gb) GB · needs \(m.ram_gb) GB memory")
                .font(.callout).foregroundStyle(.secondary)
            actions(m, downloading: downloading)
        }
        .padding(.vertical, 2)
        .contextMenu {
            if m.downloaded {
                Button("Show in Finder") { app.models.reveal(m) }
                Button("Clear Saved Conversations") { Task { await app.models.clearState(m) } }
                Divider()
                Button("Move to Trash…", role: .destructive) { trashing = m }
            }
        }
    }

    @ViewBuilder private func actions(_ m: ModelList.Model, downloading: Bool) -> some View {
        if downloading {
            Button("Stop") { app.models.cancelDownload() }
                .help("The files fetched so far stay; downloading again resumes them")
        } else if m.downloaded {
            if m.fits && !app.server.isUp {
                Button("Run") {
                    app.server.start(pack: m.packArg)
                    app.selection = .section(.overview)
                }
            }
        } else if m.download != nil {
            Button("Download") { app.models.startDownload(m) }
                .disabled(app.models.isDownloading || !m.fits || !m.room)
                .help(app.models.isDownloading ? "One download at a time" : m.fits ? "" : "This Mac has too little memory for it")
        }
    }

    private func progressText(_ p: ModelsStore.Progress) -> String {
        guard p.need > 0 else { return p.phase }
        return "\(Fmt.bytes(p.done)) of \(Fmt.bytes(p.need)) · \(Fmt.bytes(UInt64(p.rate)))/s · \(p.filesDone)/\(p.files) files · \(Fmt.duration(p.eta)) left"
    }
}

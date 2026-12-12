import Charts
import SwiftUI

/// The same data as `saetta monitor` (src/monitor.h): decode speed and the Mac over the last two
/// minutes, recent requests with their prompt and answer speeds, the conversations kept.
struct MonitorView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                HStack(alignment: .top, spacing: 16) {
                    Tile(title: "Answering", value: app.server.metrics?.state == "generating" ? Fmt.rate(app.server.metrics?.tok_s ?? 0) : "–",
                         unit: "tok/s", history: app.server.decodeHistory, color: .green)
                    Tile(title: "GPU", value: app.server.system.gpuUtil.map { String(format: "%.0f", $0 * 100) } ?? "–",
                         unit: "%", history: app.server.gpuHistory.map { $0 * 100 }, color: .blue, maxY: 100)
                    Tile(title: "Memory", value: Fmt.memory(app.server.system.ramUsed), unit: "of \(Fmt.memory(app.server.system.ramTotal))",
                         history: app.server.memHistory.map { $0 * 100 }, color: .purple, maxY: 100)
                }
                HStack(spacing: 24) {
                    LabeledContent("Swap", value: Fmt.memory(app.server.system.swapUsed))
                    LabeledContent("Thermal state", value: app.server.system.thermalLabel)
                    if let m = app.server.metrics {
                        LabeledContent("Requests", value: m.requests.formatted())
                        LabeledContent("Prompt tokens reused", value: m.prompt_tokens > 0 ? String(format: "%.0f%%", 100 * Double(m.reused_tokens) / Double(m.prompt_tokens)) : "–")
                    }
                }
                .font(.callout)

                if let m = app.server.metrics {
                    if m.state == "reading" {
                        VStack(alignment: .leading) {
                            Text("Reading a prompt: \(Fmt.tokens(m.prompt_done)) of \(Fmt.tokens(m.prompt_total)) tokens (\(Fmt.tokens(m.reused)) reused)")
                            ProgressView(value: Double(m.prompt_done), total: Double(max(m.prompt_total, 1)))
                        }
                    }
                    requests(m)
                    conversations(m)
                } else {
                    ContentUnavailableView("No server running", systemImage: "bolt.slash",
                                           description: Text("Start the server to see its requests and speeds."))
                }
            }
            .padding(20)
        }
        .navigationTitle("Monitor")
    }

    @ViewBuilder private func requests(_ m: Metrics) -> some View {
        Text("Recent requests").font(.headline)
        if m.recent.isEmpty {
            Text("None yet.").foregroundStyle(.secondary)
        } else {
            Chart(Array(m.recent.enumerated()), id: \.offset) { i, r in
                BarMark(x: .value("Request", i + 1), y: .value("Answer tok/s", r.decodeRate))
                    .foregroundStyle(.green)
            }
            .chartXAxisLabel("Request")
            .chartYAxisLabel("Answer tok/s")
            .frame(height: 140)
            .accessibilityLabel("Answer speed of the recent requests")
            Table(m.recent.reversed()) {
                TableColumn("Ended") { r in Text(Date(timeIntervalSince1970: TimeInterval(r.end)), style: .time) }
                TableColumn("API", value: \.api)
                TableColumn("Prompt") { r in Text(Fmt.tokens(r.prompt)).monospacedDigit() }
                TableColumn("Reused") { r in Text(Fmt.tokens(r.reused)).monospacedDigit() }
                TableColumn("First token") { r in Text(Fmt.duration(Double(r.prefill_ms) / 1000)).monospacedDigit() }
                TableColumn("Read tok/s") { r in Text(r.prompt > r.reused ? Fmt.rate(r.prefillRate) : "–").monospacedDigit() }
                TableColumn("Output") { r in Text(r.output.formatted()).monospacedDigit() }
                TableColumn("Answer tok/s") { r in Text(Fmt.rate(r.decodeRate)).monospacedDigit() }
                TableColumn("Finish", value: \.finish)
            }
            .frame(minHeight: 220)
        }
    }

    @ViewBuilder private func conversations(_ m: Metrics) -> some View {
        Text("Conversations kept").font(.headline)
        ForEach(Array(m.conversations.enumerated()), id: \.offset) { i, c in
            HStack {
                Text("\(i + 1)").monospacedDigit().foregroundStyle(.secondary)
                ProgressView(value: Double(c.tokens), total: Double(max(c.cap, 1)))
                Text("\(Fmt.tokens(c.tokens)) tokens").monospacedDigit()
                Text(c.active ? "active" : "kept").foregroundStyle(.secondary)
            }
        }
    }
}

struct Tile: View {
    let title: String
    let value: String
    let unit: String
    let history: [Double]
    let color: Color
    var maxY: Double? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.callout).foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(value).font(.system(.title, design: .rounded).weight(.semibold)).monospacedDigit()
                Text(unit).font(.callout).foregroundStyle(.secondary)
            }
            Chart(Array(history.enumerated()), id: \.offset) { i, v in
                AreaMark(x: .value("t", i), y: .value(title, v))
                    .foregroundStyle(color.opacity(0.25).gradient)
                LineMark(x: .value("t", i), y: .value(title, v))
                    .foregroundStyle(color)
            }
            .chartXAxis(.hidden)
            .chartYAxis(.hidden)
            .chartYScale(domain: 0...(maxY ?? max(history.max() ?? 1, 1)))
            .frame(height: 60)
            .accessibilityLabel("\(title) over the last two minutes")
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: .rect(cornerRadius: 12))
    }
}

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
                         unit: "tok/s", history: app.server.decodeHistory, color: .green, minTop: 20,
                         format: { Fmt.rate($0) + " tok/s" }, axisFormat: Fmt.axisRate)
                    Tile(title: "GPU", value: app.server.system.gpuUtil.map { String(format: "%.0f", $0 * 100) } ?? "–",
                         unit: "%", history: app.server.gpuHistory.map { $0 * 100 }, color: .blue, maxY: 100,
                         format: { String(format: "%.0f%%", $0) }, axisFormat: { String(format: "%.0f%%", $0) })
                    Tile(title: "Memory", value: Fmt.memory(app.server.system.ramUsed), unit: "of \(Fmt.memory(app.server.system.ramTotal))",
                         history: app.server.memHistory.map { $0 * 100 }, color: .purple, maxY: 100,
                         format: { String(format: "%.0f%% used", $0) }, axisFormat: { String(format: "%.0f%%", $0) })
                }
                HStack(spacing: 24) {
                    LabeledContent("Swap", value: Fmt.memory(app.server.system.swapUsed))
                    LabeledContent("Thermal state", value: app.server.system.thermalLabel)
                    if let m = app.server.metrics {
                        LabeledContent("Requests", value: String(m.requests))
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
                        .frame(maxWidth: .infinity)
                        .padding(.top, 24)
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
            let reqs = Array(m.recent.enumerated())
            HStack(alignment: .top, spacing: 16) {
                GraphCard(title: "Answer speed", color: .green,
                          points: reqs.map { GraphPoint(x: Double($0.offset + 1), y: $0.element.decodeRate) },
                          format: { Fmt.rate($0) + " tok/s" }, axisFormat: Fmt.axisRate)
                GraphCard(title: "Prompt reading", color: .orange,
                          points: reqs.filter { $0.element.prompt > $0.element.reused }
                              .map { GraphPoint(x: Double($0.offset + 1), y: $0.element.prefillRate) },
                          format: { Fmt.rate($0) + " tok/s" }, axisFormat: Fmt.axisRate)
                GraphCard(title: "First token", color: .teal,
                          points: reqs.map { GraphPoint(x: Double($0.offset + 1), y: Double($0.element.prefill_ms) / 1000) },
                          format: { Fmt.duration($0) })
            }
            Table(m.recent.reversed()) {
                TableColumn("Ended") { r in Text(Date(timeIntervalSince1970: TimeInterval(r.end)), style: .time) }
                TableColumn("API", value: \.api)
                TableColumn("Prompt") { r in Text(Fmt.tokens(r.prompt)).monospacedDigit() }
                TableColumn("Reused") { r in Text(Fmt.tokens(r.reused)).monospacedDigit() }
                TableColumn("First token") { r in Text(Fmt.duration(Double(r.prefill_ms) / 1000)).monospacedDigit() }
                TableColumn("Read tok/s") { r in Text(r.prompt > r.reused ? Fmt.rate(r.prefillRate) : "–").monospacedDigit() }
                TableColumn("Output") { r in Text(String(r.output)).monospacedDigit() }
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
    var minTop: Double = 1
    var format: (Double) -> String = { String(format: "%.0f", $0) }
    var axisFormat: (Double) -> String = { String(format: "%.0f", $0) }

    /// The samples as points on a time axis: seconds before now, two samples a second.
    private var points: [GraphPoint] {
        let n = history.count
        return history.enumerated().map { GraphPoint(x: Double($0.offset - (n - 1)) / 2, y: $0.element) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.callout).foregroundStyle(.secondary)
                Spacer()
                if let peak = history.max(), peak > 0 {
                    Text("peak \(format(peak))").font(.caption).foregroundStyle(.tertiary).monospacedDigit()
                }
            }
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(value).font(.system(.title, design: .rounded).weight(.semibold)).monospacedDigit()
                    .contentTransition(.numericText())
                Text(unit).font(.callout).foregroundStyle(.secondary)
            }
            SplineGraph(points: points, color: color, yMax: maxY, minTop: minTop, xDomain: -120...0, height: 80,
                        xLabel: { $0 >= 0 ? "now" : "\(Int(-$0)) s ago" }, yLabel: format, yAxisLabel: axisFormat)
                .accessibilityLabel("\(title) over the last two minutes")
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: .rect(cornerRadius: 12))
    }
}

/// A graph of the recent requests, one point each, oldest first.
struct GraphCard: View {
    let title: String
    let color: Color
    let points: [GraphPoint]
    let format: (Double) -> String
    var axisFormat: ((Double) -> String)? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.callout).foregroundStyle(.secondary)
                Spacer()
                if let last = points.last {
                    Text("last \(format(last.y))").font(.caption).foregroundStyle(.tertiary).monospacedDigit()
                }
            }
            if points.isEmpty {
                Text("No data yet").font(.caption).foregroundStyle(.tertiary).frame(maxWidth: .infinity, minHeight: 110)
            } else {
                SplineGraph(points: points, color: color, showsPoints: true, height: 110,
                            xLabel: { "request \(Int($0))" }, yLabel: format, xAxisLabels: false, yAxisLabel: axisFormat)
                    .accessibilityLabel("\(title) of the recent requests")
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: .rect(cornerRadius: 12))
    }
}

struct GraphPoint: Identifiable, Equatable {
    var id: Double { x }
    let x: Double
    let y: Double
}

/// A smooth line graph: a monotone spline (it never overshoots below zero or above the data),
/// a fading fill under it, light grid lines, and on hover a guide with the value under the pointer.
struct SplineGraph: View {
    let points: [GraphPoint]
    let color: Color
    var yMax: Double? = nil
    /// The least top of the scale, so a quiet stretch does not draw noise as peaks.
    var minTop: Double = 1
    var xDomain: ClosedRange<Double>? = nil
    var showsPoints = false
    var height: CGFloat = 80
    let xLabel: (Double) -> String
    let yLabel: (Double) -> String
    var xAxisLabels = true
    /// Shorter text for the axis than for the hover bubble (no unit).
    var yAxisLabel: ((Double) -> String)? = nil
    @State private var hoverX: Double?

    private var top: Double {
        if let yMax { return yMax }
        let m = points.map(\.y).max() ?? 0
        return max(m * 1.15, minTop)
    }

    private var hovered: GraphPoint? {
        guard let hx = hoverX else { return nil }
        return points.min { abs($0.x - hx) < abs($1.x - hx) }
    }

    var body: some View {
        Chart {
            ForEach(points) { p in
                AreaMark(x: .value("x", p.x), yStart: .value("base", 0), yEnd: .value("y", p.y))
                    .interpolationMethod(.monotone)
                    .foregroundStyle(LinearGradient(colors: [color.opacity(0.35), color.opacity(0.02)], startPoint: .top, endPoint: .bottom))
                LineMark(x: .value("x", p.x), y: .value("y", p.y))
                    .interpolationMethod(.monotone)
                    .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
                    .foregroundStyle(color)
                if showsPoints && points.count <= 40 {
                    PointMark(x: .value("x", p.x), y: .value("y", p.y))
                        .symbolSize(18)
                        .foregroundStyle(color)
                }
            }
            if let h = hovered {
                RuleMark(x: .value("x", h.x))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    .foregroundStyle(.secondary.opacity(0.6))
                    .annotation(position: .top, spacing: 2, overflowResolution: .init(x: .fit(to: .chart), y: .disabled)) {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(yLabel(h.y)).font(.caption.weight(.semibold)).monospacedDigit()
                            Text(xLabel(h.x)).font(.caption2).foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 6).padding(.vertical, 3)
                        .background(.regularMaterial, in: .rect(cornerRadius: 6))
                    }
                PointMark(x: .value("x", h.x), y: .value("y", h.y))
                    .symbolSize(60)
                    .foregroundStyle(color)
            }
        }
        .chartXSelection(value: $hoverX)
        .chartYScale(domain: 0...top)
        .chartXScale(domain: xDomain ?? ((points.first?.x ?? 0)...max(points.last?.x ?? 1, (points.first?.x ?? 0) + 1)))
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 4)) { v in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5)).foregroundStyle(.quaternary)
                if xAxisLabels, let x = v.as(Double.self) {
                    AxisValueLabel { Text(xLabel(x)).font(.caption2) }
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .trailing, values: .automatic(desiredCount: 3)) { v in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5, dash: [2, 3])).foregroundStyle(.quaternary)
                if let y = v.as(Double.self) {
                    AxisValueLabel { Text((yAxisLabel ?? yLabel)(y)).font(.caption2) }
                }
            }
        }
        .frame(height: height)
    }
}

extension Fmt {
    /// A rate on a graph axis: whole numbers without a decimal.
    static func axisRate(_ r: Double) -> String { r == r.rounded() ? String(format: "%.0f", r) : rate(r) }
}

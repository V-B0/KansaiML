import SwiftUI

/// Give this Mac to the current run (`kansai work`), within its limits and the run's rules, and watch what it reports.
struct WorkView: View {
    @Bindable var model: AppModel

    var body: some View {
        PixelScroll {
            VStack(alignment: .leading, spacing: 20) {
                control
                if model.workRunning || model.work != nil { report }
                if let e = model.workError { Notice(text: e) { model.workError = nil } }
            }
            .padding(.bottom, 12)
        }
    }

    private var control: some View {
        Panel(spacing: 14) {
            if let run = model.workRunning ? model.workRun : model.currentRun?.name {
                HStack(alignment: .center, spacing: 14) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 8) {
                            Text(run).font(.kTitle).foregroundStyle(Palette.text).lineLimit(1).truncationMode(.middle)
                            stateChip
                        }
                        Text("The current run. Kansai reports this Mac's state to its host and follows your limits and the owner's rules.")
                            .font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 12)
                    if model.workRunning {
                        Button { model.stopWork() } label: { KLabel("Stop working", "stop") }.buttonStyle(KButtonStyle())
                    } else {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Report every").font(.kSmallMedium).foregroundStyle(Palette.text)
                            PixelSegmented(options: [(2.0, "2 s"), (5.0, "5 s"), (15.0, "15 s")], selection: $model.workInterval, label: "Report every")
                        }
                        PrimaryButton(title: "Start working", icon: "play") { model.startWork() }
                    }
                }
                Text("No training work is handed out yet: for now the run sees this Mac ready, or paused and why.")
                    .font(.kSmall).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
                if let l = model.status?.limits {
                    HStack(spacing: 10) {
                        Text("Your limits").font(.kSmallMedium).foregroundStyle(Palette.text)
                        Text("CPU \(percentText(l.cpu)) · GPU \(percentText(l.gpu)) · memory \(percentText(l.ram)) · \(l.adaptive ? "adaptive" : "fixed") · pauses below \(percentText(l.pause_below))")
                            .font(.kSmall).monospacedDigit().foregroundStyle(Palette.dim)
                        Spacer()
                        Button { model.open(.mac) } label: { KLabel("Change limits") }.buttonStyle(KButtonStyle(small: true))
                    }
                }
            } else {
                EmptyState(icon: "bolt", title: "No current run", text: "Join a run, or create one and start its host, to give it this Mac's time.")
            }
        }
    }

    @ViewBuilder private var stateChip: some View {
        if model.workRunning {
            if let w = model.work { w.paused ? Chip(text: "Paused", tone: .warn) : Chip(text: "Ready", tone: .ok) }
            else { Chip(text: "Starting", tone: .warn) }
        } else {
            Chip(text: "Not working")
        }
    }

    private var report: some View {
        Panel(spacing: 14) {
            if let w = model.work {
                HStack(alignment: .firstTextBaseline) {
                    Heading(title: w.paused ? "Paused" : "Allowed now")
                    Spacer()
                    Text("Report \(model.workReports)" + (w.t.map { " · " + Date(timeIntervalSince1970: $0).formatted(date: .omitted, time: .standard) } ?? ""))
                        .font(.kSmall).monospacedDigit().foregroundStyle(Palette.dim)
                }
                if w.paused {
                    HStack(alignment: .top, spacing: 10) {
                        StatusDot(state: .warn, label: "Paused").padding(.top, 5)
                        Text(w.reason ?? "Paused").font(.kHeadline).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true)
                    }
                    .accessibilityElement(children: .combine)
                }
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(["cpu", "gpu", "ram"], id: \.self) { r in
                        Meter(label: r == "ram" ? "Memory" : r.uppercased(), value: w.allowed?[r], text: percentText(w.allowed?[r]),
                              floor: w.floor?[r], ceiling: w.ceiling?[r], width: 420, labelWidth: 90, color: w.paused ? Palette.warn : Palette.ok)
                    }
                }
                HStack(spacing: 14) {
                    legend("Bar", "what Kansai may use now")
                    legend("Ticks", "the floor and the ceiling (hover for numbers)")
                }
                if let n = w.note { Text(n.prefix(1).uppercased() + n.dropFirst() + ".").font(.kBody).foregroundStyle(Palette.dim) }
            } else {
                Text("Waiting for the first report…").font(.kBody).foregroundStyle(Palette.dim)
            }
        }
    }

    private func legend(_ k: String, _ v: String) -> some View {
        (Text(k).foregroundStyle(Palette.text) + Text(": " + v).foregroundStyle(Palette.dim)).font(.kSmall)
    }
}

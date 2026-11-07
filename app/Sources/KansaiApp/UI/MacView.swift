import SwiftUI

/// This Mac: what it is, how busy it is now (`status`), and how much of it Kansai may use (`limits`).
struct MacView: View {
    @Bindable var model: AppModel

    var body: some View {
        PixelScroll {
            HStack(alignment: .top, spacing: 20) {
                machine.frame(maxWidth: .infinity)
                limits.frame(width: 400)
            }
            .padding(.bottom, 12)
        }
    }

    private var machine: some View {
        Panel(spacing: 16) {
            if let s = model.status {
                VStack(alignment: .leading, spacing: 4) {
                    Text(s.machine.name).font(.kTitle).foregroundStyle(Palette.text)
                    Text([s.machine.chip, s.machine.cores.map { "\($0) cores" }, s.machine.ram_gb.map { String(format: "%.0f GB memory", $0) }]
                            .compactMap { $0 }.joined(separator: " · "))
                        .font(.kBody).foregroundStyle(Palette.dim)
                }
                .accessibilityElement(children: .combine)
                if let r = s.reading, r.error == nil {
                    Heading(title: "Right now")
                    VStack(alignment: .leading, spacing: 12) {
                        Meter(label: "CPU in use", value: r.cpu_total, text: percentText(r.cpu_total), width: 160, labelWidth: 132)
                        Meter(label: "GPU in use", value: r.gpu_total, text: percentText(r.gpu_total), width: 160, labelWidth: 132)
                        Meter(label: "Free memory", value: r.ram_total.flatMap { t in r.ram_available.map { $0 / t } },
                              text: r.ram_total.map { String(format: "%.1f of %.0f GB", (r.ram_available ?? 0) / 1_073_741_824, $0 / 1_073_741_824) } ?? gigabytes(r.ram_available),
                              width: 160, labelWidth: 132)
                        HStack(spacing: 12) {
                            Text("Memory pressure").font(.kBody).foregroundStyle(Palette.text).frame(width: 132, alignment: .leading)
                            Chip(text: r.pressureName.capitalized, tone: r.pressure == 1 ? .ok : (r.pressure == 2 ? .warn : .danger))
                        }
                        .accessibilityElement(children: .combine)
                    }
                } else if let e = s.reading?.error {
                    Text("No live reading: \(e)").font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
                }
                Text(model.statusAt.map { "Updated " + $0.formatted(date: .omitted, time: .standard) } ?? "")
                    .font(.kCaption).monospacedDigit().foregroundStyle(Palette.dim)
            } else if let e = model.statusError {
                Notice(text: e, dismiss: nil)
            } else {
                Text("Reading this Mac…").font(.kBody).foregroundStyle(Palette.dim)
            }
        }
    }

    private var limits: some View {
        Panel(spacing: 16) {
            Heading(title: "Limits", detail: "The most of this Mac that Kansai may use.")
            VStack(alignment: .leading, spacing: 12) {
                shareRow("CPU", \.cpu, low: 0.05)
                shareRow("GPU", \.gpu, low: 0.05)
                shareRow("Memory", \.ram, low: 0.05)
            }
            Rectangle().fill(Palette.maroon).frame(height: 2).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 8) {
                Toggle("Adaptive", isOn: Binding(get: { model.limitsDraft.adaptive }, set: { model.limitsDraft.adaptive = $0; model.limitsDirty = true }))
                    .toggleStyle(PixelToggleStyle())
                Text("Gives way when other programs get busy. Either way, Kansai pauses when less than the floor below is free.")
                    .font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
            }
            shareRow("Pause below", \.pause_below, low: 0, high: 0.5)
            HStack(spacing: 12) {
                PrimaryButton(title: "Save limits", disabledReason: model.busy.contains("limits") ? "Saving…" : (model.limitsDirty ? nil : "No changes to save")) {
                    Task { await model.saveLimits() }
                }
                if model.limitsDirty, let saved = model.status?.limits {
                    Button { model.limitsDraft = saved; model.limitsDirty = false } label: { KLabel("Undo") }.buttonStyle(KButtonStyle())
                }
                Spacer()
            }
            .padding(.top, 2)
        }
    }

    private func shareRow(_ label: String, _ key: WritableKeyPath<LimitsInfo, Double>, low: Double, high: Double = 1) -> some View {
        HStack(spacing: 14) {
            Text(label).font(.kBody).foregroundStyle(Palette.text).frame(width: 96, alignment: .leading)
            PixelSlider(value: Binding(get: { model.limitsDraft[keyPath: key] }, set: { model.limitsDraft[keyPath: key] = $0; model.limitsDirty = true }),
                        range: low...high, width: 190, label: label)
            Text(percentText(model.limitsDraft[keyPath: key])).font(.kBodyMedium).monospacedDigit().foregroundStyle(Palette.text)
                .frame(width: 44, alignment: .trailing)
        }
    }
}

import SwiftUI

/// The runs this Mac hosts or joined (`status`), which one `kansai` acts on by default (`use`), and a new one (`create`).
struct RunsView: View {
    @Bindable var model: AppModel

    var body: some View {
        PixelScroll {
            VStack(alignment: .leading, spacing: 20) {
                Panel(spacing: 10) {
                    Heading(title: "Your runs", detail: "Hosted on this Mac, or joined with an invite. Open one to see its members.")
                    let runs = model.status?.runs ?? []
                    if runs.isEmpty {
                        HStack(alignment: .top, spacing: 18) {
                            PixelImage("odysseus", height: 96, label: "Kansai Odysseus 1.0 emblem: a galley with the K on its sail")
                            VStack(alignment: .leading, spacing: 6) {
                                Text("No runs yet").font(.kHeadline).foregroundStyle(Palette.text)
                                Text("Create a run hosted on this Mac below, or join one with an invite code.").font(.kBody).foregroundStyle(Palette.dim)
                                    .fixedSize(horizontal: false, vertical: true)
                                OdysseusStatus(model: model).padding(.top, 4)
                            }
                        }
                        .padding(.top, 6)
                        .accessibilityElement(children: .contain)
                    }
                    VStack(spacing: 0) {
                        ForEach(runs) { run in
                            row(run)
                            if run.id != runs.last?.id { Rectangle().fill(Palette.maroon).frame(height: 1).accessibilityHidden(true) }
                        }
                    }
                }
                HStack(alignment: .top, spacing: 20) {
                    Panel {
                        Heading(title: "New run", detail: "Hosted on this Mac and owned by you. Machines join it with invite codes.")
                        HStack(alignment: .top, spacing: 14) {
                            Field(label: "Name", prompt: "tinystories-1b", text: $model.createName, mono: true) { create() }
                            Field(label: "Your name in the run", optional: true, prompt: "your login", text: $model.createOwner) { create() }
                        }
                        Text("Letters, digits, '.', '_' or '-', up to 64.").font(.kSmall).foregroundStyle(Palette.dim)
                        PrimaryButton(title: "Create run", icon: "plus",
                                      disabledReason: model.busy.contains("create") ? "Creating…" : (name.isEmpty ? "Enter a name" : nil)) { create() }
                    }
                    Panel {
                        Heading(title: "Join a run", detail: "Got a 16-digit invite code from a run's owner?")
                        Button { model.open(.join) } label: { KLabel("Enter a code", "key") }.buttonStyle(KButtonStyle())
                    }
                    .frame(width: 300)
                }
            }
            .padding(.bottom, 12)
        }
    }

    private var name: String { model.createName.trimmingCharacters(in: .whitespaces) }
    private func create() { if !name.isEmpty { Task { await model.create() } } }

    private func row(_ run: RunEntry) -> some View {
        let hosting = model.hosting(run.name) || run.host != nil
        return HStack(spacing: 12) {
            Button { model.open(.run(run.name)) } label: {
                HStack(spacing: 12) {
                    StatusDot(state: run.hosted ? (hosting ? .ok : .off) : .off,
                              label: run.hosted ? (hosting ? "Hosting" : "Not hosting") : "Joined")
                    VStack(alignment: .leading, spacing: 3) {
                        Text(run.name).font(.kHeadline).foregroundStyle(Palette.text).lineLimit(1).truncationMode(.middle)
                        HStack(spacing: 6) {
                            Text(whereText(run)).font(.kSmall).foregroundStyle(Palette.dim).lineLimit(1)
                            if let a = run.address, !run.hosted { Text(a).font(.kMono(11)).foregroundStyle(Palette.dim) }
                        }
                    }
                    Spacer(minLength: 8)
                    Chip(text: run.hosted ? "Hosted here" : "Joined")
                    Chip(text: (run.role ?? "?").capitalized, tone: run.role == "owner" ? .owner : .neutral)
                    if run.current { Chip(text: "Current", tone: .ok) }
                    PixelIcon("chevron", size: 16).accessibilityHidden(true)
                }
                .padding(.vertical, 10).padding(.horizontal, 6)
            }
            .buttonStyle(FocusableStyle())
            .accessibilityLabel("\(run.name), \(run.hosted ? "hosted here" : "joined"), \(run.role ?? ""), \(whereText(run))\(run.current ? ", current run" : "")")
            .accessibilityHint("Opens the run")
            Group {
                if !run.current {
                    Button { Task { await model.use(run.name) } } label: { KLabel("Make current") }
                        .buttonStyle(KButtonStyle(small: true)).disabled(model.busy.contains("use:" + run.name))
                        .help("kansai commands and Work act on the current run")
                } else { Color.clear.frame(height: 1) }
            }
            .frame(width: 112, alignment: .trailing)
        }
    }

    private func whereText(_ run: RunEntry) -> String {
        if run.hosted { return run.host?.port.map { "Hosting on port \($0)" } ?? (model.hosting(run.name) ? "Hosting" : "Not hosting") }
        return "Host"
    }
}

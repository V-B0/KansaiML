import AppKit
import SwiftUI

let windowSize = CGSize(width: 1180, height: 780)

struct RootView: View {
    @Bindable var model: AppModel

    var body: some View {
        ZStack {
            PixelBackground()
            HStack(spacing: 0) {
                Sidebar(model: model).frame(width: 232)
                Rectangle().fill(Palette.maroon).frame(width: 2).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 0) {
                    TopBar(model: model).padding(.horizontal, 28).padding(.top, 20)
                    if let b = model.banner { Notice(text: b) { model.banner = nil }.padding(.horizontal, 28).padding(.top, 12) }
                    if !model.cli.available { Notice(text: CLI.notFound, dismiss: nil).padding(.horizontal, 28).padding(.top, 12) }
                    Group {
                        switch model.section {
                        case .mac: MacView(model: model)
                        case .runs: RunsView(model: model)
                        case .run: RunView(model: model)
                        case .join: JoinView(model: model)
                        case .work: WorkView(model: model)
                        }
                    }
                    .padding(.horizontal, 28).padding(.top, 16).padding(.bottom, 18)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                }
            }
            if let invite = model.newInvite { InviteCodeOverlay(model: model, invite: invite).zIndex(5) }
            if let c = model.confirmation { ConfirmOverlay(model: model, confirmation: c).zIndex(6) }
            if model.showAbout { AboutOverlay(model: model).zIndex(7) }
            if let toast = model.toast {
                VStack { Spacer(); ToastView(text: toast).padding(.bottom, 28) }.padding(.leading, 232).allowsHitTesting(false).zIndex(20)
            }
        }
        .foregroundStyle(Palette.text)
        .tint(Palette.red)
        .preferredColorScheme(.dark)
        // Every control draws its own focus ring in the palette.
        .focusEffectDisabled()
    }
}

// MARK: sidebar

struct Sidebar: View {
    var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 10) {
                PixelImage("logo", height: 40, label: "KansaiML")
                PixelText("KANSAIML", scale: 3, color: .light)
            }
            .padding(.top, 42).padding(.bottom, 22).padding(.horizontal, 4)
            .accessibilityElement(children: .combine)
            item(.mac, "This Mac", "tile-mac", 1)
            item(.runs, "Runs", "tile-box", 2)
            ForEach(model.status?.runs ?? []) { run in runItem(run) }
            item(.join, "Join a run", "tile-key", 3)
            item(.work, "Work", "tile-bolt", 4)
            Spacer()
            VStack(alignment: .leading, spacing: 3) {
                if let m = model.status?.machine { Text(m.name).font(.kSmallMedium).foregroundStyle(Palette.text).lineLimit(1) }
                Text(["Kansai " + (model.status?.version ?? "–"), model.isDemo ? "demo data" : nil].compactMap { $0 }.joined(separator: " · "))
                    .font(.kCaption).foregroundStyle(Palette.dim)
            }
            .padding(.horizontal, 10)
            .accessibilityElement(children: .combine)
        }
        .padding(.horizontal, 12).padding(.bottom, 18)
        .frame(maxHeight: .infinity, alignment: .top)
        // A full panel colour, so the glyphs' black shadow shows (on the near-black ground it would vanish).
        .background(Palette.panel)
    }

    private func item(_ s: Section, _ title: String, _ icon: String, _ key: Int) -> some View {
        let selected = model.section == s
        return Button { model.open(s) } label: {
            HStack(spacing: 10) {
                // The chosen section shows its red tile; the others their plain glyph (the tile without its frame).
                Group {
                    if selected { PixelIcon(icon, size: 24) } else { PixelIcon(String(icon.dropFirst(5)), size: 16) }
                }
                .frame(width: 24, height: 24).accessibilityHidden(true)
                Text(title).font(.kBodyMedium).foregroundStyle(Palette.text)
                Spacer()
                Text("⌘\(key)").font(.kCaption).monospacedDigit().foregroundStyle(Palette.dim).accessibilityHidden(true)
            }
            .padding(.horizontal, 8).padding(.vertical, 5)
            .background { if selected { selection } }
        }
        .buttonStyle(FocusableStyle())
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
        .accessibilityHint("Command-\(key)")
    }

    private func runItem(_ run: RunEntry) -> some View {
        let selected = model.section == .run(run.name)
        let hosting = model.hosting(run.name) || run.host != nil
        return Button { model.open(.run(run.name)) } label: {
            HStack(spacing: 8) {
                if run.hosted { StatusDot(state: hosting ? .ok : .off, label: hosting ? "Hosting" : "Not hosting", size: 6) }
                else { Color.clear.frame(width: 6, height: 6) }
                Text(run.name).font(.kBody).foregroundStyle(Palette.text).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 4)
                if run.current { Text("current").font(.kCaption).foregroundStyle(Palette.dim) }
            }
            .padding(.leading, 40).padding(.trailing, 10).padding(.vertical, 5)
            .background { if selected { selection } }
        }
        .buttonStyle(FocusableStyle())
        .help(run.hosted ? "Hosted on this Mac" : "Joined; host \(run.address ?? "?")")
        .accessibilityLabel("\(run.name), \(run.hosted ? (hosting ? "hosting" : "not hosting") : "joined")\(run.current ? ", current run" : "")")
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }

    private var selection: some View {
        PixelFrame(step: 2).fill(Palette.maroon).overlay(PixelFrame(step: 2).inset(by: 1).stroke(Palette.red, lineWidth: 2))
    }
}

// MARK: top bar

struct TopBar: View {
    var model: AppModel

    var body: some View {
        HStack(alignment: .center, spacing: 16) {
            let title = PixelText.clip(model.section.title, 28)
            PixelText(title, scale: PixelText.fitScale(title, width: 560, maxScale: 4), color: .light)
                .accessibilityAddTraits(.isHeader)
            Spacer(minLength: 12)
            HStack(spacing: 18) {
                hostStatus
                workStatus
            }
            .font(.kSmallMedium)
        }
        .frame(height: 40)
    }

    @ViewBuilder private var hostStatus: some View {
        if model.hostRunning {
            if let h = model.host { item(.ok, "Hosting on :\(h.port)", help: "Hosting \(h.run) at \(h.address)") }
            else { item(.warn, "Starting host…", help: "kansai host is starting") }
        } else if let r = model.status?.runs.first(where: { $0.host != nil }), let p = r.host?.port {
            item(.ok, "Hosting on :\(p)", help: "\(r.name) is hosted by another kansai process")
        } else {
            item(.off, "Not hosting", help: "No run is being hosted from this Mac")
        }
    }

    @ViewBuilder private var workStatus: some View {
        if model.workRunning {
            if let w = model.work { w.paused ? item(.warn, "Paused", help: w.reason ?? "Paused") : item(.ok, "Working", help: "Working for \(model.workRun ?? "")") }
            else { item(.warn, "Starting work…", help: "kansai work is starting") }
        } else {
            item(.off, "Not working", help: "This Mac isn't giving time to a run")
        }
    }

    private func item(_ state: DotState, _ text: String, help: String) -> some View {
        HStack(spacing: 6) {
            StatusDot(state: state, label: text)
            Text(text).foregroundStyle(Palette.text).monospacedDigit()
        }
        .help(help)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(text)
    }
}

// MARK: about

/// The line for Kansai Odysseus 1.0, the community run, shown with its emblem.
let odysseusLine = "Kansai Odysseus 1.0 — the community run — opens once it's announced, here and on the KansaiML website."

/// Beside the Odysseus emblem: what KansaiML's owner has announced about the community run. Nothing is fetched until Check is
/// pressed; then `kansai community` fetches the website's announcement once, and only one signed by the owner's key shows the
/// run's details.
struct OdysseusStatus: View {
    var model: AppModel

    private var checking: Bool { model.busy.contains("community") }

    /// "2026-12-01T18:00:00Z" as a date and time on this Mac's clock; anything else as written.
    static func when(_ iso: String) -> String {
        guard let d = ISO8601DateFormatter().date(from: iso) else { return iso }
        return d.formatted(date: .long, time: .shortened)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let c = model.community, c.verified, c.status != "closed" {   // closed: as if never announced
                HStack(spacing: 8) {
                    Text(c.run ?? "Kansai Odysseus 1.0").font(.kHeadline).foregroundStyle(Palette.text)
                    Chip(text: (c.status ?? "").capitalized, tone: c.open ? .ok : (c.status == "paused" ? .warn : .neutral))
                }
                if let s = c.summary { Text(s).font(.kBody).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true) }
                if let o = c.opens { Text("Opens " + Self.when(o)).font(.kSmall).foregroundStyle(Palette.dim) }
                if let how = c.join?.how { Text(how).font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true) }
                if let host = c.join?.host { Text(host).font(.kMono(12)).foregroundStyle(Palette.text).textSelection(.enabled) }
                HStack(spacing: 6) {
                    StatusDot(state: .ok, label: "Signed")
                    Text("Signed by KansaiML's owner").font(.kCaption).foregroundStyle(Palette.dim)
                }
            } else {
                Text(odysseusLine).font(.kBody).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true)
                if let c = model.community, c.announced, let reason = c.reason {
                    Text(reason).font(.kSmall).foregroundStyle(Palette.warn).fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack(spacing: 10) {
                Button { Task { await model.checkCommunity() } } label: { KLabel(checking ? "Checking…" : "Check whether it's open", "refresh") }
                    .buttonStyle(KButtonStyle(small: true))
                    .disabled(checking)
                    .help("Fetches the announcement from the KansaiML website once and checks its signature. Nothing is sent about this Mac.")
                if let t = model.communityChecked, model.communityError == nil {
                    Text((model.community?.announced == true ? "Checked " : "Not announced yet · checked ") + t.formatted(date: .omitted, time: .shortened))
                        .font(.kSmall).foregroundStyle(Palette.dim)
                }
            }
            .padding(.top, 4)
            if let e = model.communityError {
                Text(e).font(.kSmall).foregroundStyle(Palette.danger).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            }
        }
    }
}

/// App menu > About KansaiML: the logo, the versions, and the Odysseus emblem. Esc or Done closes it.
struct AboutOverlay: View {
    var model: AppModel

    private var appVersion: String { (Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String) ?? "development build" }

    var body: some View {
        ZStack {
            Palette.dark.opacity(0.8).ignoresSafeArea().onTapGesture { model.showAbout = false }.accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 16) {
                HStack(spacing: 12) {
                    PixelImage("logo", height: 40, label: "KansaiML")
                    PixelText("KANSAIML", scale: 4, color: .light)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("Version \(appVersion)").font(.kBodyMedium).foregroundStyle(Palette.text)
                    if let v = model.status?.version { Text("kansai \(v)").font(.kMono(12)).foregroundStyle(Palette.dim) }
                    Text("Train models together, across your Macs.").font(.kBody).foregroundStyle(Palette.dim)
                }
                .accessibilityElement(children: .combine)
                Rectangle().fill(Palette.maroon).frame(height: 1).accessibilityHidden(true)
                HStack(alignment: .top, spacing: 16) {
                    PixelImage("odysseus", height: 96, label: "Kansai Odysseus 1.0 emblem: a galley with the K on its sail")
                    OdysseusStatus(model: model)
                }
                Rectangle().fill(Palette.maroon).frame(height: 1).accessibilityHidden(true)
                HStack {
                    Text("Apache License 2.0.").font(.kSmall).foregroundStyle(Palette.dim)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 12)
                    Button { model.showAbout = false } label: { KLabel("Done") }.buttonStyle(KButtonStyle()).keyboardShortcut(.cancelAction)
                }
            }
            .padding(24)
            .frame(width: 500)
            .pixelPanel(fill: Palette.panel, step: 4)
            .accessibilityElement(children: .contain)
            .accessibilityAddTraits(.isModal)
        }
    }
}

import AppKit
import SwiftUI

/// A run's page: hosting it, its members (with an inspector for roles, permissions and rules), invites, run-wide rules, the audit log.
struct RunView: View {
    @Bindable var model: AppModel

    var body: some View {
        if let run = model.viewedRun {
            VStack(alignment: .leading, spacing: 14) {
                RunHeader(model: model, run: run)
                HStack(spacing: 12) {
                    PixelSegmented(options: RunSection.allCases.map { ($0, $0.rawValue) }, selection: $model.runSection, label: "Section")
                    Spacer()
                    Button { Task { await model.refreshRun() } } label: { KLabel("Refresh", "refresh") }
                        .buttonStyle(KButtonStyle(small: true)).help("Refresh (⌘R)")
                }
                if let e = model.runError { Notice(text: e) { model.runError = nil } }
                switch model.runSection {
                case .members: MembersSection(model: model, run: run)
                case .invites: PixelScroll { InvitesSection(model: model).padding(.bottom, 12) }
                case .rules: PixelScroll { RulesSection(model: model).padding(.bottom, 12) }
                case .log: PixelScroll { LogSection(model: model).padding(.bottom, 12) }
                }
            }
        } else {
            Panel {
                EmptyState(icon: "users", title: "This run is gone", text: "It no longer appears in kansai status. Pick another run in the sidebar.")
            }
        }
    }
}

// MARK: header and host

struct RunHeader: View {
    @Bindable var model: AppModel
    var run: RunEntry

    var body: some View {
        Panel(padding: 16, spacing: 10) {
            HStack(alignment: .center, spacing: 16) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 6) {
                        Chip(text: run.hosted ? "Hosted here" : "Joined")
                        Chip(text: (run.role ?? "?").capitalized, tone: run.role == "owner" ? .owner : .neutral)
                        if run.current { Chip(text: "Current run", tone: .ok) }
                        else {
                            Button { Task { await model.use(run.name) } } label: { KLabel("Make current") }
                                .buttonStyle(KButtonStyle(small: true)).help("kansai commands and Work act on the current run")
                        }
                    }
                    hostLine
                }
                Spacer(minLength: 12)
                if run.hosted { hostControls }
            }
            if let e = model.hostError { Notice(text: e) { model.hostError = nil } }
        }
    }

    @ViewBuilder private var hostLine: some View {
        if model.hosting(run.name), let h = model.host {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    StatusDot(state: .ok, label: "Hosting")
                    Text("Hosting at").font(.kBody).foregroundStyle(Palette.text)
                    Text(h.address).font(.kMono(13, .medium)).foregroundStyle(Palette.text).textSelection(.enabled)
                }
                HStack(spacing: 6) {
                    Text("Certificate").font(.kSmall).foregroundStyle(Palette.dim)
                    Text(h.fingerprint.prefix(32).enumerated().map { $0.offset > 0 && $0.offset % 4 == 0 ? " \($0.element)" : "\($0.element)" }.joined() + " …")
                        .font(.kMono(11)).foregroundStyle(Palette.dim).textSelection(.enabled).help(h.fingerprint)
                }
                .padding(.leading, 16)
                if let d = h.discovery, d != "on" { Text("Finding hosts by broadcast is off: \(d)").font(.kSmall).foregroundStyle(Palette.dim).padding(.leading, 16) }
            }
        } else if model.hostRunning && model.host == nil {
            HStack(spacing: 8) { StatusDot(state: .warn, label: "Starting"); Text("Starting the host…").font(.kBody).foregroundStyle(Palette.text) }
        } else if model.hostRunning, let other = model.host?.run {
            HStack(spacing: 8) { StatusDot(state: .off, label: "Not hosting"); Text("This app is hosting \(other). Stop it to host this run.").font(.kBody).foregroundStyle(Palette.dim) }
        } else if let lock = run.host {
            HStack(spacing: 8) {
                StatusDot(state: .ok, label: "Hosting")
                Text("Hosted on port \(lock.port.map(String.init) ?? "?") by another kansai process" + (lock.pid.map { " (pid \($0))" } ?? ""))
                    .font(.kBody).foregroundStyle(Palette.text)
            }
        } else if run.hosted {
            HStack(spacing: 8) {
                StatusDot(state: .off, label: "Not hosting")
                Text("Not hosting: machines can't reach this run until the host runs.").font(.kBody).foregroundStyle(Palette.dim)
            }
        } else {
            HStack(spacing: 8) {
                Text("Host").font(.kBody).foregroundStyle(Palette.dim)
                Text(run.address ?? "?").font(.kMono(13)).foregroundStyle(Palette.text).textSelection(.enabled)
            }
        }
    }

    @ViewBuilder private var hostControls: some View {
        if model.hosting(run.name) || (model.hostRunning && model.host == nil) {
            Button { model.stopHost() } label: { KLabel("Stop hosting", "stop") }.buttonStyle(KButtonStyle())
        } else if !model.hostRunning && run.host == nil {
            HStack(alignment: .bottom, spacing: 14) {
                Field(label: "Port", prompt: "7651", text: $model.hostPort, mono: true, width: 76)
                Toggle("Find by broadcast", isOn: $model.hostDiscovery).toggleStyle(PixelToggleStyle()).padding(.bottom, 6)
                    .help("Answer machines on this network that look for hosts, so they can join without an address")
                PrimaryButton(title: "Start hosting", icon: "play") { model.startHost() }
            }
        }
    }
}

// MARK: members

/// Generic "⋯" actions menu; in snapshots, just its button.
struct ActionsMenu<Items: View>: View {
    var label: String
    @ViewBuilder var items: Items
    @Environment(\.snapshotMode) private var snapshot
    var body: some View {
        let button = PixelIcon("more", size: 16, label: label).padding(4)
            .background(PixelFrame(step: 2).fill(Palette.panel))
            .overlay(PixelFrame(step: 2).inset(by: 1).stroke(Palette.light.opacity(0.35), lineWidth: 1.5))
        if snapshot { button } else {
            Menu { items } label: { button }
                .menuStyle(.button).buttonStyle(FocusableStyle()).menuIndicator(.hidden).fixedSize()
                .help(label)
        }
    }
}

struct MembersSection: View {
    @Bindable var model: AppModel
    var run: RunEntry

    var body: some View {
        HStack(alignment: .top, spacing: 16) {
            PixelScroll {
                VStack(alignment: .leading, spacing: 12) {
                    if model.members.isEmpty {
                        Panel { EmptyState(icon: "users", title: model.runLoadedFor == nil ? "Loading members…" : "No members", text: "Members appear once the run answers.") }
                    }
                    ForEach(model.members) { user in UserGroup(model: model, user: user) }
                }
                .padding(.bottom, 12)
            }
            PixelScroll { Inspector(model: model).padding(.bottom, 12) }
                .frame(width: 308)
        }
    }
}

struct UserGroup: View {
    @Bindable var model: AppModel
    var user: Member

    private var selected: Bool { model.inspected == user.id || user.machines.contains { $0.id == model.inspected } }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button { model.inspected = model.inspected == user.id ? nil : user.id } label: {
                HStack(spacing: 10) {
                    PixelIcon("user", size: 16).accessibilityHidden(true)
                    Text(user.name).font(.kHeadline).foregroundStyle(user.removed ? Palette.dim : Palette.text).lineLimit(1)
                    Chip(text: user.role.capitalized, tone: user.role == "owner" ? .owner : .neutral)
                    if user.removed { Chip(text: "Removed") }
                    Spacer(minLength: 8)
                    Text(user.id).font(.kMono(11)).foregroundStyle(Palette.dim)
                }
                .padding(.vertical, 4)
            }
            .buttonStyle(FocusableStyle())
            .accessibilityLabel("\(user.name), \(user.role)\(user.removed ? ", removed" : ""), \(user.machines.count) machine\(user.machines.count == 1 ? "" : "s")")
            .accessibilityHint("Shows role, permissions and rules")
            ForEach(user.machines) { m in MachineRow(model: model, user: user, machine: m) }
        }
        .padding(.horizontal, 14).padding(.vertical, 10)
        .pixelPanel(fill: selected ? Palette.panelHi : Palette.panel, step: 3, highlight: selected ? Palette.red : Palette.maroon)
    }
}

struct MachineRow: View {
    @Bindable var model: AppModel
    var user: Member
    var machine: MemberMachine

    var body: some View {
        let live = machine.live
        let online = (live?.online ?? false) && !machine.suspended && !machine.removed
        let paused = online && (live?.paused ?? false)
        HStack(spacing: 10) {
            StatusDot(state: dot(online: online, paused: paused), label: statusText(online: online, live: live))
            VStack(alignment: .leading, spacing: 1) {
                Text(machine.name).font(.kBodyMedium).foregroundStyle(machine.removed ? Palette.dim : Palette.text).lineLimit(1).truncationMode(.middle)
                Text(machine.id).font(.kMono(11)).foregroundStyle(Palette.dim)
            }
            .frame(width: 116, alignment: .leading)
            Group {
                if machine.removed { Text("Removed").font(.kSmall).foregroundStyle(Palette.dim) }
                else if machine.suspended { Chip(text: "Suspended", tone: .warn) }
                else if paused { Text("Paused: \(live?.reason ?? "")").font(.kSmall).foregroundStyle(Palette.warn).lineLimit(1).truncationMode(.tail).help(live?.reason ?? "") }
                else if online, let a = live?.allowed {
                    HStack(spacing: 8) {
                        MiniMeter(label: "CPU", value: a.cpu, floor: live?.floor?.cpu, ceiling: live?.ceiling?.cpu)
                        MiniMeter(label: "GPU", value: a.gpu, floor: live?.floor?.gpu, ceiling: live?.ceiling?.gpu)
                        MiniMeter(label: "RAM", value: a.ram, floor: live?.floor?.ram, ceiling: live?.ceiling?.ram)
                    }
                } else { Text("Not reporting").font(.kSmall).foregroundStyle(Palette.dim) }
            }
            Spacer(minLength: 6)
            if user.role != "owner" && !machine.removed {
                ActionsMenu(label: "Actions for \(machine.name)") {
                    Button("Permissions and rules…") { model.inspected = machine.id }
                    Button(machine.suspended ? "Resume" : "Suspend") {
                        Task { await model.change([machine.suspended ? "resume" : "suspend", machine.id],
                                                  done: machine.suspended ? "Resumed \(machine.name)" : "Suspended \(machine.name)") }
                    }
                    Divider()
                    Button("Remove \(machine.name)…", role: .destructive) { model.confirmRemove(machine.id) }
                }
            }
        }
        .padding(.leading, 20).padding(.vertical, 5).padding(.trailing, 2)
        .background { if model.inspected == machine.id { PixelFrame(step: 2).fill(Palette.maroon.opacity(0.55)) } }
    }

    private func dot(online: Bool, paused: Bool) -> DotState {
        if machine.removed { return .off }
        if machine.suspended { return .warnOutline }
        if paused { return .warn }
        return online ? .ok : .off
    }

    private func statusText(online: Bool, live: Live?) -> String {
        if machine.removed { return "Removed" }
        if machine.suspended { return "Suspended" }
        if online, live?.paused == true { return "Paused: \(live?.reason ?? "")" }
        return online ? "Online" : "Offline"
    }
}

// MARK: inspector

struct Inspector: View {
    @Bindable var model: AppModel

    var body: some View {
        if let u = model.member(model.inspected) { userPanel(u) }
        else if let (u, m) = model.machine(model.inspected) { machinePanel(u, m) }
        else {
            Panel {
                EmptyState(icon: "users", title: "Select a member", text: "Click a user to change their role, permissions and contribution rules. A machine's ⋯ menu opens its own.")
            }
        }
    }

    private func header(_ title: String, _ subtitle: String, id: String) -> some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.kTitle).foregroundStyle(Palette.text).lineLimit(1).truncationMode(.middle)
                Text(subtitle).font(.kSmall).foregroundStyle(Palette.dim)
                Text(id).font(.kMono(11)).foregroundStyle(Palette.dim).textSelection(.enabled)
            }
            Spacer()
            Button { model.inspected = nil } label: { PixelIcon("cross", size: 16, label: "Close inspector") }
                .buttonStyle(FocusableStyle()).help("Close the inspector")
        }
    }

    private func userPanel(_ u: Member) -> some View {
        Panel(spacing: 16, selected: true) {
            header(u.name, "\(u.role.capitalized) · \(u.machines.filter { !$0.removed }.count) machine\(u.machines.filter { !$0.removed }.count == 1 ? "" : "s")", id: u.id)
            if u.role == "owner" {
                Text("The owner can't be narrowed or removed, only replaced.").font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
            } else if !u.removed {
                VStack(alignment: .leading, spacing: 8) {
                    Heading(title: "Role")
                    PixelSegmented(options: Collab.assignableRoles.map { ($0, $0.capitalized) }, selection: Binding(get: { u.role }, set: { role in
                        guard role != u.role else { return }
                        Task { await model.change(["role", u.id, role], done: "\(u.name) is now \(role)") }
                    }), label: "Role")
                }
                permissions(u.permissions, id: u.id, detail: "Their role's permissions, plus any granted, minus any revoked.")
            }
            if !u.removed {
                rules(detail: "For all of \(u.name)'s machines. The narrowest rule wins, per resource.", target: u.id)
            }
            if u.role != "owner" && !u.removed {
                Rectangle().fill(Palette.maroon).frame(height: 1).accessibilityHidden(true)
                Button { model.confirmRemove(u.id) } label: { KLabel("Remove \(u.name)…", "trash") }.buttonStyle(KButtonStyle(kind: .destructive))
            }
        }
    }

    private func machinePanel(_ u: Member, _ m: MemberMachine) -> some View {
        Panel(spacing: 16, selected: true) {
            header(m.name, "Machine of \(u.name)", id: m.id)
            if !m.removed {
                permissions(m.permissions, id: m.id, detail: "Its user's permissions, minus any revoked for this machine alone.")
                rules(detail: "For this machine only. The narrowest rule wins.", target: m.id)
                Rectangle().fill(Palette.maroon).frame(height: 1).accessibilityHidden(true)
                HStack(spacing: 10) {
                    Button {
                        Task { await model.change([m.suspended ? "resume" : "suspend", m.id], done: m.suspended ? "Resumed \(m.name)" : "Suspended \(m.name)") }
                    } label: { KLabel(m.suspended ? "Resume" : "Suspend", m.suspended ? "play" : "pause") }.buttonStyle(KButtonStyle())
                    Button { model.confirmRemove(m.id) } label: { KLabel("Remove…", "trash") }.buttonStyle(KButtonStyle(kind: .destructive))
                }
            } else {
                Text("Removed. Its key no longer works.").font(.kBody).foregroundStyle(Palette.dim)
            }
        }
    }

    private func permissions(_ has: [String], id: String, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Heading(title: "Permissions", detail: detail)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 6, alignment: .leading), GridItem(.flexible(), spacing: 6, alignment: .leading)], alignment: .leading, spacing: 8) {
                ForEach(Collab.permissions, id: \.self) { p in
                    let on = has.contains(p)
                    Toggle(Collab.label(p).prefix(1).uppercased() + Collab.label(p).dropFirst(), isOn: Binding(get: { on }, set: { _ in
                        Task { await model.toggle(p, on: id, has: on) }
                    }))
                    .toggleStyle(PixelCheckboxStyle())
                }
            }
        }
    }

    private func rules(detail: String, target: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Heading(title: "Contribution", detail: detail)
            RuleRows(min: $model.inspectorMin, max: $model.inspectorMax, sliderWidth: 118)
            HStack(spacing: 10) {
                PrimaryButton(title: "Save rules", disabledReason: model.busy.contains("rules") ? "Saving…" : nil) {
                    Task { await model.saveRules(target: target, min: model.inspectorMin, max: model.inspectorMax) }
                }
                Button { Task { await model.saveRules(target: target, min: [:], max: [:], clear: true) } } label: { KLabel("Clear") }
                    .buttonStyle(KButtonStyle(small: true))
            }
        }
    }
}

/// At least / at most per resource, as one range slider each.
struct RuleRows: View {
    @Binding var min: [String: Double]
    @Binding var max: [String: Double]
    var sliderWidth: CGFloat = 220

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(["cpu", "gpu", "ram"], id: \.self) { r in
                let name = r == "ram" ? "Memory" : r.uppercased()
                HStack(spacing: 10) {
                    Text(name).font(.kBody).foregroundStyle(Palette.text).frame(width: 58, alignment: .leading)
                    PixelRangeSlider(low: Binding(get: { min[r] ?? 0 }, set: { min[r] = $0 }), high: Binding(get: { max[r] ?? 1 }, set: { max[r] = $0 }),
                                     width: sliderWidth, label: name)
                    Text(text(min[r] ?? 0, max[r] ?? 1)).font(.kSmallMedium).monospacedDigit().foregroundStyle(Palette.text).frame(width: 62, alignment: .trailing)
                }
            }
        }
    }

    private func text(_ lo: Double, _ hi: Double) -> String {
        switch (lo > 0.001, hi < 0.999) {
        case (false, false): return "No rule"
        case (true, false): return "≥ " + percentText(lo)
        case (false, true): return "≤ " + percentText(hi)
        case (true, true): return "\(Int((lo * 100).rounded()))–\(percentText(hi))"
        }
    }
}

// MARK: invites

struct InvitesSection: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            Panel {
                Heading(title: "New invite", detail: "A 16-digit code for one more machine. It is shown once.")
                HStack(alignment: .top, spacing: 28) {
                    labelled("Role") { PixelSegmented(options: Collab.assignableRoles.map { ($0, $0.capitalized) }, selection: $model.inviteRole, label: "Role") }
                    labelled("Expires after") {
                        PixelSegmented(options: [("30m", "30 min"), ("1h", "1 hour"), ("24h", "1 day"), ("7d", "7 days")], selection: $model.inviteExpiry, label: "Expires after")
                    }
                    labelled("Uses") {
                        HStack(spacing: 8) {
                            Button { model.inviteUses = Swift.max(1, model.inviteUses - 1) } label: { Text("−").frame(width: 12) }
                                .buttonStyle(KButtonStyle(small: true)).accessibilityLabel("Fewer uses")
                            Text("\(model.inviteUses)").font(.kBodyMedium).monospacedDigit().frame(width: 28)
                                .accessibilityLabel("\(model.inviteUses) use\(model.inviteUses == 1 ? "" : "s")")
                            Button { model.inviteUses = Swift.min(50, model.inviteUses + 1) } label: { Text("+").frame(width: 12) }
                                .buttonStyle(KButtonStyle(small: true)).accessibilityLabel("More uses")
                        }
                    }
                }
                PrimaryButton(title: "Make invite", icon: "key", disabledReason: model.busy.contains("invite") ? "Making…" : nil) {
                    Task { await model.makeInvite() }
                }
            }
            Panel(spacing: 10) {
                Heading(title: "Open invites", detail: "Codes aren't kept, only a slow hash of each: an open invite can be cancelled, not shown again.")
                if model.invites.isEmpty { Text("No open invites.").font(.kBody).foregroundStyle(Palette.dim).padding(.top, 4) }
                VStack(spacing: 0) {
                    ForEach(model.invites) { i in
                        HStack(spacing: 12) {
                            PixelIcon("key", size: 16).accessibilityHidden(true)
                            Text(i.id).font(.kMono(12)).foregroundStyle(Palette.text)
                            Chip(text: (i.role ?? "another machine").capitalized)
                            Text("\(i.uses) use\(i.uses == 1 ? "" : "s") left").font(.kBody).monospacedDigit().foregroundStyle(Palette.text)
                            Text("ends in " + ago(i.expires - Date().timeIntervalSince1970)).font(.kBody).monospacedDigit().foregroundStyle(Palette.dim)
                            Spacer()
                            Button { model.confirmCancel(i) } label: { KLabel("Cancel invite…") }
                                .buttonStyle(KButtonStyle(kind: .destructive, small: true)).disabled(model.busy.contains("cancel:" + i.id))
                        }
                        .padding(.vertical, 8)
                        .accessibilityElement(children: .combine)
                        if i.id != model.invites.last?.id { Rectangle().fill(Palette.maroon).frame(height: 1).accessibilityHidden(true) }
                    }
                }
            }
        }
    }

    private func labelled<C: View>(_ label: String, @ViewBuilder _ content: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 6) { Text(label).font(.kSmallMedium).foregroundStyle(Palette.text); content() }
    }
}

/// The new invite's code, large, once. Esc or Done closes it.
struct InviteCodeOverlay: View {
    @Bindable var model: AppModel
    var invite: NewInvite

    var body: some View {
        ZStack {
            Palette.dark.opacity(0.84).ignoresSafeArea().accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 16) {
                Heading(title: "Invite code", detail: [invite.run, model.inviteRole.capitalized, invite.expires_in.map { "ends in " + ago($0) }].compactMap { $0 }.joined(separator: " · "))
                PixelText(invite.code, scale: 6, color: .light)
                    .padding(.vertical, 22)
                    .frame(maxWidth: .infinity)
                    .background(PixelFrame(step: 4).fill(Palette.dark))
                    .overlay(PixelFrame(step: 4).inset(by: 1).stroke(Palette.maroon, lineWidth: 2))
                VStack(alignment: .leading, spacing: 6) {
                    Text("On the other machine").font(.kSmallMedium).foregroundStyle(Palette.text)
                    HStack(spacing: 12) {
                        Text(model.joinCommand(for: invite.code)).font(.kMono(13)).foregroundStyle(Palette.text).textSelection(.enabled).lineLimit(1)
                            .padding(.horizontal, 10).padding(.vertical, 8).frame(maxWidth: .infinity, alignment: .leading)
                            .background(PixelFrame(step: 2).fill(Palette.dark))
                            .overlay(PixelFrame(step: 2).inset(by: 1).stroke(Palette.maroon, lineWidth: 2))
                        PrimaryButton(title: "Copy", icon: "copy") { model.copyInvite() }
                    }
                    Text(invite.address == nil
                         ? "This run isn't being hosted yet: start the host before they join."
                         : "On the same network the other machine finds this host by itself; from elsewhere it needs --host as above.")
                        .font(.kSmall).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
                }
                HStack(spacing: 10) {
                    StatusDot(state: .warn, label: "Note")
                    Text("Shown once. The code isn't stored anywhere.").font(.kBody).foregroundStyle(Palette.text)
                    Spacer()
                    Button { model.newInvite = nil } label: { KLabel("Done") }.buttonStyle(KButtonStyle()).keyboardShortcut(.cancelAction)
                }
            }
            .padding(24)
            .frame(width: 860)
            .pixelPanel(fill: Palette.panel, step: 4)
            .accessibilityElement(children: .contain)
            .accessibilityAddTraits(.isModal)
        }
    }
}

// MARK: rules

struct RulesSection: View {
    @Bindable var model: AppModel

    var body: some View {
        HStack(alignment: .top, spacing: 20) {
            Panel {
                Heading(title: "Rules for every machine", detail: "The least a machine must be able to give, and the most it may. A machine that can't give its minimum pauses.")
                RuleRows(min: $model.ruleMin, max: $model.ruleMax, sliderWidth: 240)
                Text("Rules for one user or machine are in the member's inspector; the narrowest rule wins, per resource. Setting rules needs manage_run.")
                    .font(.kSmall).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 12) {
                    PrimaryButton(title: "Save rules", disabledReason: model.busy.contains("rules") ? "Saving…" : nil) {
                        Task { await model.saveRules(target: nil, min: model.ruleMin, max: model.ruleMax) }
                    }
                    Button { Task { await model.saveRules(target: nil, min: [:], max: [:], clear: true) } } label: { KLabel("Clear rules") }
                        .buttonStyle(KButtonStyle())
                }
            }
            Panel(spacing: 10) {
                Heading(title: "Set so far", detail: "From the audit log: kansai keeps the rules but has no command that lists them.")
                let set = model.log.filter { $0.action == "set_contribution" }
                if set.isEmpty { Text("No rules in the last 50 entries.").font(.kBody).foregroundStyle(Palette.dim) }
                ForEach(set.prefix(6)) { e in
                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text(target(e)).font(.kBodyMedium).foregroundStyle(Palette.text)
                            Spacer()
                            Text(stamp(e.t)).font(.kSmall).monospacedDigit().foregroundStyle(Palette.dim)
                        }
                        Text("At least \(shares(e.detail["minimum"])) · at most \(shares(e.detail["maximum"]))").font(.kSmall).foregroundStyle(Palette.dim)
                    }
                    .padding(.vertical, 4)
                    .accessibilityElement(children: .combine)
                }
            }
            .frame(width: 300)
        }
    }

    private func target(_ e: LogEntry) -> String {
        if case .string(let t)? = e.detail["target"] { return model.name(of: t) }
        return "Every machine"
    }

    private func shares(_ v: JSONValue?) -> String {
        guard case .object(let o)? = v, !o.isEmpty else { return "none" }
        return o.keys.sorted().map { k in
            if case .number(let n)? = o[k] { return "\(k.uppercased()) \(percentText(n))" }
            return k
        }.joined(separator: ", ")
    }
}

// MARK: log

struct LogSection: View {
    var model: AppModel

    var body: some View {
        Panel(spacing: 6) {
            Heading(title: "Audit log", detail: "The last 50 changes, newest first. Each entry holds the hash of the one before.")
            if model.log.isEmpty { Text("Nothing logged yet.").font(.kBody).foregroundStyle(Palette.dim) }
            VStack(spacing: 0) {
                ForEach(model.log) { e in
                    HStack(alignment: .firstTextBaseline, spacing: 14) {
                        Text(stamp(e.t)).font(.kSmall).monospacedDigit().foregroundStyle(Palette.dim).frame(width: 96, alignment: .leading)
                        Text(sentence(e.action)).font(.kBodyMedium).foregroundStyle(Palette.text).frame(width: 130, alignment: .leading)
                        Text(model.name(of: e.actor)).font(.kBody).foregroundStyle(Palette.text).frame(width: 110, alignment: .leading).lineLimit(1)
                        Text(detail(e)).font(.kSmall).foregroundStyle(Palette.dim).lineLimit(1).truncationMode(.tail).help(detail(e))
                        Spacer(minLength: 0)
                    }
                    .padding(.vertical, 6)
                    .accessibilityElement(children: .combine)
                    if e.id != model.log.last?.id { Rectangle().fill(Palette.maroon.opacity(0.7)).frame(height: 1).accessibilityHidden(true) }
                }
            }
        }
    }

    private func detail(_ e: LogEntry) -> String {
        e.detail.keys.sorted().compactMap { k in
            let v = e.detail[k]!
            if v.isEmpty { return nil }
            if case .string(let s) = v { return "\(k.replacingOccurrences(of: "_", with: " ")) \(model.name(of: s))" }
            return "\(k.replacingOccurrences(of: "_", with: " ")) \(v.description)"
        }.joined(separator: " · ")
    }
}

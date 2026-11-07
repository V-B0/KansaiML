import AppKit
import SwiftUI

/// Join a run with a 16-digit invite code: four boxes of four, the last (check) digit tested as soon as it is typed.
struct JoinView: View {
    @Bindable var model: AppModel

    var body: some View {
        PixelScroll {
            VStack(alignment: .leading, spacing: 20) {
                Panel(spacing: 16) {
                    Heading(title: "Invite code", detail: "The 16 digits the run's owner gave you. Type them, or paste them with ⌘V.")
                    CodeEntry(digits: $model.joinDigits)
                    checkLine
                    HStack(alignment: .top, spacing: 16) {
                        Field(label: "Host", optional: true, prompt: "found on this network", text: $model.joinHost, mono: true) { submit() }
                        Field(label: "This machine's name", optional: true, prompt: model.status?.machine.name ?? "this Mac's name", text: $model.joinMachine) { submit() }
                        Field(label: "Your name in the run", optional: true, prompt: "your login", text: $model.joinUser) { submit() }
                    }
                    Text(JoinView.notice(machine: machineName)).font(.kBody).foregroundStyle(Palette.dim)
                        .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                        .accessibilityLabel("What joining shares: " + JoinView.notice(machine: machineName))
                    HStack(spacing: 12) {
                        PrimaryButton(title: model.busy.contains("join") ? "Joining…" : "Join run", icon: "key", disabledReason: model.joinBlocker,
                                      shortcut: .defaultAction) { submit() }
                        if !model.joinDigits.isEmpty {
                            Button { model.joinDigits = ""; model.joinError = nil } label: { KLabel("Clear code") }.buttonStyle(KButtonStyle())
                        }
                    }
                    if let e = model.joinError { Notice(text: e) { model.joinError = nil } }
                }
                if let j = model.joined { joinedPanel(j) }
            }
            .padding(.bottom, 12)
        }
    }

    private func submit() { if model.joinBlocker == nil { Task { await model.join() } } }

    private var machineName: String {
        let typed = model.joinMachine.trimmingCharacters(in: .whitespaces)
        return typed.isEmpty ? (model.status?.machine.name ?? "this Mac") : typed
    }

    /// The notice `kansai join` prints before joining. Pressing Join counts as agreeing to it.
    static func notice(machine: String) -> String {
        "Joining shares with the run's host, and with members who can view the run: your name in the run and this machine's name (\(machine)); this machine's IP address, which the host's log keeps; and while Work runs, how much CPU, GPU and memory Kansai may use and whether it's paused. The host can't run code here; it can send jobs and models only within the limits you set."
    }

    @ViewBuilder private var checkLine: some View {
        HStack(spacing: 8) {
            switch model.joinCheck {
            case .incomplete(let n):
                StatusDot(state: .off, label: "Incomplete")
                Text("\(n) of 16 digits").font(.kBody).monospacedDigit().foregroundStyle(Palette.dim)
            case .ok:
                StatusDot(state: .ok, label: "Valid")
                Text("The check digit matches.").font(.kBody).foregroundStyle(Palette.text)
            case .typo:
                StatusDot(state: .danger, label: "Typo")
                Text("Typo: the last digit doesn't match the others.").font(.kBody).foregroundStyle(Palette.danger)
            case .malformed:
                StatusDot(state: .danger, label: "Malformed")
                Text("An invite code is 16 digits.").font(.kBody).foregroundStyle(Palette.danger)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private func joinedPanel(_ j: JoinResult) -> some View {
        Panel {
            Heading(title: "Joined \(j.run)",
                    detail: "As \(j.whoami.user_name ?? "?") (\(j.whoami.role ?? "?")), this machine as \(j.whoami.machine_name ?? "?"). The host's certificate is pinned from now on.")
            HStack(spacing: 6) {
                Text("Host").font(.kSmall).foregroundStyle(Palette.dim)
                Text(j.address).font(.kMono(12)).foregroundStyle(Palette.text).textSelection(.enabled)
            }
            HStack(spacing: 12) {
                PrimaryButton(title: "Start working", icon: "bolt") { model.joined = nil; model.open(.work) }
                Button { model.joined = nil; model.open(.mac) } label: { KLabel("Set limits first", "gauge") }.buttonStyle(KButtonStyle())
                Button { model.joined = nil } label: { KLabel("Done") }.buttonStyle(KButtonStyle(kind: .quiet))
            }
        }
    }
}

/// Sixteen digit slots in four boxes, drawn in the pixel face. Typing fills them in order, Delete takes the last one back, and a
/// pasted code (with or without spaces and dashes) fills them all. Not a text field, so it looks the same in snapshots.
struct CodeEntry: View {
    @Binding var digits: String
    @FocusState private var focused: Bool
    @Environment(\.snapshotMode) private var snapshot

    var body: some View {
        let d = Array(digits)
        let check = InviteCode.check(digits)
        let typo = check == .typo
        let showFocus = focused || snapshot
        HStack(spacing: 14) {
            ForEach(0..<4, id: \.self) { box in
                HStack(spacing: 6) {
                    ForEach(0..<4, id: \.self) { k in
                        let i = box * 4 + k
                        ZStack {
                            if i < d.count {
                                PixelText(String(d[i]), scale: 5, color: (typo && i == 15) ? .red : .light).accessibilityHidden(true)
                            } else {
                                Rectangle().fill(i == d.count && showFocus ? Palette.red : Palette.maroon).frame(width: 24, height: 4).offset(y: 16)
                            }
                        }
                        .frame(width: 32, height: 48)
                    }
                }
                .padding(.horizontal, 10).padding(.vertical, 6)
                .background(PixelFrame(step: 3).fill(Palette.dark))
                .overlay(PixelFrame(step: 3).inset(by: 1).stroke(typo && box == 3 ? Palette.danger : (showFocus ? Palette.red : Palette.maroon), lineWidth: 2))
            }
        }
        .padding(4)
        .contentShape(Rectangle())
        .focusable()
        .focused($focused)
        .focusEffectDisabled()
        .onTapGesture { focused = true }
        .onKeyPress(phases: .down) { press in
            if press.key == .delete || press.characters == "\u{7F}" || press.characters == "\u{8}" {
                if !digits.isEmpty { digits.removeLast() }
                return .handled
            }
            if press.modifiers.contains(.command) { return .ignored }
            let typed = press.characters.filter { $0.isASCII && $0.isNumber }
            guard !typed.isEmpty else { return press.characters == " " || press.characters == "-" ? .handled : .ignored }
            digits = String((digits + typed).prefix(16))
            return .handled
        }
        .onPasteCommand(of: [.plainText]) { providers in
            for p in providers {
                _ = p.loadObject(ofClass: NSString.self) { obj, _ in
                    guard let s = (obj as? NSString).map(String.init) else { return }
                    let only = s.filter { $0.isASCII && $0.isNumber }
                    DispatchQueue.main.async { digits = String(only.prefix(16)) }
                }
            }
        }
        .onAppear { if !snapshot { focused = true } }
        .accessibilityElement()
        .accessibilityLabel("Invite code")
        .accessibilityValue(accessibilityValue(check))
        .accessibilityHint("Type the 16 digits; Delete removes the last one")
    }

    private func accessibilityValue(_ check: InviteCode.Check) -> String {
        switch check {
        case .incomplete(let n): return "\(n) of 16 digits" + (n > 0 ? ": " + InviteCode.grouped(digits) : "")
        case .ok: return "16 digits, the check digit matches: " + InviteCode.grouped(digits)
        case .typo: return "16 digits, typo: the last digit doesn't match the others"
        case .malformed: return "not a 16-digit code"
        }
    }
}

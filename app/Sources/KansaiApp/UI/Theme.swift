import AppKit
import SwiftUI

// The controls both apps draw with (installer/Sources/KansaiInstaller/Theme.swift is a symlink to this file): the stepped pixel
// frames and palette, with the system font for everything that is read rather than looked at. Nothing here knows about either app's model.
//
// Type roles, three and no more:
//   display  the 5x7 pixel face (PixelText): the wordmark, screen titles, a run's name as a page title, invite-code digits
//   text     SF Pro, sentence case: 11 caption, 12 small, 13 body, 15 headline, 20 title
//   data     SF Mono: ids, addresses, fingerprints, typed codes, command lines
// Numbers that change (percentages, sizes, times) use tabular digits.

// MARK: snapshots

/// True while a screen is rendered to a PNG with ImageRenderer. ImageRenderer draws only what SwiftUI draws itself, so the few views
/// AppKit provides (text fields, scroll views, menus) show a look-alike instead.
private struct SnapshotModeKey: EnvironmentKey { static let defaultValue = false }
private struct SnapshotScrollKey: EnvironmentKey { static let defaultValue: CGFloat = 0 }
extension EnvironmentValues {
    var snapshotMode: Bool {
        get { self[SnapshotModeKey.self] }
        set { self[SnapshotModeKey.self] = newValue }
    }
    /// How far a snapshot scrolls its PixelScroll down, to show what lies below the fold.
    var snapshotScroll: CGFloat {
        get { self[SnapshotScrollKey.self] }
        set { self[SnapshotScrollKey.self] = newValue }
    }
}

// MARK: type

extension Font {
    static let kCaption = Font.system(size: 11)
    static let kCaptionMedium = Font.system(size: 11, weight: .medium)
    static let kSmall = Font.system(size: 12)
    static let kSmallMedium = Font.system(size: 12, weight: .medium)
    static let kBody = Font.system(size: 13)
    static let kBodyMedium = Font.system(size: 13, weight: .medium)
    static let kBodySemibold = Font.system(size: 13, weight: .semibold)
    static let kHeadline = Font.system(size: 15, weight: .semibold)
    static let kTitle = Font.system(size: 20, weight: .semibold)
    static func kMono(_ size: CGFloat = 12, _ weight: Font.Weight = .regular) -> Font { .system(size: size, weight: weight, design: .monospaced) }
}

extension View {
    /// Body text: SF Pro 13, primary colour unless given.
    func body13(_ color: Color = Palette.text) -> some View { font(.kBody).foregroundStyle(color) }
    /// Secondary text: the dimmed light colour (6.2:1 on a panel).
    func secondaryText(_ font: Font = .kBody) -> some View { self.font(font).foregroundStyle(Palette.dim) }
}

func percentText(_ x: Double?) -> String { x.map { String(format: "%.0f%%", $0 * 100) } ?? "–" }

// MARK: background

/// The dark ground with a faint dithered band at the bottom edge, drawn once per size. The installer's welcome screen adds a slow,
/// sparse ember drift (`embers`), which stops for Reduce Motion and while the app is in the background; nothing else moves.
struct PixelBackground: View {
    var embers = false
    var animated = true
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var appActive = true

    var body: some View {
        ZStack {
            Canvas { gc, size in
                let cell: CGFloat = 6
                gc.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Palette.dark))
                // ordered 4x4 Bayer threshold: rows get denser toward the bottom edge
                let bayer: [[Int]] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]
                let cols = Int(size.width / cell) + 1, rows = Int(size.height / cell) + 1
                let start = Double(rows) * 0.88
                var path = Path()
                for r in Int(start)..<rows {
                    let density = (Double(r) - start) / (Double(rows) - start)
                    for c in 0..<cols where Double(bayer[r % 4][c % 4]) / 16.0 < density * 0.42 {
                        path.addRect(CGRect(x: CGFloat(c) * cell, y: CGFloat(r) * cell, width: cell, height: cell))
                    }
                }
                gc.fill(path, with: .color(Palette.maroon.opacity(0.55)))
            }
            if embers {
                TimelineView(.animation(minimumInterval: 1.0 / 4.0, paused: !animated || reduceMotion || !appActive)) { ctx in
                    let t = (animated && !reduceMotion) ? ctx.date.timeIntervalSinceReferenceDate : 0
                    Canvas { gc, size in
                        let cell: CGFloat = 6
                        var rng = SplitMix(12345)
                        for i in 0..<16 {
                            let bx = Double(rng.next() % 10000) / 10000, by = Double(rng.next() % 10000) / 10000
                            let speed = 2 + Double(rng.next() % 4)
                            let phase = Double(rng.next() % 628) / 100
                            // embers stay in the lower part of the window, below the content, rising out of the dithered band
                            let top = size.height * 0.62, span = size.height - top
                            let y = top + (by * span - fmod(t * speed, span) + span).truncatingRemainder(dividingBy: span)
                            let x = bx * size.width + sin(t * 0.3 + phase) * 6
                            let px = CGFloat((x / cell).rounded(.down)) * cell, py = CGFloat((y / cell).rounded(.down)) * cell
                            let color: Color = i % 5 == 0 ? Palette.light : (i % 3 == 0 ? Palette.gray : Palette.red)
                            gc.fill(Path(CGRect(x: px, y: py, width: cell, height: cell)), with: .color(color.opacity(0.55)))
                        }
                    }
                }
                .accessibilityHidden(true)
            }
        }
        .ignoresSafeArea()
        .accessibilityHidden(true)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in appActive = true }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didResignActiveNotification)) { _ in appActive = false }
    }
}

struct SplitMix {
    var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}

// MARK: focus

extension View {
    /// The keyboard focus ring: a stepped frame in the light colour, 4 pt outside the control (visible on dark, panel, maroon and red).
    func focusRing(_ on: Bool, step: CGFloat = 2) -> some View {
        overlay { if on { PixelFrame(step: step + 1).stroke(Palette.light, lineWidth: 2).padding(-4).allowsHitTesting(false) } }
    }

    @ViewBuilder func optionalShortcut(_ s: KeyboardShortcut?) -> some View {
        if let s { keyboardShortcut(s) } else { self }
    }
}

/// A button that draws only its label, plus the focus ring and a pressed dim. For rows, segments, switches, menus.
struct FocusableStyle: ButtonStyle {
    var step: CGFloat = 2
    @Environment(\.isFocused) private var focused
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.opacity(configuration.isPressed ? 0.8 : 1).focusRing(focused, step: step).contentShape(Rectangle())
    }
}

// MARK: buttons

enum ButtonKind { case primary, secondary, destructive, quiet }

/// Buttons: one primary (red) per panel, the rest outlined; destructive ones are danger-red text and outline, and ask first.
struct KButtonStyle: ButtonStyle {
    var kind: ButtonKind = .secondary
    var small = false
    @State private var hover = false
    @Environment(\.isEnabled) private var enabled
    @Environment(\.isFocused) private var focused

    func makeBody(configuration: Configuration) -> some View {
        let pressed = configuration.isPressed
        let fill: Color, stroke: Color?, label: Color
        if !enabled {
            fill = .clear; stroke = Palette.gray; label = Palette.dim
        } else {
            switch kind {
            case .primary:
                fill = pressed ? Color(hex: 0xA8121B) : (hover ? Color(hex: 0xDA2C36) : Palette.red); stroke = nil; label = Palette.ink
            case .secondary:
                fill = pressed ? Palette.maroon : (hover ? Color(hex: 0x3D070B) : Palette.panel); stroke = Palette.light.opacity(0.5); label = Palette.text
            case .destructive:
                fill = pressed ? Color(hex: 0x4A1214) : (hover ? Color(hex: 0x3A0C0E) : Palette.panel); stroke = Palette.danger; label = Palette.danger
            case .quiet:
                fill = pressed ? Palette.maroon : (hover ? Palette.maroon.opacity(0.6) : .clear); stroke = nil; label = Palette.text
            }
        }
        return configuration.label
            .font(kind == .primary ? (small ? .kSmallMedium : .kBodySemibold) : (small ? .kSmallMedium : .kBodyMedium))
            .foregroundStyle(label)
            .padding(.horizontal, small ? 9 : 14).padding(.vertical, small ? 4 : 7)
            .background { PixelFrame(step: 2).fill(fill) }
            .overlay { if let stroke { PixelFrame(step: 2).inset(by: 1).stroke(stroke, lineWidth: 2) } }
            .focusRing(focused)
            .contentShape(Rectangle())
            .onHover { hover = $0 }
    }
}

/// A button's content: an optional 16 px sprite and a sentence-case title. The sprite is hidden from VoiceOver: the title says it.
struct KLabel: View {
    var title: String
    var icon: String?
    init(_ title: String, _ icon: String? = nil) { self.title = title; self.icon = icon }
    var body: some View {
        HStack(spacing: 6) {
            if let icon { PixelIcon(icon, size: 16).accessibilityHidden(true) }
            if !title.isEmpty { Text(title) }
        }
    }
}

/// The primary action of a panel. Disabled, it stays an outline and says why next to it, instead of turning into a grey slab.
struct PrimaryButton: View {
    var title: String
    var icon: String? = nil
    /// nil: enabled. Otherwise the reason it can't be used yet ("Enter all 16 digits").
    var disabledReason: String? = nil
    var shortcut: KeyboardShortcut? = nil
    var action: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Button(action: action) { KLabel(title, icon) }
                .buttonStyle(KButtonStyle(kind: .primary))
                .disabled(disabledReason != nil)
                .optionalShortcut(shortcut)
                .accessibilityHint(disabledReason ?? "")
            if let disabledReason { Text(disabledReason).font(.kSmall).foregroundStyle(Palette.dim) }
        }
    }
}

// MARK: switches, checkboxes, segments, menus

/// An on/off switch drawn on the pixel grid, then the label.
struct PixelToggleStyle: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        Button { configuration.isOn.toggle() } label: {
            HStack(spacing: 10) {
                ZStack(alignment: configuration.isOn ? .trailing : .leading) {
                    Rectangle().fill(configuration.isOn ? Palette.red : Palette.dark).frame(width: 36, height: 18)
                    Rectangle().fill(configuration.isOn ? Palette.ink : Palette.gray).frame(width: 12, height: 12).padding(3)
                }
                .overlay(Rectangle().strokeBorder(configuration.isOn ? Palette.red : Palette.gray, lineWidth: 1))
                .frame(width: 36, height: 18)
                configuration.label.font(.kBody).foregroundStyle(Palette.text)
            }
        }
        .buttonStyle(FocusableStyle(step: 1))
        .accessibilityElement(children: .combine)
        .accessibilityValue(configuration.isOn ? "On" : "Off")
        .accessibilityAddTraits(.isToggle)
    }
}

/// A checkbox on the pixel grid: a red square with a light core when on.
struct PixelCheckboxStyle: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        Button { configuration.isOn.toggle() } label: {
            HStack(spacing: 8) {
                ZStack {
                    Rectangle().fill(configuration.isOn ? Palette.red : Palette.dark)
                    Rectangle().strokeBorder(configuration.isOn ? Palette.red : Palette.light.opacity(0.55), lineWidth: 2)
                    if configuration.isOn { Rectangle().fill(Palette.ink).frame(width: 6, height: 6) }
                }
                .frame(width: 14, height: 14)
                configuration.label.font(.kBody).foregroundStyle(Palette.text).lineLimit(1)
            }
        }
        .buttonStyle(FocusableStyle(step: 1))
        .accessibilityElement(children: .combine)
        .accessibilityValue(configuration.isOn ? "Checked" : "Unchecked")
        .accessibilityAddTraits(.isToggle)
    }
}

/// A segmented control: a dark well, the chosen segment filled red.
struct PixelSegmented<T: Hashable>: View {
    var options: [(T, String)]
    @Binding var selection: T
    var label: String = ""

    var body: some View {
        HStack(spacing: 2) {
            ForEach(Array(options.enumerated()), id: \.offset) { _, o in
                let on = o.0 == selection
                Button { selection = o.0 } label: {
                    Text(o.1).font(.kSmallMedium).foregroundStyle(on ? Palette.ink : Palette.text)
                        .padding(.horizontal, 11).padding(.vertical, 4)
                        .background { if on { PixelFrame(step: 2).fill(Palette.red) } }
                }
                .buttonStyle(FocusableStyle())
                .accessibilityAddTraits(on ? [.isButton, .isSelected] : .isButton)
            }
        }
        .padding(3)
        .background(PixelFrame(step: 3).fill(Palette.dark))
        .overlay(PixelFrame(step: 3).inset(by: 1).stroke(Palette.maroon, lineWidth: 2))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label)
    }
}

/// A drop-down drawn as a pixel well; the list itself is the system menu.
struct PixelPicker<T: Hashable>: View {
    var options: [(T, String)]
    @Binding var selection: T
    var width: CGFloat = 220
    @Environment(\.snapshotMode) private var snapshot

    var body: some View {
        if snapshot { label } else {
            Menu {
                ForEach(Array(options.enumerated()), id: \.offset) { _, o in Button(o.1) { selection = o.0 } }
            } label: { label }
            .menuStyle(.button).buttonStyle(FocusableStyle()).menuIndicator(.hidden)
        }
    }

    private var label: some View {
        HStack {
            Text(options.first { $0.0 == selection }?.1 ?? "–").font(.kBody).foregroundStyle(Palette.text).lineLimit(1)
            Spacer(minLength: 6)
            PixelIcon("chevron_down", size: 16).accessibilityHidden(true)
        }
        .padding(.horizontal, 10).padding(.vertical, 6).frame(width: width)
        .background(PixelFrame(step: 2).fill(Palette.dark))
        .overlay(PixelFrame(step: 2).inset(by: 1).stroke(Palette.maroon, lineWidth: 2))
    }
}

// MARK: bars and sliders

/// A bar on the pixel grid. `ticks` (fractions of the bar) mark a floor and a ceiling.
struct PixelProgress: View {
    var value: Double
    var total: Double = 1
    var width: CGFloat? = nil
    var height: CGFloat = 10
    var color: Color = Palette.red
    var ticks: [Double] = []

    var body: some View {
        GeometryReader { geo in
            let f = total <= 0 ? 0 : min(1, max(0, value / total))
            let inner = geo.size.width - 4
            let filled = (inner * f / 2).rounded(.down) * 2
            ZStack(alignment: .leading) {
                Rectangle().fill(Palette.dark).frame(height: height)
                Rectangle().fill(color).frame(width: max(0, filled), height: height - 4).padding(.leading, 2)
                Rectangle().strokeBorder(Palette.maroon, lineWidth: 1).frame(height: height)
                ForEach(Array(ticks.enumerated()), id: \.offset) { _, t in
                    Rectangle().fill(Palette.light).frame(width: 2, height: height + 6)
                        .offset(x: 2 + (inner * min(1, max(0, t))).rounded() - 1)
                }
            }
            .frame(height: height + 6)
        }
        .frame(width: width, height: height + 6)
        .accessibilityHidden(true)
    }
}

/// A slider on the pixel grid: drag, click, or focus it and use the arrow keys. `step` snaps the value (0.05 = 5 %).
struct PixelSlider: View {
    @Binding var value: Double
    var range: ClosedRange<Double>
    var width: CGFloat = 180
    var step: Double = 0.05
    var label: String = ""
    @FocusState private var focused: Bool
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        let f = (min(range.upperBound, max(range.lowerBound, value)) - range.lowerBound) / (range.upperBound - range.lowerBound)
        ZStack(alignment: .leading) {
            Rectangle().fill(Palette.dark).frame(height: 8).overlay(Rectangle().strokeBorder(Palette.maroon, lineWidth: 1))
            Rectangle().fill(enabled ? Palette.red : Palette.gray).frame(width: max(0, width * f), height: 8)
            Rectangle().fill(enabled ? Palette.light : Palette.gray).frame(width: 10, height: 20)
                .overlay(Rectangle().strokeBorder(Palette.dark, lineWidth: 2))
                .focusRing(focused, step: 1)
                .offset(x: width * f - 5)
        }
        .frame(width: width, height: 24)
        .contentShape(Rectangle())
        .focusable(enabled)
        .focused($focused)
        .focusEffectDisabled()
        .onKeyPress(.leftArrow) { nudge(-1); return .handled }
        .onKeyPress(.rightArrow) { nudge(1); return .handled }
        .gesture(DragGesture(minimumDistance: 0).onChanged { g in
            guard enabled else { return }
            set(range.lowerBound + min(1, max(0, g.location.x / width)) * (range.upperBound - range.lowerBound))
        })
        .accessibilityElement()
        .accessibilityLabel(label)
        .accessibilityValue(percentText(value))
        .accessibilityAdjustableAction { dir in nudge(dir == .increment ? 1 : -1) }
    }

    private func nudge(_ d: Double) { set(value + d * step) }
    private func set(_ v: Double) { value = min(range.upperBound, max(range.lowerBound, (v / step).rounded() * step)) }
}

/// Two handles on one bar: the least and the most (a contribution rule). Drag the nearer handle; with focus, the arrow keys move the
/// upper one and Option-arrows the lower one.
struct PixelRangeSlider: View {
    @Binding var low: Double
    @Binding var high: Double
    var width: CGFloat = 170
    var step: Double = 0.05
    var label: String = ""
    @State private var dragging: Int? = nil
    @FocusState private var focused: Bool

    var body: some View {
        let lo = min(1, max(0, low)), hi = min(1, max(0, high))
        ZStack(alignment: .leading) {
            Rectangle().fill(Palette.dark).frame(height: 8).overlay(Rectangle().strokeBorder(Palette.maroon, lineWidth: 1))
            Rectangle().fill(Palette.red).frame(width: max(0, width * (hi - lo)), height: 8).offset(x: width * lo)
            handle.offset(x: width * lo - 5)
            handle.offset(x: width * hi - 5)
        }
        .frame(width: width, height: 24)
        .focusRing(focused, step: 1)
        .contentShape(Rectangle())
        .focusable()
        .focused($focused)
        .focusEffectDisabled()
        .onKeyPress(keys: [.leftArrow, .rightArrow]) { press in
            let d = (press.key == .rightArrow ? 1.0 : -1.0) * step
            if press.modifiers.contains(.option) { setLow(low + d) } else { setHigh(high + d) }
            return .handled
        }
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { g in
                let v = min(1, max(0, g.location.x / width))
                if dragging == nil { dragging = abs(v - lo) <= abs(v - hi) && !(v > hi) ? 0 : 1 }
                if dragging == 0 { setLow(v) } else { setHigh(v) }
            }
            .onEnded { _ in dragging = nil })
        .accessibilityElement()
        .accessibilityLabel(label)
        .accessibilityValue("at least \(percentText(low)), at most \(percentText(high))")
    }

    private var handle: some View {
        Rectangle().fill(Palette.light).frame(width: 10, height: 20).overlay(Rectangle().strokeBorder(Palette.dark, lineWidth: 2))
    }
    private func snap(_ v: Double) -> Double { min(1, max(0, (v / step).rounded() * step)) }
    private func setLow(_ v: Double) { low = min(snap(v), high) }
    private func setHigh(_ v: Double) { high = max(snap(v), low) }
}

// MARK: fields and containers

/// A labelled one-line text field in a dark pixel well; the well's outline turns red while it has focus. `mono` for literal data
/// (addresses, ports). In snapshots it shows its text (or the prompt) the same way.
struct Field: View {
    var label: String = ""
    var optional = false
    var prompt: String
    @Binding var text: String
    var mono = false
    var width: CGFloat? = nil
    var onSubmit: () -> Void = {}
    @FocusState private var focused: Bool
    @Environment(\.snapshotMode) private var snapshot

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !label.isEmpty {
                (Text(label).foregroundStyle(Palette.text) + Text(optional ? " (optional)" : "").foregroundStyle(Palette.dim)).font(.kSmallMedium)
            }
            Group {
                if snapshot {
                    Text(text.isEmpty ? prompt : text).foregroundStyle(text.isEmpty ? Palette.dim : Palette.text).lineLimit(1)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    TextField(label, text: $text, prompt: Text(prompt).foregroundStyle(Palette.dim)).textFieldStyle(.plain)
                        .foregroundStyle(Palette.text).focused($focused).onSubmit(onSubmit)
                        .labelsHidden()
                }
            }
            .font(mono ? .kMono(13) : .kBody)
            .padding(.horizontal, 10).padding(.vertical, 7)
            .frame(width: width)
            .background(PixelFrame(step: 2).fill(Palette.dark))
            .overlay(PixelFrame(step: 2).inset(by: 1).stroke(focused ? Palette.red : Palette.maroon, lineWidth: 2))
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label + (optional ? ", optional" : ""))
    }
}

/// A vertical scroll view; in snapshots the content is laid out from the top and clipped to the window.
struct PixelScroll<Content: View>: View {
    @ViewBuilder var content: Content
    @Environment(\.snapshotMode) private var snapshot
    @Environment(\.snapshotScroll) private var scroll
    var body: some View {
        if snapshot {
            VStack(spacing: 0) { content }.fixedSize(horizontal: false, vertical: true).offset(y: -scroll)
                .frame(maxWidth: .infinity, minHeight: 0, maxHeight: .infinity, alignment: .top).clipped()
        } else {
            ScrollView(.vertical) { content }.scrollIndicators(.automatic)
        }
    }
}

/// A heading inside a panel: SF Pro 15 semibold, and at most one line of secondary text below it.
struct Heading: View {
    var title: String
    var detail: String? = nil
    var icon: String? = nil
    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                if let icon { PixelIcon(icon, size: 16).accessibilityHidden(true) }
                Text(title).font(.kHeadline).foregroundStyle(Palette.text)
            }
            if let detail { Text(detail).font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true) }
        }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }
}

enum Tone { case neutral, owner, ok, warn, danger }

/// A small outlined label: roles, states. Neutral by default; the status tones only for status.
struct Chip: View {
    var text: String
    var tone: Tone = .neutral
    var body: some View {
        let (fg, stroke): (Color, Color) = {
            switch tone {
            case .neutral: return (Palette.dim, Palette.light.opacity(0.35))
            case .owner: return (Palette.text, Palette.red)
            case .ok: return (Palette.ok, Palette.ok.opacity(0.7))
            case .warn: return (Palette.warn, Palette.warn.opacity(0.7))
            case .danger: return (Palette.danger, Palette.danger.opacity(0.7))
            }
        }()
        Text(text).font(.kCaptionMedium).foregroundStyle(fg).lineLimit(1)
            .padding(.horizontal, 7).padding(.vertical, 2)
            .overlay(PixelFrame(step: 1).inset(by: 0.75).stroke(stroke, lineWidth: 1.5))
    }
}

enum DotState { case ok, warn, warnOutline, off, pending, active, danger }

/// A status square: ok (online, working, done), warn (paused), warn outline (suspended), grey (offline, removed), grey outline (not yet),
/// red (in progress: the brand colour marks where you are). Always labelled.
struct StatusDot: View {
    var state: DotState
    var label: String
    var size: CGFloat = 8
    var body: some View {
        ZStack {
            switch state {
            case .ok: Rectangle().fill(Palette.ok)
            case .warn: Rectangle().fill(Palette.warn)
            case .warnOutline: Rectangle().strokeBorder(Palette.warn, lineWidth: 2)
            case .off: Rectangle().fill(Palette.gray)
            case .pending: Rectangle().strokeBorder(Palette.gray, lineWidth: 2)
            case .active: Rectangle().fill(Palette.red)
            case .danger: Rectangle().fill(Palette.danger)
            }
        }
        .frame(width: size, height: size)
        .accessibilityElement()
        .accessibilityLabel(label)
        .help(label)
    }
}

/// A message about a failure (or something to act on), with the command's own words.
struct Notice: View {
    var text: String
    var tone: Tone = .danger
    var dismiss: (() -> Void)?
    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            StatusDot(state: tone == .warn ? .warn : .danger, label: tone == .warn ? "Note" : "Error").padding(.top, 4)
            Text(text).font(.kBody).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            if let dismiss {
                Button(action: dismiss) { PixelIcon("cross", size: 16, label: "Dismiss") }.buttonStyle(FocusableStyle()).help("Dismiss")
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 10)
        .background(PixelFrame(step: 3).fill(Palette.panel))
        .overlay(PixelFrame(step: 3).inset(by: 1).stroke(tone == .warn ? Palette.warn.opacity(0.8) : Palette.danger.opacity(0.8), lineWidth: 2))
    }
}

struct ToastView: View {
    var text: String
    var body: some View {
        HStack(spacing: 8) {
            StatusDot(state: .ok, label: "Done")
            Text(text).font(.kBodyMedium).foregroundStyle(Palette.text)
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
        .pixelPanel(fill: Palette.panelHi, step: 3, raised: false)
        .accessibilityElement(children: .combine)
    }
}

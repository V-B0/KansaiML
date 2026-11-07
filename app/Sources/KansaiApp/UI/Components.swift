import SwiftUI

// Pieces the app's screens share. The pixel kit and the controls are in Pixel.swift and Theme.swift (shared with the installer).

/// A pixel panel: the building block of every screen.
struct Panel<Content: View>: View {
    var padding: CGFloat = 18
    var spacing: CGFloat = 14
    var selected = false
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: spacing) { content }
            .padding(padding).frame(maxWidth: .infinity, alignment: .leading)
            .pixelPanel(fill: selected ? Palette.panelHi : Palette.panel, step: 3, highlight: selected ? Palette.red : Palette.maroon)
    }
}

/// The one meter: a label, a bar, the value in tabular digits. A floor and a ceiling show as ticks on the bar, their numbers in the
/// help tag and for VoiceOver.
struct Meter: View {
    var label: String
    var value: Double?
    var text: String
    var floor: Double? = nil
    var ceiling: Double? = nil
    var width: CGFloat = 220
    var labelWidth: CGFloat = 120
    var color: Color = Palette.red

    var body: some View {
        HStack(spacing: 12) {
            Text(label).font(.kBody).foregroundStyle(Palette.text).frame(width: labelWidth, alignment: .leading)
            PixelProgress(value: value ?? 0, width: width, height: 10, color: color, ticks: [floor, ceiling].compactMap { $0 })
            Text(text).font(.kBodyMedium).monospacedDigit().foregroundStyle(value == nil ? Palette.dim : Palette.text)
                .lineLimit(1).fixedSize()
        }
        .help(bounds.isEmpty ? "\(label): \(text)" : "\(label): \(text) (\(bounds))")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(bounds.isEmpty ? text : "\(text), \(bounds)")
    }

    private var bounds: String {
        [floor.map { "floor \(percentText($0))" }, ceiling.map { "ceiling \(percentText($0))" }].compactMap { $0 }.joined(separator: ", ")
    }
}

/// A meter small enough for a member row: what a machine may use of one resource, with its floor and ceiling as ticks.
struct MiniMeter: View {
    var label: String
    var value: Double?
    var floor: Double?
    var ceiling: Double?
    var color: Color = Palette.ok

    var body: some View {
        HStack(spacing: 5) {
            Text(label).font(.kCaption).foregroundStyle(Palette.dim).frame(width: 25, alignment: .leading)
            PixelProgress(value: value ?? 0, width: 36, height: 8, color: color, ticks: [floor, ceiling].compactMap { $0 })
            Text(percentText(value)).font(.kCaptionMedium).monospacedDigit().foregroundStyle(Palette.text).frame(width: 29, alignment: .trailing)
        }
        .help("\(label): may use \(percentText(value)); floor \(percentText(floor)), ceiling \(percentText(ceiling))")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue("may use \(percentText(value)), floor \(percentText(floor)), ceiling \(percentText(ceiling))")
    }
}

/// An empty state: what's missing and what to do about it.
struct EmptyState: View {
    var icon: String
    var title: String
    var text: String
    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            PixelIcon(icon, size: 32).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.kHeadline).foregroundStyle(Palette.text)
                Text(text).font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

/// The question before something that can't be undone. Esc or Cancel closes it; the destructive button names what goes.
struct ConfirmOverlay: View {
    var model: AppModel
    var confirmation: Confirmation

    var body: some View {
        ZStack {
            Palette.dark.opacity(0.78).ignoresSafeArea().onTapGesture { model.confirmation = nil }.accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 12) {
                Text(confirmation.title).font(.kHeadline).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true)
                Text(confirmation.message).font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 12) {
                    Spacer()
                    Button { model.confirmation = nil } label: { KLabel("Cancel") }
                        .buttonStyle(KButtonStyle()).keyboardShortcut(.cancelAction)
                    Button {
                        let run = confirmation.run
                        model.confirmation = nil
                        Task { await run() }
                    } label: { KLabel(confirmation.action, "trash") }
                        .buttonStyle(KButtonStyle(kind: .destructive))
                }
                .padding(.top, 6)
            }
            .padding(22)
            .frame(width: 460)
            .pixelPanel(fill: Palette.panel, step: 4)
            .accessibilityElement(children: .contain)
            .accessibilityAddTraits(.isModal)
        }
    }
}

func ago(_ seconds: Double) -> String {
    let s = max(0, seconds)
    for (unit, n) in [(" d", 86400.0), (" h", 3600.0), (" min", 60.0)] where s >= n { return "\(Int((s / n).rounded()))\(unit)" }
    return "\(Int(s)) s"
}

func gigabytes(_ bytes: Double?) -> String { bytes.map { String(format: "%.1f GB", $0 / 1_073_741_824) } ?? "–" }

private let stampFormat: DateFormatter = {
    let f = DateFormatter()
    f.dateFormat = "MMM d, HH:mm"
    return f
}()

func stamp(_ t: Double) -> String { stampFormat.string(from: Date(timeIntervalSince1970: t)) }

/// "set_contribution" -> "Set contribution".
func sentence(_ s: String) -> String {
    let t = s.replacingOccurrences(of: "_", with: " ")
    return t.prefix(1).uppercased() + t.dropFirst()
}

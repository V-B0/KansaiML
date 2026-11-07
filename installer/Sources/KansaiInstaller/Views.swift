import AppKit
import SwiftUI

struct InstallerApp: App {
    var body: some Scene {
        Window("KansaiML Installer", id: "installer") {
            RootView().frame(width: windowSize.width, height: windowSize.height)
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
    }
}

let windowSize = CGSize(width: 800, height: 620)

struct RootView: View {
    @State var model = InstallerModel()
    var animated = true
    var autoload = true

    var body: some View {
        ZStack {
            // A slow ember drift on the welcome screen only (stopped by Reduce Motion); the other screens are still.
            PixelBackground(embers: model.screen == .welcome, animated: animated)
            VStack(alignment: .leading, spacing: 22) {
                header
                content
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 40).padding(.top, 40).padding(.bottom, 28)
        }
        .frame(width: windowSize.width, height: windowSize.height)
        .foregroundStyle(Palette.text)
        .preferredColorScheme(.dark)
        .focusEffectDisabled()
        .task { if autoload { await model.loadRelease() } }
    }

    private var header: some View {
        HStack(alignment: .bottom, spacing: 14) {
            PixelImage("logo", height: 40, label: "KansaiML").padding(.bottom, 2)
            PixelText("KANSAIML", scale: 6, color: .light)
            PixelText("INSTALLER", scale: 3, color: .red).padding(.bottom, 4)
            Spacer()
            if let r = model.release { Chip(text: r.tag).padding(.bottom, 6) }
        }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }

    @ViewBuilder private var content: some View {
        switch model.screen {
        case .welcome: WelcomeView(model: model)
        case .options: OptionsView(model: model)
        case .working: WorkingView(model: model)
        case .done(let path): DoneView(model: model, path: path)
        case .removed(let text): MessageView(title: "All done", text: text, model: model)
        case .confirmUninstall: UninstallView(model: model)
        case .failed(let text): FailedView(model: model, text: text)
        }
    }
}

/// One line of a checklist: a glyph for its state (check, cross, warning; the step's own glyph while it runs or waits), the label,
/// and a detail on the right.
struct CheckRow: View {
    var state: DotState
    var title: String
    var detail: String = ""
    var mono = false
    /// The glyph while the step runs (full strength) or waits (dimmed); done, failed and attention use check, cross and warning.
    var icon: String = "clock"
    /// The glyph once done (a check, unless the row means something else: the shield for signed releases).
    var doneIcon: String = "check"
    var body: some View {
        HStack(spacing: 12) {
            PixelIcon(glyph, size: 16, label: stateLabel).opacity(state == .pending ? 0.4 : 1)
            Text(title).font(state == .active ? .kBodySemibold : .kBody)
                .foregroundStyle(state == .pending ? Palette.dim : (state == .danger ? Palette.danger : Palette.text))
            Spacer(minLength: 8)
            if !detail.isEmpty { Text(detail).font(mono ? .kMono(12) : .kBody).monospacedDigit().foregroundStyle(Palette.dim).lineLimit(1).truncationMode(.middle) }
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .combine)
    }
    private var glyph: String {
        switch state {
        case .ok: return doneIcon
        case .danger: return "cross"
        case .warn, .warnOutline: return "warning"
        default: return icon
        }
    }
    private var stateLabel: String {
        switch state {
        case .ok: return "Done"
        case .active: return "In progress"
        case .pending: return "Not yet"
        case .warn, .warnOutline: return "Attention"
        case .danger: return "Failed"
        case .off: return "Off"
        }
    }
}

struct Panel<Content: View>: View {
    var spacing: CGFloat = 12
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: spacing) { content }
            .padding(22).frame(maxWidth: .infinity, alignment: .leading)
            .pixelPanel(fill: Palette.panel, step: 4)
    }
}

struct ButtonRow<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View { HStack(spacing: 12) { content }.padding(.top, 2) }
}

func tilde(_ path: String) -> String {
    let home = NSHomeDirectory()
    return path.hasPrefix(home + "/") ? "~" + path.dropFirst(home.count) : path
}

// MARK: screens

struct WelcomeView: View {
    var model: InstallerModel
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Panel {
                Heading(title: "Train models together, across your Macs", detail: "This installs KansaiML.app and the kansai command line.")
                VStack(alignment: .leading, spacing: 6) {
                    CheckRow(state: model.macOSOK ? .ok : .danger, title: "macOS 14 or later")
                    CheckRow(state: model.siliconOK ? .ok : .danger, title: "Apple silicon")
                    CheckRow(state: model.python.usable ? .ok : .danger, title: "Python 3.9 or later", detail: model.python.detail)
                    CheckRow(state: model.hasReleaseKey ? .ok : .warn, title: "Signed releases",
                             detail: model.hasReleaseKey ? "Release key built in" : "Development build: no release key", doneIcon: "shield")
                    if model.loadingRelease { CheckRow(state: .active, title: "Latest version", detail: "Looking…", icon: "search") }
                    else if let r = model.release { CheckRow(state: .ok, title: "Latest version", detail: r.tag) }
                    else { CheckRow(state: .danger, title: "Latest version", detail: "Not available") }
                    if let i = model.installed {
                        CheckRow(state: model.updateAvailable ? .warn : .ok, title: model.updateAvailable ? "Update available" : "Installed", detail: "v" + i.version)
                    } else { CheckRow(state: .pending, title: "Not installed yet", icon: "download") }
                }
                .padding(.top, 4)
            }
            if !model.python.usable { Notice(text: model.python.advice, tone: .warn, dismiss: nil) }
            if let e = model.releaseError { Notice(text: e, dismiss: nil) }
            ButtonRow {
                PrimaryButton(title: model.installed == nil ? "Install" : (model.updateAvailable ? "Update" : "Reinstall"), icon: "download",
                              disabledReason: blocker, shortcut: .defaultAction) { model.screen = .options }
                if model.installed != nil || model.commandLineVersion != nil {
                    Button { model.screen = .confirmUninstall } label: { KLabel("Uninstall…") }.buttonStyle(KButtonStyle(kind: .destructive))
                }
                if model.release == nil && !model.loadingRelease {
                    Button { Task { await model.loadRelease() } } label: { KLabel("Try again", "refresh") }.buttonStyle(KButtonStyle())
                }
                Spacer()
                Button { NSApp.terminate(nil) } label: { KLabel("Quit") }.buttonStyle(KButtonStyle())
            }
        }
    }

    private var blocker: String? {
        if !model.macOSOK || !model.siliconOK { return "This Mac can't run KansaiML" }
        if !model.python.usable { return "Install the Command Line Tools first" }
        if !model.hasReleaseKey && Trust.overrideKey == nil && !Trust.allowUnsigned { return "This build can't verify releases" }
        if model.release == nil && ProcessInfo.processInfo.environment["KANSAI_INSTALL_ZIP"] == nil {
            return model.loadingRelease ? "Looking for the latest version…" : "No release to install"
        }
        return nil
    }
}

struct OptionsView: View {
    @Bindable var model: InstallerModel
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Panel(spacing: 14) {
                Heading(title: "Where to install the app")
                HStack(spacing: 12) {
                    Text(model.destinationDirectory.path).font(.kMono(13)).foregroundStyle(Palette.text).lineLimit(1).truncationMode(.middle)
                        .padding(.horizontal, 10).padding(.vertical, 7).frame(maxWidth: .infinity, alignment: .leading)
                        .background(PixelFrame(step: 2).fill(Palette.dark))
                        .overlay(PixelFrame(step: 2).inset(by: 1).stroke(Palette.maroon, lineWidth: 2))
                    Button { model.chooseDestination() } label: { KLabel("Choose…", "folder") }.buttonStyle(KButtonStyle())
                }
                Heading(title: "The command line",
                        detail: "kansai goes into its own Python environment, linked from \(tilde(CommandLineTool.link.path)). Nothing is downloaded for it: the wheel comes in the package.")
                    .padding(.top, 4)
                Text(tilde(CommandLineTool.venv.path)).font(.kMono(12)).foregroundStyle(Palette.dim)
                Toggle("Open KansaiML when it's installed", isOn: $model.openWhenDone).toggleStyle(PixelToggleStyle()).padding(.top, 2)
            }
            ButtonRow {
                PrimaryButton(title: "Install now", icon: "download", shortcut: .defaultAction) { Task { await model.install() } }
                Button { model.screen = .welcome } label: { KLabel("Back") }.buttonStyle(KButtonStyle()).keyboardShortcut(.cancelAction)
                Spacer()
            }
        }
    }
}

struct WorkingView: View {
    var model: InstallerModel
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Panel(spacing: 14) {
                Heading(title: "Installing", detail: "Please keep this window open.")
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(Stage.allCases, id: \.rawValue) { s in
                        let done = model.stageDone.contains(s), now = s == model.stage && !done
                        CheckRow(state: done ? .ok : (now ? .active : .pending), title: s.title, detail: detail(s, now: now), icon: s.glyph)
                    }
                }
                PixelProgress(value: progress, total: Double(Stage.allCases.count), height: 12)
                    .accessibilityElement().accessibilityLabel("Progress").accessibilityValue("\(model.stageDone.count) of \(Stage.allCases.count) steps")
            }
        }
    }

    private func detail(_ s: Stage, now: Bool) -> String {
        guard now, s == .download, model.bytesTotal > 0 else { return "" }
        return String(format: "%.1f of %.1f MB", Double(model.bytesDone) / 1_048_576, Double(model.bytesTotal) / 1_048_576)
    }

    private var progress: Double {
        var v = Double(model.stageDone.count)
        if model.stage == .download, model.bytesTotal > 0 { v += Double(model.bytesDone) / Double(model.bytesTotal) }
        return v
    }
}

struct DoneView: View {
    var model: InstallerModel
    var path: String
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Panel(spacing: 12) {
                Text("KansaiML is installed").font(.kTitle).foregroundStyle(Palette.text)
                VStack(alignment: .leading, spacing: 6) {
                    CheckRow(state: .ok, title: "The app", detail: tilde(path), mono: true)
                    CheckRow(state: .ok, title: "The kansai command", detail: tilde(CommandLineTool.link.path), mono: true)
                }
                if let hint = model.pathHint {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("\(tilde(CommandLineTool.binDirectory.path)) isn't on your PATH yet. Add this line to ~/.zshrc, then open a new Terminal window:")
                            .font(.kBody).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true)
                        HStack(spacing: 10) {
                            Text(hint).font(.kMono(13)).foregroundStyle(Palette.text).textSelection(.enabled).lineLimit(1)
                                .padding(.horizontal, 10).padding(.vertical, 7).frame(maxWidth: .infinity, alignment: .leading)
                                .background(PixelFrame(step: 2).fill(Palette.dark))
                                .overlay(PixelFrame(step: 2).inset(by: 1).stroke(Palette.maroon, lineWidth: 2))
                            Button {
                                NSPasteboard.general.clearContents(); NSPasteboard.general.setString(hint, forType: .string)
                            } label: { KLabel("Copy", "copy") }.buttonStyle(KButtonStyle())
                        }
                    }
                    .padding(.top, 6)
                } else {
                    Text("Try kansai status in Terminal.").font(.kBody).foregroundStyle(Palette.dim)
                }
            }
            ButtonRow {
                PrimaryButton(title: "Open KansaiML", icon: "play", shortcut: .defaultAction) { NSWorkspace.shared.open(URL(fileURLWithPath: path)) }
                Button { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) } label: { KLabel("Show in Finder", "folder") }
                    .buttonStyle(KButtonStyle())
                Spacer()
                Button { NSApp.terminate(nil) } label: { KLabel("Quit") }.buttonStyle(KButtonStyle())
            }
        }
    }
}

struct MessageView: View {
    var title: String
    var text: String
    var model: InstallerModel
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Panel {
                HStack(spacing: 10) {
                    StatusDot(state: .ok, label: "Done")
                    Text(title).font(.kTitle).foregroundStyle(Palette.text)
                }
                Text(text).font(.kBody).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true)
            }
            ButtonRow {
                Button { model.screen = .welcome; Task { await model.loadRelease() } } label: { KLabel("Back") }.buttonStyle(KButtonStyle())
                Spacer()
                Button { NSApp.terminate(nil) } label: { KLabel("Quit") }.buttonStyle(KButtonStyle()).keyboardShortcut(.defaultAction)
            }
        }
    }
}

struct FailedView: View {
    var model: InstallerModel
    var text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Panel {
                HStack(spacing: 10) {
                    StatusDot(state: .danger, label: "Failed")
                    Text("Something went wrong").font(.kTitle).foregroundStyle(Palette.text)
                }
                Text(text).font(.kBody).foregroundStyle(Palette.text).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                Text(model.changedSomething
                     ? "You can try again; installing again replaces what is there. The package is also on the releases page."
                     : "Nothing was changed on your Mac. You can try again, or get the package by hand from the releases page.")
                    .font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
            }
            ButtonRow {
                PrimaryButton(title: "Try again", icon: "refresh", shortcut: .defaultAction) { model.screen = .welcome; Task { await model.loadRelease() } }
                Button { NSWorkspace.shared.open(Source.pageURL) } label: { KLabel("Releases page") }.buttonStyle(KButtonStyle())
                Spacer()
                Button { NSApp.terminate(nil) } label: { KLabel("Quit") }.buttonStyle(KButtonStyle())
            }
        }
    }
}

struct UninstallView: View {
    @Bindable var model: InstallerModel
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Panel(spacing: 12) {
                Text("Remove KansaiML?").font(.kTitle).foregroundStyle(Palette.text)
                VStack(alignment: .leading, spacing: 4) {
                    if let app = model.installed?.url.path { Text(tilde(app)).font(.kMono(12)).foregroundStyle(Palette.dim).lineLimit(1).truncationMode(.middle) }
                    Text(tilde(CommandLineTool.venv.path)).font(.kMono(12)).foregroundStyle(Palette.dim).lineLimit(1).truncationMode(.middle)
                    Text(tilde(CommandLineTool.link.path)).font(.kMono(12)).foregroundStyle(Palette.dim).lineLimit(1).truncationMode(.middle)
                }
                Toggle("Also remove my runs and keys (\(tilde(CommandLineTool.userData.path)))", isOn: $model.removeUserData)
                    .toggleStyle(PixelCheckboxStyle()).padding(.top, 4)
                Text("Everything goes to the Trash, so it can be put back. Unticked, the runs you host or joined and their keys stay.")
                    .font(.kBody).foregroundStyle(Palette.dim).fixedSize(horizontal: false, vertical: true)
            }
            ButtonRow {
                Button { model.uninstall() } label: { KLabel(model.removeUserData ? "Remove all" : "Remove KansaiML", "trash") }
                    .buttonStyle(KButtonStyle(kind: .destructive))
                Button { model.screen = .welcome } label: { KLabel("Back") }.buttonStyle(KButtonStyle()).keyboardShortcut(.cancelAction)
                Spacer()
            }
        }
    }
}

// MARK: snapshots

/// Renders each screen to a PNG off screen (ImageRenderer): the way the installer's looks are checked without screen-recording permission.
@MainActor func writeSnapshots(to dir: URL) {
    try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    func make(_ name: String, _ prepare: (InstallerModel) -> Void) {
        let model = InstallerModel(checkSystem: false)
        model.python = .ok("3.9.6")
        model.hasReleaseKey = true
        model.release = ReleaseInfo(tag: "v1.0.0", packageURL: URL(string: "https://example.invalid/x.zip")!, packageName: "KansaiML-1.0.0-macos-arm64.zip", packageSize: 24_000_000, checksumURL: nil, notes: "")
        prepare(model)
        let view = RootView(model: model, animated: false, autoload: false).environment(\.snapshotMode, true)
        let renderer = ImageRenderer(content: view)
        renderer.scale = 2
        guard let cg = renderer.cgImage, let png = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:]) else { print("could not render \(name)"); return }
        try? png.write(to: dir.appendingPathComponent(name + ".png"))
        print("wrote \(name).png")
    }
    let app = URL(fileURLWithPath: "/Applications/KansaiML.app")
    make("1-welcome") { $0.installed = nil }
    make("2-welcome-update") { $0.installed = InstalledApp(url: app, version: "0.0.9"); $0.commandLineVersion = "0.0.9" }
    make("3-welcome-no-python") { $0.python = .missing }
    make("4-options") { $0.screen = .options }
    make("5-working") { m in m.screen = .working; m.stage = .download; m.stageDone = [.fetch]; m.bytesDone = 9_700_000; m.bytesTotal = 24_000_000 }
    make("6-working-command-line") { m in m.screen = .working; m.stage = .commandLine; m.stageDone = [.fetch, .download, .verify, .unpack, .install] }
    make("7-done-path-hint") { m in m.screen = .done(app.path); m.pathHint = CommandLineTool.pathLine }
    make("8-failed") { $0.screen = .failed(InstallError.checksum(expected: "3f9a0c5e7b21d4c8", got: "a71e44c09b3d2f10").localizedDescription) }
    make("9-uninstall") { m in m.installed = InstalledApp(url: app, version: "1.0.0"); m.screen = .confirmUninstall }
    make("10-removed") { $0.screen = .removed("KansaiML and its command line were moved to the Trash. Your runs and keys in ~/.kansai were kept.") }
}

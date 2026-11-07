import AppKit
import Foundation
import SwiftUI

// KansaiML.app: the window (default), or a mode without one.
//   --shots <dir>    write a PNG of every screen, rendered off screen from the built-in demo data, and quit
//   --selftest       drive the app's model against the real `kansai` (needs KANSAI_HOME set to a scratch folder) and quit
// KANSAI_APP_DEMO=1 runs the window on the built-in demo data instead of the command line.
let args = CommandLine.arguments
if let i = args.firstIndex(of: "--shots"), i + 1 < args.count {
    Task { @MainActor in
        await writeShots(to: URL(fileURLWithPath: args[i + 1], isDirectory: true))
        exit(0)
    }
    RunLoop.main.run()
} else if args.contains("--selftest") {
    Task { @MainActor in
        let ok = await SelfTest.run()
        exit(ok ? 0 : 1)
    }
    RunLoop.main.run()
} else {
    KansaiApp.main()
}

struct KansaiApp: App {
    @State private var model = AppModel()
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("KansaiML", id: "main") {
            RootView(model: model)
                .frame(minWidth: 1100, minHeight: 720)
                .task {
                    delegate.model = model
                    await model.pollLoop()
                }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: windowSize.width, height: windowSize.height)
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("About KansaiML") { model.showAbout = true }
            }
            CommandGroup(replacing: .newItem) {
                Button("New Invite") { model.runSection = .invites }
                    .keyboardShortcut("n")
                    .disabled(model.viewedRunName == nil)
            }
            CommandGroup(after: .sidebar) {
                Button("This Mac") { model.open(.mac) }.keyboardShortcut("1")
                Button("Runs") { model.open(.runs) }.keyboardShortcut("2")
                Button("Join a Run") { model.open(.join) }.keyboardShortcut("3")
                Button("Work") { model.open(.work) }.keyboardShortcut("4")
                Divider()
                Button("Refresh") { Task { await model.refreshAll() } }.keyboardShortcut("r")
            }
        }
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    var model: AppModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        if let w = NSApp.windows.first {
            w.titlebarAppearsTransparent = true
            w.isMovableByWindowBackground = true
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    /// The host and work processes this app started get SIGINT, so the host removes its lock and `work` says goodbye.
    func applicationWillTerminate(_ notification: Notification) { model?.shutdown() }
}

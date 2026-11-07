import AppKit
import Foundation

// KansaiInstaller: the graphical installer (default) and a scriptable mode.
//   --headless [--uninstall [--remove-data]]   install (or remove) without a window, printing the stages; used by the tests and for scripting
//   --snapshots <dir>                          write a PNG of every screen (rendered off screen, no permissions needed)
let args = CommandLine.arguments
if args.contains("--headless") {
    Task { @MainActor in
        let model = InstallerModel()
        if args.contains("--uninstall") {
            model.removeUserData = args.contains("--remove-data")
            model.uninstall()
        } else {
            await model.install()
        }
        for line in model.log { print(line) }
        switch model.screen {
        case .done(let path):
            print("installed: \(path)")
            print("command line: \(CommandLineTool.link.path) -> \(CommandLineTool.venvKansai.path)")
            if let hint = model.pathHint { print("\(CommandLineTool.binDirectory.path) is not on your PATH. Add this line to ~/.zshrc:\n  \(hint)") }
            exit(0)
        case .removed(let text): print(text); exit(0)
        case .failed(let text): FileHandle.standardError.write(Data(("failed: \(text)\n").utf8)); exit(1)
        default: exit(2)
        }
    }
    RunLoop.main.run()
} else if let i = args.firstIndex(of: "--snapshots"), i + 1 < args.count {
    Task { @MainActor in
        writeSnapshots(to: URL(fileURLWithPath: args[i + 1], isDirectory: true))
        exit(0)
    }
    RunLoop.main.run()
} else {
    InstallerApp.main()
}

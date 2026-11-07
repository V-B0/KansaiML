import AppKit
import Foundation
import Observation

/// The app KansaiML installs; the package also carries the `kansai` command line as a wheel.
let installedAppName = "KansaiML.app"

enum Stage: Int, CaseIterable {
    case fetch, download, verify, unpack, install, commandLine, finish
    var title: String {
        switch self {
        case .fetch: return "Find the latest version"
        case .download: return "Download"
        case .verify: return "Check the download"
        case .unpack: return "Unpack"
        case .install: return "Install the app"
        case .commandLine: return "Install the command line"
        case .finish: return "Finish up"
        }
    }
    /// The drawn glyph for the step's checklist line.
    var glyph: String {
        switch self {
        case .fetch: return "search"
        case .download: return "download"
        case .verify: return "lock"
        case .unpack: return "box"
        case .install: return "mac"
        case .commandLine: return "console"
        case .finish: return "clock"
        }
    }
    var icon: String {
        switch self {
        case .fetch: return "search"
        case .download: return "download"
        case .verify: return "lock"
        case .unpack: return "box"
        case .install: return "mac"
        case .commandLine: return "console"
        case .finish: return "check"
        }
    }
}

enum Screen: Equatable {
    case welcome, options, working, done(String), removed(String), failed(String), confirmUninstall
}

struct InstalledApp: Equatable {
    var url: URL
    var version: String
}

@MainActor @Observable final class InstallerModel {
    var screen: Screen = .welcome
    var release: ReleaseInfo?
    var releaseError: String?
    var loadingRelease = false
    var installed: InstalledApp?
    var commandLineVersion: String?
    var python: CommandLineTool.PythonCheck = .missing
    /// Whether this build carries the release-signing key (a development build doesn't, and installs nothing from the network).
    var hasReleaseKey = Trust.embeddedKey != nil
    var destinationDirectory: URL
    var openWhenDone = true
    var removeUserData = false
    var stage: Stage = .fetch
    var stageDone: Set<Stage> = []
    var bytesDone: Int64 = 0
    var bytesTotal: Int64 = 0
    /// Set once something on disk was changed, so a failure says so instead of "nothing was changed".
    var changedSomething = false
    /// The line to add to ~/.zshrc, when the folder with the `kansai` link isn't on PATH.
    var pathHint: String?
    /// Whether the package being installed came with a valid release signature.
    var signed = false
    var log: [String] = []

    let net = Net()

    init(checkSystem: Bool = true) {
        let apps = URL(fileURLWithPath: "/Applications", isDirectory: true)
        let userApps = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications", isDirectory: true)
        if let custom = ProcessInfo.processInfo.environment["KANSAI_INSTALL_DIR"] { destinationDirectory = URL(fileURLWithPath: custom, isDirectory: true) }
        else { destinationDirectory = FileManager.default.isWritableFile(atPath: apps.path) ? apps : userApps }
        if checkSystem {
            refreshInstalled()
            python = CommandLineTool.checkPython()
        }
    }

    // MARK: checks

    var macOSOK: Bool { ProcessInfo.processInfo.operatingSystemVersion.majorVersion >= 14 }
    var siliconOK: Bool {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        return sysctlbyname("hw.optional.arm64", &value, &size, nil, 0) == 0 && value == 1
    }
    var canInstall: Bool { macOSOK && siliconOK && python.usable }
    var destinationApp: URL { destinationDirectory.appendingPathComponent(installedAppName, isDirectory: true) }

    var updateAvailable: Bool {
        guard let release, let installed else { return false }
        return isNewer(release.version, than: installed.version)
    }

    func refreshInstalled() {
        // With a custom folder (KANSAI_INSTALL_DIR, the tests) only that folder is looked at: never the real /Applications.
        let custom = ProcessInfo.processInfo.environment["KANSAI_INSTALL_DIR"] != nil
        let candidates = custom ? [destinationApp] : [destinationApp,
                          URL(fileURLWithPath: "/Applications/" + installedAppName),
                          FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications/" + installedAppName)]
        commandLineVersion = CommandLineTool.installedVersion()
        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            let info = NSDictionary(contentsOf: url.appendingPathComponent("Contents/Info.plist"))
            installed = InstalledApp(url: url, version: (info?["CFBundleShortVersionString"] as? String) ?? "?")
            return
        }
        installed = nil
    }

    func loadRelease() async {
        loadingRelease = true; releaseError = nil
        defer { loadingRelease = false }
        do { release = try await net.latestRelease() }
        catch { release = nil; releaseError = error.localizedDescription }
    }

    // MARK: install

    private func note(_ s: String) { log.append(s); if ProcessInfo.processInfo.environment["KANSAI_INSTALL_VERBOSE"] != nil { FileHandle.standardError.write(Data((s + "\n").utf8)) } }

    func install() async {
        screen = .working; stageDone = []; bytesDone = 0; bytesTotal = 0; log = []; changedSomething = false; pathHint = nil
        var tempFiles: [URL] = []
        defer { for f in tempFiles { try? FileManager.default.removeItem(at: f) } }
        do {
            guard macOSOK && siliconOK else { throw InstallError.unsupported(macOSOK ? "KansaiML needs a Mac with Apple silicon." : "KansaiML needs macOS 14 or later.") }
            python = CommandLineTool.checkPython()
            guard python.usable else { throw InstallError.python(python.advice) }

            // 1. what to install
            stage = .fetch
            // The trust root first, before anything is fetched: a build without the release key installs nothing from the network.
            let trust = try Trust.key()
            if trust == nil && !Trust.allowUnsigned { throw InstallError.noKey }
            if let trust { note("checking signatures with \(trust.origin)") } else { note("no release key: KANSAI_INSTALL_ALLOW_UNSIGNED=1 for a local source") }
            var packageURL: URL, expected: String?, version: String
            signed = false
            if let local = ProcessInfo.processInfo.environment["KANSAI_INSTALL_ZIP"] {
                // A package on disk is trusted the same way: <zip>.sha256 and <zip>.sha256.sig next to it.
                packageURL = URL(fileURLWithPath: local); version = "local"
                note("using the package on disk: \(local)")
                let sumURL = URL(fileURLWithPath: local + ".sha256"), sigURL = URL(fileURLWithPath: local + ".sha256.sig")
                if let trust {
                    guard FileManager.default.fileExists(atPath: sigURL.path), FileManager.default.fileExists(atPath: sumURL.path) else {
                        throw InstallError.missingSignature(sigURL.lastPathComponent)
                    }
                    let sum = try await net.data(sumURL)
                    guard Trust.verify(sum, signature: try await net.data(sigURL), key: trust.key) else { throw InstallError.badSignature }
                    signed = true
                    expected = firstWord(sum)
                } else {
                    if let given = ProcessInfo.processInfo.environment["KANSAI_INSTALL_SHA256"] { expected = given }
                    else if FileManager.default.fileExists(atPath: sumURL.path) { expected = firstWord(try await net.data(sumURL)) }
                    else { expected = nil }
                }
            } else {
                if release == nil { release = try await net.latestRelease() }
                guard let release else { throw InstallError.badRelease("no release") }
                packageURL = release.packageURL; version = release.version
                // With a test key or no key, every file has to come from this Mac too.
                if Trust.overrideKey != nil || trust == nil {
                    for u in [release.packageURL, release.checksumURL, release.signatureURL].compactMap({ $0 }) where !Source.isLoopback(u) {
                        throw InstallError.notLocal(u.absoluteString)
                    }
                }
                guard let sumURL = release.checksumURL else { throw InstallError.missingChecksum }
                if let trust {
                    // The signature is checked before the checksum is believed.
                    guard let sigURL = release.signatureURL else { throw InstallError.missingSignature(release.packageName + ".sha256.sig") }
                    let sum = try await net.data(sumURL)
                    guard Trust.verify(sum, signature: try await net.data(sigURL), key: trust.key) else { throw InstallError.badSignature }
                    signed = true
                    expected = firstWord(sum)
                    note("signature of \(release.packageName).sha256 ok")
                } else {
                    expected = firstWord(try await net.data(sumURL))
                }
                note("latest version \(release.tag)")
            }
            stageDone.insert(.fetch)

            // 2. download
            stage = .download
            bytesTotal = release?.packageSize ?? 0
            let zip = try await net.download(packageURL) { [weak self] done, total in
                Task { @MainActor in self?.bytesDone = done; if total > 0 { self?.bytesTotal = total } }
            }
            tempFiles.append(zip)
            stageDone.insert(.download)

            // 3. verify: nothing is unpacked unless the download matches the published checksum
            stage = .verify
            let got = try sha256(of: zip)
            if let expected { guard expected.lowercased() == got else { throw InstallError.checksum(expected: expected, got: got) } }
            else if ProcessInfo.processInfo.environment["KANSAI_INSTALL_ZIP"] == nil || signed { throw InstallError.missingChecksum }
            note("checksum \(got.prefix(16))... ok")
            stageDone.insert(.verify)

            // 4. unpack: KansaiML.app and wheels/kansaiml-<version>-cp39-...whl
            stage = .unpack
            let work = FileManager.default.temporaryDirectory.appendingPathComponent("kansaiml-install-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
            tempFiles.append(work)
            try run("/usr/bin/ditto", ["-x", "-k", zip.path, work.path], failure: { InstallError.unpack($0) })
            let top = try FileManager.default.contentsOfDirectory(at: work, includingPropertiesForKeys: nil)
            guard let appURL = top.first(where: { $0.lastPathComponent == installedAppName }) ?? top.first(where: { $0.pathExtension == "app" }) else {
                throw InstallError.unpack("the package holds no app")
            }
            let wheels = (try? FileManager.default.contentsOfDirectory(at: work.appendingPathComponent("wheels"), includingPropertiesForKeys: nil)) ?? []
            guard let wheel = wheels.filter({ $0.pathExtension == "whl" && $0.lastPathComponent.lowercased().hasPrefix("kansaiml-") })
                    .sorted(by: { $0.lastPathComponent < $1.lastPathComponent }).last else {
                throw InstallError.unpack("the package holds no kansaiml wheel")
            }
            note("unpacked \(appURL.lastPathComponent) and \(wheel.lastPathComponent)")
            stageDone.insert(.unpack)

            // 5. the app, keeping the old copy until the new one is in place
            stage = .install
            try FileManager.default.createDirectory(at: destinationDirectory, withIntermediateDirectories: true)
            let target = destinationDirectory.appendingPathComponent(appURL.lastPathComponent, isDirectory: true)
            if FileManager.default.fileExists(atPath: target.path) {
                let backup = destinationDirectory.appendingPathComponent(".kansaiml-old-\(UUID().uuidString)", isDirectory: true)
                try FileManager.default.moveItem(at: target, to: backup)
                do { try run("/usr/bin/ditto", [appURL.path, target.path], failure: { InstallError.copy($0) }) }
                catch { try? FileManager.default.removeItem(at: target); try? FileManager.default.moveItem(at: backup, to: target); throw error }
                try? FileManager.default.removeItem(at: backup)
            } else {
                try run("/usr/bin/ditto", [appURL.path, target.path], failure: { InstallError.copy($0) })
            }
            changedSomething = true
            // The package was downloaded, so macOS marks the app as quarantined and an ad-hoc signed app would be refused at first
            // start. The user has just chosen to install it, so the mark is removed from this one app.
            // Only for a package whose signature verified: an unsigned development package keeps the mark, and Gatekeeper asks.
            if signed { _ = try? run("/usr/bin/xattr", ["-dr", "com.apple.quarantine", target.path], failure: { InstallError.copy($0) }) }
            else { note("kept the quarantine mark: the package wasn't signed") }
            note("installed \(version) at \(target.path)")
            stageDone.insert(.install)

            // 6. the command line
            stage = .commandLine
            let wheelPath = wheel
            let notes = try await Task.detached { try CommandLineTool.install(wheel: wheelPath, trash: InstallerModel.trash) }.value
            notes.forEach(note)
            stageDone.insert(.commandLine)

            // 7. finish
            stage = .finish
            if !CommandLineTool.binOnPath() {
                pathHint = CommandLineTool.exportLine
                note("\(CommandLineTool.binDirectory.path) is not on your PATH; add this line to ~/.zshrc: \(CommandLineTool.exportLine)")
            }
            stageDone.insert(.finish)
            refreshInstalled()
            screen = .done(target.path)
            if openWhenDone && ProcessInfo.processInfo.environment["KANSAI_INSTALL_NO_OPEN"] == nil { NSWorkspace.shared.open(target) }
        } catch {
            screen = .failed(error.localizedDescription)
        }
    }

    /// To the Trash, or deleted with KANSAI_INSTALL_NO_TRASH (the tests: nothing lands in the real Trash).
    nonisolated static func trash(_ url: URL) throws {
        if ProcessInfo.processInfo.environment["KANSAI_INSTALL_NO_TRASH"] != nil { try FileManager.default.removeItem(at: url) }
        else {
            do { try FileManager.default.trashItem(at: url, resultingItemURL: nil) } catch { try FileManager.default.removeItem(at: url) }
        }
    }

    func uninstall() {
        let noTrash = ProcessInfo.processInfo.environment["KANSAI_INSTALL_NO_TRASH"] != nil
        let trash = InstallerModel.trash
        var removed: [String] = []
        if let installed {
            do { try trash(installed.url); removed.append(installed.url.path) }
            catch { screen = .failed("Could not remove the app: \(error.localizedDescription)"); return }
        }
        removed += CommandLineTool.uninstall(trash: trash)
        if removeUserData, FileManager.default.fileExists(atPath: CommandLineTool.userData.path) {
            do { try trash(CommandLineTool.userData); removed.append(CommandLineTool.userData.path) } catch {}
        }
        removed.forEach { note("removed \($0)") }
        refreshInstalled()
        if removed.isEmpty { screen = .removed("Nothing to remove."); return }
        let place = noTrash ? "removed" : "moved to the Trash"
        screen = .removed(removeUserData
            ? "KansaiML, its command line and your runs and keys (\(CommandLineTool.userData.path)) were \(place)."
            : "KansaiML and its command line were \(place). Your runs and keys in \(CommandLineTool.userData.path) were kept.")
    }

    func chooseDestination() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.canCreateDirectories = true
        panel.prompt = "Choose"; panel.directoryURL = destinationDirectory
        if panel.runModal() == .OK, let url = panel.url { destinationDirectory = url; refreshInstalled() }
    }

    /// The hash at the start of a `.sha256` file ("<hex>  <name>").
    private func firstWord(_ d: Data) -> String? {
        String(decoding: d, as: UTF8.self).split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "\t" || $0 == "\r" }).first.map(String.init)
    }

    @discardableResult
    private func run(_ tool: String, _ args: [String], failure: (String) -> InstallError) throws -> String {
        do { return try CommandLineTool.run(tool, args) }
        catch { throw failure(error.localizedDescription) }
    }
}

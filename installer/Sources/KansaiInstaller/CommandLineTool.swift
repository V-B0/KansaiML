import Foundation

/// The `kansai` command line: a virtual environment made with macOS's own Python, the release's wheel installed into it without any
/// download (`pip install --no-index`), and a link in ~/.local/bin. KANSAI_INSTALL_VENV and KANSAI_INSTALL_BIN move both for the tests.
enum CommandLineTool {
    static let systemPython = "/usr/bin/python3"
    static let pathLine = #"export PATH="$HOME/.local/bin:$PATH""#

    static var supportDirectory: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/KansaiML", isDirectory: true)
    }
    static var venv: URL {
        if let v = ProcessInfo.processInfo.environment["KANSAI_INSTALL_VENV"] { return URL(fileURLWithPath: v, isDirectory: true) }
        return supportDirectory.appendingPathComponent("venv", isDirectory: true)
    }
    static var binDirectory: URL {
        if let b = ProcessInfo.processInfo.environment["KANSAI_INSTALL_BIN"] { return URL(fileURLWithPath: b, isDirectory: true) }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".local/bin", isDirectory: true)
    }
    static var link: URL { binDirectory.appendingPathComponent("kansai") }
    static var venvKansai: URL { venv.appendingPathComponent("bin/kansai") }
    /// Runs and keys (`kansai`'s own state): kept on uninstall unless asked.
    static var userData: URL {
        if let h = ProcessInfo.processInfo.environment["KANSAI_HOME"], !h.isEmpty { return URL(fileURLWithPath: h, isDirectory: true) }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".kansai", isDirectory: true)
    }

    // MARK: Python

    enum PythonCheck: Equatable {
        case ok(String)
        case missing
        case tooOld(String)

        var usable: Bool { if case .ok = self { return true }; return false }
        var detail: String {
            switch self {
            case .ok(let v): return v
            case .missing: return "Not installed"
            case .tooOld(let v): return v + ", too old"
            }
        }
        var advice: String {
            switch self {
            case .ok: return ""
            case .missing: return "The kansai command line runs on macOS's own Python 3.9, which comes with Apple's Command Line Tools. Run xcode-select --install in Terminal, then open this installer again."
            case .tooOld(let v): return "This Mac's /usr/bin/python3 is \(v); kansai needs 3.9 or later. Run xcode-select --install in Terminal to update the Command Line Tools, then open this installer again."
            }
        }
    }

    /// /usr/bin/python3 is a stub that pops up the Command Line Tools installer when they are missing: look for the real one first.
    static func checkPython() -> PythonCheck {
        guard let dev = try? run("/usr/bin/xcode-select", ["-p"]).trimmingCharacters(in: .whitespacesAndNewlines), !dev.isEmpty,
              FileManager.default.isExecutableFile(atPath: dev + "/usr/bin/python3") else { return .missing }
        guard let v = try? run(systemPython, ["-I", "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"]).trimmingCharacters(in: .whitespacesAndNewlines) else {
            return .missing
        }
        let parts = v.split(separator: ".").compactMap { Int($0) }
        guard parts.count >= 2 else { return .missing }
        return (parts[0], parts[1]) >= (3, 9) ? .ok(v) : .tooOld(v)
    }

    // MARK: install

    /// Why an existing venv can't be reused, or nil if it can: it, its bin folder, its python and its pyvenv.cfg must belong to this user
    /// and not be writable by group or others, and its python must lead to /usr/bin, the Command Line Tools, or the venv itself.
    static func untrustedReason() -> String? {
        let fm = FileManager.default
        let uid = getuid()
        let python = venv.appendingPathComponent("bin/python").path
        for p in [venv.path, venv.appendingPathComponent("bin").path, python, venv.appendingPathComponent("pyvenv.cfg").path] {
            guard let a = try? fm.attributesOfItem(atPath: p) else { return "\(p) is missing" }       // lstat: a link is judged itself
            if (a[.ownerAccountID] as? NSNumber)?.uint32Value != uid { return "\(p) belongs to another user" }
            if (a[.type] as? FileAttributeType) != .typeSymbolicLink, let mode = (a[.posixPermissions] as? NSNumber)?.intValue, mode & 0o022 != 0 {
                return "\(p) can be changed by other users"
            }
        }
        guard let real = realPath(python) else { return "its python leads nowhere" }
        let roots = ["/usr/bin/", "/Library/Developer/CommandLineTools/"] + (realPath(venv.path).map { [$0 + "/"] } ?? [])
        if !roots.contains(where: { real.hasPrefix($0) }) { return "its python leads to \(real)" }
        return nil
    }

    static func realPath(_ p: String) -> String? {
        guard let r = realpath(p, nil) else { return nil }
        defer { free(r) }
        return String(cString: r)
    }

    /// Makes (or reuses) the venv, installs `wheel` into it and links `kansai` into the bin folder. Returns lines for the log. A venv that
    /// fails `untrustedReason` goes to the Trash (`trash`) and is made again.
    static func install(wheel: URL, trash: (URL) throws -> Void) throws -> [String] {
        var notes: [String] = []
        let fm = FileManager.default
        let py = venv.appendingPathComponent("bin/python").path
        var reuse = false
        if fm.fileExists(atPath: venv.path) {
            if let why = untrustedReason() {
                notes.append("not reusing \(venv.path): \(why); moved it to the Trash")
                do { try trash(venv) } catch { throw InstallError.commandLine("couldn't move the old environment aside: \(error.localizedDescription)") }
            } else if fm.isExecutableFile(atPath: py), (try? run(py, ["-I", "-c", "import sys"])) != nil {
                reuse = true
            } else {
                try? fm.removeItem(at: venv)
            }
        }
        if reuse {
            notes.append("reusing the environment at \(venv.path)")
        } else {
            try fm.createDirectory(at: venv.deletingLastPathComponent(), withIntermediateDirectories: true)
            do { try run(systemPython, ["-I", "-m", "venv", venv.path]) }
            catch { throw InstallError.commandLine("python3 -m venv failed: \(error.localizedDescription)") }
            notes.append("made a Python environment at \(venv.path)")
        }
        do {
            // -I: no PYTHON* variables, no user site; --isolated and PIP_CONFIG_FILE=/dev/null: no PIP_* variables, no pip.conf anywhere.
            try run(py, ["-I", "-m", "pip", "install", "--isolated", "--no-input", "--no-index", "--no-deps", "--force-reinstall", "--disable-pip-version-check",
                         "--no-cache-dir", "--quiet", wheel.path],
                    env: ["PIP_CONFIG_FILE": "/dev/null"])
        } catch { throw InstallError.commandLine("pip could not install \(wheel.lastPathComponent): \(error.localizedDescription)") }
        guard fm.isExecutableFile(atPath: venvKansai.path) else { throw InstallError.commandLine("the wheel installed no kansai command") }
        notes.append("installed \(wheel.lastPathComponent)")

        try fm.createDirectory(at: binDirectory, withIntermediateDirectories: true)
        if let existing = try? fm.destinationOfSymbolicLink(atPath: link.path) {
            notes.append("replaced the link to \(existing)")
            try fm.removeItem(at: link)
        } else if fm.fileExists(atPath: link.path) {
            // Someone else's `kansai` (a pip --user install, say): set it aside rather than delete it.
            let aside = binDirectory.appendingPathComponent("kansai.before-kansaiml")
            try? fm.removeItem(at: aside)
            try fm.moveItem(at: link, to: aside)
            notes.append("moved the kansai that was there to \(aside.path)")
        }
        do { try fm.createSymbolicLink(at: link, withDestinationURL: venvKansai) }
        catch { throw InstallError.commandLine("could not link \(link.path): \(error.localizedDescription)") }
        notes.append("linked \(link.path) -> \(venvKansai.path)")
        return notes
    }

    /// The installed command line's version (`kansai --version`), or nil if there is none.
    static func installedVersion() -> String? {
        guard FileManager.default.isExecutableFile(atPath: venvKansai.path) else { return nil }
        let out = (try? run(venvKansai.path, ["--version"]))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return out.split(separator: " ").last.map(String.init) ?? "?"
    }

    // MARK: PATH

    /// Whether a shell would find the bin folder: on this process's PATH, in /etc/paths(.d), or named in one of the usual shell files.
    /// (The installer does not run the user's shell to find out.)
    static func binOnPath() -> Bool {
        let dir = binDirectory.path, home = NSHomeDirectory()
        if (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").contains(where: { $0 == dir || $0 == dir + "/" }) { return true }
        let forms = [dir, dir.replacingOccurrences(of: home, with: "$HOME"), dir.replacingOccurrences(of: home, with: "${HOME}"), dir.replacingOccurrences(of: home, with: "~")]
        var files = ["/etc/paths"] + ((try? FileManager.default.contentsOfDirectory(atPath: "/etc/paths.d"))?.map { "/etc/paths.d/" + $0 } ?? [])
        files += [".zshrc", ".zprofile", ".zshenv", ".zlogin", ".bash_profile", ".bashrc", ".profile"].map { home + "/" + $0 }
        for f in files {
            guard let text = try? String(contentsOfFile: f, encoding: .utf8) else { continue }
            for line in text.split(separator: "\n") where !line.trimmingCharacters(in: .whitespaces).hasPrefix("#") {
                if forms.contains(where: { line.contains($0) }) { return true }
            }
        }
        return false
    }

    /// The line to add to ~/.zshrc when the bin folder isn't on PATH.
    static var exportLine: String {
        let dir = binDirectory.path, home = NSHomeDirectory()
        if dir == home + "/.local/bin" { return pathLine }
        let shown = dir.hasPrefix(home + "/") ? "$HOME" + String(dir.dropFirst(home.count)) : dir
        return "export PATH=\"\(shown):$PATH\""
    }

    // MARK: uninstall

    /// Removes the link (only if it points into our venv) and the venv. Returns what was removed.
    static func uninstall(trash: (URL) throws -> Void) -> [String] {
        let fm = FileManager.default
        var removed: [String] = []
        if let dest = try? fm.destinationOfSymbolicLink(atPath: link.path), dest.hasPrefix(venv.path) {
            try? fm.removeItem(at: link)
            removed.append(link.path)
        }
        if fm.fileExists(atPath: venv.path) {
            do { try trash(venv); removed.append(venv.path) } catch {}
            // The default venv lives alone in Application Support/KansaiML: don't leave the empty folder behind.
            let parent = venv.deletingLastPathComponent()
            if ProcessInfo.processInfo.environment["KANSAI_INSTALL_VENV"] == nil, (try? fm.contentsOfDirectory(atPath: parent.path))?.isEmpty == true {
                try? fm.removeItem(at: parent)
            }
        }
        return removed
    }

    // MARK: running tools

    struct ToolError: LocalizedError {
        var text: String
        var errorDescription: String? { text }
    }

    /// The environment for every tool the installer runs: the inherited one without anything that steers Python, pip, the developer
    /// tools' shims or the dynamic loader, and a fixed PATH. `extra` adds what is set on purpose.
    static func childEnvironment(_ extra: [String: String] = [:]) -> [String: String] {
        let drop = ["DEVELOPER_DIR", "SDKROOT", "TOOLCHAINS"]
        var e = ProcessInfo.processInfo.environment.filter { k, _ in
            !(k.hasPrefix("PYTHON") || k.hasPrefix("PIP_") || k.hasPrefix("__PYVENV") || k.hasPrefix("DYLD_") || drop.contains(k))
        }
        e["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
        for (k, v) in extra { e[k] = v }
        return e
    }

    @discardableResult
    static func run(_ tool: String, _ args: [String], env: [String: String] = [:]) throws -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: tool)
        p.arguments = args
        p.environment = childEnvironment(env)
        p.standardInput = FileHandle.nullDevice
        let out = Pipe()
        p.standardOutput = out; p.standardError = out
        try p.run()
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        let text = String(decoding: data, as: UTF8.self)
        if p.terminationStatus != 0 {
            let tail = text.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: "\n").suffix(4).joined(separator: "\n")
            throw ToolError(text: tail.isEmpty ? "\((tool as NSString).lastPathComponent) exited with status \(p.terminationStatus)" : tail)
        }
        return text
    }
}

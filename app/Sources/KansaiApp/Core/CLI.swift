import Foundation

// The app is a front end to the `kansai` command line and nothing else: every action runs `kansai <command> ... --json` and reads
// what it prints. On failure a command prints {"error": "..."} and exits 1; that message is what the app shows.

/// How to start `kansai`: a program and the words that come before the command (`/path/python -m kansai` -> ["-m", "kansai"]).
struct CLILocation: Equatable, Sendable {
    var executable: String
    var prefix: [String]
    var source: String
    var display: String { ([executable] + prefix).map { $0.contains(" ") ? "'\($0)'" : $0 }.joined(separator: " ") }
    /// Set through KANSAI_CLI: a development setup, which may rely on PYTHONPATH.
    var development: Bool { source == "KANSAI_CLI" }
}

/// `kansai <command> --json <rest>`: --json goes straight after the command, so it stays before any `--`.
func withJSON(_ args: [String]) -> [String] {
    guard let first = args.first else { return ["--json"] }
    return [first, "--json"] + args.dropFirst()
}

enum CLILocator {
    /// Looks, in order, at $KANSAI_CLI, `kansai` on PATH, ~/.local/bin, Homebrew's two prefixes, and the installer's venv.
    static func find(env: [String: String] = ProcessInfo.processInfo.environment, home: String = NSHomeDirectory()) -> CLILocation? {
        let fm = FileManager.default
        if let custom = env["KANSAI_CLI"]?.trimmingCharacters(in: .whitespaces), !custom.isEmpty {
            let words = splitCommandLine(custom)
            guard let first = words.first else { return nil }
            let exe = first.contains("/") ? expandTilde(first, home: home) : (which(first, path: env["PATH"]) ?? first)
            return CLILocation(executable: exe, prefix: Array(words.dropFirst()), source: "KANSAI_CLI")
        }
        if let p = which("kansai", path: env["PATH"]) { return CLILocation(executable: p, prefix: [], source: "PATH") }
        for c in ["\(home)/.local/bin/kansai", "/opt/homebrew/bin/kansai", "/usr/local/bin/kansai", "\(home)/Library/Application Support/KansaiML/venv/bin/kansai"]
        where fm.isExecutableFile(atPath: c) {
            return CLILocation(executable: c, prefix: [], source: c)
        }
        return nil
    }

    static func which(_ name: String, path: String?) -> String? {
        for dir in (path ?? "").split(separator: ":") where !dir.isEmpty {
            let p = "\(dir)/\(name)"
            if FileManager.default.isExecutableFile(atPath: p) { return p }
        }
        return nil
    }

    static func expandTilde(_ s: String, home: String) -> String { s == "~" ? home : (s.hasPrefix("~/") ? home + s.dropFirst(1) : s) }

    /// Words of a command line: whitespace separates, '...' and "..." group, a backslash escapes the next character.
    static func splitCommandLine(_ s: String) -> [String] {
        var words: [String] = [], cur = "", quote: Character? = nil, escaped = false, started = false
        for ch in s {
            if escaped { cur.append(ch); escaped = false; started = true; continue }
            if ch == "\\" && quote != "'" { escaped = true; continue }
            if let q = quote {
                if ch == q { quote = nil } else { cur.append(ch) }
                continue
            }
            if ch == "'" || ch == "\"" { quote = ch; started = true; continue }
            if ch == " " || ch == "\t" || ch == "\n" {
                if started { words.append(cur); cur = ""; started = false }
                continue
            }
            cur.append(ch); started = true
        }
        if started { words.append(cur) }
        return words
    }
}

/// A failed command: its {"error": ...} message as is, or what went wrong around it (no CLI, a crash, unreadable output).
struct CLIFailure: Error, Equatable, LocalizedError {
    var message: String
    var errorDescription: String? { message }
}

/// The environment every `kansai` process gets: the app's own, with colour off and output unbuffered and in UTF-8, and without the
/// variables that make Python run other code at start (PYTHONSTARTUP, PYTHONINSPECT, PYTHONHOME, PYTHONEXECUTABLE, PYTHONUSERBASE,
/// PYTHONBREAKPOINT). PYTHONPATH is kept only when KANSAI_CLI was set explicitly (development: the repository's python/ folder).
func cliEnvironment(_ extra: [String: String] = [:], development: Bool = false) -> [String: String] {
    var env = ProcessInfo.processInfo.environment
    for k in ["PYTHONSTARTUP", "PYTHONINSPECT", "PYTHONHOME", "PYTHONEXECUTABLE", "PYTHONUSERBASE", "PYTHONBREAKPOINT", "__PYVENV_LAUNCHER__"] { env[k] = nil }
    if !development { env["PYTHONPATH"] = nil }
    env["NO_COLOR"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    for (k, v) in extra { env[k] = v }
    return env
}

/// Runs one-shot commands, or answers them from the built-in demo (KANSAI_APP_DEMO=1).
final class CLI: @unchecked Sendable {
    let location: CLILocation?
    let demo: DemoCLI?
    /// Seconds a one-shot command may take before it is interrupted.
    var timeout: TimeInterval = 90

    init(location: CLILocation?, demo: DemoCLI? = nil) { self.location = location; self.demo = demo }

    static func fromEnvironment() -> CLI {
        if ProcessInfo.processInfo.environment["KANSAI_APP_DEMO"] == "1" { return CLI(location: nil, demo: DemoCLI()) }
        return CLI(location: CLILocator.find())
    }

    var available: Bool { demo != nil || location != nil }
    var describe: String { demo != nil ? "built-in demo data" : (location?.display ?? "not found") }

    static let notFound = "The kansai command line wasn't found. Install it with the KansaiML installer, or set KANSAI_CLI to its path."

    /// `kansai <args> --json`; the parsed result, or the command's error message.
    func call<T: Decodable>(_ type: T.Type, _ args: [String], env: [String: String] = [:]) async throws -> T {
        let data = try await raw(args, env: env)
        do { return try JSONDecoder().decode(T.self, from: data) }
        catch { throw CLIFailure(message: "kansai \(args.first ?? "") printed something the app can't read: \(String(decoding: data.prefix(300), as: UTF8.self))") }
    }

    /// The JSON bytes a command printed on success.
    func raw(_ args: [String], env: [String: String] = [:]) async throws -> Data {
        let full = withJSON(args)
        if let demo { return try await demo.run(full) }
        guard let location else { throw CLIFailure(message: CLI.notFound) }
        let timeout = self.timeout
        let result: (Int32, Data, Data) = try await withCheckedThrowingContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async {
                let p = Process()
                p.executableURL = URL(fileURLWithPath: location.executable)
                p.arguments = location.prefix + full
                p.environment = cliEnvironment(env, development: location.development)
                p.standardInput = FileHandle.nullDevice
                let out = Pipe(), err = Pipe()
                p.standardOutput = out; p.standardError = err
                do { try p.run() } catch {
                    cont.resume(throwing: CLIFailure(message: "Couldn't start \(location.display): \(error.localizedDescription)")); return
                }
                let watchdog = DispatchWorkItem { if p.isRunning { p.interrupt() } }
                DispatchQueue.global().asyncAfter(deadline: .now() + timeout, execute: watchdog)
                var errData = Data()
                let group = DispatchGroup()
                DispatchQueue.global().async(group: group) { errData = err.fileHandleForReading.readDataToEndOfFile() }
                let outData = out.fileHandleForReading.readDataToEndOfFile()
                group.wait()
                p.waitUntilExit()
                watchdog.cancel()
                cont.resume(returning: (p.terminationStatus, outData, errData))
            }
        }
        return try CLI.interpret(status: result.0, stdout: result.1, stderr: result.2, command: args.first ?? "")
    }

    /// Exit 0 and JSON: the JSON. Otherwise the {"error"} message as is, else the end of what went to stderr.
    static func interpret(status: Int32, stdout: Data, stderr: Data, command: String) throws -> Data {
        let text = String(decoding: stdout, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        // With --json only the result is printed; take the last line in case anything else slipped out before it.
        let last = text.split(separator: "\n").last.map(String.init) ?? ""
        if let e = try? JSONDecoder().decode(CLIErrorJSON.self, from: Data(last.utf8)) { throw CLIFailure(message: e.error) }
        if status == 0, !last.isEmpty { return Data(last.utf8) }
        let err = String(decoding: stderr, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let tail = err.split(separator: "\n").suffix(3).joined(separator: "\n")
        if status == 0 { throw CLIFailure(message: "kansai \(command) printed nothing") }
        throw CLIFailure(message: tail.isEmpty ? "kansai \(command) stopped with status \(status)" : tail)
    }
}

/// A command that keeps running and prints one JSON line per event (`host`, `work`). `stop` sends SIGINT, which both commands
/// treat as the end: the host closes and removes its lock, `work` says goodbye to the host.
@MainActor final class LongRunning {
    private(set) var isRunning = false
    private var process: Process?
    private var demoTask: Task<Void, Never>?
    private var stopping = false

    /// The end of what a process wrote to stderr, kept short.
    private final class ErrTail: @unchecked Sendable {
        private let lock = NSLock()
        private var data = Data()
        func append(_ chunk: Data) { lock.lock(); data.append(chunk); if data.count > 65536 { data = data.suffix(16384) }; lock.unlock() }
        var text: String { lock.lock(); defer { lock.unlock() }; return String(decoding: data, as: UTF8.self) }
    }

    /// Splits output into lines on its own queue and hands them to the main queue in order.
    private final class LineReader: @unchecked Sendable {
        private let q = DispatchQueue(label: "kansai.lines")
        private var buffer = Data()
        func lines(_ chunk: Data, flush: Bool = false) -> [String] {
            q.sync {
                buffer.append(chunk)
                var out: [String] = []
                while let nl = buffer.firstIndex(of: 0x0A) {
                    out.append(String(decoding: buffer[buffer.startIndex..<nl], as: UTF8.self))
                    buffer = Data(buffer[(nl + 1)...])
                }
                if flush && !buffer.isEmpty { out.append(String(decoding: buffer, as: UTF8.self)); buffer = Data() }
                return out.filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            }
        }
    }

    /// Starts `kansai <args> --json`. `onLine` gets every line it prints; `onExit` its exit status and the end of its stderr.
    func start(_ cli: CLI, _ args: [String], env: [String: String] = [:], onLine: @escaping @MainActor (String) -> Void,
               onExit: @escaping @MainActor (Int32, String) -> Void) {
        guard !isRunning else { return }
        let full = withJSON(args)
        stopping = false
        if let demo = cli.demo {
            isRunning = true
            demoTask = Task { @MainActor [weak self] in
                await demo.stream(full) { onLine($0) }
                self?.isRunning = false
                onExit(0, "")
            }
            return
        }
        guard let location = cli.location else { onExit(127, CLI.notFound); return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: location.executable)
        p.arguments = location.prefix + full
        p.environment = cliEnvironment(env, development: location.development)
        p.standardInput = FileHandle.nullDevice
        let out = Pipe(), err = Pipe()
        p.standardOutput = out; p.standardError = err
        let reader = LineReader()
        out.fileHandleForReading.readabilityHandler = { h in
            let lines = reader.lines(h.availableData)
            if !lines.isEmpty { DispatchQueue.main.async { MainActor.assumeIsolated { lines.forEach(onLine) } } }
        }
        let errText = ErrTail()
        err.fileHandleForReading.readabilityHandler = { h in
            let chunk = h.availableData
            errText.append(chunk)
        }
        p.terminationHandler = { [weak self] proc in
            // Take what is left in the pipes before reporting the end, so the last line is never lost.
            out.fileHandleForReading.readabilityHandler = nil
            err.fileHandleForReading.readabilityHandler = nil
            let lines = reader.lines(out.fileHandleForReading.readDataToEndOfFile(), flush: true)
            let restErr = err.fileHandleForReading.readDataToEndOfFile()
            errText.append(restErr)
            let errTail = errText.text
            let status = proc.terminationStatus
            let tail = errTail.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: "\n").suffix(3).joined(separator: "\n")
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    lines.forEach(onLine)
                    self?.isRunning = false
                    self?.process = nil
                    onExit(status, tail)
                }
            }
        }
        do {
            try p.run()
            process = p
            isRunning = true
        } catch {
            onExit(126, "Couldn't start \(location.display): \(error.localizedDescription)")
        }
    }

    /// SIGINT, and SIGTERM if it is still running after `grace` seconds.
    func stop(grace: TimeInterval = 8) {
        if let demoTask { demoTask.cancel(); self.demoTask = nil; return }
        guard let p = process, p.isRunning, !stopping else { return }
        stopping = true
        p.interrupt()
        DispatchQueue.global().asyncAfter(deadline: .now() + grace) { if p.isRunning { p.terminate() } }
    }

    /// For quitting: SIGINT and wait (up to `grace` seconds) so the host removes its lock before the app goes.
    func stopAndWait(grace: TimeInterval = 5) {
        demoTask?.cancel()
        guard let p = process, p.isRunning else { return }
        p.interrupt()
        let deadline = Date().addingTimeInterval(grace)
        while p.isRunning && Date() < deadline { usleep(20_000) }
        if p.isRunning { p.terminate() }
    }
}

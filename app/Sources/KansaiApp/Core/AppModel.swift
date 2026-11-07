import AppKit
import Foundation
import Observation

/// Where the window is: the sidebar's sections, and a run's own page.
enum Section: Hashable {
    case mac, runs, run(String), join, work

    var title: String {
        switch self {
        case .mac: return "This Mac"
        case .runs: return "Runs"
        case .run(let name): return name
        case .join: return "Join a run"
        case .work: return "Work"
        }
    }
}

enum RunSection: String, CaseIterable {
    case members = "Members", invites = "Invites", rules = "Rules", log = "Log"
}

/// A question asked before something that can't be undone (remove a member, cancel an invite).
struct Confirmation: Identifiable {
    let id = UUID()
    var title: String
    var message: String
    var action: String
    var run: @MainActor () async -> Void
}

/// Everything on screen. Each action is one `kansai ... --json` call through `cli`; results replace the state, failures land in
/// `banner` (or the screen's own error) with the command's message as is.
@MainActor @Observable final class AppModel {
    let cli: CLI
    var section: Section = .mac
    var runSection: RunSection = .members
    var toast: String?
    var banner: String?
    var busy: Set<String> = []
    var confirmation: Confirmation?
    var showAbout = false

    // This Mac
    var status: StatusInfo?
    var statusError: String?
    var statusAt: Date?
    var limitsDraft = LimitsInfo(cpu: 1, gpu: 1, ram: 1, adaptive: true, pause_below: 0.1, margin: nil)
    var limitsDirty = false

    // A run's page
    var members: [Member] = []
    var invites: [InviteInfo] = []
    var log: [LogEntry] = []
    var runLoadedFor: String?
    var runError: String?
    /// The user or machine id shown in the inspector.
    var inspected: String? { didSet { if inspected != oldValue { loadInspectorRules() } } }
    var newInvite: NewInvite?
    var inviteRole = "worker"
    var inviteExpiry = "24h"
    var inviteUses = 1
    /// Contribution rules being edited: run-wide on the Rules tab, and for the inspected user or machine.
    var ruleMin: [String: Double] = ["cpu": 0, "gpu": 0, "ram": 0]
    var ruleMax: [String: Double] = ["cpu": 1, "gpu": 1, "ram": 1]
    var inspectorMin: [String: Double] = ["cpu": 0, "gpu": 0, "ram": 0]
    var inspectorMax: [String: Double] = ["cpu": 1, "gpu": 1, "ram": 1]

    // Host
    let hostProcess = LongRunning()
    var host: HostStarted?
    var hostRunning = false
    var hostError: String?
    var hostPort = "7651"
    var hostDiscovery = true

    // Work
    let workProcess = LongRunning()
    var work: WorkReport?
    var workRunning = false
    var workRun: String?
    var workError: String?
    var workInterval: Double = 5
    var workReports = 0

    // Join
    var joinDigits = ""
    var joinHost = ""
    var joinMachine = ""
    var joinUser = ""
    var joinError: String?
    var joined: JoinResult?

    // Runs
    var createName = ""
    var createOwner = ""

    // The community run: checked only when someone presses Check (one fetch of the website's announcement)
    var community: CommunityStatus?
    var communityChecked: Date?
    var communityError: String?

    init(cli: CLI = CLI.fromEnvironment()) { self.cli = cli }

    /// The run `kansai` commands act on by default (`use`): Work follows it.
    var currentRun: RunEntry? { status?.currentRun }
    /// The run whose page is open.
    var viewedRunName: String? { if case .run(let n) = section { return n }; return nil }
    var viewedRun: RunEntry? { viewedRunName.flatMap { n in status?.runs.first { $0.name == n } } }
    var isDemo: Bool { cli.demo != nil }

    func open(_ s: Section) {
        section = s
        banner = nil
        if case .run(let name) = s, runLoadedFor != name {
            members = []; invites = []; log = []; inspected = nil
            Task { await refreshRun() }
        }
    }

    // MARK: helpers

    func notify(_ text: String) {
        toast = text
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 2_400_000_000)
            if toast == text { toast = nil }
        }
    }

    /// `kansai community`: whether the community run has been announced, with the owner's signature checked by the command.
    func checkCommunity() async {
        busy.insert("community")
        defer { busy.remove("community") }
        do {
            community = try await cli.call(CommunityStatus.self, ["community"])
            communityError = nil
        } catch {
            communityError = error.localizedDescription
        }
        communityChecked = Date()
    }

    /// Runs one command, marking `key` busy meanwhile; failures go to the banner as the command's message.
    @discardableResult
    func perform(_ key: String, _ work: () async throws -> Void) async -> Bool {
        busy.insert(key)
        defer { busy.remove(key) }
        do { try await work(); return true } catch { banner = error.localizedDescription; return false }
    }

    // MARK: what may reach the command line
    //
    // Ids and names that came back from the host go into argument lists. They are checked against the shapes kansai makes, and every
    // positional value follows `--`, so nothing that looks like an option is ever read as one. Values of options use `--opt=value`.

    /// A user or machine id as kansai makes them: u-/m- and 8 hex digits.
    nonisolated static func isMemberID(_ s: String) -> Bool { s.range(of: "^[um]-[0-9a-f]{8}$", options: .regularExpression) != nil }
    nonisolated static func isMachineID(_ s: String) -> Bool { s.range(of: "^m-[0-9a-f]{8}$", options: .regularExpression) != nil }
    nonisolated static func isInviteID(_ s: String) -> Bool { s.range(of: "^i-[0-9a-f]{8}$", options: .regularExpression) != nil }
    /// A run's name: kansai's own rule (letters, digits, '.', '_', '-', not starting with '-'), plus the "@host" kansai adds to a joined
    /// run whose name was taken.
    nonisolated static func isRunName(_ s: String) -> Bool {
        s.range(of: #"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}(@[A-Za-z0-9_.:\[\]-]{1,255})?$"#, options: .regularExpression) != nil
    }

    struct Refused: LocalizedError {
        var errorDescription: String?
        init(_ s: String) { errorDescription = s }
    }

    /// `--run=NAME` for the run on screen (or the current one), refused if the name isn't a run name.
    private func runOption(_ name: String? = nil) throws -> [String] {
        guard let n = name ?? viewedRunName ?? currentRun?.name else { return [] }
        guard AppModel.isRunName(n) else { throw Refused("Refused: \(n) isn't a run name kansai would make.") }
        return ["--run=\(n)"]
    }

    private func runArgs(_ name: String? = nil) -> [String] { (try? runOption(name)) ?? ["--run=-"] }

    /// The display name for a user or machine id (the audit log names people by id).
    func name(of id: String?) -> String {
        guard let id else { return "–" }
        for u in members {
            if u.id == id { return u.name }
            if let m = u.machines.first(where: { $0.id == id }) { return m.name }
        }
        return id
    }

    func member(_ id: String?) -> Member? { members.first { $0.id == id } }
    func machine(_ id: String?) -> (Member, MemberMachine)? {
        for u in members { if let m = u.machines.first(where: { $0.id == id }) { return (u, m) } }
        return nil
    }

    func ask(_ title: String, _ message: String, action: String, _ run: @escaping @MainActor () async -> Void) {
        confirmation = Confirmation(title: title, message: message, action: action, run: run)
    }

    // MARK: status and limits

    func refreshStatus() async {
        do {
            let s = try await cli.call(StatusInfo.self, ["status"])
            status = s
            statusError = nil
            statusAt = Date()
            if !limitsDirty { limitsDraft = s.limits }
            if let v = viewedRunName, !s.runs.contains(where: { $0.name == v }) { section = .runs }
        } catch {
            statusError = error.localizedDescription
        }
    }

    func saveLimits() async {
        let l = limitsDraft
        await perform("limits") {
            let saved = try await cli.call(LimitsInfo.self, ["limits", "--cpu=" + share(l.cpu), "--gpu=" + share(l.gpu), "--ram=" + share(l.ram),
                                                             "--adaptive=" + (l.adaptive ? "on" : "off"), "--pause-below=" + share(l.pause_below)])
            limitsDraft = saved
            limitsDirty = false
            status?.limits = saved
            notify("Limits saved")
        }
    }

    private func share(_ v: Double) -> String { String(format: "%.0f%%", (v * 100).rounded()) }

    // MARK: runs

    func use(_ run: String) async {
        await perform("use:" + run) {
            guard AppModel.isRunName(run) else { throw Refused("Refused: \(run) isn't a run name kansai would make.") }
            _ = try await cli.raw(["use", "--", run])
            await refreshStatus()
            notify("\(run) is now the current run")
        }
    }

    func create() async {
        let name = createName.trimmingCharacters(in: .whitespaces), owner = createOwner.trimmingCharacters(in: .whitespaces)
        await perform("create") {
            var args = ["create"]
            if !owner.isEmpty { args.append("--owner=" + owner) }
            args += ["--", name]
            let r = try await cli.call(CreateResult.self, args)
            createName = ""
            await refreshStatus()
            notify("Created \(r.run)")
            open(.run(r.run))
        }
    }

    // MARK: a run's page

    func refreshRun() async {
        guard let run = viewedRunName else { return }
        let args: [String]
        do { args = try runOption(run) } catch { runError = error.localizedDescription; return }
        async let m = try cli.call([Member].self, ["members", "--all"] + args)
        async let i = try cli.call([InviteInfo].self, ["invites"] + args)
        async let l = try cli.call([LogEntry].self, ["log", "--last=50"] + args)
        do {
            members = try await m
            runError = nil
        } catch { runError = error.localizedDescription }
        invites = (try? await i) ?? invites
        log = (try? await l).map { Array($0.reversed()) } ?? log
        if runLoadedFor != run { runLoadedFor = run; loadRunRules(); loadInspectorRules() }
    }

    func refreshMembers() async {
        guard let run = viewedRunName else { return }
        do { members = try await cli.call([Member].self, ["members", "--all"] + runArgs(run)); runError = nil }
        catch { runError = error.localizedDescription }
    }

    /// One change to a member: `[command, id, ...]` for grant, revoke, role, suspend, resume or remove. The id must be a user or machine
    /// id (a machine's for suspend and resume) and the rest a known permission or role; anything else is refused before kansai runs.
    func change(_ words: [String], done: String) async {
        let ok = await perform(words.joined(separator: " ")) {
            guard let cmd = words.first, words.count >= 2 else { throw Refused("Refused: nothing to change.") }
            let id = words[1], rest = Array(words.dropFirst(2))
            switch cmd {
            case "grant", "revoke":
                guard AppModel.isMemberID(id) else { throw Refused("Refused: \(id) isn't a user or machine id (u- or m- and 8 hex digits).") }
                guard !rest.isEmpty, rest.allSatisfy(Collab.permissions.contains) else { throw Refused("Refused: unknown permission \(rest.joined(separator: " ")).") }
            case "role":
                guard AppModel.isMemberID(id), id.hasPrefix("u-") else { throw Refused("Refused: \(id) isn't a user id (u- and 8 hex digits).") }
                guard rest.count == 1, Collab.assignableRoles.contains(rest[0]) else { throw Refused("Refused: unknown role \(rest.joined(separator: " ")).") }
            case "suspend", "resume":
                guard AppModel.isMachineID(id), rest.isEmpty else { throw Refused("Refused: \(id) isn't a machine id (m- and 8 hex digits).") }
            case "remove":
                guard AppModel.isMemberID(id), rest.isEmpty else { throw Refused("Refused: \(id) isn't a user or machine id (u- or m- and 8 hex digits).") }
            default:
                throw Refused("Refused: \(cmd) isn't a member change.")
            }
            _ = try await cli.raw([cmd] + runOption() + ["--", id] + rest)
            notify(done)
        }
        if ok { await refreshRun() }
    }

    func toggle(_ permission: String, on id: String, has: Bool) async {
        await change([has ? "revoke" : "grant", id, permission], done: has ? "Revoked \(Collab.label(permission))" : "Granted \(Collab.label(permission))")
    }

    func confirmRemove(_ id: String) {
        let run = viewedRunName ?? "this run"
        if let u = member(id) {
            let n = u.machines.filter { !$0.removed }.count
            ask("Remove \(u.name) from \(run)?", "\(n == 1 ? "Their machine goes" : "Their \(n) machines go") with them, and their keys stop working. The record stays in the log.",
                action: "Remove \(u.name)") { [weak self] in await self?.change(["remove", id], done: "Removed \(u.name)"); self?.inspected = nil }
        } else if let (_, m) = machine(id) {
            ask("Remove \(m.name) from \(run)?", "Its key stops working. The record stays in the log.", action: "Remove \(m.name)") { [weak self] in
                await self?.change(["remove", id], done: "Removed \(m.name)")
                if self?.inspected == id { self?.inspected = nil }
            }
        }
    }

    func makeInvite() async {
        await perform("invite") {
            guard Collab.assignableRoles.contains(inviteRole), ["30m", "1h", "24h", "7d"].contains(inviteExpiry), (1...50).contains(inviteUses) else {
                throw Refused("Refused: that invite's settings aren't ones the app offers.")
            }
            newInvite = try await cli.call(NewInvite.self, ["invite", "--role=" + inviteRole, "--expires=" + inviteExpiry, "--uses=\(inviteUses)"] + runOption())
        }
        invites = (try? await cli.call([InviteInfo].self, ["invites"] + runArgs())) ?? invites
    }

    func confirmCancel(_ invite: InviteInfo) {
        ask("Cancel invite \(invite.id)?", "Its code stops working at once. Codes aren't stored, so it can't be shown or restored.", action: "Cancel invite") { [weak self] in
            await self?.cancelInvite(invite.id)
        }
    }

    func cancelInvite(_ id: String) async {
        await perform("cancel:" + id) {
            guard AppModel.isInviteID(id) else { throw Refused("Refused: \(id) isn't an invite id (i- and 8 hex digits).") }
            _ = try await cli.raw(["cancel"] + runOption() + ["--", id])
            notify("Invite cancelled")
        }
        invites = (try? await cli.call([InviteInfo].self, ["invites"] + runArgs())) ?? invites
    }

    func copyInvite() {
        guard let code = newInvite?.code else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(joinCommand(for: code), forType: .string)
        notify("Copied")
    }

    func joinCommand(for code: String) -> String {
        var s = "kansai join \(code)"
        if let a = newInvite?.address { s += " --host \(a)" }
        return s
    }

    // MARK: contribution rules

    /// The last rule the audit log shows for a target (nil: the whole run). `kansai` keeps the rules but has no command that lists them.
    func loggedRule(for target: String?) -> (min: [String: Double], max: [String: Double])? {
        for e in log where e.action == "set_contribution" {
            let t: String? = { if case .string(let s)? = e.detail["target"] { return s }; return nil }()
            guard t == target else { continue }
            func d(_ v: JSONValue?) -> [String: Double] {
                guard case .object(let o)? = v else { return [:] }
                return o.compactMapValues { if case .number(let n) = $0 { return n }; return nil }
            }
            return (d(e.detail["minimum"]), d(e.detail["maximum"]))
        }
        return nil
    }

    private func drafts(for target: String?) -> ([String: Double], [String: Double]) {
        let r = loggedRule(for: target)
        var lo: [String: Double] = [:], hi: [String: Double] = [:]
        for k in ["cpu", "gpu", "ram"] { lo[k] = r?.min[k] ?? 0; hi[k] = r?.max[k] ?? 1 }
        return (lo, hi)
    }

    func loadRunRules() { (ruleMin, ruleMax) = drafts(for: nil) }
    func loadInspectorRules() { if let id = inspected { (inspectorMin, inspectorMax) = drafts(for: id) } }

    /// `contribution [WHO] --min cpu=20%,... --max ...`. A minimum of 0 or a maximum of 100 % is the same as none, so only the others
    /// are sent; clearing sends both empty.
    func saveRules(target: String?, min lo: [String: Double], max hi: [String: Double], clear: Bool = false) async {
        func spec(_ d: [String: Double], skip: Double) -> String {
            clear ? "" : ["cpu", "gpu", "ram"].compactMap { r in
                let v = d[r] ?? skip
                return abs(v - skip) < 0.001 ? nil : "\(r)=\(share(v))"
            }.joined(separator: ",")
        }
        await perform("rules") {
            if let target, !AppModel.isMemberID(target) { throw Refused("Refused: \(target) isn't a user or machine id (u- or m- and 8 hex digits).") }
            let args = ["contribution"] + (try runOption()) + ["--min=" + spec(lo, skip: 0), "--max=" + spec(hi, skip: 1), "--"] + (target.map { [$0] } ?? [])
            _ = try await cli.raw(args)
            notify(clear ? "Rules cleared" : "Rules saved")
        }
        log = (try? await cli.call([LogEntry].self, ["log", "--last=50"] + runArgs())).map { Array($0.reversed()) } ?? log
        if target == nil { loadRunRules() } else { loadInspectorRules() }
    }

    // MARK: host

    func hosting(_ run: String?) -> Bool { hostRunning && host?.run == run && run != nil }

    func startHost() {
        guard let run = viewedRunName, !hostRunning else { return }
        hostError = nil
        host = nil
        let port = hostPort.trimmingCharacters(in: .whitespaces).isEmpty ? "7651" : hostPort.trimmingCharacters(in: .whitespaces)
        guard let p = Int(port), (0...65535).contains(p), port.allSatisfy(\.isNumber) else { hostError = "The port is a number from 0 to 65535."; return }
        guard AppModel.isRunName(run) else { hostError = "Refused: \(run) isn't a run name kansai would make."; return }
        var args = ["host", "--run=" + run, "--port=\(p)"]
        if !hostDiscovery { args.append("--no-discovery") }
        hostRunning = true
        hostProcess.start(cli, args, onLine: { [weak self] line in
            guard let self else { return }
            let data = Data(line.utf8)
            if let e = try? JSONDecoder().decode(CLIErrorJSON.self, from: data) { self.hostError = e.error }
            else if let h = try? JSONDecoder().decode(HostStarted.self, from: data) {
                self.host = h
                Task { await self.refreshStatus() }
            }
        }, onExit: { [weak self] code, errTail in
            guard let self else { return }
            self.hostRunning = false
            self.host = nil
            if code != 0 && self.hostError == nil { self.hostError = errTail.isEmpty ? "kansai host stopped with status \(code)" : errTail }
            Task { await self.refreshStatus() }
        })
    }

    func stopHost() { hostProcess.stop() }

    // MARK: work

    func startWork() {
        guard let run = currentRun?.name, !workRunning else { return }
        workError = nil
        work = nil
        workReports = 0
        workRun = run
        workRunning = true
        let interval = workInterval == workInterval.rounded() ? String(Int(workInterval)) : String(workInterval)
        guard AppModel.isRunName(run) else { workError = "Refused: \(run) isn't a run name kansai would make."; workRunning = false; return }
        workProcess.start(cli, ["work", "--run=" + run, "--interval=" + interval], onLine: { [weak self] line in
            guard let self else { return }
            let data = Data(line.utf8)
            if let e = try? JSONDecoder().decode(CLIErrorJSON.self, from: data) { self.workError = e.error }
            else if let r = try? JSONDecoder().decode(WorkReport.self, from: data) { self.work = r; self.workReports += 1 }
        }, onExit: { [weak self] code, errTail in
            guard let self else { return }
            self.workRunning = false
            if code != 0 && self.workError == nil { self.workError = errTail.isEmpty ? "kansai work stopped with status \(code)" : errTail }
        })
    }

    func stopWork() { workProcess.stop() }

    /// On quit: stop what this app started, and wait briefly so the host removes its lock.
    func shutdown() {
        hostProcess.stopAndWait()
        workProcess.stopAndWait()
    }

    // MARK: join

    var joinCheck: InviteCode.Check { InviteCode.check(joinDigits) }

    /// Why Join can't be pressed yet, or nil when it can.
    var joinBlocker: String? {
        if busy.contains("join") { return "Joining…" }
        switch joinCheck {
        case .ok: return nil
        case .incomplete(let n): return n == 0 ? "Enter the 16-digit code" : "Enter all 16 digits (\(n) so far)"
        case .typo: return "Fix the typo in the code first"
        case .malformed: return "An invite code is 16 digits"
        }
    }

    /// `join --yes [--host=] [--name=] [--as=] -- CODE`. Pressing Join is agreeing to the notice on the Join page (the one `kansai join`
    /// shows at a terminal), so --yes is passed.
    func joinArguments(_ digits: String) -> [String] {
        var args = ["join", "--yes"]
        let h = joinHost.trimmingCharacters(in: .whitespaces), m = joinMachine.trimmingCharacters(in: .whitespaces), u = joinUser.trimmingCharacters(in: .whitespaces)
        if !h.isEmpty { args.append("--host=" + h) }
        if !m.isEmpty { args.append("--name=" + m) }
        if !u.isEmpty { args.append("--as=" + u) }
        return args + ["--", InviteCode.grouped(digits)]
    }

    func join() async {
        guard case .ok(let digits) = joinCheck, !busy.contains("join") else { return }
        joinError = nil
        let args = joinArguments(digits)
        busy.insert("join")
        defer { busy.remove("join") }
        do {
            joined = try await cli.call(JoinResult.self, args)
            joinDigits = ""
            await refreshStatus()
        } catch { joinError = error.localizedDescription }
    }

    // MARK: polling

    /// Refreshes what the visible screen shows: this Mac's reading every 3 s, a run's members (live dots) every 6 s. Slower while the
    /// app is in the background, nothing on the Join page. Each refresh is one short `kansai` process.
    func pollLoop() async {
        await refreshStatus()
        var tick = 0
        while !Task.isCancelled {
            let active = NSApp?.isActive ?? true
            try? await Task.sleep(nanoseconds: active ? 3_000_000_000 : 15_000_000_000)
            tick += 1
            switch section {
            case .mac, .runs, .work: await refreshStatus()
            case .run(let name):
                if runLoadedFor != name { await refreshRun() }
                else if runSection == .members && tick % 2 == 0 { await refreshMembers() }
            case .join: break
            }
        }
    }

    func refreshAll() async {
        await refreshStatus()
        if viewedRunName != nil { await refreshRun() }
    }
}

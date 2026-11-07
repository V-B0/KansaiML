import Foundation

/// Built-in answers to `kansai ... --json` (KANSAI_APP_DEMO=1): a run "tinystories-1b" hosted on this Mac with an owner, an admin and two
/// workers, one machine paused with a reason, and one open invite. The answers are JSON in the shapes cli.py prints and go through the
/// app's own parsing, so the demo and the screenshots exercise the same code as the real command line. Changes made in the app (limits,
/// roles, invites...) are kept for the session.
actor DemoCLI {
    private var status: StatusInfo
    private var members: [Member]
    private var invites: [InviteInfo]
    private var log: [LogEntry]
    private var hosting: HostStarted?
    private var nextCode = 0

    static let hostInfo = HostStarted(run: "tinystories-1b", running: true, port: 7651, address: "192.168.1.20:7651",
                                      fingerprint: "9f2c4be07a1d53e8b6c0f41d27a9e5c3184b6d0e2f7a9c1b5e3d8f6a0c2b4e71", discovery: "on")

    /// `empty`: a Mac with no runs yet (the Runs page's empty state).
    init(empty: Bool = false) {
        let now = Date().timeIntervalSince1970
        status = StatusInfo(
            machine: MachineInfo(name: "Studio", chip: "Apple M4 Pro", cores: 12, ram_gb: 24.0),
            limits: LimitsInfo(cpu: 0.5, gpu: 0.6, ram: 0.4, adaptive: true, pause_below: 0.1, margin: 0.05),
            reading: Reading(cpu_total: 0.23, cpu_self: 0.01, gpu_total: 0.41, gpu_self: 0, ram_available: 11_811_160_064, ram_self: 22_659_504,
                             ram_total: 25_769_803_776, pressure: 1, error: nil),
            runs: [RunEntry(name: "tinystories-1b", kind: "hosted", role: "owner", host: nil, address: nil, current: true),
                   RunEntry(name: "shakespeare-char", kind: "joined", role: "worker", host: nil, address: "192.168.1.31:7651", current: false)],
            version: "1.0.0")
        let all = Collab.permissions
        let admin = all.filter { $0 != "manage_run" }
        let worker = ["train", "view"]
        func live(_ cpu: Double, _ gpu: Double, _ ram: Double, paused: String? = nil) -> Live {
            Live(paused: paused != nil, reason: paused, allowed: Shares(cpu: cpu, gpu: gpu, ram: ram), ceiling: Shares(cpu: cpu, gpu: gpu, ram: ram),
                 floor: Shares(cpu: 0.2, gpu: 0.1, ram: 0.1), working: false, note: "ready, no work yet", t: now - 4, online: true)
        }
        members = [
            Member(id: "u-1a2b3c4d", name: "valentino", role: "owner", removed: false, permissions: all.sorted(), machines: [
                MemberMachine(id: "m-0a1b2c3d", name: "Studio", suspended: false, removed: false, permissions: all.sorted(), live: live(0.5, 0.6, 0.4))]),
            Member(id: "u-5e6f7a8b", name: "mika", role: "admin", removed: false, permissions: admin.sorted(), machines: [
                MemberMachine(id: "m-9c8d7e6f", name: "mika-mbp", suspended: false, removed: false, permissions: admin.sorted(), live: live(0.35, 0.5, 0.3))]),
            Member(id: "u-2468ace0", name: "ren", role: "worker", removed: false, permissions: worker, machines: [
                MemberMachine(id: "m-13579bdf", name: "ren-mini", suspended: false, removed: false, permissions: worker, live: live(0.8, 0.9, 0.5)),
                MemberMachine(id: "m-02468ace", name: "ren-old-air", suspended: true, removed: false, permissions: [], live: nil)]),
            Member(id: "u-fedcba98", name: "sora", role: "worker", removed: false, permissions: worker, machines: [
                MemberMachine(id: "m-7e5d3c1b", name: "sora-air", suspended: false, removed: false, permissions: worker,
                              live: live(0, 0, 0, paused: "less than 10% of the GPU is free (another program is using it)"))]),
        ]
        invites = [InviteInfo(id: "i-7f3e9a21", role: "worker", for_user: nil, by: "u-1a2b3c4d", expires: now + 20 * 3600 + 1200, uses: 1)]
        let o = "u-1a2b3c4d"
        func e(_ seq: Int, _ ago: Double, _ actor: String?, _ action: String, _ detail: [String: JSONValue]) -> LogEntry {
            LogEntry(seq: seq, t: now - ago, actor: actor, action: action, detail: detail)
        }
        log = [
            e(0, 6 * 86400, o, "create", ["run": .string("tinystories-1b"), "user": .string(o), "machine": .string("m-0a1b2c3d")]),
            e(1, 6 * 86400 - 300, o, "invite", ["invite": .string("i-11aa22bb"), "role": .string("admin"), "expires": .number(86400), "uses": .number(1)]),
            e(2, 5 * 86400, "m-9c8d7e6f", "join", ["invite": .string("i-11aa22bb"), "user": .string("u-5e6f7a8b"), "machine": .string("m-9c8d7e6f"), "source": .string("192.168.1.24")]),
            e(3, 4 * 86400, "u-5e6f7a8b", "invite", ["invite": .string("i-33cc44dd"), "role": .string("worker"), "expires": .number(604800), "uses": .number(3)]),
            e(4, 3 * 86400, "m-13579bdf", "join", ["invite": .string("i-33cc44dd"), "user": .string("u-2468ace0"), "machine": .string("m-13579bdf"), "source": .string("192.168.1.40")]),
            e(5, 3 * 86400 - 900, "m-7e5d3c1b", "join", ["invite": .string("i-33cc44dd"), "user": .string("u-fedcba98"), "machine": .string("m-7e5d3c1b"), "source": .string("10.0.0.7")]),
            e(6, 2 * 86400, o, "set_contribution", ["target": .null, "minimum": .object(["cpu": .number(0.2), "gpu": .number(0.1)]), "maximum": .object(["cpu": .number(0.8)])]),
            e(7, 86400, "u-5e6f7a8b", "suspend", ["machine": .string("m-02468ace")]),
            e(8, 3 * 3600, o, "invite", ["invite": .string("i-7f3e9a21"), "role": .string("worker"), "expires": .number(86400), "uses": .number(1)]),
        ]
        if empty { status.runs = [] }
    }

    // MARK: one-shot commands

    func run(_ args: [String]) async throws -> Data {
        try? await Task.sleep(nanoseconds: 60_000_000)
        let a = Args(args)
        switch a.command {
        case "status":
            status.runs = status.runs.map { r in
                var r = r
                if r.hosted, let h = hosting, h.run == r.name { r.host = HostLock(pid: 4242, port: h.port, fingerprint: h.fingerprint) } else if r.hosted { r.host = nil }
                return r
            }
            return try enc(status)
        case "runs": return try enc(status.runs)
        case "community":
            return try enc(CommunityStatus(announced: false, verified: false, open: false,
                                           reason: "Kansai Odysseus 1.0 hasn't been announced yet"))
        case "limits":
            var l = status.limits
            if let v = a["--cpu"] { l.cpu = try share(v) }
            if let v = a["--gpu"] { l.gpu = try share(v) }
            if let v = a["--ram"] { l.ram = try share(v) }
            if let v = a["--pause-below"] { l.pause_below = try share(v) }
            if let v = a["--adaptive"] { l.adaptive = v == "on" }
            for (k, v) in [("cpu", l.cpu), ("gpu", l.gpu), ("ram", l.ram)] where v <= 0 { throw fail("the \(k) limit must be above 0%") }
            status.limits = l
            return try enc(l)
        case "use":
            guard let name = a.positional.first, status.runs.contains(where: { $0.name == name }) else { throw fail("no run called '\(a.positional.first ?? "")'") }
            for i in status.runs.indices { status.runs[i].current = status.runs[i].name == name }
            return try enc(["current": name])
        case "create":
            guard let name = a.positional.first, name.range(of: "^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$", options: .regularExpression) != nil else {
                throw fail("a run's name is letters, digits, '.', '_' or '-', up to 64")
            }
            if status.runs.contains(where: { $0.name == name }) { throw fail("there's already a run called \(name)") }
            for i in status.runs.indices { status.runs[i].current = false }
            status.runs.append(RunEntry(name: name, kind: "hosted", role: "owner", host: nil, address: nil, current: true))
            return try enc(CreateResult(run: name, user: "u-00c0ffee", machine: "m-00c0ffee"))
        case "name":
            status.machine.name = a.positional.first ?? status.machine.name
            return try enc(["machine_name": status.machine.name])
        case "members": return try enc(members)
        case "invites": return try enc(invites)
        case "invite":
            nextCode += 1
            let code = InviteCode.make(String(format: "4096128755%05d", 30268 + nextCode * 7919))
            let role = a["--role"] ?? "worker"
            let expires = duration(a["--expires"] ?? "24h")
            let id = String(format: "i-%08x", 0x5a5a0000 + nextCode)
            invites.append(InviteInfo(id: id, role: role, for_user: nil, by: "u-1a2b3c4d", expires: Date().timeIntervalSince1970 + expires, uses: Int(a["--uses"] ?? "1") ?? 1))
            note("invite", ["invite": .string(id), "role": .string(role), "expires": .number(expires), "uses": .number(Double(Int(a["--uses"] ?? "1") ?? 1))])
            return try enc(NewInvite(code: code, run: currentName, address: hosting?.address, expires_in: expires))
        case "cancel":
            let id = a.positional.first ?? ""
            guard invites.contains(where: { $0.id == id }) else { throw fail("no invite \(id)") }
            invites.removeAll { $0.id == id }
            note("cancel_invite", ["invite": .string(id)])
            return try enc(["cancelled": id])
        case "grant", "revoke":
            let who = a.positional.first ?? "", perms = Array(a.positional.dropFirst())
            try changePermissions(who, perms, grant: a.command == "grant")
            note(a.command, ["target": .string(who), "permissions": .array(perms.sorted().map(JSONValue.string))])
            return try enc(["done": a.command, "target": who])
        case "role":
            let who = a.positional.first ?? "", role = a.positional.dropFirst().first ?? ""
            guard let i = members.firstIndex(where: { $0.id == who || $0.name == who }) else { throw fail("nobody called '\(who)' in this run") }
            guard members[i].role != "owner" else { throw fail("valentino (u-1a2b3c4d) can't change valentino (u-1a2b3c4d): same role or higher") }
            members[i].role = role
            members[i].permissions = rolePermissions(role)
            for j in members[i].machines.indices where !members[i].machines[j].suspended { members[i].machines[j].permissions = members[i].permissions }
            note("set_role", ["user": .string(members[i].id), "role": .string(role)])
            return try enc(["done": "role", "target": members[i].id])
        case "suspend", "resume":
            let who = a.positional.first ?? ""
            guard let (i, j) = machineIndex(who) else { throw fail("nobody called '\(who)' in this run") }
            members[i].machines[j].suspended = a.command == "suspend"
            members[i].machines[j].permissions = a.command == "suspend" ? [] : members[i].permissions
            if a.command == "suspend" { members[i].machines[j].live = nil }
            note(a.command, ["machine": .string(members[i].machines[j].id)])
            return try enc(["done": a.command, "target": members[i].machines[j].id])
        case "remove":
            let who = a.positional.first ?? ""
            if let i = members.firstIndex(where: { $0.id == who || $0.name == who }) {
                guard members[i].role != "owner" else { throw fail("valentino (u-1a2b3c4d) can't change valentino (u-1a2b3c4d): same role or higher") }
                members[i].removed = true; members[i].permissions = []
                for j in members[i].machines.indices { members[i].machines[j].removed = true; members[i].machines[j].permissions = []; members[i].machines[j].live = nil }
            } else if let (i, j) = machineIndex(who) {
                members[i].machines[j].removed = true; members[i].machines[j].permissions = []; members[i].machines[j].live = nil
            } else { throw fail("nobody called '\(who)' in this run") }
            note("remove", ["target": .string(who)])
            return try enc(["done": "remove", "target": who])
        case "contribution":
            let target = a.positional.first
            let minimum = try shares(a["--min"] ?? ""), maximum = try shares(a["--max"] ?? "")
            for r in ["cpu", "gpu", "ram"] where (minimum[r] ?? 0) > (maximum[r] ?? 1) { throw fail("the minimum \(r) share is above the maximum") }
            note("set_contribution", ["target": target.map(JSONValue.string) ?? .null, "minimum": .object(minimum.mapValues(JSONValue.number)),
                                      "maximum": .object(maximum.mapValues(JSONValue.number))])
            return try JSONSerialization.data(withJSONObject: ["target": target.map { $0 as Any } ?? NSNull(), "minimum": minimum, "maximum": maximum])
        case "log":
            let last = Int(a["--last"] ?? "30") ?? 30
            return try enc(Array(log.suffix(max(1, last))))
        case "join":
            switch InviteCode.check(a.positional.first ?? "") {
            case .ok: break
            case .typo: throw fail("that code has a typo: its last digit doesn't match the others")
            default: throw fail("an invite code is 16 digits")
            }
            let run = "tinystories-1b@192.168.1.20"
            if !status.runs.contains(where: { $0.name == run }) {
                for i in status.runs.indices { status.runs[i].current = false }
                status.runs.append(RunEntry(name: run, kind: "joined", role: "worker", host: nil, address: a["--host"] ?? "192.168.1.20:7651", current: true))
            }
            return try enc(JoinResult(run: run, address: a["--host"] ?? "192.168.1.20:7651",
                                      whoami: WhoAmI(run: "tinystories-1b", user: "u-0badcafe", user_name: a["--as"] ?? "ren", role: "worker",
                                                     permissions: ["train", "view"], machine: "m-0badcafe", machine_name: a["--name"] ?? status.machine.name)))
        case "leave":
            return try enc(["left": currentName])
        default:
            throw fail("the demo doesn't know `\(a.command)`")
        }
    }

    // MARK: long-running commands

    /// `host` prints one line and runs until stopped; `work` prints a report every interval.
    func stream(_ args: [String], _ emit: @escaping @MainActor (String) -> Void) async {
        let a = Args(args)
        if a.command == "host" {
            var h = DemoCLI.hostInfo
            h.run = currentName
            if let p = a["--port"], let n = Int(p), n > 0 { h.port = n; h.address = "192.168.1.20:\(n)" }
            hosting = h
            let line = String(decoding: (try? enc(h)) ?? Data(), as: UTF8.self)
            await emit(line)
            while !Task.isCancelled { try? await Task.sleep(nanoseconds: 200_000_000) }
            hosting = nil
        } else if a.command == "work" {
            let interval = Double(a["--interval"] ?? "5") ?? 5
            var n = 0
            while !Task.isCancelled {
                await emit(String(decoding: (try? enc(DemoCLI.workReport(n, run: currentName))) ?? Data(), as: UTF8.self))
                n += 1
                try? await Task.sleep(nanoseconds: UInt64(interval * 1_000_000_000))
            }
            await emit("{\"stopped\": true}")
        }
    }

    /// The demo's work reports: ready within the limits, and every fourth one paused because the GPU is busy.
    static func workReport(_ n: Int, run: String) -> WorkReport {
        let busy = n % 4 == 3
        let ceiling = Shares(cpu: 0.5, gpu: 0.6, ram: 0.4), floor = Shares(cpu: 0.2, gpu: 0.1, ram: 0.1)
        return WorkReport(paused: busy, reason: busy ? "less than 10% of the GPU is free (another program is using it)" : nil,
                          allowed: busy ? Shares(cpu: 0.5, gpu: 0, ram: 0.4) : Shares(cpu: 0.5, gpu: [0.6, 0.45, 0.55][n % 3], ram: 0.4),
                          ceiling: ceiling, floor: floor, last_sleep: 0, working: false, note: busy ? nil : "ready, no work yet", run: run,
                          t: Date().timeIntervalSince1970)
    }

    // MARK: helpers

    private var currentName: String { status.runs.first(where: \.current)?.name ?? "tinystories-1b" }

    private func note(_ action: String, _ detail: [String: JSONValue]) {
        log.append(LogEntry(seq: log.count, t: Date().timeIntervalSince1970, actor: "u-1a2b3c4d", action: action, detail: detail))
    }

    private func machineIndex(_ who: String) -> (Int, Int)? {
        for (i, u) in members.enumerated() { if let j = u.machines.firstIndex(where: { $0.id == who || $0.name == who }) { return (i, j) } }
        return nil
    }

    private func rolePermissions(_ role: String) -> [String] {
        switch role {
        case "owner": return Collab.permissions.sorted()
        case "admin": return Collab.permissions.filter { $0 != "manage_run" }.sorted()
        case "trusted": return ["download_model", "train", "trusted_updates", "view"]
        case "worker": return ["train", "view"]
        default: return ["view"]
        }
    }

    private func changePermissions(_ who: String, _ perms: [String], grant: Bool) throws {
        let bad = Set(perms).subtracting(Collab.permissions)
        if !bad.isEmpty { throw fail("unknown permission \(bad.sorted().joined(separator: ", ")); they are \(Collab.permissions.joined(separator: ", "))") }
        if let i = members.firstIndex(where: { $0.id == who || $0.name == who }) {
            if members[i].role == "owner" { throw fail("valentino (u-1a2b3c4d) can't change valentino (u-1a2b3c4d): same role or higher") }
            var p = Set(members[i].permissions)
            if grant { p.formUnion(perms) } else { p.subtract(perms) }
            members[i].permissions = p.sorted()
            for j in members[i].machines.indices where !members[i].machines[j].suspended && !members[i].machines[j].removed {
                members[i].machines[j].permissions = grant ? Array(Set(members[i].machines[j].permissions).union(perms)).sorted()
                                                           : members[i].machines[j].permissions.filter { !perms.contains($0) }
            }
        } else if let (i, j) = machineIndex(who) {
            if grant {
                let beyond = Set(perms).subtracting(members[i].permissions)
                if !beyond.isEmpty { throw fail("\(members[i].machines[j].name) (\(members[i].machines[j].id)) can't have \(beyond.sorted().joined(separator: ", ")): its user doesn't. Grant it to the user.") }
                members[i].machines[j].permissions = Array(Set(members[i].machines[j].permissions).union(perms)).sorted()
            } else {
                members[i].machines[j].permissions = members[i].machines[j].permissions.filter { !perms.contains($0) }
            }
        } else { throw fail("nobody called '\(who)' in this run") }
    }

    private func enc<T: Encodable>(_ v: T) throws -> Data { try JSONEncoder().encode(v) }
    private func fail(_ s: String) -> CLIFailure { CLIFailure(message: s) }

    private func share(_ s: String) throws -> Double {
        let t = s.trimmingCharacters(in: .whitespaces)
        guard var v = Double(t.hasSuffix("%") ? String(t.dropLast()) : t) else { throw fail("'\(s)' isn't a share like 50% or 0.5") }
        if t.hasSuffix("%") || v > 1 { v /= 100 }
        guard (0...1).contains(v) else { throw fail("'\(s)' is outside 0–100%") }
        return v
    }

    private func shares(_ s: String) throws -> [String: Double] {
        var out: [String: Double] = [:]
        for part in s.split(separator: ",") where !part.isEmpty {
            let kv = part.split(separator: "=", maxSplits: 1).map(String.init)
            guard kv.count == 2, ["cpu", "gpu", "ram"].contains(kv[0]) else { throw fail("'\(part)' isn't like cpu=20%") }
            out[kv[0]] = try share(kv[1])
        }
        return out
    }

    private func duration(_ s: String) -> Double {
        let unit = s.last.map(String.init) ?? ""
        let n = Double(s.filter { $0.isNumber || $0 == "." }) ?? 24
        return n * (["s": 1, "m": 60, "h": 3600, "d": 86400][unit] ?? 1)
    }

    /// `command --flag --option=value ... -- positional...`, the way the app builds its command lines.
    struct Args {
        var command = ""
        var positional: [String] = []
        var options: [String: String] = [:]
        init(_ args: [String]) {
            command = args.first ?? ""
            var rest = args.dropFirst()
            while let w = rest.first {
                rest = rest.dropFirst()
                if w == "--" { positional += rest; break }
                if w.hasPrefix("--") {
                    let kv = w.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false).map(String.init)
                    options[kv[0]] = kv.count > 1 ? kv[1] : ""
                } else { positional.append(w) }
            }
        }
        subscript(_ k: String) -> String? { options[k] }
    }
}

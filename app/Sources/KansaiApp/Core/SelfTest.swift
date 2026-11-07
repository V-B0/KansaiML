import Foundation

/// `--selftest`: drives the app's model, without any window, against the real `kansai` command line: create a run, save limits, start
/// the host through the long-running runner, make an invite and check its code, join it from a second home, change that member, stream
/// `work`, then stop everything with SIGINT and check the host removed its lock. It refuses to run without $KANSAI_HOME, so it never
/// touches ~/.kansai; the second machine lives in $KANSAI_HOME/second.
@MainActor enum SelfTest {
    static func run() async -> Bool {
        let env = ProcessInfo.processInfo.environment
        guard let home = env["KANSAI_HOME"], !home.isEmpty else {
            print("selftest: set KANSAI_HOME to a scratch folder first (it never uses ~/.kansai)"); return false
        }
        let cli = CLI.fromEnvironment()
        guard cli.demo == nil, let location = cli.location else { print("selftest: \(CLI.notFound)"); return false }
        print("selftest: kansai = \(location.display) (from \(location.source)), KANSAI_HOME = \(home)")
        var failures = 0
        func check(_ ok: Bool, _ what: String) {
            print("selftest: \(ok ? "ok  " : "FAIL") \(what)")
            if !ok { failures += 1 }
        }
        func waitFor(_ seconds: Double, _ done: () -> Bool) async {
            let end = Date().addingTimeInterval(seconds)
            while !done() && Date() < end { try? await Task.sleep(nanoseconds: 100_000_000) }
        }

        // Variables that would make Python run something else at start: every kansai call below fails unless they are dropped.
        setenv("PYTHONHOME", "/nonexistent-kansai-selftest", 1)
        setenv("PYTHONINSPECT", "1", 1)
        setenv("PYTHONSTARTUP", "/nonexistent-kansai-selftest/startup.py", 1)
        let plain = cliEnvironment(), dev = cliEnvironment(development: true)
        check(["PYTHONHOME", "PYTHONINSPECT", "PYTHONSTARTUP", "PYTHONEXECUTABLE", "PYTHONUSERBASE", "PYTHONBREAKPOINT"].allSatisfy { plain[$0] == nil && dev[$0] == nil },
              "the kansai child environment drops PYTHONHOME, PYTHONINSPECT, PYTHONSTARTUP and the rest")
        check(plain["PYTHONPATH"] == nil && (env["PYTHONPATH"] == nil || dev["PYTHONPATH"] != nil), "PYTHONPATH reaches kansai only with KANSAI_CLI (development)")

        let model = AppModel(cli: cli)
        defer { model.shutdown() }

        await model.refreshStatus()
        check(model.status != nil, "status parses: \(model.status.map { "\($0.machine.name), \($0.machine.cores ?? 0) cores" } ?? model.statusError ?? "?")")

        let run = "selftest-\(Int(Date().timeIntervalSince1970) % 100_000)"
        model.createName = run
        model.createOwner = "tester"
        await model.create()
        check(model.currentRun?.name == run && model.currentRun?.role == "owner", "create \(run): it is the current run, owned here \(model.banner ?? "")")

        model.limitsDraft.cpu = 0.5
        model.limitsDraft.pause_below = 0.15
        model.limitsDirty = true
        await model.saveLimits()
        await model.refreshStatus()
        check(abs((model.status?.limits.cpu ?? 0) - 0.5) < 0.001 && abs((model.status?.limits.pause_below ?? 0) - 0.15) < 0.001,
              "limits --cpu 50% --pause-below 15% saved and read back")

        model.banner = nil
        await model.use("no-such-run")
        check(model.banner == "no run called 'no-such-run'", "a failing command's message is shown as printed: \(model.banner ?? "nil")")
        model.banner = nil

        model.hostPort = "0"
        model.hostDiscovery = false
        model.startHost()
        await waitFor(20) { model.host != nil || !model.hostRunning }
        check(model.host != nil && model.hostRunning, "host --port 0 started: \(model.host.map { "\($0.address), certificate \($0.fingerprint.prefix(12))..." } ?? model.hostError ?? "no line")")
        guard let port = model.host?.port else { return false }
        await waitFor(5) { model.currentRun?.host != nil }
        check(model.currentRun?.host?.port == port, "status shows the host's lock on :\(port)")

        model.inviteRole = "worker"
        model.inviteExpiry = "1h"
        model.inviteUses = 1
        await model.makeInvite()
        let code = model.newInvite?.code ?? ""
        if case .ok = InviteCode.check(code) { check(true, "invite code \(code) passes the app's check digit") }
        else { check(false, "invite code '\(code)' fails the app's check digit \(model.banner ?? "")") }
        check(model.newInvite?.address?.hasSuffix(":\(port)") == true, "the invite names the host: \(model.newInvite?.address ?? "nil")")
        check(model.invites.count == 1, "invites lists \(model.invites.count) open invite(s)")

        model.joinMachine = "--name=evil"
        let ja = model.joinArguments(code.filter(\.isNumber))
        check(ja.prefix(2) == ["join", "--yes"] && ja.suffix(2) == ["--", code] && ja.contains("--name=--name=evil"),
              "the app's join passes --yes, the code after --, and names as --name=value: \(ja.joined(separator: " "))")
        model.joinMachine = ""
        let second = (home as NSString).appendingPathComponent("second")
        try? FileManager.default.createDirectory(atPath: second, withIntermediateDirectories: true)
        do {
            let j = try await cli.call(JoinResult.self, ["join", "--yes", "--host=127.0.0.1:\(port)", "--name=second-mac", "--as=tester2", "--", code],
                                       env: ["KANSAI_HOME": second])
            check(j.whoami.role == "worker" && j.whoami.machine_name == "second-mac", "a second home joined with the code as \(j.whoami.user_name ?? "?") (\(j.whoami.role ?? "?"))")
        } catch { check(false, "join from a second home: \(error.localizedDescription)") }
        do {
            _ = try await cli.call(JoinResult.self, ["join", "--yes", "--host=127.0.0.1:\(port)", "--name=third", "--", code], env: ["KANSAI_HOME": second + "-3"])
            check(false, "a used-up code is refused")
        } catch { check(!error.localizedDescription.isEmpty, "a used-up code is refused with the CLI's message: \(error.localizedDescription)") }

        await model.refreshRun()
        let joiner = model.members.first { $0.name == "tester2" }
        check(model.members.count == 2 && joiner != nil, "members lists \(model.members.map { "\($0.name) (\($0.role))" }.joined(separator: ", "))")
        if let u = joiner, let m = u.machines.first {
            await model.toggle("download_model", on: u.id, has: false)
            check(model.members.first { $0.id == u.id }?.permissions.contains("download_model") == true, "grant download_model to tester2")
            await model.toggle("download_model", on: u.id, has: true)
            check(model.members.first { $0.id == u.id }?.permissions.contains("download_model") == false, "revoke it again")
            model.banner = nil
            await model.change(["suspend", "--all"], done: "")
            check(model.banner?.hasPrefix("Refused") == true, "an id that looks like an option is refused before kansai runs: \(model.banner ?? "nil")")
            model.banner = nil
            await model.change(["grant", u.id, "view", "--run=x"], done: "")
            check(model.banner?.hasPrefix("Refused") == true, "an unknown permission is refused: \(model.banner ?? "nil")")
            model.banner = nil
            await model.change(["role", u.id, "trusted"], done: "")
            check(model.members.first { $0.id == u.id }?.role == "trusted", "role tester2 trusted")
            await model.change(["suspend", m.id], done: "")
            check(model.members.first { $0.id == u.id }?.machines.first?.suspended == true, "suspend second-mac")
            await model.change(["resume", m.id], done: "")
            check(model.members.first { $0.id == u.id }?.machines.first?.suspended == false, "resume second-mac")
        }

        model.ruleMin = ["cpu": 0.2, "gpu": 0, "ram": 0]
        model.ruleMax = ["cpu": 0.9, "gpu": 1, "ram": 1]
        model.banner = nil
        await model.saveRules(target: nil, min: model.ruleMin, max: model.ruleMax)
        let runRule = model.loggedRule(for: nil)
        check(model.banner == nil && runRule?.min["cpu"] == 0.2 && runRule?.max["cpu"] == 0.9,
              "contribution --min cpu=20% --max cpu=90% for every machine, read back from the log \(model.banner ?? "")")
        if let u = joiner {
            model.inspected = u.id
            model.inspectorMin = ["cpu": 0, "gpu": 0.1, "ram": 0]
            model.inspectorMax = ["cpu": 0.5, "gpu": 1, "ram": 1]
            await model.saveRules(target: u.id, min: model.inspectorMin, max: model.inspectorMax)
            let userRule = model.loggedRule(for: u.id)
            check(model.banner == nil && userRule?.min["gpu"] == 0.1 && userRule?.max["cpu"] == 0.5,
                  "contribution \(u.id) --min gpu=10% --max cpu=50% from the inspector \(model.banner ?? "")")
            model.inspected = nil
        }

        await model.makeInvite()
        let extra = model.invites.first?.id
        model.newInvite = nil
        if let extra { await model.cancelInvite(extra) }
        check(extra != nil && model.invites.isEmpty, "a second invite was made and cancelled")

        if let m = joiner?.machines.first {
            model.confirmRemove(m.id)
            let asked = model.confirmation
            check(asked?.title == "Remove second-mac from \(run)?", "remove asks first: \(asked?.title ?? "no question") \(asked?.message ?? "")")
            model.confirmation = nil
            if let asked { await asked.run() }
            check(model.machine(m.id)?.1.removed == true, "confirming removes second-mac")
        }

        model.workInterval = 1
        model.startWork()
        await waitFor(20) { model.workReports >= 2 || !model.workRunning }
        check(model.workReports >= 2, "work streamed \(model.workReports) report(s): \(model.work.map { $0.paused ? "paused: \($0.reason ?? "")" : "may use cpu \(pct($0.allowed?.cpu))" } ?? model.workError ?? "none")")
        await model.refreshMembers()
        let owner = model.members.first { $0.role == "owner" }?.machines.first
        check(owner?.live?.online == true, "members shows the owner's machine live")
        model.stopWork()
        await waitFor(15) { !model.workRunning }
        check(!model.workRunning && model.workError == nil, "work stopped on SIGINT \(model.workError ?? "")")

        model.stopHost()
        await waitFor(15) { !model.hostRunning }
        check(!model.hostRunning && model.hostError == nil, "host stopped on SIGINT \(model.hostError ?? "")")
        await model.refreshStatus()
        check(model.currentRun?.host == nil, "the host removed its lock")

        await model.refreshRun()
        let actions = Set(model.log.map(\.action))
        check(["create", "invite", "join", "grant", "revoke", "set_role", "suspend", "resume", "set_contribution", "cancel_invite"].allSatisfy(actions.contains),
              "the audit log has every change: \(actions.sorted().joined(separator: " "))")

        print("selftest: \(failures == 0 ? "passed" : "\(failures) failure(s)")")
        return failures == 0
    }
}

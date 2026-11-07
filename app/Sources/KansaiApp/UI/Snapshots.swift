import AppKit
import SwiftUI

/// `--shots <dir>`: renders every screen to a PNG off screen (ImageRenderer, no window, no screen-recording permission) and quits.
/// The screens are filled from the built-in demo, through the same parsing as the real command line, so no host has to run.
@MainActor func writeShots(to dir: URL) async {
    try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let model = AppModel(cli: CLI(location: nil, demo: DemoCLI()))
    await model.refreshAll()

    func shot(_ name: String, scroll: CGFloat = 0, of other: AppModel? = nil) {
        let model = other ?? model
        model.toast = nil
        let view = RootView(model: model)
            .frame(width: windowSize.width, height: windowSize.height)
            .environment(\.snapshotMode, true)
            .environment(\.snapshotScroll, scroll)
        let renderer = ImageRenderer(content: view)
        renderer.scale = 2
        guard let cg = renderer.cgImage, let png = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:]) else {
            print("could not render \(name)"); return
        }
        try? png.write(to: dir.appendingPathComponent(name + ".png"))
        print("wrote \(name).png")
    }
    func wait(_ seconds: Double, until done: () -> Bool) async {
        let end = Date().addingTimeInterval(seconds)
        while !done() && Date() < end { try? await Task.sleep(nanoseconds: 50_000_000) }
    }

    model.section = .mac
    shot("01-this-mac")
    model.limitsDraft.cpu = 0.75; model.limitsDraft.adaptive = false; model.limitsDirty = true
    shot("02-this-mac-editing")
    model.limitsDraft = model.status!.limits; model.limitsDirty = false

    model.section = .runs
    model.createName = "llama-tiny"
    shot("03-runs")
    model.createName = ""
    let fresh = AppModel(cli: CLI(location: nil, demo: DemoCLI(empty: true)))
    await fresh.refreshAll()
    fresh.section = .runs
    shot("03b-runs-empty", of: fresh)
    // the community run once its owner has announced it (demo content; the real one comes from the website, signed)
    fresh.community = CommunityStatus(announced: true, verified: true, open: true, run: "Kansai Odysseus 1.0", status: "open",
                                      summary: "The first model trained by the community, on Macs that lend their spare time. (Demo announcement.)",
                                      opens: "2026-12-01T18:00:00Z", reason: nil,
                                      join: CommunityJoin(how: "Install KansaiML, then ask for an invite code on GitHub.",
                                                          host: "odysseus.example.org:7651", fingerprint: nil), links: nil)
    fresh.communityChecked = Date(timeIntervalSince1970: 1_798_000_000)
    shot("03c-runs-community-open", of: fresh)

    model.section = .run("tinystories-1b")
    await model.refreshRun()
    model.runSection = .members
    shot("04-run-not-hosting")
    model.startHost()
    await wait(3) { model.host != nil }
    await model.refreshStatus()
    shot("05-run-members")
    model.inspected = "u-2468ace0"
    shot("06-run-inspect-user")
    model.inspected = "m-7e5d3c1b"
    shot("07-run-inspect-machine")
    model.inspected = nil
    model.confirmRemove("m-02468ace")
    shot("08-run-confirm-remove")
    model.confirmation = nil

    model.runSection = .invites
    shot("09-run-invites")
    await model.makeInvite()
    shot("10-run-invite-code")
    model.newInvite = nil

    model.runSection = .rules
    model.ruleMin = ["cpu": 0.2, "gpu": 0.1, "ram": 0]
    model.ruleMax = ["cpu": 0.8, "gpu": 1, "ram": 1]
    shot("11-run-rules")

    model.runSection = .log
    shot("12-run-log")

    model.section = .join
    model.joinDigits = String(InviteCode.make("409612875530268").filter(\.isNumber).prefix(11))
    shot("13-join-typing")
    model.joinDigits = InviteCode.make("409612875530268").filter(\.isNumber)
    model.joinHost = "192.168.1.20:7651"
    shot("14-join-ok")
    var typo = Array(model.joinDigits); typo[15] = typo[15] == "9" ? "0" : Character(String((typo[15].wholeNumberValue ?? 0) + 1))
    model.joinDigits = String(typo)
    shot("15-join-typo")
    model.joinDigits = InviteCode.make("409612875530268").filter(\.isNumber)
    model.joinError = "that code isn't a valid invite: it's wrong, used up, expired or cancelled"
    shot("16-join-error")
    model.joinError = nil
    await model.join()
    shot("17-joined")

    await model.use("tinystories-1b")
    model.joined = nil
    model.section = .work
    model.workInterval = 2
    shot("18-work-idle")
    model.startWork()
    await wait(3) { model.work != nil }
    shot("19-work-ready")
    model.work = DemoCLI.workReport(3, run: "tinystories-1b")
    shot("20-work-paused")
    model.stopWork()
    model.stopHost()
    await wait(2) { !model.workRunning && !model.hostRunning }
    model.section = .mac
    model.showAbout = true
    shot("21-about")
    model.showAbout = false
}

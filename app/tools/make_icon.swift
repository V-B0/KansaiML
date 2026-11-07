// Makes Resources/AppIcon.icns from assets/KansaiML.png (80x80 pixel art): scaled up 10x without smoothing onto a 1024 canvas (the
// logo keeps its own frame and cut corner), then sips for the smaller sizes and iconutil.
// usage: swift tools/make_icon.swift <logo.png> <out.icns>
import AppKit
import Foundation

let args = CommandLine.arguments
guard args.count == 3, let src = NSImage(contentsOfFile: args[1]),
      let cg = src.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    print("usage: make_icon.swift <logo.png> <out.icns>"); exit(1)
}
let scale = 10, side = cg.width * scale, canvas = 1024, off = (canvas - side) / 2
let ctx = CGContext(data: nil, width: canvas, height: canvas, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
ctx.interpolationQuality = .none
ctx.draw(cg, in: CGRect(x: off, y: off, width: side, height: side))
let master = ctx.makeImage()!

let fm = FileManager.default
let set = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("kansai-\(UUID().uuidString).iconset")
try! fm.createDirectory(at: set, withIntermediateDirectories: true)
let big = set.appendingPathComponent("icon_512x512@2x.png")
try! NSBitmapImageRep(cgImage: master).representation(using: .png, properties: [:])!.write(to: big)
func run(_ tool: String, _ a: [String]) {
    let pr = Process(); pr.executableURL = URL(fileURLWithPath: tool); pr.arguments = a
    pr.standardOutput = FileHandle.nullDevice
    try! pr.run(); pr.waitUntilExit()
    if pr.terminationStatus != 0 { print("\(tool) failed"); exit(1) }
}
for (name, px) in [("16x16", 16), ("16x16@2x", 32), ("32x32", 32), ("32x32@2x", 64), ("128x128", 128), ("128x128@2x", 256),
                   ("256x256", 256), ("256x256@2x", 512), ("512x512", 512)] {
    run("/usr/bin/sips", ["-z", "\(px)", "\(px)", big.path, "--out", set.appendingPathComponent("icon_\(name).png").path])
}
run("/usr/bin/iconutil", ["-c", "icns", set.path, "-o", args[2]])
try? fm.removeItem(at: set)
print("wrote \(args[2])")

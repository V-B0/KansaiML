import AppKit
import ImageIO
import SwiftUI

// The pixel kit shared by KansaiML.app and the installer (installer/Sources/KansaiInstaller/Pixel.swift is a symlink to this file):
// the palette, the 16x16 sprites, the 5x7 bitmap font and the stepped pixel panels.

/// The five colours of the pixel art (sprites, frames, the ground), in Kansai's red.
/// Around them, a few tokens with one job each: two status colours, and two tints for text that has to reach 4.5:1.
enum Palette {
    static let darkHex: UInt32 = 0x040404, maroonHex: UInt32 = 0x5C0A0E, redHex: UInt32 = 0xC81E28, lightHex: UInt32 = 0xFFB4A8, grayHex: UInt32 = 0x6F7781
    static let dark = Color(hex: darkHex)
    static let maroon = Color(hex: maroonHex)
    /// The brand: the logo, the one primary button of a panel, selection, focus.
    static let red = Color(hex: redHex)
    static let light = Color(hex: lightHex)
    /// Non-text only (offline dots, disabled strokes): 4.2:1 on a panel, too faint for text.
    static let gray = Color(hex: grayHex)
    /// A panel body: the maroon darkened toward the near-black, so frames can stack without a sixth colour.
    static let panel = Color(hex: 0x260406)
    static let panelHi = Color(hex: 0x360609)

    /// Primary text: the light colour (11:1 on a panel).
    static let text = light
    /// Secondary text: the light colour at 72 %, tinted from the foreground rather than grey (6.2:1 on a panel, 4.9:1 on maroon).
    static let dim = Color(hex: lightHex).opacity(0.72)
    /// Labels on red (5.1:1 on the brand red).
    static let ink = Color(hex: 0xFFF1EE)
    /// Destructive text and outlines: the red lifted until it reads as text (7.5:1 on a panel).
    static let danger = Color(hex: 0xFF7A70)
    /// Status, for dots, chips and meter fills only: working/online, and paused/attention.
    static let ok = Color(hex: 0x5FBF7F)
    static let warn = Color(hex: 0xE3A73F)
}

extension Color {
    init(hex: UInt32) {
        self.init(.sRGB, red: Double((hex >> 16) & 255) / 255, green: Double((hex >> 8) & 255) / 255, blue: Double(hex & 255) / 255, opacity: 1)
    }
}

enum PixelColor: UInt32 {
    case dark = 0x040404, maroon = 0x5C0A0E, red = 0xC81E28, light = 0xFFB4A8, gray = 0x6F7781
    var color: Color { Color(hex: rawValue) }
}

// MARK: sprite data

enum Sprites {
    private static func letterColor(_ c: Character) -> UInt32? {
        switch c {
        case "K": return Palette.darkHex
        case "M": return Palette.maroonHex
        case "R": return Palette.redHex
        case "L": return Palette.lightHex
        case "G": return Palette.grayHex
        default: return nil
        }
    }

    /// name -> rows of 16 characters (K M R L G, '.' clear).
    static let icons: [String: [[UInt32?]]] = {
        var out: [String: [[UInt32?]]] = [:]
        for block in SpriteData.icons.components(separatedBy: "\n\n") {
            let lines = block.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            guard let name = lines.first, lines.count > 1 else { continue }
            out[name] = lines.dropFirst().map { $0.map { letterColor($0) } }
        }
        return out
    }()

    /// glyph -> 7 rows of 5 bits (bit 4 = leftmost column).
    static let font: [Character: [UInt8]] = {
        var out: [Character: [UInt8]] = [:]
        for block in SpriteData.font.components(separatedBy: "\n\n") {
            let lines = block.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            guard let head = lines.first, let ch = head.first, lines.count == 8 else { continue }
            out[ch] = lines.dropFirst().map { row in row.enumerated().reduce(UInt8(0)) { $1.element == "#" ? $0 | (1 << (4 - UInt8($1.offset))) : $0 } }
        }
        return out
    }()

    /// SF Symbol names -> sprite names, so call sites can keep descriptive names.
    static func name(forSymbol s: String) -> String? {
        switch s {
        case "play.fill", "play.circle.fill": return "play"
        case "stop.fill": return "stop"
        case "pause.fill": return "pause"
        case "clock.fill", "clock": return "clock"
        case "arrow.clockwise", "arrow.triangle.2.circlepath": return "refresh"
        case "xmark.circle.fill", "xmark": return "cross"
        case "folder", "folder.fill": return "folder"
        case "cpu", "memorychip", "memorychip.fill": return "chip"
        case "trash", "trash.fill": return "trash"
        case "key.fill": return "key"
        case "exclamationmark.triangle.fill": return "warning"
        case "checkmark.seal.fill", "checkmark.circle.fill": return "check"
        case "bolt.fill": return "bolt"
        case "square.and.arrow.down", "arrow.down.app.fill": return "download"
        case "tag.fill": return "tag"
        case "shippingbox.fill": return "box"
        case "plus.circle.fill", "plus": return "plus"
        case "person.fill": return "user"
        case "person.2.fill": return "users"
        case "desktopcomputer", "laptopcomputer": return "mac"
        case "doc.on.doc": return "copy"
        case "server.rack": return "server"
        case "info.circle.fill", "info.circle", "questionmark.circle": return "info"
        case "magnifyingglass": return "search"
        case "lock.fill": return "lock"
        case "eye": return "eye"
        case "speedometer": return "gauge"
        default: return nil
        }
    }
}

// MARK: drawn sprites

/// The sprites drawn in Aseprite (app/art/*.aseprite, exported to app/Resources/sprites/*.png): 16x16 white glyphs with a 1 px black
/// shadow, 24x24 red tiles in the logo's frame, the 80x80 logo and the 48x48 Odysseus emblem. Looked for in the app bundle
/// (Contents/Resources/sprites, copied there by build.sh), then beside a development build (<package>/Resources/sprites, which the
/// installer reaches through a symlink). A name without a PNG falls back to the old palette sprite in SpriteData.
enum SpriteFiles {
    static let directory: URL? = {
        let fm = FileManager.default
        if let r = Bundle.main.resourceURL?.appendingPathComponent("sprites", isDirectory: true), fm.fileExists(atPath: r.appendingPathComponent("logo.png").path) { return r }
        var dir = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
        for _ in 0..<6 {
            let c = dir.appendingPathComponent("Resources/sprites", isDirectory: true)
            if fm.fileExists(atPath: c.appendingPathComponent("logo.png").path) { return c }
            dir = dir.deletingLastPathComponent()
        }
        return nil
    }()

    nonisolated(unsafe) private static var cache: [String: CGImage?] = [:]
    private static let lock = NSLock()

    static func image(_ name: String) -> CGImage? {
        lock.lock(); defer { lock.unlock() }
        if let hit = cache[name] { return hit }
        var img: CGImage?
        if let dir = directory, name.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }),
           let src = CGImageSourceCreateWithURL(dir.appendingPathComponent(name + ".png") as CFURL, nil) {
            img = CGImageSourceCreateImageAtIndex(src, 0, nil)
        }
        cache[name] = img
        return img
    }
}

/// A drawn sprite at a whole multiple of its pixels, never smoothed: the logo at 40 pt is its 80 pixels exactly on a Retina screen.
struct PixelImage: View {
    var name: String
    var height: CGFloat
    var label: String
    init(_ name: String, height: CGFloat, label: String) { self.name = name; self.height = height; self.label = label }
    var body: some View {
        Group {
            if let img = SpriteFiles.image(name) {
                Image(decorative: img, scale: 1).interpolation(.none).resizable()
                    .frame(width: height * CGFloat(img.width) / CGFloat(max(1, img.height)), height: height)
            } else {
                PixelIcon(name, size: height)
            }
        }
        .accessibilityElement()
        .accessibilityLabel(label)
        .accessibilityAddTraits(.isImage)
    }
}

// MARK: raster cache

enum PixelRaster {
    nonisolated(unsafe) private static var cache: [String: CGImage] = [:]
    private static let lock = NSLock()

    static func image(key: String, width: Int, height: Int, pixel: (Int, Int) -> UInt32?) -> CGImage? {
        lock.lock(); defer { lock.unlock() }
        if let hit = cache[key] { return hit }
        // Live numbers (percentages, times) make new strings all day: start over rather than grow without end.
        if cache.count > 4000 { cache.removeAll(keepingCapacity: true) }
        var buf = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                guard let c = pixel(x, y) else { continue }
                let i = (y * width + x) * 4
                buf[i] = UInt8((c >> 16) & 255); buf[i + 1] = UInt8((c >> 8) & 255); buf[i + 2] = UInt8(c & 255); buf[i + 3] = 255
            }
        }
        guard let provider = CGDataProvider(data: Data(buf) as CFData),
              let img = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue), provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        cache[key] = img
        return img
    }
}

// MARK: views

/// A sprite with hard pixel edges: the drawn PNG when there is one (16x16 glyphs, 24x24 tiles), else the old 16x16 palette sprite.
/// `size` should be a multiple of the sprite's pixels (16 or 24) so every sprite pixel is a whole number of screen pixels.
struct PixelIcon: View {
    var name: String
    var size: CGFloat = 32
    var label: String?
    init(_ name: String, size: CGFloat = 32, label: String? = nil) { self.name = name; self.size = size; self.label = label }
    init(symbol: String, size: CGFloat = 32) { self.name = Sprites.icons[symbol] != nil ? symbol : (Sprites.name(forSymbol: symbol) ?? "info"); self.size = size }

    /// What each sprite means, for VoiceOver.
    static func meaning(_ name: String) -> String {
        switch name {
        case "logo": return "KansaiML"
        case "tile-mac": return "This Mac"
        case "tile-box": return "Runs"
        case "tile-key": return "Join"
        case "tile-bolt": return "Work"
        case "tile-users": return "Members"
        case "tile-server": return "Host"
        case "tile-shield": return "Signed"
        case "tile-download": return "Install"
        case "shield": return "Signed"
        case "invite": return "Invite"
        case "eye_off": return "Hidden"
        case "chip": return "Chip"
        case "mac": return "Mac"
        case "users": return "Members"
        case "user": return "User"
        case "box": return "Runs"
        case "server": return "Host"
        case "key": return "Invite"
        case "bolt": return "Work"
        case "check": return "Done"
        case "cross": return "Close"
        case "warning": return "Warning"
        case "copy": return "Copy"
        case "trash": return "Remove"
        case "more": return "More"
        case "chevron": return "Choose"
        case "clock": return "Time"
        case "console": return "Log"
        case "gauge": return "Limits"
        case "play": return "Start"
        case "stop": return "Stop"
        case "pause": return "Paused"
        case "refresh": return "Refresh"
        case "plus": return "New"
        case "folder": return "Folder"
        case "download": return "Install"
        case "search": return "Look up"
        case "lock": return "Verify"
        case "tag": return "Version"
        case "info": return "Information"
        default: return name
        }
    }

    var body: some View {
        Group {
            if let png = SpriteFiles.image(name) {
                Image(decorative: png, scale: 1).interpolation(.none).resizable().frame(width: size, height: size)
            } else if let grid = Sprites.icons[name], let img = PixelRaster.image(key: "icon:" + name, width: 16, height: 16, pixel: { x, y in grid[y][x] }) {
                Image(decorative: img, scale: 1).interpolation(.none).resizable().frame(width: size, height: size)
            } else {
                Color.clear.frame(width: size, height: size)
            }
        }
        .accessibilityElement()
        .accessibilityLabel(label ?? Self.meaning(name))
        .accessibilityAddTraits(.isImage)
    }
}

/// Text in the 5x7 bitmap font (capitals, digits and common punctuation; lower case is shown as capitals). `scale` is the screen pixels per font pixel.
/// The display face: the wordmark, screen titles, a run's name as a page title, and invite-code digits. Nothing else.
struct PixelText: View {
    var text: String
    var raw: String
    var scale: CGFloat
    var color: PixelColor
    var shadow: Bool

    init(_ text: String, scale: CGFloat = 3, color: PixelColor = .light, shadow: Bool = true) {
        self.text = Self.sanitize(text); self.raw = text; self.scale = scale; self.color = color; self.shadow = shadow
    }

    /// The font has no accents or symbols: fold accents away (É -> E), drop trademark signs, show anything else unknown as '?'.
    static func sanitize(_ s: String) -> String {
        let folded = s.folding(options: [.diacriticInsensitive], locale: nil).uppercased()
        var out = ""
        for ch in folded {
            if Sprites.font[ch] != nil || ch == " " { out.append(ch) }
            else if "™®©".contains(ch) { continue }
            else if ch == "\u{2019}" || ch == "\u{2018}" { out.append("'") }
            else if ch == "\u{2013}" || ch == "\u{2014}" { out.append("-") }
            else if ch == "\u{2026}" { out.append("...") }
            else if ch == "\u{00B7}" || ch == "\u{2022}" { out.append("-") }
            else { out.append("?") }
        }
        return out
    }

    static func cells(_ text: String) -> (w: Int, h: Int) { (max(1, text.count * 6 - 1) + 1, 8) }

    /// The largest scale, between `minScale` and `maxScale`, at which `text` fits in `width` points.
    static func fitScale(_ text: String, width: CGFloat, maxScale: CGFloat, minScale: CGFloat = 2) -> CGFloat {
        let cells = CGFloat(cells(sanitize(text)).w)
        return max(minScale, min(maxScale, (width / cells).rounded(.down)))
    }

    /// `text` cut to `n` characters with "..." at the end, for names that would push a row out of the window.
    static func clip(_ text: String, _ n: Int) -> String { text.count <= n ? text : String(text.prefix(max(1, n - 3))) + "..." }

    var body: some View {
        let up = Array(text.uppercased())
        let (w, h) = Self.cells(text.uppercased())
        let key = "text:\(text.uppercased()):\(color.rawValue):\(shadow)"
        let rows: [Character: [UInt8]] = Sprites.font
        if let img = PixelRaster.image(key: key, width: w, height: h, pixel: { x, y in
            func lit(_ px: Int, _ py: Int) -> Bool {
                guard px >= 0, py >= 0, py < 7 else { return false }
                let idx = px / 6, col = px % 6
                guard col < 5, idx < up.count, let g = rows[up[idx]] else { return false }
                return g[py] & (1 << (4 - UInt8(col))) != 0
            }
            if lit(x, y) { return color.rawValue }
            if shadow && lit(x - 1, y - 1) { return Palette.darkHex }
            return nil
        }) {
            Image(decorative: img, scale: 1).interpolation(.none).resizable().frame(width: CGFloat(w) * scale, height: CGFloat(h) * scale)
                .accessibilityElement()
                .accessibilityLabel(raw)
                .accessibilityAddTraits(.isStaticText)
        }
    }
}

/// A rectangle with stepped (two-pixel staircase) corners, the frame shape of the whole UI.
struct PixelFrame: Shape {
    var step: CGFloat = 3
    func path(in r: CGRect) -> Path {
        let s = step, w = r.width, h = r.height
        var p = Path()
        let pts: [CGPoint] = [
            CGPoint(x: 2 * s, y: 0), CGPoint(x: w - 2 * s, y: 0), CGPoint(x: w - 2 * s, y: s), CGPoint(x: w - s, y: s), CGPoint(x: w - s, y: 2 * s), CGPoint(x: w, y: 2 * s),
            CGPoint(x: w, y: h - 2 * s), CGPoint(x: w - s, y: h - 2 * s), CGPoint(x: w - s, y: h - s), CGPoint(x: w - 2 * s, y: h - s), CGPoint(x: w - 2 * s, y: h),
            CGPoint(x: 2 * s, y: h), CGPoint(x: 2 * s, y: h - s), CGPoint(x: s, y: h - s), CGPoint(x: s, y: h - 2 * s), CGPoint(x: 0, y: h - 2 * s),
            CGPoint(x: 0, y: 2 * s), CGPoint(x: s, y: 2 * s), CGPoint(x: s, y: s), CGPoint(x: 2 * s, y: s),
        ]
        p.move(to: CGPoint(x: r.minX + pts[0].x, y: r.minY + pts[0].y))
        for pt in pts.dropFirst() { p.addLine(to: CGPoint(x: r.minX + pt.x, y: r.minY + pt.y)) }
        p.closeSubpath()
        return p
    }
}

extension View {
    /// The standard panel: hard black shadow, stepped corners, black outline, a lit top-left edge.
    func pixelPanel(fill: Color = Palette.panel, step: CGFloat = 3, raised: Bool = true, shadow: Bool = true, highlight: Color = Palette.maroon) -> some View {
        background {
            ZStack {
                if shadow { PixelFrame(step: step).fill(Palette.dark).offset(x: 4, y: 5) }
                PixelFrame(step: step).fill(fill)
            }
        }
        .overlay {
            ZStack {
                if raised {
                    PixelFrame(step: step).inset(by: 3).stroke(highlight, style: StrokeStyle(lineWidth: 3, lineJoin: .miter))
                } else if fill == Palette.dark {
                    PixelFrame(step: step).inset(by: 3).stroke(Palette.maroon, style: StrokeStyle(lineWidth: 3, lineJoin: .miter))
                }
                PixelFrame(step: step).stroke(Palette.dark, style: StrokeStyle(lineWidth: 6, lineJoin: .miter)).clipShape(PixelFrame(step: step))
            }
        }
    }
}

extension PixelFrame {
    func inset(by amount: CGFloat) -> some Shape { InsetFrame(step: step, amount: amount) }
}

struct InsetFrame: Shape {
    var step: CGFloat
    var amount: CGFloat
    func path(in r: CGRect) -> Path { PixelFrame(step: step).path(in: r.insetBy(dx: amount, dy: amount)) }
}

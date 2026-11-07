// swift-tools-version:5.9
import PackageDescription

// The installer shares the app's pixel kit (Pixel.swift: palette, 5x7 font, icons, panels; SpriteData.swift: the sprite pixels;
// Theme.swift: buttons, toggles, background) through symlinks into ../app, so the two apps draw with literally the same pixels.
let package = Package(
    name: "KansaiInstaller",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "KansaiInstaller",
            path: "Sources/KansaiInstaller"
        )
    ]
)

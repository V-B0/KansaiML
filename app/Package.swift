// swift-tools-version:5.9
import PackageDescription

// KansaiML.app: a front end to the `kansai` command line. The installer (../installer) shares UI/Pixel.swift, UI/SpriteData.swift and
// UI/Theme.swift through symlinks, so both apps draw with the same pixels.
let package = Package(
    name: "KansaiApp",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "KansaiApp",
            path: "Sources/KansaiApp"
        )
    ]
)

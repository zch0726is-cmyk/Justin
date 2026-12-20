// swift-tools-version:5.9
import PackageDescription

// LumaCore: platform-independent decision logic for Luma (scene, pose, spatial,
// aesthetics, style). No Apple-only frameworks, so it builds and is unit-tested
// on Linux as well as inside the iOS app target.
let package = Package(
    name: "LumaCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "LumaCore", targets: ["LumaCore"])],
    targets: [
        .target(name: "LumaCore"),
        .testTarget(name: "LumaCoreTests", dependencies: ["LumaCore"]),
    ]
)

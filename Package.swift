// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SupertonicV1CoreML",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "SupertonicV1CoreML",
            targets: ["SupertonicV1CoreML"]
        ),
    ],
    targets: [
        .target(
            name: "SupertonicV1CoreML",
            path: "Sources/SupertonicV1CoreML"
        ),
        .testTarget(
            name: "SupertonicV1CoreMLTests",
            dependencies: ["SupertonicV1CoreML"],
            path: "tests/SupertonicV1CoreMLTests"
        ),
    ]
)

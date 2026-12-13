// swift-tools-version: 6.2
// Saetta.app: the Mac app for saetta's server, models, monitor and coding agents.
// Built by app/build.sh (make app), which wraps the executable and the saetta binary into Saetta.app.
import PackageDescription

let package = Package(
    name: "Saetta",
    platforms: [.macOS(.v26)],
    dependencies: [
        // the terminal tabs in a session (docs: third-party notices in the release's LICENSE)
        .package(url: "https://github.com/migueldeicaza/SwiftTerm", exact: "1.99.6"),
    ],
    targets: [
        .executableTarget(
            name: "Saetta",
            dependencies: [.product(name: "SwiftTerm", package: "SwiftTerm")],
            path: "Sources/Saetta",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "SaettaTests",
            dependencies: ["Saetta"],
            path: "Tests/SaettaTests",
            resources: [.copy("Fixtures")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)

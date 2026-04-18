// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "coreml-occt-models",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(name: "CoremlOcctModels", targets: ["CoremlOcctModels"]),
        .library(name: "SAMSegmenter", targets: ["SAMSegmenter"]),
        .library(name: "DrawingEmbedder", targets: ["DrawingEmbedder"]),
        .library(name: "EngineeringVLM", targets: ["EngineeringVLM"]),
        .library(name: "LayoutDetector", targets: ["LayoutDetector"]),
        .executable(name: "bench-sam", targets: ["BenchSAM"]),
        .executable(name: "bench-mobileclip", targets: ["BenchMobileCLIP"]),
        .executable(name: "bench-fastvlm", targets: ["BenchFastVLM"]),
        .executable(name: "bench-layout", targets: ["BenchLayout"]),
    ],
    targets: [
        .target(
            name: "CoremlOcctModels",
            dependencies: ["SAMSegmenter", "DrawingEmbedder", "EngineeringVLM", "LayoutDetector"],
            path: "Sources/CoremlOcctModels"
        ),
        .target(name: "SAMSegmenter", path: "Sources/SAMSegmenter"),
        .target(name: "DrawingEmbedder", path: "Sources/DrawingEmbedder"),
        .target(name: "EngineeringVLM", path: "Sources/EngineeringVLM"),
        .target(name: "LayoutDetector", path: "Sources/LayoutDetector"),
        .executableTarget(name: "BenchSAM", dependencies: ["SAMSegmenter"], path: "benchmarks/BenchSAM"),
        .executableTarget(name: "BenchMobileCLIP", dependencies: ["DrawingEmbedder"], path: "benchmarks/BenchMobileCLIP"),
        .executableTarget(name: "BenchFastVLM", dependencies: ["EngineeringVLM"], path: "benchmarks/BenchFastVLM"),
        .executableTarget(name: "BenchLayout", dependencies: ["LayoutDetector"], path: "benchmarks/BenchLayout"),
        .testTarget(
            name: "CoremlOcctModelsTests",
            dependencies: ["CoremlOcctModels"],
            path: "Tests/CoremlOcctModelsTests"
        ),
    ]
)

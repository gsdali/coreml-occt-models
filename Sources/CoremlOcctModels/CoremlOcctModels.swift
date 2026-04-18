// Umbrella module — re-exports all wrappers so callers can
// `import CoremlOcctModels` and access every model.
@_exported import SAMSegmenter
@_exported import DrawingEmbedder
@_exported import EngineeringVLM
@_exported import LayoutDetector

import Foundation

public enum CoremlOcctModels {
    /// Version of this wrapper package.
    public static let version = "0.1.0"

    /// Upstream Apple HuggingFace commits mirrored here.
    /// Update these when bumping artefacts.
    public static let pinnedUpstream: [String: String] = [
        "apple/coreml-sam2-tiny":                  "6d04587b4937500c26afbdeeb9777a336efaeef6",
        "apple/coreml-mobileclip":                 "3e0a7bfb9fe83da8a3efaa3fd8f7df24214bb947",
        "apple/FastVLM-1.5B":                      "dd6608dfa0e17b050e1dde2856c3437fcba197ac",
        "apple/coreml-detr-semantic-segmentation": "7c771f8867a479d1441ac5fb0a8de31feea76bb6",
    ]

    /// Default artefacts directory, relative to CWD. Override via
    /// `COREML_OCCT_ARTEFACTS` env var.
    public static var artefactsDirectory: URL {
        if let path = ProcessInfo.processInfo.environment["COREML_OCCT_ARTEFACTS"] {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        return URL(fileURLWithPath: "artefacts", isDirectory: true)
    }
}

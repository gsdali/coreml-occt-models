import XCTest
@testable import CoremlOcctModels

final class CoremlOcctModelsTests: XCTestCase {
    func testPinnedUpstreamCoversAllFourRepos() {
        let pinned = CoremlOcctModels.pinnedUpstream
        XCTAssertEqual(pinned.count, 4)
        XCTAssertNotNil(pinned["apple/coreml-sam2-tiny"])
        XCTAssertNotNil(pinned["apple/coreml-mobileclip"])
        XCTAssertNotNil(pinned["apple/FastVLM-1.5B"])
        XCTAssertNotNil(pinned["apple/coreml-detr-semantic-segmentation"])
        for sha in pinned.values {
            XCTAssertEqual(sha.count, 40, "expected 40-char git sha, got \(sha)")
        }
    }

    func testVersion() {
        XCTAssertFalse(CoremlOcctModels.version.isEmpty)
    }

    func testArtefactsDirectoryRespectsOverride() {
        setenv("COREML_OCCT_ARTEFACTS", "/tmp/fake-artefacts", 1)
        defer { unsetenv("COREML_OCCT_ARTEFACTS") }
        XCTAssertEqual(
            CoremlOcctModels.artefactsDirectory.path,
            "/tmp/fake-artefacts"
        )
    }
}

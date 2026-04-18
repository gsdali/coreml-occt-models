import CoreML
import CoreImage
import CoreGraphics
import Foundation

#if canImport(AppKit)
import AppKit
#endif
#if canImport(UIKit)
import UIKit
#endif

/// High-level wrapper for Apple's `coreml-sam2-tiny` 3-stage pipeline.
///
/// Upstream: https://huggingface.co/apple/coreml-sam2-tiny (Apache-2.0)
///
/// Artefacts expected in `artefactsDirectory`:
///   - SAM2TinyImageEncoderFLOAT16.mlpackage
///   - SAM2TinyPromptEncoderFLOAT16.mlpackage
///   - SAM2TinyMaskDecoderFLOAT16.mlpackage
///
/// Example:
/// ```swift
/// let seg = try SAMSegmenter()
/// let mask = try seg.segment(imageURL: url,
///                            points: [.init(x: 512, y: 512, label: .foreground)])
/// ```
public final class SAMSegmenter {
    /// SAM2 always operates on 1024x1024 imagery internally.
    public static let inputSize = CGSize(width: 1024, height: 1024)

    public struct Prompt {
        public enum Label: Int32 { case background = 0, foreground = 1 }
        public var x: Float
        public var y: Float
        public var label: Label
        public init(x: Float, y: Float, label: Label) {
            self.x = x; self.y = y; self.label = label
        }
    }

    /// Result of a segmentation call.
    public struct Segmentation {
        /// Low-resolution mask (256x256 float, values around 0; threshold at 0 for binary).
        public let lowResMask: MLMultiArray
        /// Per-mask quality score (SAM emits 3 proposals; highest-scoring selected).
        public let score: Float
        /// Size the prompt points were expressed in; used when re-scaling the mask.
        public let sourceSize: CGSize
    }

    private let imageEncoder: MLModel
    private let promptEncoder: MLModel
    private let maskDecoder: MLModel
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    /// Load the three `.mlpackage` files from `directory` (defaults to `./artefacts`).
    public init(
        directory: URL? = nil,
        configuration: MLModelConfiguration = SAMSegmenter.defaultConfig()
    ) throws {
        let root = directory ?? URL(fileURLWithPath: "artefacts", isDirectory: true)
        let encURL = root.appendingPathComponent("SAM2TinyImageEncoderFLOAT16.mlpackage")
        let promptURL = root.appendingPathComponent("SAM2TinyPromptEncoderFLOAT16.mlpackage")
        let decURL = root.appendingPathComponent("SAM2TinyMaskDecoderFLOAT16.mlpackage")
        self.imageEncoder = try Self.loadModel(at: encURL, configuration: configuration)
        self.promptEncoder = try Self.loadModel(at: promptURL, configuration: configuration)
        self.maskDecoder = try Self.loadModel(at: decURL, configuration: configuration)
    }

    /// Load a CoreML model from either a raw `.mlpackage` (compiled on the fly) or a
    /// pre-compiled `.mlmodelc` bundle.
    static func loadModel(at url: URL, configuration: MLModelConfiguration) throws -> MLModel {
        if url.pathExtension == "mlmodelc" {
            return try MLModel(contentsOf: url, configuration: configuration)
        }
        let compiled = try MLModel.compileModel(at: url)
        return try MLModel(contentsOf: compiled, configuration: configuration)
    }

    public static func defaultConfig() -> MLModelConfiguration {
        let c = MLModelConfiguration()
        c.computeUnits = .all
        return c
    }

    /// Segment using a set of point prompts. Points are in the source image's pixel space.
    public func segment(imageURL: URL, points: [Prompt]) throws -> Segmentation {
        guard let cg = Self.loadCGImage(from: imageURL) else {
            throw SAMError.imageLoadFailed(imageURL)
        }
        return try segment(cgImage: cg, points: points)
    }

    public func segment(cgImage: CGImage, points: [Prompt]) throws -> Segmentation {
        let sourceSize = CGSize(width: cgImage.width, height: cgImage.height)
        let resized = try resizeToInput(cgImage: cgImage)
        let pixelBuffer = try Self.pixelBuffer(from: resized, size: Self.inputSize)

        // Stage 1: image encoder.
        let encFeatures = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pixelBuffer),
        ])
        let encOut = try imageEncoder.prediction(from: encFeatures)

        // Stage 2: prompt encoder. Scale point coords from source space -> 1024x1024.
        let scaleX = Float(Self.inputSize.width) / Float(sourceSize.width)
        let scaleY = Float(Self.inputSize.height) / Float(sourceSize.height)
        let coords = try MLMultiArray(shape: [1, NSNumber(value: points.count), 2], dataType: .float32)
        let labels = try MLMultiArray(shape: [1, NSNumber(value: points.count)], dataType: .int32)
        for (i, p) in points.enumerated() {
            coords[[0, NSNumber(value: i), 0]] = NSNumber(value: p.x * scaleX)
            coords[[0, NSNumber(value: i), 1]] = NSNumber(value: p.y * scaleY)
            labels[[0, NSNumber(value: i)]] = NSNumber(value: p.label.rawValue)
        }
        let promptFeatures = try MLDictionaryFeatureProvider(dictionary: [
            "points": MLFeatureValue(multiArray: coords),
            "labels": MLFeatureValue(multiArray: labels),
        ])
        let promptOut = try promptEncoder.prediction(from: promptFeatures)

        // Stage 3: mask decoder.
        var decDict: [String: MLFeatureValue] = [:]
        if let embedding = encOut.featureValue(for: "image_embedding") {
            decDict["image_embedding"] = embedding
        }
        if let feats0 = encOut.featureValue(for: "feats_s0") {
            decDict["feats_s0"] = feats0
        }
        if let feats1 = encOut.featureValue(for: "feats_s1") {
            decDict["feats_s1"] = feats1
        }
        if let sparse = promptOut.featureValue(for: "sparse_embeddings") {
            decDict["sparse_embedding"] = sparse
        }
        if let dense = promptOut.featureValue(for: "dense_embeddings") {
            decDict["dense_embedding"] = dense
        }
        let decFeatures = try MLDictionaryFeatureProvider(dictionary: decDict)
        let decOut = try maskDecoder.prediction(from: decFeatures)

        guard let masks = decOut.featureValue(for: "low_res_masks")?.multiArrayValue,
              let scores = decOut.featureValue(for: "scores")?.multiArrayValue
        else {
            throw SAMError.missingOutput("low_res_masks/scores")
        }
        let best = Self.bestMaskIndex(scores: scores)
        let chosen = try Self.sliceMask(from: masks, at: best)
        return Segmentation(
            lowResMask: chosen,
            score: scores[best].floatValue,
            sourceSize: sourceSize
        )
    }

    // MARK: - Helpers

    private static func bestMaskIndex(scores: MLMultiArray) -> Int {
        var bestIdx = 0
        var best = -Float.infinity
        for i in 0..<scores.count {
            let v = scores[i].floatValue
            if v > best { best = v; bestIdx = i }
        }
        return bestIdx
    }

    private static func sliceMask(from masks: MLMultiArray, at index: Int) throws -> MLMultiArray {
        // Expected shape: [1, 3, H, W] — pick mask at `index` along axis 1.
        guard masks.shape.count == 4 else {
            throw SAMError.unexpectedShape("low_res_masks", masks.shape)
        }
        let h = masks.shape[2].intValue
        let w = masks.shape[3].intValue
        let out = try MLMultiArray(shape: [NSNumber(value: h), NSNumber(value: w)], dataType: .float32)
        for y in 0..<h {
            for x in 0..<w {
                out[[NSNumber(value: y), NSNumber(value: x)]] =
                    masks[[0, NSNumber(value: index), NSNumber(value: y), NSNumber(value: x)]]
            }
        }
        return out
    }

    private func resizeToInput(cgImage: CGImage) throws -> CGImage {
        let ciImage = CIImage(cgImage: cgImage)
        let sx = Self.inputSize.width / CGFloat(cgImage.width)
        let sy = Self.inputSize.height / CGFloat(cgImage.height)
        let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        guard let out = ciContext.createCGImage(scaled, from: CGRect(origin: .zero, size: Self.inputSize)) else {
            throw SAMError.resizeFailed
        }
        return out
    }

    private static func loadCGImage(from url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }

    /// Build an ARGB8 CVPixelBuffer from a CGImage at the given size. Matches what CoreML vision
    /// models expect when the model spec was compiled with an image input.
    static func pixelBuffer(from cgImage: CGImage, size: CGSize) throws -> CVPixelBuffer {
        let w = Int(size.width), h = Int(size.height)
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, w, h,
            kCVPixelFormatType_32ARGB,
            attrs as CFDictionary, &pb
        )
        guard status == kCVReturnSuccess, let buffer = pb else {
            throw SAMError.pixelBufferCreationFailed
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: w, height: h,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
                      | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw SAMError.pixelBufferCreationFailed
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buffer
    }
}

public enum SAMError: Error {
    case imageLoadFailed(URL)
    case resizeFailed
    case pixelBufferCreationFailed
    case missingOutput(String)
    case unexpectedShape(String, [NSNumber])
}

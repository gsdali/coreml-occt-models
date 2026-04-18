import CoreML
import CoreImage
import CoreGraphics
import Foundation

/// High-level wrapper for Apple's MobileCLIP S2 image + text encoders.
///
/// Upstream: https://huggingface.co/apple/coreml-mobileclip (S2 variant)
/// License: **Apple Sample Code License** — downstream consumers must
/// review ASCL terms, which are more restrictive than MIT/Apache.
///
/// The name "DrawingEmbedder" reflects this repo's OCCT-focused use
/// case (embedding engineering drawings), but the underlying model is
/// a general-purpose CLIP variant.
///
/// Artefacts expected in `artefactsDirectory`:
///   - mobileclip_s2_image.mlpackage
///   - mobileclip_s2_text.mlpackage  (only loaded when `encodeText` is called)
public final class DrawingEmbedder {
    /// MobileCLIP S2 was exported at 256x256 input resolution.
    public static let imageInputSize = CGSize(width: 256, height: 256)

    private let imageEncoder: MLModel
    private let textEncoderURL: URL
    private var _textEncoder: MLModel?
    private let configuration: MLModelConfiguration
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    public init(
        directory: URL? = nil,
        configuration: MLModelConfiguration = DrawingEmbedder.defaultConfig()
    ) throws {
        let root = directory ?? URL(fileURLWithPath: "artefacts", isDirectory: true)
        let imgURL = root.appendingPathComponent("mobileclip_s2_image.mlpackage")
        self.imageEncoder = try Self.loadModel(at: imgURL, configuration: configuration)
        self.textEncoderURL = root.appendingPathComponent("mobileclip_s2_text.mlpackage")
        self.configuration = configuration
    }

    public static func defaultConfig() -> MLModelConfiguration {
        let c = MLModelConfiguration()
        c.computeUnits = .all
        return c
    }

    /// Embed an image file into a unit-normalised CLIP embedding vector.
    public func embed(imageURL: URL) throws -> [Float] {
        guard let src = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw EmbedError.imageLoadFailed(imageURL)
        }
        return try embed(cgImage: cg)
    }

    public func embed(cgImage: CGImage) throws -> [Float] {
        let ciImage = CIImage(cgImage: cgImage)
        let sx = Self.imageInputSize.width / CGFloat(cgImage.width)
        let sy = Self.imageInputSize.height / CGFloat(cgImage.height)
        let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        guard let resized = ciContext.createCGImage(scaled, from: CGRect(origin: .zero, size: Self.imageInputSize)) else {
            throw EmbedError.resizeFailed
        }
        let pb = try SAMSegmenterPixelBuffer.make(from: resized, size: Self.imageInputSize)
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pb),
        ])
        let out = try imageEncoder.prediction(from: features)
        return Self.extractVector(from: out)
    }

    /// Embed tokenised text. Caller is responsible for producing the 77-token CLIP BPE
    /// token array; this wrapper only runs the CoreML forward pass so we don't pull in
    /// a tokenizer dependency here. Use the Python bridge for end-to-end text embedding.
    public func embedTokens(_ tokens: [Int32]) throws -> [Float] {
        let enc = try loadTextEncoder()
        let arr = try MLMultiArray(shape: [1, NSNumber(value: tokens.count)], dataType: .int32)
        for (i, t) in tokens.enumerated() {
            arr[[0, NSNumber(value: i)]] = NSNumber(value: t)
        }
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "text": MLFeatureValue(multiArray: arr),
        ])
        let out = try enc.prediction(from: features)
        return Self.extractVector(from: out)
    }

    private func loadTextEncoder() throws -> MLModel {
        if let e = _textEncoder { return e }
        let e = try Self.loadModel(at: textEncoderURL, configuration: configuration)
        _textEncoder = e
        return e
    }

    static func loadModel(at url: URL, configuration: MLModelConfiguration) throws -> MLModel {
        if url.pathExtension == "mlmodelc" {
            return try MLModel(contentsOf: url, configuration: configuration)
        }
        let compiled = try MLModel.compileModel(at: url)
        return try MLModel(contentsOf: compiled, configuration: configuration)
    }

    private static func extractVector(from output: MLFeatureProvider) -> [Float] {
        for name in output.featureNames {
            if let arr = output.featureValue(for: name)?.multiArrayValue {
                var v = [Float](repeating: 0, count: arr.count)
                for i in 0..<arr.count { v[i] = arr[i].floatValue }
                // Unit-normalise — CLIP similarity is cosine.
                var norm: Float = 0
                for x in v { norm += x * x }
                norm = sqrt(norm)
                if norm > 0 { for i in 0..<v.count { v[i] /= norm } }
                return v
            }
        }
        return []
    }
}

/// Shared ARGB8 pixel-buffer builder, re-used by several wrappers.
enum SAMSegmenterPixelBuffer {
    static func make(from cgImage: CGImage, size: CGSize) throws -> CVPixelBuffer {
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
            throw EmbedError.pixelBufferCreationFailed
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
            throw EmbedError.pixelBufferCreationFailed
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buffer
    }
}

public enum EmbedError: Error {
    case imageLoadFailed(URL)
    case resizeFailed
    case pixelBufferCreationFailed
    case missingOutput(String)
}

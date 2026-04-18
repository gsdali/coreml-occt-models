import CoreML
import CoreImage
import CoreGraphics
import Foundation

/// High-level wrapper for Apple's FastVLM 1.5B hybrid vision-language model.
///
/// Upstream (vision encoder source + export harness):
///   - https://huggingface.co/apple/FastVLM-1.5B (safetensors)
///   - https://github.com/apple/ml-fastvlm/tree/main/model_export
/// Upstream (MLX-quantised decoder):
///   - https://huggingface.co/apple/FastVLM-1.5B-int8
///
/// License: **Apple Sample Code License** — more restrictive than
/// MIT/Apache. Downstream consumers must review ASCL terms.
///
/// ### Hybrid architecture
///
/// FastVLM is a *hybrid* model: the vision encoder (`fastvithd`) runs
/// as CoreML on the Apple Neural Engine, while the language model
/// decoder runs via MLX on the GPU. This Swift wrapper only handles
/// the **vision encoder** half. For end-to-end text generation, use
/// the Python bridge (`Python/fastvlm_bridge.py`) which shells out to
/// the MLX decoder from `apple/ml-fastvlm`.
///
/// Artefacts expected in `artefactsDirectory`:
///   - `fastvithd.mlpackage` (produced by
///     `apple/ml-fastvlm/model_export/export_vision_encoder.py`;
///     *not* mirrored in this repo — see README for export steps)
public final class EngineeringVLM {
    /// FastVLM's `fastvithd` encoder expects 1024x1024 RGB input.
    public static let imageInputSize = CGSize(width: 1024, height: 1024)

    /// Prompt tuned for engineering-drawing captioning. Callers can
    /// override when building a full pipeline with the MLX decoder.
    public static let defaultPrompt =
        "Describe the engineering drawing: list views (top/front/side), "
        + "visible dimensions, title block entries, and any standard "
        + "annotations (GD&T symbols, tolerances, surface finish)."

    private let visionEncoder: MLModel
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    public init(
        directory: URL? = nil,
        configuration: MLModelConfiguration = EngineeringVLM.defaultConfig()
    ) throws {
        let root = directory ?? URL(fileURLWithPath: "artefacts", isDirectory: true)
        let encURL = root.appendingPathComponent("fastvithd.mlpackage")
        self.visionEncoder = try Self.loadModel(at: encURL, configuration: configuration)
    }

    static func loadModel(at url: URL, configuration: MLModelConfiguration) throws -> MLModel {
        if url.pathExtension == "mlmodelc" {
            return try MLModel(contentsOf: url, configuration: configuration)
        }
        let compiled = try MLModel.compileModel(at: url)
        return try MLModel(contentsOf: compiled, configuration: configuration)
    }

    public static func defaultConfig() -> MLModelConfiguration {
        let c = MLModelConfiguration()
        // Vision encoder is the ANE-friendly half; keep .all to let the
        // compiler dispatch where it fits.
        c.computeUnits = .all
        return c
    }

    /// Run the vision encoder on an image and return the flat feature vector.
    /// The decoder step must be driven by MLX — see Python/fastvlm_bridge.py.
    public func encode(imageURL: URL) throws -> VisionFeatures {
        guard let src = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw VLMError.imageLoadFailed(imageURL)
        }
        return try encode(cgImage: cg)
    }

    public func encode(cgImage: CGImage) throws -> VisionFeatures {
        let ciImage = CIImage(cgImage: cgImage)
        let sx = Self.imageInputSize.width / CGFloat(cgImage.width)
        let sy = Self.imageInputSize.height / CGFloat(cgImage.height)
        let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        guard let resized = ciContext.createCGImage(scaled, from: CGRect(origin: .zero, size: Self.imageInputSize)) else {
            throw VLMError.resizeFailed
        }
        let pb = try SAMSegmenterPixelBufferShared.make(from: resized, size: Self.imageInputSize)
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "images": MLFeatureValue(pixelBuffer: pb),
        ])
        let out = try visionEncoder.prediction(from: features)
        for name in out.featureNames {
            if let arr = out.featureValue(for: name)?.multiArrayValue {
                return VisionFeatures(name: name, tokens: arr)
            }
        }
        throw VLMError.missingOutput("vision_features")
    }

    public struct VisionFeatures {
        public let name: String
        public let tokens: MLMultiArray
    }
}

/// Separate namespace here (instead of importing DrawingEmbedder) so each
/// wrapper target remains independent and compiles on its own.
enum SAMSegmenterPixelBufferShared {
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
            throw VLMError.pixelBufferCreationFailed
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
            throw VLMError.pixelBufferCreationFailed
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buffer
    }
}

public enum VLMError: Error {
    case imageLoadFailed(URL)
    case resizeFailed
    case pixelBufferCreationFailed
    case missingOutput(String)
}

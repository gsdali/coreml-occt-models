import CoreML
import CoreImage
import CoreGraphics
import Foundation

/// High-level wrapper for Apple's DETR ResNet-50 semantic segmentation model.
///
/// Upstream: https://huggingface.co/apple/coreml-detr-semantic-segmentation (Apache-2.0)
///
/// Note: the upstream model is a *semantic segmentation* model (COCO-trained),
/// not a drawing-layout detector. The "LayoutDetector" naming reflects this
/// repo's downstream use case (engineering-drawing layout hints) rather than
/// the model's training task. For drawing-specific layout detection, see
/// `gsdali/coreml-detr-doclayout` (s3).
///
/// Artefacts expected in `artefactsDirectory`:
///   - DETRResnet50SemanticSegmentationF16.mlpackage
public final class LayoutDetector {
    /// The upstream model resizes the shorter edge to 448 and centre-crops.
    public static let inputSize = CGSize(width: 448, height: 448)

    public struct Detection {
        /// Raw per-pixel class-index map (Int32) at the model's output resolution.
        public let classMap: MLMultiArray
        /// Size of the source image, used to map detections back to pixel coords.
        public let sourceSize: CGSize
    }

    private let model: MLModel
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    public init(
        directory: URL? = nil,
        configuration: MLModelConfiguration = LayoutDetector.defaultConfig()
    ) throws {
        let root = directory ?? URL(fileURLWithPath: "artefacts", isDirectory: true)
        let url = root.appendingPathComponent("DETRResnet50SemanticSegmentationF16.mlpackage")
        self.model = try Self.loadModel(at: url, configuration: configuration)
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
        c.computeUnits = .all
        return c
    }

    public func detect(imageURL: URL) throws -> Detection {
        guard let src = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw LayoutError.imageLoadFailed(imageURL)
        }
        return try detect(cgImage: cg)
    }

    public func detect(cgImage: CGImage) throws -> Detection {
        let sourceSize = CGSize(width: cgImage.width, height: cgImage.height)
        let resized = try resizeAndCrop(cgImage)
        let pb = try LayoutPixelBuffer.make(from: resized, size: Self.inputSize)
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pb),
        ])
        let out = try model.prediction(from: features)

        // The upstream model exposes the per-pixel class map under a
        // single output (named "semanticPredictions" in Apple's sample
        // or similar). Pick the first MLMultiArray we find.
        for name in out.featureNames {
            if let arr = out.featureValue(for: name)?.multiArrayValue {
                return Detection(classMap: arr, sourceSize: sourceSize)
            }
        }
        throw LayoutError.missingOutput("semanticPredictions")
    }

    private func resizeAndCrop(_ cgImage: CGImage) throws -> CGImage {
        let shorter = min(cgImage.width, cgImage.height)
        let scale = Self.inputSize.width / CGFloat(shorter)
        let ciImage = CIImage(cgImage: cgImage)
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let ext = ciImage.extent
        let cropX = (ext.width - Self.inputSize.width) / 2
        let cropY = (ext.height - Self.inputSize.height) / 2
        let cropRect = CGRect(x: ext.origin.x + cropX,
                              y: ext.origin.y + cropY,
                              width: Self.inputSize.width,
                              height: Self.inputSize.height)
        guard let out = ciContext.createCGImage(ciImage, from: cropRect) else {
            throw LayoutError.resizeFailed
        }
        return out
    }
}

enum LayoutPixelBuffer {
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
            throw LayoutError.pixelBufferCreationFailed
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
            throw LayoutError.pixelBufferCreationFailed
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buffer
    }
}

public enum LayoutError: Error {
    case imageLoadFailed(URL)
    case resizeFailed
    case pixelBufferCreationFailed
    case missingOutput(String)
}

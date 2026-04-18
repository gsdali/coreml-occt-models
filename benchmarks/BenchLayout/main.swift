import Foundation
import LayoutDetector

let args = CommandLine.arguments
guard args.count >= 2 else {
    FileHandle.standardError.write("usage: bench-layout <image_path> [iterations]\n".data(using: .utf8)!)
    exit(2)
}
let imagePath = args[1]
let iterations = args.count >= 3 ? (Int(args[2]) ?? 20) : 20

let url = URL(fileURLWithPath: imagePath)
let det = try LayoutDetector()

_ = try det.detect(imageURL: url)

var samples: [Double] = []
samples.reserveCapacity(iterations)
for _ in 0..<iterations {
    let t0 = Date()
    _ = try det.detect(imageURL: url)
    samples.append(Date().timeIntervalSince(t0) * 1000)
}
samples.sort()
let p50 = samples[samples.count / 2]
let p95 = samples[Int(Double(samples.count) * 0.95)]
let mean = samples.reduce(0, +) / Double(samples.count)
print(String(format: "detr_resnet50_seg: n=%d mean=%.1fms p50=%.1fms p95=%.1fms",
             iterations, mean, p50, p95))

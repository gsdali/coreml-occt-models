import Foundation
import SAMSegmenter

// Usage: bench-sam <image_path> [iterations]
// Reports warm p50/p95 latency for a single-point segmentation call.

let args = CommandLine.arguments
guard args.count >= 2 else {
    FileHandle.standardError.write("usage: bench-sam <image_path> [iterations]\n".data(using: .utf8)!)
    exit(2)
}
let imagePath = args[1]
let iterations = args.count >= 3 ? (Int(args[2]) ?? 20) : 20

let url = URL(fileURLWithPath: imagePath)
let seg = try SAMSegmenter()

// Warm-up (first run includes ANE JIT).
_ = try seg.segment(imageURL: url, points: [
    .init(x: 512, y: 512, label: .foreground)
])

var samples: [Double] = []
samples.reserveCapacity(iterations)
for _ in 0..<iterations {
    let t0 = Date()
    _ = try seg.segment(imageURL: url, points: [
        .init(x: 512, y: 512, label: .foreground)
    ])
    samples.append(Date().timeIntervalSince(t0) * 1000)
}
samples.sort()
let p50 = samples[samples.count / 2]
let p95 = samples[Int(Double(samples.count) * 0.95)]
let mean = samples.reduce(0, +) / Double(samples.count)
print(String(format: "sam2_tiny: n=%d mean=%.1fms p50=%.1fms p95=%.1fms",
             iterations, mean, p50, p95))

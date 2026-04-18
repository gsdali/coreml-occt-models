import Foundation
import EngineeringVLM

// Benchmarks the **vision encoder only** — the full end-to-end (including
// the MLX decoder) is measured from Python/fastvlm_bridge.py, which has
// access to MLX.

let args = CommandLine.arguments
guard args.count >= 2 else {
    FileHandle.standardError.write("usage: bench-fastvlm <image_path> [iterations]\n".data(using: .utf8)!)
    exit(2)
}
let imagePath = args[1]
let iterations = args.count >= 3 ? (Int(args[2]) ?? 10) : 10

let url = URL(fileURLWithPath: imagePath)
let vlm = try EngineeringVLM()

_ = try vlm.encode(imageURL: url) // warm-up

var samples: [Double] = []
samples.reserveCapacity(iterations)
for _ in 0..<iterations {
    let t0 = Date()
    _ = try vlm.encode(imageURL: url)
    samples.append(Date().timeIntervalSince(t0) * 1000)
}
samples.sort()
let p50 = samples[samples.count / 2]
let p95 = samples[Int(Double(samples.count) * 0.95)]
let mean = samples.reduce(0, +) / Double(samples.count)
print(String(format: "fastvlm_vision_encoder: n=%d mean=%.1fms p50=%.1fms p95=%.1fms",
             iterations, mean, p50, p95))

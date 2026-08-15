import Foundation
import MLX

func repoWeightsRoot(relative: String = "weights/mlx") -> URL? {
    var url = URL(fileURLWithPath: #filePath)
    for _ in 0..<8 {
        url.deleteLastPathComponent()
        let candidate = url.appending(path: relative)
        if FileManager.default.fileExists(
            atPath: candidate.appending(path: "vocoder/config.json").path)
        {
            return candidate
        }
    }
    return nil
}

func fixtureDirectory() throws -> URL {
    if let url = Bundle.module.resourceURL?.appending(path: "Fixtures"),
        FileManager.default.fileExists(atPath: url.appending(path: "tiny_ref.safetensors").path)
    {
        return url
    }
    let source = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appending(path: "Fixtures")
    if FileManager.default.fileExists(atPath: source.appending(path: "tiny_ref.safetensors").path) {
        return source
    }
    throw CocoaError(.fileNoSuchFile)
}

func cosine(_ a: MLXArray, _ b: MLXArray) -> Float {
    let x = a.asType(.float32).reshaped([-1])
    let y = b.asType(.float32).reshaped([-1])
    let numerator = (x * y).sum()
    let denominator = sqrt((x * x).sum()) * sqrt((y * y).sum()) + 1e-8
    return (numerator / denominator).item(Float.self)
}

import Foundation
import MLX
import MLXNN

public enum WeightLoaderError: Error, LocalizedError {
    case missingWeights(URL)
    case emptyWeights(URL)

    public var errorDescription: String? {
        switch self {
        case .missingWeights(let url):
            "Converted weights missing in \(url.path)"
        case .emptyWeights(let url):
            "No tensors in \(url.path)"
        }
    }
}

public enum WeightLoader {
    public static func loadSafetensors(in directory: URL) throws -> [String: MLXArray] {
        let files = try FileManager.default.contentsOfDirectory(
            at: directory.resolvingSymlinksInPath(),
            includingPropertiesForKeys: nil
        )
        .filter { $0.pathExtension == "safetensors" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if files.isEmpty {
            throw WeightLoaderError.missingWeights(directory)
        }
        var merged: [String: MLXArray] = [:]
        for file in files {
            let part = try loadArrays(url: file)
            for (key, value) in part {
                merged[key] = value
            }
        }
        if merged.isEmpty {
            throw WeightLoaderError.emptyWeights(directory)
        }
        return merged
    }

    public static func load(module: Module, from directory: URL) throws {
        try load(module: module, weights: loadSafetensors(in: directory))
    }

    public static func load(module: Module, file: URL) throws {
        try load(module: module, weights: try loadArrays(url: file))
    }

    public static func load(module: Module, weights: [String: MLXArray]) throws {
        try module.update(
            parameters: ModuleParameters.unflattened(weights),
            verify: .all
        )
        eval(module)
    }

    public static func applyLinearQuantize(_ module: Module, bits: Int, groupSize: Int = 64) {
        quantize(model: module, groupSize: groupSize, bits: bits) { _, layer in
            guard let linear = layer as? Linear else { return false }
            return linear.weight.dim(-1) % groupSize == 0
        }
    }

    public static func load(
        module: Module,
        from directory: URL,
        quantization: QuantizationMeta?,
        quantized: Bool
    ) throws {
        if quantized, let quantization {
            applyLinearQuantize(module, bits: quantization.bits, groupSize: quantization.groupSize)
        }
        try load(module: module, from: directory)
    }
}

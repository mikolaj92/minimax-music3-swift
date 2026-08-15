import Foundation
import MLX

/// Growing KV cache. Concat only — no in-place slice writes.
/// Swift `MLXArray` subscript-set on an optional property does not reliably
/// persist (COW), which made decode-with-cache diverge from Python (~0.99 cosine)
/// while prefill still matched.
public final class KVCache {
    public private(set) var offset = 0
    public private(set) var keys: MLXArray?
    public private(set) var values: MLXArray?

    public init() {}

    public func updateAndFetch(keys newKeys: MLXArray, values newValues: MLXArray) -> (
        MLXArray, MLXArray
    ) {
        let nextKeys: MLXArray
        let nextValues: MLXArray
        if let keys, let values {
            nextKeys = concatenated([keys, newKeys], axis: 2)
            nextValues = concatenated([values, newValues], axis: 2)
        } else {
            nextKeys = newKeys
            nextValues = newValues
        }
        self.keys = nextKeys
        self.values = nextValues
        offset = nextKeys.dim(2)
        eval(nextKeys, nextValues)
        return (nextKeys, nextValues)
    }
}

func makePromptCache(layerCount: Int) -> [KVCache] {
    (0..<layerCount).map { _ in KVCache() }
}

func lastToken(_ hidden: MLXArray) -> MLXArray {
    hidden[0..., hidden.dim(1) - 1]
}

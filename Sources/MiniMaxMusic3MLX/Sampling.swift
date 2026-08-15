import Foundation
import MLX
import MLXRandom

/// Official Music 3 top-k. `MLX.top` is unsorted, so the k-th threshold is the
/// min of those k values — same fix as `sampling.py`.
public func sampleTopK(_ logits: MLXArray, key: MLXArray, topK: Int = arSamplingTopK) -> (
    MLXArray, MLXArray
) {
    let values = which(isNaN(logits), MLXArray(-1e9 as Float), logits).asType(.float32)
    let k = min(topK, values.dim(-1))
    let threshold = top(values, k: k, axis: -1).min(axis: -1, keepDims: true)
    let masked = which(values .< threshold, MLXArray(-1e9 as Float), values)
    let nextKey = split(key: key).1
    let tokens = MLXRandom.categorical(masked, axis: -1, key: key)
    return (tokens, nextKey)
}

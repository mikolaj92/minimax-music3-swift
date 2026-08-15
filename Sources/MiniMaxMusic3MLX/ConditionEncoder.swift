import Foundation
import MLX
import MLXNN

public func latentLength(frames: Int, config: Music3Config) -> Int {
    max(
        1,
        Int(
            Double(frames)
                * Double(config.outputSamplingRate)
                / Double(config.inputSamplingRate)
                * Double(config.inputHopLength)
                / Double(config.outputHopLength)
        )
    )
}

public func nearestInterpolate1D(_ xNCL: MLXArray, size: Int) -> MLXArray {
    let length = xNCL.dim(-1)
    if size == length {
        return xNCL
    }
    let idx = clip(
        (MLXArray(0 ..< size).asType(.float32) * (Float(length) / Float(size))).asType(.int32),
        min: 0,
        max: length - 1
    )
    return take(xNCL, idx, axis: 2)
}

public func fuseFrameHiddens(globalHidden: MLXArray, depthHiddens: MLXArray) -> MLXArray {
    concatenated([globalHidden, depthHiddens], axis: -1)
}

public final class ConditionEncoder: Module {
    public let config: Music3Config
    @ParameterInfo(key: "layer_weight_logits") var layerWeightLogits: MLXArray
    @ParameterInfo(key: "layer_scale") var layerScale: MLXArray
    let proj: Conv1d

    public init(_ config: Music3Config) {
        self.config = config
        self._layerWeightLogits.wrappedValue = MLXArray.zeros([config.numConditionLayers])
        self._layerScale.wrappedValue = MLXArray.ones([1])
        self.proj = Conv1d(
            inputChannels: config.hiddenSize,
            outputChannels: config.conditionOutDim,
            kernelSize: 3,
            padding: 1
        )
    }

    /// `hiddenStates` `[B, frames, num_layers * hidden]` → `[B, latent_len, out_dim]`.
    public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let batch = hiddenStates.dim(0)
        let numFrames = hiddenStates.dim(1)
        let layers = config.numConditionLayers
        var hidden = hiddenStates.reshaped([batch, numFrames, layers, config.hiddenSize])
        hidden = hidden.transposed(0, 2, 3, 1)
        let weights = softmax(layerWeightLogits.asType(.float32), axis: 0).asType(hidden.dtype)
        hidden = (hidden * weights.reshaped([1, layers, 1, 1])).sum(axis: 1)
        hidden = layerScale.asType(hidden.dtype) * hidden
        hidden = nlcToNCL(proj(nclToNLC(hidden)))
        hidden = nearestInterpolate1D(hidden, size: latentLength(frames: numFrames, config: config))
        return hidden.transposed(0, 2, 1)
    }
}

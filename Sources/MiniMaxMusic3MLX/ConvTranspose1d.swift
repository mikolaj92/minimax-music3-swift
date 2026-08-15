import Foundation
import MLX
import MLXNN
import MLXRandom

/// MLX Swift has ``convTransposed1d`` but no `nn.ConvTranspose1d`.
/// Weight layout is `[out, K, in]`, matching converted Python MLX weights.
open class ConvTranspose1d: Module, UnaryLayer {
    public let weight: MLXArray
    public let bias: MLXArray?
    public let stride: Int
    public let padding: Int
    public let dilation: Int
    public let outputPadding: Int
    public let groups: Int

    public init(
        inputChannels: Int,
        outputChannels: Int,
        kernelSize: Int,
        stride: Int = 1,
        padding: Int = 0,
        dilation: Int = 1,
        outputPadding: Int = 0,
        groups: Int = 1,
        bias: Bool = true
    ) {
        precondition(inputChannels % groups == 0, "Input channels must be divisible by groups")
        let scale = sqrt(1 / Float(inputChannels * kernelSize))
        self.weight = MLXRandom.uniform(
            low: -scale,
            high: scale,
            [outputChannels, kernelSize, inputChannels / groups]
        )
        self.bias = bias ? MLXArray.zeros([outputChannels]) : nil
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.outputPadding = outputPadding
        self.groups = groups
    }

    open func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = convTransposed1d(
            x,
            weight,
            stride: stride,
            padding: padding,
            dilation: dilation,
            outputPadding: outputPadding,
            groups: groups
        )
        if let bias {
            y = y + bias
        }
        return y
    }
}

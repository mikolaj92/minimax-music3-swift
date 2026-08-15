import Foundation
import MLX
import MLXNN

/// Official MiniMaxMusic3Snake1d stores `alpha` as `[1, C, 1]` in NCL.
final class Snake1d: Module {
    let alpha: MLXArray

    init(channels: Int) {
        self.alpha = MLXArray.ones([1, channels, 1])
    }

    func callAsFunction(_ xNCL: MLXArray) -> MLXArray {
        let alpha = self.alpha.asType(xNCL.dtype)
        let sine = sin(alpha * xNCL)
        return xNCL + (1.0 / (alpha + 1e-9)) * (sine * sine)
    }
}

final class ResidualUnit: Module {
    let snake1: Snake1d
    let conv1: Conv1d
    let snake2: Snake1d
    let conv2: Conv1d

    init(dim: Int, dilation: Int) {
        let pad = (7 - 1) * dilation / 2
        self.snake1 = Snake1d(channels: dim)
        self.conv1 = Conv1d(
            inputChannels: dim,
            outputChannels: dim,
            kernelSize: 7,
            padding: pad,
            dilation: dilation
        )
        self.snake2 = Snake1d(channels: dim)
        self.conv2 = Conv1d(inputChannels: dim, outputChannels: dim, kernelSize: 1)
    }

    func callAsFunction(_ xNCL: MLXArray) -> MLXArray {
        var y = nclToNLC(snake1(xNCL))
        y = conv1(y)
        y = nclToNLC(snake2(nlcToNCL(y)))
        y = conv2(y)
        return xNCL + nlcToNCL(y)
    }
}

final class VocoderBlock: Module {
    let snake1: Snake1d
    @ModuleInfo(key: "conv_t1") var convT1: ConvTranspose1d
    @ModuleInfo(key: "res_unit1") var resUnit1: ResidualUnit
    @ModuleInfo(key: "res_unit2") var resUnit2: ResidualUnit
    @ModuleInfo(key: "res_unit3") var resUnit3: ResidualUnit

    init(inputDim: Int, outputDim: Int, stride: Int) {
        self.snake1 = Snake1d(channels: inputDim)
        let padding = Int(ceil(Double(stride) / 2.0))
        self._convT1.wrappedValue = ConvTranspose1d(
            inputChannels: inputDim,
            outputChannels: outputDim,
            kernelSize: 2 * stride,
            stride: stride,
            padding: padding
        )
        self._resUnit1.wrappedValue = ResidualUnit(dim: outputDim, dilation: 1)
        self._resUnit2.wrappedValue = ResidualUnit(dim: outputDim, dilation: 3)
        self._resUnit3.wrappedValue = ResidualUnit(dim: outputDim, dilation: 9)
    }

    func callAsFunction(_ xNCL: MLXArray) -> MLXArray {
        var y = convT1(nclToNLC(snake1(xNCL)))
        y = nlcToNCL(y)
        y = resUnit1(y)
        y = resUnit2(y)
        return resUnit3(y)
    }
}

public final class Vocoder: Module {
    public let config: Music3Config
    @ModuleInfo(key: "dec_in_proj") var decInProj: Conv1d
    @ModuleInfo(key: "conv_in") var convIn: Conv1d
    let blocks: [VocoderBlock]
    @ModuleInfo(key: "snake_out") var snakeOut: Snake1d
    @ModuleInfo(key: "conv_out") var convOut: Conv1d

    public init(_ config: Music3Config) {
        self.config = config
        let latentHalf = config.ditInChannels / 2
        self._decInProj.wrappedValue = Conv1d(
            inputChannels: latentHalf,
            outputChannels: config.vocoderInputDim,
            kernelSize: 1
        )
        self._convIn.wrappedValue = Conv1d(
            inputChannels: config.vocoderInputDim,
            outputChannels: config.vocoderHiddenDim,
            kernelSize: 7,
            padding: 3
        )
        var built: [VocoderBlock] = []
        var outputDim = config.vocoderHiddenDim
        for (index, stride) in config.vocoderUpsamplingRatios.enumerated() {
            let inputDim = config.vocoderHiddenDim / (1 << index)
            outputDim = config.vocoderHiddenDim / (1 << (index + 1))
            built.append(VocoderBlock(inputDim: inputDim, outputDim: outputDim, stride: stride))
        }
        self.blocks = built
        self._snakeOut.wrappedValue = Snake1d(channels: outputDim)
        self._convOut.wrappedValue = Conv1d(
            inputChannels: outputDim,
            outputChannels: 1,
            kernelSize: 7,
            padding: 3
        )
    }

    /// `latents` `[B, C, T]` → stereo `[B, 2, samples]` in `[-1, 1]`.
    public func callAsFunction(_ latents: MLXArray) -> MLXArray {
        let batch = latents.dim(0)
        let length = latents.dim(2)
        let half = config.ditInChannels / 2
        var hidden = latents.reshaped([batch * 2, half, length])
        hidden = nlcToNCL(decInProj(nclToNLC(hidden)))
        hidden = nlcToNCL(convIn(nclToNLC(hidden)))
        for block in blocks {
            hidden = block(hidden)
        }
        let wave = tanh(convOut(nclToNLC(snakeOut(hidden))))
        return nlcToNCL(wave).reshaped([batch, 2, -1])
    }
}

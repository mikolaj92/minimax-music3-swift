import Foundation
import MLX
import MLXNN
import MLXRandom

func applyPartialRotary(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let rotaryDim = cos.dim(-1)
    let cos = cos.expandedDimensions(axis: 1).asType(x.dtype)
    let sin = sin.expandedDimensions(axis: 1).asType(x.dtype)
    let rotated = x[.ellipsis, ..<rotaryDim]
    let half = rotaryDim / 2
    let first = rotated[.ellipsis, ..<half]
    let second = rotated[.ellipsis, half...]
    let rotateHalf = concatenated([-second, first], axis: -1)
    let mixed = rotated * cos + rotateHalf * sin
    return concatenated([mixed, x[.ellipsis, rotaryDim...]], axis: -1)
}

final class FourierEmbedding: Module {
    let weight: MLXArray

    init(embeddingDim: Int) {
        self.weight = MLXRandom.normal([embeddingDim / 2, 1])
    }

    func callAsFunction(_ timestep: MLXArray) -> MLXArray {
        let angles = (Float(2) * Float.pi) * timestep.reshaped([-1, 1]).matmul(weight.transposed())
        return concatenated([cos(angles), sin(angles)], axis: -1)
    }
}

final class TimestepEmbedding: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(inDim: Int, outDim: Int) {
        self._linear1.wrappedValue = Linear(inDim, outDim)
        self._linear2.wrappedValue = Linear(outDim, outDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(silu(linear1(x)))
    }
}

final class DiTAttention: Module {
    let heads: Int
    let headDim: Int
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]

    init(dim: Int, heads: Int, headDim: Int) {
        self.heads = heads
        self.headDim = headDim
        let inner = heads * headDim
        self._toQ.wrappedValue = Linear(dim, inner, bias: false)
        self._toK.wrappedValue = Linear(dim, inner, bias: false)
        self._toV.wrappedValue = Linear(dim, inner, bias: false)
        // ponytail: official Diffusers stores ModuleList(Linear, Dropout); Dropout p=0 is a no-op
        self._toOut.wrappedValue = [Linear(inner, dim, bias: false)]
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)
        var q = toQ(x).reshaped([b, s, heads, headDim])
        var k = toK(x).reshaped([b, s, heads, headDim])
        var v = toV(x).reshaped([b, s, heads, headDim])
        q = applyPartialRotary(q, cos: cos, sin: sin)
        k = applyPartialRotary(k, cos: cos, sin: sin)
        q = q.transposed(0, 2, 1, 3)
        k = k.transposed(0, 2, 1, 3)
        v = v.transposed(0, 2, 1, 3)
        let scale = 1 / sqrt(Float(headDim))
        var y = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: nil)
        y = y.transposed(0, 2, 1, 3).reshaped([b, s, -1])
        return toOut[0](y)
    }
}

final class DiTBlock: Module {
    let norm1: LayerNorm
    let attn: DiTAttention
    let norm2: LayerNorm
    @ModuleInfo(key: "ff_in") var ffIn: Linear
    @ModuleInfo(key: "ff_out") var ffOut: Linear

    init(dim: Int, heads: Int, headDim: Int, ffInner: Int) {
        self.norm1 = LayerNorm(dimensions: dim)
        self.attn = DiTAttention(dim: dim, heads: heads, headDim: headDim)
        self.norm2 = LayerNorm(dimensions: dim)
        self._ffIn.wrappedValue = Linear(dim, ffInner * 2)
        self._ffOut.wrappedValue = Linear(ffInner, dim)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let attended = x + attn(norm1(x), cos: cos, sin: sin)
        let parts = split(ffIn(norm2(attended)), parts: 2, axis: -1)
        return attended + ffOut(parts[0] * silu(parts[1]))
    }
}

public final class FlowMatchingTransformer: Module {
    public let config: Music3Config
    @ModuleInfo(key: "time_proj") var timeProj: FourierEmbedding
    @ModuleInfo(key: "time_embed") var timeEmbed: TimestepEmbedding
    @ModuleInfo(key: "preprocess_conv") var preprocessConv: Conv1d
    @ModuleInfo(key: "proj_in") var projIn: Linear
    let rotaryDim: Int
    @ModuleInfo(key: "transformer_blocks") var transformerBlocks: [DiTBlock]
    @ModuleInfo(key: "proj_out") var projOut: Linear
    @ModuleInfo(key: "postprocess_conv") var postprocessConv: Conv1d

    public init(_ config: Music3Config) {
        self.config = config
        let inner = config.ditNumHeads * config.ditHeadDim
        let concat = 2 * config.ditInChannels + config.conditionOutDim
        self._timeProj.wrappedValue = FourierEmbedding(embeddingDim: config.ditFourierDim)
        self._timeEmbed.wrappedValue = TimestepEmbedding(inDim: config.ditFourierDim, outDim: inner)
        self._preprocessConv.wrappedValue = Conv1d(
            inputChannels: concat,
            outputChannels: concat,
            kernelSize: 1,
            bias: false
        )
        self._projIn.wrappedValue = Linear(concat, inner, bias: false)
        self.rotaryDim = config.ditRotaryDim
        self._transformerBlocks.wrappedValue = (0..<config.ditNumLayers).map { _ in
            DiTBlock(
                dim: inner,
                heads: config.ditNumHeads,
                headDim: config.ditHeadDim,
                ffInner: config.ditFFInnerDim
            )
        }
        self._projOut.wrappedValue = Linear(inner, config.ditInChannels, bias: false)
        self._postprocessConv.wrappedValue = Conv1d(
            inputChannels: config.ditInChannels,
            outputChannels: config.ditInChannels,
            kernelSize: 1,
            bias: false
        )
    }

    func rotary(seqLen: Int) -> (MLXArray, MLXArray) {
        let dim = rotaryDim
        let invFreq = MLXArray(
            stride(from: 0, to: dim, by: 2).map { index in
                1 / pow(Float(10_000), Float(index) / Float(dim))
            }
        )
        let steps = MLXArray((0..<seqLen).map { Float($0) })
        var freqs = outer(steps, invFreq)
        freqs = concatenated([freqs, freqs], axis: -1)
        return (cos(freqs), sin(freqs))
    }

    /// `hiddenStates` / return: `[B, C, T]`. `encoderHiddenStates`: `[B, T, cond]`.
    public func callAsFunction(
        _ hiddenStates: MLXArray,
        _ timestep: MLXArray,
        _ encoderHiddenStates: MLXArray
    ) -> MLXArray {
        let zeros = MLXArray.zeros(like: hiddenStates)
        let cond = encoderHiddenStates.transposed(0, 2, 1)
        var x = concatenated([hiddenStates, zeros, cond], axis: 1)
        var xNLC = x.transposed(0, 2, 1)
        xNLC = preprocessConv(xNLC) + xNLC
        let temb = timeEmbed(timeProj(timestep))
        x = projIn(xNLC)
        x = concatenated([temb.expandedDimensions(axis: 1), x], axis: 1)
        let (cos, sin) = rotary(seqLen: x.dim(1))
        for block in transformerBlocks {
            x = block(x, cos: cos, sin: sin)
        }
        x = projOut(x[0..., 1...])
        x = postprocessConv(x) + x
        return x.transposed(0, 2, 1)
    }
}

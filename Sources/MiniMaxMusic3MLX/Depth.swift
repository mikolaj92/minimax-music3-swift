import Foundation
import MLX
import MLXNN

final class DepthAttention: Module {
    let heads: Int
    let headDim: Int
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear

    init(dim: Int, heads: Int) {
        self.heads = heads
        self.headDim = dim / heads
        self._toQ.wrappedValue = Linear(dim, dim, bias: false)
        self._toK.wrappedValue = Linear(dim, dim, bias: false)
        self._toV.wrappedValue = Linear(dim, dim, bias: false)
        self._toOut.wrappedValue = Linear(dim, dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)
        let q = toQ(x).reshaped([b, s, heads, headDim]).transposed(0, 2, 1, 3)
        let k = toK(x).reshaped([b, s, heads, headDim]).transposed(0, 2, 1, 3)
        let v = toV(x).reshaped([b, s, heads, headDim]).transposed(0, 2, 1, 3)
        let scale = 1 / sqrt(Float(headDim))
        let y = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .causal)
        return toOut(y.transposed(0, 2, 1, 3).reshaped([b, s, -1]))
    }
}

final class DepthBlock: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    let attn: DepthAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dim: Int, heads: Int, intermediate: Int, eps: Float) {
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        self.attn = DepthAttention(dim: dim, heads: heads)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        self._gateProj.wrappedValue = Linear(dim, intermediate, bias: false)
        self._upProj.wrappedValue = Linear(dim, intermediate, bias: false)
        self._downProj.wrappedValue = Linear(intermediate, dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = x + attn(inputLayerNorm(x))
        let n = postAttentionLayerNorm(residual)
        return residual + downProj(silu(gateProj(n)) * upProj(n))
    }
}

public final class RVQDepthDecoder: Module {
    public let config: Music3Config
    @ModuleInfo(key: "audio_embeddings") var audioEmbeddings: Embedding
    @ModuleInfo public var projection: Linear
    @ModuleInfo(key: "pos_embedding") var posEmbedding: Embedding
    let layers: [DepthBlock]
    let norm: RMSNorm
    @ModuleInfo(key: "audio_heads") var audioHeads: [Linear]

    public var embeddings: Embedding { audioEmbeddings }
    public var heads: [Linear] { audioHeads }

    public init(_ config: Music3Config) {
        self.config = config
        let residual = config.residualCodebooks
        self._audioEmbeddings.wrappedValue = Embedding(
            embeddingCount: config.audioVocabSize * residual,
            dimensions: config.hiddenSize
        )
        self._projection.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        self._posEmbedding.wrappedValue = Embedding(
            embeddingCount: config.depthMaxPositionEmbeddings,
            dimensions: config.hiddenSize
        )
        self.layers = (0..<config.depthNumLayers).map { _ in
            DepthBlock(
                dim: config.hiddenSize,
                heads: config.depthNumHeads,
                intermediate: config.depthIntermediateSize,
                eps: config.rmsNormEps
            )
        }
        self.norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._audioHeads.wrappedValue = (0..<residual).map { _ in
            Linear(config.hiddenSize, config.audioVocabSize, bias: false)
        }
    }

    public func callAsFunction(_ inputsEmbeds: MLXArray) -> MLXArray {
        let positions = MLXArray(Array(0..<inputsEmbeds.dim(1)))
        var hidden = inputsEmbeds + posEmbedding(positions)
        for layer in layers {
            hidden = layer(hidden)
        }
        return norm(hidden)
    }
}

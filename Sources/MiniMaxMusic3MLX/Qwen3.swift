import Foundation
import MLX
import MLXNN

/// Qwen3 backbone copied from mlx-swift-lm / mlx-lm, plus MiniMax entry points:
/// `hidden(embeddings:cache:)` (last-layer states before `lm_head`) and
/// `logits(from:)`. Weight keys stay 1:1 with the converted MiniMax checkpoint.
public struct Qwen3Configuration: Sendable, Equatable {
    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var rmsNormEps: Float
    public var vocabularySize: Int
    public var kvHeads: Int
    public var ropeTheta: Float
    public var headDim: Int
    public var tieWordEmbeddings: Bool
    public var maxPositionEmbeddings: Int

    public init(
        hiddenSize: Int,
        hiddenLayers: Int,
        intermediateSize: Int,
        attentionHeads: Int,
        rmsNormEps: Float,
        vocabularySize: Int,
        kvHeads: Int,
        ropeTheta: Float,
        headDim: Int,
        tieWordEmbeddings: Bool,
        maxPositionEmbeddings: Int
    ) {
        self.hiddenSize = hiddenSize
        self.hiddenLayers = hiddenLayers
        self.intermediateSize = intermediateSize
        self.attentionHeads = attentionHeads
        self.rmsNormEps = rmsNormEps
        self.vocabularySize = vocabularySize
        self.kvHeads = kvHeads
        self.ropeTheta = ropeTheta
        self.headDim = headDim
        self.tieWordEmbeddings = tieWordEmbeddings
        self.maxPositionEmbeddings = maxPositionEmbeddings
    }

    public init(_ config: Music3Config) {
        self.init(
            hiddenSize: config.hiddenSize,
            hiddenLayers: config.numHiddenLayers,
            intermediateSize: config.intermediateSize,
            attentionHeads: config.numAttentionHeads,
            rmsNormEps: config.rmsNormEps,
            vocabularySize: config.vocabSize,
            kvHeads: config.numKeyValueHeads,
            ropeTheta: config.ropeTheta,
            headDim: config.headDim,
            tieWordEmbeddings: config.tieWordEmbeddings,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }
}

final class Qwen3Attention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let ropeBase: Float

    init(_ args: Qwen3Configuration) {
        self.heads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.headDim = args.headDim
        self.scale = pow(Float(args.headDim), -0.5)
        self.ropeBase = args.ropeTheta
        self._qProj.wrappedValue = Linear(args.hiddenSize, args.attentionHeads * args.headDim, bias: false)
        self._kProj.wrappedValue = Linear(args.hiddenSize, args.kvHeads * args.headDim, bias: false)
        self._vProj.wrappedValue = Linear(args.hiddenSize, args.kvHeads * args.headDim, bias: false)
        self._oProj.wrappedValue = Linear(args.attentionHeads * args.headDim, args.hiddenSize, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: args.headDim, eps: args.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: args.headDim, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        var queries = qNorm(qProj(x).reshaped([batch, length, heads, headDim])).transposed(0, 2, 1, 3)
        var keys = kNorm(kProj(x).reshaped([batch, length, kvHeads, headDim])).transposed(0, 2, 1, 3)
        var values = vProj(x).reshaped([batch, length, kvHeads, headDim]).transposed(0, 2, 1, 3)

        let offset = cache?.offset ?? 0
        queries = applyRope(queries, offset: offset)
        keys = applyRope(keys, offset: offset)
        if let cache {
            (keys, values) = cache.updateAndFetch(keys: keys, values: values)
        }
        // Metal SDPA for Tq=1 ignores the cached KV tail; decode uses matmul.
        let output =
            length == 1
            ? decodeAttention(queries: queries, keys: keys, values: values)
            : MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        return oProj(output.transposed(0, 2, 1, 3).reshaped([batch, length, -1]))
    }

    func decodeAttention(queries: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        var keys = keys
        var values = values
        if heads != kvHeads {
            let repeats = heads / kvHeads
            keys = repeated(keys.expandedDimensions(axis: 2), count: repeats, axis: 2)
                .reshaped([keys.dim(0), heads, keys.dim(2), headDim])
            values = repeated(values.expandedDimensions(axis: 2), count: repeats, axis: 2)
                .reshaped([values.dim(0), heads, values.dim(2), headDim])
        }
        var scores = matmul(queries * scale, keys.transposed(0, 1, 3, 2))
        scores = softmax(scores.asType(.float32), axis: -1).asType(queries.dtype)
        return matmul(scores, values)
    }

    func applyRope(_ x: MLXArray, offset: Int) -> MLXArray {
        applyQwen3RoPE(x, dimensions: headDim, base: ropeBase, offset: offset)
    }
}

/// Non-traditional RoPE, same formula as mlx `fast.rope(..., traditional=False)`.
/// Metal `MLXFast.RoPE` disagrees with Python on T=1, which is every AR decode step.
func applyQwen3RoPE(_ x: MLXArray, dimensions: Int, base: Float, offset: Int) -> MLXArray {
    let seq = x.dim(-2)
    let half = dimensions / 2
    let positions = MLXArray(Array(offset..<(offset + seq))).asType(.float32)
    let exponents = MLXArray((0..<half).map { Float($0) * 2 / Float(dimensions) })
    let invFreq = 1 / pow(MLXArray(base), exponents)
    let angles = positions.reshaped([seq, 1]) * invFreq.reshaped([1, half])
    let cosA = cos(angles).asType(x.dtype)
    let sinA = sin(angles).asType(x.dtype)
    let x1 = x[.ellipsis, ..<half]
    let x2 = x[.ellipsis, half..<dimensions]
    let rotated = concatenated([x1 * cosA - x2 * sinA, x2 * cosA + x1 * sinA], axis: -1)
    if x.dim(-1) == dimensions {
        return rotated
    }
    return concatenated([rotated, x[.ellipsis, dimensions...]], axis: -1)
}

final class Qwen3MLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        self._gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        self._upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class Qwen3TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: Qwen3Attention
    let mlp: Qwen3MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: Qwen3Configuration) {
        self._attention.wrappedValue = Qwen3Attention(args)
        self.mlp = Qwen3MLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let attended = x + attention(inputLayerNorm(x), mask: mask, cache: cache)
        return attended + mlp(postAttentionLayerNorm(attended))
    }
}

public final class Qwen3ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Qwen3TransformerBlock]
    let norm: RMSNorm

    public init(_ args: Qwen3Configuration) {
        precondition(args.vocabularySize > 0)
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        self.layers = (0..<args.hiddenLayers).map { _ in Qwen3TransformerBlock(args) }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    public var layerCount: Int { layers.count }

    public func callAsFunction(_ embeddings: MLXArray, cache: [KVCache]?) -> MLXArray {
        let mask: MLXFast.ScaledDotProductAttentionMaskMode =
            embeddings.dim(1) == 1 ? .none : .causal
        var hidden = embeddings
        for (index, layer) in layers.enumerated() {
            hidden = layer(hidden, mask: mask, cache: cache?[index])
        }
        return norm(hidden)
    }
}

public final class Qwen3Model: Module {
    public let configuration: Qwen3Configuration
    public let model: Qwen3ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Qwen3Configuration) {
        self.configuration = args
        self.model = Qwen3ModelInner(args)
        if !args.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public convenience init(_ config: Music3Config) {
        self.init(Qwen3Configuration(config))
    }

    public var layerCount: Int { model.layerCount }

    public var embedTokens: Embedding { model.embedTokens }

    /// Last-layer hidden states after RMSNorm, before `lm_head`.
    public func hidden(embeddings: MLXArray, cache: [KVCache]?) -> MLXArray {
        model(embeddings, cache: cache)
    }

    public func logits(from hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return embedTokens.asLinear(hidden)
    }
}

public func qwen3Hidden(
    _ languageModel: Qwen3Model,
    embeddings: MLXArray,
    cache: [KVCache]? = nil
) -> (MLXArray, [KVCache]) {
    let cache = cache ?? makePromptCache(layerCount: languageModel.layerCount)
    let hidden = languageModel.hidden(embeddings: embeddings, cache: cache)
    return (hidden, cache)
}

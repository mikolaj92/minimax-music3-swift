import Foundation
import MLX
import MLXRandom

public struct ARFrame {
    public var semanticCode: MLXArray
    public var residualCodes: MLXArray
    public var frameHidden: MLXArray
    public var lastHidden: MLXArray
    public var cache: [KVCache]
    public var ended: Bool
}

func embedAudioFrame(
    _ languageModel: Qwen3Model,
    depth: RVQDepthDecoder,
    config: Music3Config,
    frameCodes: MLXArray
) -> MLXArray {
    var embeds = languageModel.embedTokens(frameCodes[0..., 0..<1] + config.audioCodeOffset)
    let offsets = MLXArray(Array(0..<config.residualCodebooks).map { Int32($0 * config.audioVocabSize) })
    let extra = depth.embeddings(frameCodes[0..., 1...] + offsets.reshaped([1, -1])).sum(
        axis: 1, keepDims: true)
    embeds = embeds + extra.asType(embeds.dtype)
    return embeds * pow(Float(config.numCodebooks), -0.5)
}

public func generateDepthCodes(
    _ languageModel: Qwen3Model,
    depth: RVQDepthDecoder,
    config: Music3Config,
    lastHidden: MLXArray,
    semanticCode: MLXArray,
    rngKey: MLXArray
) -> (MLXArray, MLXArray, MLXArray) {
    var sequence = [depth.projection(lastHidden).expandedDimensions(axis: 1)]
    let codeEmbed = languageModel.embedTokens(semanticCode + config.audioCodeOffset)
    sequence.append(depth.projection(codeEmbed).expandedDimensions(axis: 1))
    var codes = [semanticCode]
    var hiddenParts: [MLXArray] = []
    var key = rngKey
    for index in 1..<config.numCodebooks {
        let hidden = lastToken(depth(concatenated(sequence, axis: 1)))
        hiddenParts.append(hidden[0..<1])
        let logits = depth.heads[index - 1](hidden)
        let conditional = logits[0..<1].asType(.float32)
        let unconditional = logits[1..<2].asType(.float32)
        let guided = unconditional + (conditional - unconditional) * arCFGScale
        let sampled: MLXArray
        (sampled, key) = sampleTopK(guided, key: key, topK: arSamplingTopK)
        let code = concatenated([sampled, sampled], axis: 0)
        codes.append(code)
        if index < config.numCodebooks - 1 {
            let embed = depth.embeddings(code + (index - 1) * config.audioVocabSize)
            sequence.append(depth.projection(embed).expandedDimensions(axis: 1))
        }
    }
    return (stacked(codes, axis: 1), concatenated(hiddenParts, axis: -1), key)
}

public func arOneFrame(
    _ languageModel: Qwen3Model,
    depth: RVQDepthDecoder,
    config: Music3Config,
    lastHidden: MLXArray,
    cache: [KVCache],
    rngKey: MLXArray,
    emitFrame: Bool = true
) -> ARFrame {
    var logits = languageModel.logits(from: lastHidden).asType(.float32)
    let vocab = logits.dim(-1)
    let ids = MLXArray(0..<vocab)
    let start = config.audioCodeOffset
    let end = start + config.semanticVocabSize
    let allow = ((ids .>= start) .&& (ids .< end)) .|| (ids .== config.audioEndTokenID)
    logits = which(allow.expandedDimensions(axis: 0), logits, MLXArray(-1e9 as Float))
    let conditional = logits[0..<1]
    let unconditional = logits[1..<2]
    var guided = unconditional + (conditional - unconditional) * arCFGScale
    let k = min(arCFGTopK, conditional.dim(-1))
    let threshold = top(conditional, k: k, axis: -1).min(axis: -1, keepDims: true)
    guided = which(conditional .< threshold, MLXArray(-1e9 as Float), guided)
    guided = which(allow.expandedDimensions(axis: 0), guided, MLXArray(-1e9 as Float))
    let sampled: MLXArray
    var key = rngKey
    (sampled, key) = sampleTopK(guided, key: key, topK: arSamplingTopK)
    eval(sampled)
    let token = Int(sampled.asType(.int32).item(Int32.self))
    if token == config.audioEndTokenID {
        return ARFrame(
            semanticCode: sampled,
            residualCodes: MLXArray.zeros([2, config.residualCodebooks], type: Int32.self),
            frameHidden: MLXArray.zeros([1, config.numCodebooks * config.hiddenSize]),
            lastHidden: lastHidden,
            cache: cache,
            ended: true
        )
    }

    let semanticCode = concatenated([sampled, sampled], axis: 0) - config.audioCodeOffset
    let (frameCodes, depthHidden, _) = generateDepthCodes(
        languageModel,
        depth: depth,
        config: config,
        lastHidden: lastHidden,
        semanticCode: semanticCode,
        rngKey: key
    )
    let frameHidden =
        emitFrame
        ? fuseFrameHiddens(globalHidden: lastHidden[0..<1], depthHiddens: depthHidden)
        : MLXArray.zeros([1, config.numCodebooks * config.hiddenSize])
    let feedback = embedAudioFrame(languageModel, depth: depth, config: config, frameCodes: frameCodes)
    let (hidden, nextCache) = qwen3Hidden(languageModel, embeddings: feedback, cache: cache)
    return ARFrame(
        semanticCode: semanticCode,
        residualCodes: frameCodes[0..., 1...],
        frameHidden: frameHidden,
        lastHidden: lastToken(hidden),
        cache: nextCache,
        ended: false
    )
}

public func generateFrameHiddens(
    _ languageModel: Qwen3Model,
    depth: RVQDepthDecoder,
    config: Music3Config,
    textIDs: MLXArray,
    maxFrames: Int,
    seed: UInt64 = 0,
    progress: (@Sendable (PipelineProgress) -> Void)? = nil
) throws -> MLXArray {
    MLXRandom.seed(seed)
    var key = MLXRandom.key(seed)
    let embeds = languageModel.embedTokens(textIDs)
    var (hidden, cache) = qwen3Hidden(languageModel, embeddings: embeds, cache: nil)
    var lastHidden = lastToken(hidden)
    var frames: [MLXArray] = []
    // First decode only consumes <|audio_start|> and is not an emitted frame.
    for frameIndex in 0...maxFrames {
        let splitKeys = split(key: key)
        key = splitKeys.0
        let result = arOneFrame(
            languageModel,
            depth: depth,
            config: config,
            lastHidden: lastHidden,
            cache: cache,
            rngKey: splitKeys.1,
            emitFrame: frameIndex > 0
        )
        lastHidden = result.lastHidden
        cache = result.cache
        if result.ended {
            break
        }
        if frameIndex > 0 {
            frames.append(result.frameHidden)
            progress?(
                PipelineProgress(label: "AR", completed: frames.count, total: maxFrames))
            if frames.count == 1 || frames.count % 50 == 0 || frames.count >= maxFrames {
                print("  AR frame \(frames.count)/\(maxFrames)")
            }
            if frames.count >= maxFrames {
                break
            }
        }
    }
    guard !frames.isEmpty else {
        throw ARError.zeroFrames
    }
    return stacked(frames, axis: 1)
}

public enum ARError: Error, LocalizedError {
    case zeroFrames

    public var errorDescription: String? {
        switch self {
        case .zeroFrames:
            "MiniMax Music 3 generated zero audio frames"
        }
    }
}

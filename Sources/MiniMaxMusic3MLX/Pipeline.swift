import Foundation
import MLX
import MLXNN
import MLXRandom

public struct PipelineProgress: Sendable, Equatable {
    public var label: String
    public var completed: Int
    public var total: Int

    public init(label: String, completed: Int, total: Int) {
        self.label = label
        self.completed = completed
        self.total = total
    }

    public var fraction: Double {
        guard total > 0 else { return 0 }
        return min(1, Double(completed) / Double(total))
    }
}

public func chunkStarts(numFrames: Int) -> [Int] {
    if numFrames <= chunkFrames {
        return [0]
    }
    return Array(stride(from: 0, to: numFrames - chunkHop, by: chunkHop))
}

func cropWaveform(_ wave: MLXArray, chunkIndex: Int, numChunks: Int) -> MLXArray {
    let hop = latentHopLength
    let left = chunkIndex == 0 ? 0 : cropLeftLatent * hop
    let right = chunkIndex == numChunks - 1 ? 0 : cropRightLatent * hop
    let end = wave.dim(-1) - right
    if end <= left {
        return wave
    }
    return wave[.ellipsis, left..<end]
}

func runFlow(
    transformer: FlowMatchingTransformer,
    conditionEncoder: ConditionEncoder,
    vocoder: Vocoder,
    config: Music3Config,
    frameHiddens: MLXArray,
    numInferenceSteps: Int,
    seed: UInt64,
    progress: (@Sendable (PipelineProgress) -> Void)? = nil
) -> MLXArray {
    let starts = chunkStarts(numFrames: frameHiddens.dim(1))
    var waves: [MLXArray] = []
    var previousLatent: MLXArray?
    var previousCondition: MLXArray?
    MLXRandom.seed(seed + 7)
    for (windowIndex, start) in starts.enumerated() {
        let end = min(start + chunkFrames, frameHiddens.dim(1))
        let condition = conditionEncoder(frameHiddens[0..., start..<end])
        let length = condition.dim(1)
        let noise = MLXRandom.normal([1, config.ditInChannels, length]).asType(condition.dtype)
        let (latents, nextCondition) = denoiseChunk(
            transformer,
            latents: noise,
            condition: condition,
            numInferenceSteps: numInferenceSteps,
            guidanceScale: ditCFGScale,
            previousLatent: previousLatent,
            previousCondition: previousCondition
        ) { step, total in
            let completed = windowIndex * total + step
            let all = starts.count * total
            progress?(PipelineProgress(label: "DiT", completed: completed, total: all))
        }
        let carryStart = max(0, latents.dim(-1) - 2 * overlapLatentLength)
        let carryEnd = max(carryStart, latents.dim(-1) - overlapLatentLength)
        previousLatent = latents[.ellipsis, carryStart..<carryEnd]
        previousCondition = nextCondition[0..., carryStart..<carryEnd]
        waves.append(vocoder(latents))
    }
    let cropped = waves.enumerated().map { index, wave in
        cropWaveform(wave, chunkIndex: index, numChunks: waves.count)
    }
    return concatenated(cropped, axis: -1)
}

public struct Music3Modules: @unchecked Sendable {
    public var config: Music3Config
    public var languageModel: Qwen3Model
    public var depthDecoder: RVQDepthDecoder
    public var conditionEncoder: ConditionEncoder
    public var transformer: FlowMatchingTransformer
    public var vocoder: Vocoder
    public var tokenizerDirectory: URL?

    public init(
        config: Music3Config,
        languageModel: Qwen3Model,
        depthDecoder: RVQDepthDecoder,
        conditionEncoder: ConditionEncoder,
        transformer: FlowMatchingTransformer,
        vocoder: Vocoder,
        tokenizerDirectory: URL? = nil
    ) {
        self.config = config
        self.languageModel = languageModel
        self.depthDecoder = depthDecoder
        self.conditionEncoder = conditionEncoder
        self.transformer = transformer
        self.vocoder = vocoder
        self.tokenizerDirectory = tokenizerDirectory
    }

    public static func tiny(seed: UInt64 = 0) -> Music3Modules {
        MLXRandom.seed(seed)
        let config = Music3Config.tiny()
        return Music3Modules(
            config: config,
            languageModel: Qwen3Model(config),
            depthDecoder: RVQDepthDecoder(config),
            conditionEncoder: ConditionEncoder(config),
            transformer: FlowMatchingTransformer(config),
            vocoder: Vocoder(config)
        )
    }

    public static func loadConverted(
        root: URL,
        progress: (@Sendable (PipelineProgress) -> Void)? = nil
    ) throws -> Music3Modules {
        let config = try Music3Config.fromConverted(root: root)
        let quant = Music3Config.quantization(at: root)
        let quantNames = Set(quant?.modules ?? [])
        let names = [
            "language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder",
        ]

        func load<M: Module>(_ name: String, index: Int, _ factory: () -> M) throws -> M {
            progress?(PipelineProgress(label: name, completed: index, total: names.count))
            let module = factory()
            try WeightLoader.load(
                module: module,
                from: root.appending(path: name),
                quantization: quant,
                quantized: quantNames.contains(name)
            )
            progress?(PipelineProgress(label: name, completed: index + 1, total: names.count))
            return module
        }

        let tokenizer = root.appending(path: "tokenizer").resolvingSymlinksInPath()
        return Music3Modules(
            config: config,
            languageModel: try load("language_model", index: 0) { Qwen3Model(config) },
            depthDecoder: try load("rvq_depth_decoder", index: 1) { RVQDepthDecoder(config) },
            conditionEncoder: try load("condition_encoder", index: 2) { ConditionEncoder(config) },
            transformer: try load("transformer", index: 3) { FlowMatchingTransformer(config) },
            vocoder: try load("vocoder", index: 4) { Vocoder(config) },
            tokenizerDirectory: FileManager.default.fileExists(atPath: tokenizer.path)
                ? tokenizer : nil
        )
    }
}

public func encodeTextPair(_ text: String, config: Music3Config, maxLen: Int = 32) -> MLXArray {
    var ids: [Int] = []
    for (index, scalar) in text.unicodeScalars.prefix(maxLen - 3).enumerated() {
        ids.append((Int(scalar.value) * 17 + index * 3) % 180 + 1)
    }
    if ids.isEmpty {
        ids = [1]
    }
    ids = [1] + ids + [2]
    let cond = MLXArray(ids.map { Int32($0) }).reshaped([1, ids.count])
    var uncond = ids
    if uncond.count > 3 {
        for index in 1..<(uncond.count - 2) {
            uncond[index] = config.audioCFGTokenID
        }
    }
    let uncondArray = MLXArray(uncond.map { Int32($0) }).reshaped([1, uncond.count])
    return concatenated([cond, uncondArray], axis: 0)
}

public func generateAudio(
    modules: Music3Modules,
    lyrics: String,
    caption: String,
    duration: Float = 0.2,
    steps: Int = 2,
    seed: UInt64 = 0,
    progress: (@Sendable (PipelineProgress) -> Void)? = nil
) async throws -> (MLXArray, Int) {
    guard duration > 0 else {
        throw ARError.zeroFrames
    }
    let text = assemblePrompt(caption: caption, lyrics: lyrics)
    let textIDs: MLXArray
    if let tokenizerDirectory = modules.tokenizerDirectory {
        let tokenizer = try await Music3Tokenizer(directory: tokenizerDirectory)
        textIDs = tokenizer.encodePair(text, config: modules.config)
    } else {
        textIDs = encodeTextPair(text, config: modules.config)
    }
    let maxFrames = max(1, Int(duration * modules.config.frameRate))
    progress?(PipelineProgress(label: "AR", completed: 0, total: maxFrames))
    let frameHiddens = try generateFrameHiddens(
        modules.languageModel,
        depth: modules.depthDecoder,
        config: modules.config,
        textIDs: textIDs,
        maxFrames: maxFrames,
        seed: seed,
        progress: progress
    )
    eval(frameHiddens)
    let windows = chunkStarts(numFrames: frameHiddens.dim(1)).count * max(1, steps)
    progress?(PipelineProgress(label: "DiT", completed: 0, total: windows))
    let audio = runFlow(
        transformer: modules.transformer,
        conditionEncoder: modules.conditionEncoder,
        vocoder: modules.vocoder,
        config: modules.config,
        frameHiddens: frameHiddens,
        numInferenceSteps: steps,
        seed: seed,
        progress: progress
    )
    eval(audio)
    progress?(PipelineProgress(label: "WAV", completed: 1, total: 1))
    let wave = clip(audio[0].asType(.float32), min: -1, max: 1)
    eval(wave)
    return (wave, modules.config.samplingRate)
}

public func generate(
    modules: Music3Modules,
    lyrics: String,
    caption: String,
    duration: Float = 0.2,
    steps: Int = 30,
    seed: UInt64 = 0,
    output: URL? = nil,
    progress: (@Sendable (PipelineProgress) -> Void)? = nil
) async throws -> URL {
    let (wave, rate) = try await generateAudio(
        modules: modules,
        lyrics: lyrics,
        caption: caption,
        duration: duration,
        steps: steps,
        seed: seed,
        progress: progress
    )
    let url =
        output
        ?? FileManager.default.temporaryDirectory.appending(
            path: "minimax-\(Int(Date().timeIntervalSince1970)).wav")
    try WAV.write(url: url, audio: wave, sampleRate: rate)
    return url
}

import Foundation

public let officialAudioEndTokenID = 151_670
public let officialAudioCFGTokenID = 151_654
public let officialAudioCodeOffset = 151_675
public let officialSemanticVocabSize = 16_384

public let arCFGScale: Float = 1.5
public let arCFGTopK = 50
public let arSamplingTopK = 50
public let ditCFGScale: Float = 1.7

public let frameRate: Float = 25
public let maxAudioFrames = 9_000
public let maxPromptTokens = 5_000
public let chunkFrames = 200
public let chunkHop = 100
public let latentHopLength = 512
public let overlapLatentLength = 172
public let cropLeftLatent = 86
public let cropRightLatent = 344 - 86
public let samplingRate = 44_100

public struct QuantizationMeta: Sendable, Equatable {
    public var bits: Int
    public var groupSize: Int
    public var modules: [String]

    public init(bits: Int, groupSize: Int = 64, modules: [String] = QuantizationMeta.defaultModules)
    {
        self.bits = bits
        self.groupSize = groupSize
        self.modules = modules
    }

    public static let defaultModules = [
        "language_model",
        "transformer",
        "rvq_depth_decoder",
    ]
}

public struct Music3Config: Sendable, Equatable {
    public var hiddenSize: Int
    public var numCodebooks: Int
    public var audioVocabSize: Int
    public var semanticVocabSize: Int
    public var vocabSize: Int
    public var audioCodeOffset: Int
    public var audioEndTokenID: Int
    public var audioCFGTokenID: Int

    public var numHiddenLayers: Int
    public var intermediateSize: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var rmsNormEps: Float
    public var maxPositionEmbeddings: Int
    public var ropeTheta: Float
    public var tieWordEmbeddings: Bool

    public var depthNumLayers: Int
    public var depthNumHeads: Int
    public var depthIntermediateSize: Int
    public var depthMaxPositionEmbeddings: Int

    public var conditionOutDim: Int
    public var numConditionLayers: Int
    public var inputSamplingRate: Int
    public var inputHopLength: Int
    public var outputSamplingRate: Int
    public var outputHopLength: Int
    public var ditInChannels: Int
    public var ditNumLayers: Int
    public var ditNumHeads: Int
    public var ditHeadDim: Int
    public var ditFFInnerDim: Int
    public var ditRotaryDim: Int
    public var ditFourierDim: Int

    public var vocoderInputDim: Int
    public var vocoderHiddenDim: Int
    public var vocoderUpsamplingRatios: [Int]
    public var samplingRate: Int
    public var frameRate: Float

    public init(
        hiddenSize: Int = 4096,
        numCodebooks: Int = 8,
        audioVocabSize: Int = 1024,
        semanticVocabSize: Int = officialSemanticVocabSize,
        vocabSize: Int = 200_000,
        audioCodeOffset: Int = officialAudioCodeOffset,
        audioEndTokenID: Int = officialAudioEndTokenID,
        audioCFGTokenID: Int = officialAudioCFGTokenID,
        numHiddenLayers: Int = 36,
        intermediateSize: Int = 12_288,
        numAttentionHeads: Int = 32,
        numKeyValueHeads: Int = 8,
        headDim: Int = 128,
        rmsNormEps: Float = 1e-6,
        maxPositionEmbeddings: Int = 10_240,
        ropeTheta: Float = 1_000_000,
        tieWordEmbeddings: Bool = false,
        depthNumLayers: Int = 4,
        depthNumHeads: Int = 16,
        depthIntermediateSize: Int = 6144,
        depthMaxPositionEmbeddings: Int = 16,
        conditionOutDim: Int = 2048,
        numConditionLayers: Int = 8,
        inputSamplingRate: Int = 24_000,
        inputHopLength: Int = 960,
        outputSamplingRate: Int = MiniMaxMusic3MLX.samplingRate,
        outputHopLength: Int = latentHopLength,
        ditInChannels: Int = 128,
        ditNumLayers: Int = 36,
        ditNumHeads: Int = 32,
        ditHeadDim: Int = 64,
        ditFFInnerDim: Int = 8192,
        ditRotaryDim: Int = 32,
        ditFourierDim: Int = 256,
        vocoderInputDim: Int = 1024,
        vocoderHiddenDim: Int = 1536,
        vocoderUpsamplingRatios: [Int] = [8, 8, 4, 2],
        samplingRate: Int = MiniMaxMusic3MLX.samplingRate,
        frameRate: Float = MiniMaxMusic3MLX.frameRate
    ) {
        self.hiddenSize = hiddenSize
        self.numCodebooks = numCodebooks
        self.audioVocabSize = audioVocabSize
        self.semanticVocabSize = semanticVocabSize
        self.vocabSize = vocabSize
        self.audioCodeOffset = audioCodeOffset
        self.audioEndTokenID = audioEndTokenID
        self.audioCFGTokenID = audioCFGTokenID
        self.numHiddenLayers = numHiddenLayers
        self.intermediateSize = intermediateSize
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.headDim = headDim
        self.rmsNormEps = rmsNormEps
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.ropeTheta = ropeTheta
        self.tieWordEmbeddings = tieWordEmbeddings
        self.depthNumLayers = depthNumLayers
        self.depthNumHeads = depthNumHeads
        self.depthIntermediateSize = depthIntermediateSize
        self.depthMaxPositionEmbeddings = depthMaxPositionEmbeddings
        self.conditionOutDim = conditionOutDim
        self.numConditionLayers = numConditionLayers
        self.inputSamplingRate = inputSamplingRate
        self.inputHopLength = inputHopLength
        self.outputSamplingRate = outputSamplingRate
        self.outputHopLength = outputHopLength
        self.ditInChannels = ditInChannels
        self.ditNumLayers = ditNumLayers
        self.ditNumHeads = ditNumHeads
        self.ditHeadDim = ditHeadDim
        self.ditFFInnerDim = ditFFInnerDim
        self.ditRotaryDim = ditRotaryDim
        self.ditFourierDim = ditFourierDim
        self.vocoderInputDim = vocoderInputDim
        self.vocoderHiddenDim = vocoderHiddenDim
        self.vocoderUpsamplingRatios = vocoderUpsamplingRatios
        self.samplingRate = samplingRate
        self.frameRate = frameRate
    }

    public var residualCodebooks: Int { numCodebooks - 1 }

    public static func tiny() -> Music3Config {
        Music3Config(
            hiddenSize: 64,
            numCodebooks: 8,
            audioVocabSize: 32,
            semanticVocabSize: 64,
            vocabSize: 512,
            audioCodeOffset: 200,
            audioEndTokenID: 199,
            audioCFGTokenID: 198,
            numHiddenLayers: 2,
            intermediateSize: 128,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 16,
            maxPositionEmbeddings: 256,
            ropeTheta: 10_000,
            depthNumLayers: 2,
            depthNumHeads: 4,
            depthIntermediateSize: 128,
            conditionOutDim: 32,
            numConditionLayers: 8,
            ditInChannels: 16,
            ditNumLayers: 2,
            ditNumHeads: 4,
            ditHeadDim: 16,
            ditFFInnerDim: 64,
            ditRotaryDim: 8,
            ditFourierDim: 16,
            vocoderInputDim: 16,
            vocoderHiddenDim: 32,
            vocoderUpsamplingRatios: [4, 2]
        )
    }

    public static func fromConverted(root: URL) throws -> Music3Config {
        var config = Music3Config()
        let lm = JSONObject.load(root.appending(path: "language_model/config.json"))
        if let lm {
            config.hiddenSize = lm.int("hidden_size") ?? config.hiddenSize
            config.vocabSize = lm.int("vocab_size") ?? config.vocabSize
            config.numHiddenLayers = lm.int("num_hidden_layers") ?? config.numHiddenLayers
            config.intermediateSize = lm.int("intermediate_size") ?? config.intermediateSize
            config.numAttentionHeads = lm.int("num_attention_heads") ?? config.numAttentionHeads
            config.numKeyValueHeads = lm.int("num_key_value_heads") ?? config.numKeyValueHeads
            config.headDim = lm.int("head_dim") ?? config.headDim
            config.maxPositionEmbeddings =
                lm.int("max_position_embeddings") ?? config.maxPositionEmbeddings
            config.rmsNormEps = lm.float("rms_norm_eps") ?? config.rmsNormEps
            config.ropeTheta = lm.object("rope_parameters")?.float("rope_theta") ?? config.ropeTheta
            config.tieWordEmbeddings = lm.bool("tie_word_embeddings") ?? config.tieWordEmbeddings
        }
        if let depth = JSONObject.load(root.appending(path: "rvq_depth_decoder/config.json")) {
            config.audioVocabSize = depth.int("audio_vocab_size") ?? config.audioVocabSize
            config.numCodebooks = depth.int("num_codebooks") ?? config.numCodebooks
            config.depthNumLayers = depth.int("num_layers") ?? config.depthNumLayers
            config.depthNumHeads = depth.int("num_attention_heads") ?? config.depthNumHeads
            config.depthIntermediateSize =
                depth.int("intermediate_size") ?? config.depthIntermediateSize
        }
        if let cond = JSONObject.load(root.appending(path: "condition_encoder/config.json")) {
            config.conditionOutDim = cond.int("out_dim") ?? config.conditionOutDim
            config.numConditionLayers = cond.int("num_condition_layers") ?? config.numConditionLayers
        }
        if let dit = JSONObject.load(root.appending(path: "transformer/config.json")) {
            config.ditInChannels = dit.int("in_channels") ?? config.ditInChannels
            config.ditNumLayers = dit.int("num_layers") ?? config.ditNumLayers
            config.ditNumHeads = dit.int("num_attention_heads") ?? config.ditNumHeads
            config.ditHeadDim = dit.int("attention_head_dim") ?? config.ditHeadDim
            config.ditFFInnerDim = dit.int("ff_inner_dim") ?? config.ditFFInnerDim
            config.ditRotaryDim = dit.int("rotary_dim") ?? config.ditRotaryDim
            config.ditFourierDim = dit.int("fourier_embedding_dim") ?? config.ditFourierDim
        }
        if let voc = JSONObject.load(root.appending(path: "vocoder/config.json")) {
            config.vocoderInputDim = voc.int("decoder_input_dim") ?? config.vocoderInputDim
            config.vocoderHiddenDim = voc.int("decoder_hidden_dim") ?? config.vocoderHiddenDim
            if let ratios = voc.ints("upsampling_ratios") {
                config.vocoderUpsamplingRatios = ratios
            }
            config.samplingRate = voc.int("sampling_rate") ?? config.samplingRate
        }
        return config
    }

    public static func quantization(at root: URL) -> QuantizationMeta? {
        guard let meta = JSONObject.load(root.appending(path: "mlx_config.json")),
            meta.bool("quantized") == true
        else { return nil }
        return QuantizationMeta(
            bits: meta.int("bits") ?? 4,
            groupSize: meta.int("group_size") ?? 64,
            modules: meta.strings("quantize_modules") ?? QuantizationMeta.defaultModules
        )
    }
}

struct JSONObject {
    let raw: [String: Any]

    static func load(_ url: URL) -> JSONObject? {
        guard let data = try? Data(contentsOf: url),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return JSONObject(raw: object)
    }

    func int(_ key: String) -> Int? {
        switch raw[key] {
        case let value as Int: value
        case let value as NSNumber: value.intValue
        default: nil
        }
    }

    func float(_ key: String) -> Float? {
        switch raw[key] {
        case let value as Float: value
        case let value as Double: Float(value)
        case let value as NSNumber: value.floatValue
        default: nil
        }
    }

    func bool(_ key: String) -> Bool? {
        switch raw[key] {
        case let value as Bool: value
        case let value as NSNumber: value.boolValue
        default: nil
        }
    }

    func object(_ key: String) -> JSONObject? {
        guard let value = raw[key] as? [String: Any] else { return nil }
        return JSONObject(raw: value)
    }

    func ints(_ key: String) -> [Int]? {
        guard let values = raw[key] as? [Any] else { return nil }
        return values.compactMap { item in
            switch item {
            case let value as Int: value
            case let value as NSNumber: value.intValue
            default: nil
            }
        }
    }

    func strings(_ key: String) -> [String]? {
        raw[key] as? [String]
    }
}

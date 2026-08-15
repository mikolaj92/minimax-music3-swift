import Foundation
import MLX
import MLXRandom
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct ARTests {
    @Test func sampleTopKKeepsKCandidatesNotJustArgmax() {
        let logits = MLXArray(Array(0..<10).map { Float($0) }).reshaped([1, 10])
        var seen = Set<Int>()
        for seed in 0..<80 {
            let (token, _) = sampleTopK(logits, key: MLXRandom.key(UInt64(seed)), topK: 5)
            eval(token)
            seen.insert(Int(token.asType(.int32).item(Int32.self)))
        }
        #expect(seen.min() ?? 0 >= 5)
        #expect(seen.contains(9))
        #expect(seen != [9])
    }

    @Test func tinyAROneFrameReturnsSemanticAndHidden() throws {
        let fixtures = try fixtureDirectory()
        let config = Music3Config.tiny()
        let languageModel = Qwen3Model(config)
        try WeightLoader.load(
            module: languageModel, file: fixtures.appending(path: "tiny_qwen.safetensors"))
        let depth = RVQDepthDecoder(config)
        try WeightLoader.load(module: depth, file: fixtures.appending(path: "tiny_depth.safetensors"))
        let reference = try loadArrays(url: fixtures.appending(path: "tiny_qwen_ref.safetensors"))
        guard let embeds = reference["embeds"] else {
            Issue.record("tiny_qwen_ref missing embeds")
            return
        }
        let (hidden, cache) = qwen3Hidden(languageModel, embeddings: embeds)
        let last = lastToken(hidden)
        #expect(last.shape == [2, config.hiddenSize])
        let result = arOneFrame(
            languageModel,
            depth: depth,
            config: config,
            lastHidden: last,
            cache: cache,
            rngKey: MLXRandom.key(3),
            emitFrame: true
        )
        if result.ended {
            return
        }
        eval(result.frameHidden)
        #expect(result.semanticCode.shape == [2])
        #expect(result.residualCodes.shape == [2, config.residualCodebooks])
        #expect(result.frameHidden.shape == [1, config.numCodebooks * config.hiddenSize])
        #expect(result.lastHidden.shape == [2, config.hiddenSize])
        #expect(isFinite(result.frameHidden).all().item(Bool.self))
    }

    @Test func tinyDepthFillsSevenResidualCodes() throws {
        let fixtures = try fixtureDirectory()
        let config = Music3Config.tiny()
        let languageModel = Qwen3Model(config)
        try WeightLoader.load(
            module: languageModel, file: fixtures.appending(path: "tiny_qwen.safetensors"))
        let depth = RVQDepthDecoder(config)
        try WeightLoader.load(module: depth, file: fixtures.appending(path: "tiny_depth.safetensors"))
        let last = MLXRandom.normal([2, config.hiddenSize])
        let semantic = MLXArray([Int32(3), Int32(3)])
        let (codes, depthHidden, _) = generateDepthCodes(
            languageModel,
            depth: depth,
            config: config,
            lastHidden: last,
            semanticCode: semantic,
            rngKey: MLXRandom.key(4)
        )
        eval(codes, depthHidden)
        #expect(codes.shape == [2, config.numCodebooks])
        #expect(Int(codes[0, 0].item(Int32.self)) == 3)
        #expect(depthHidden.shape == [1, config.residualCodebooks * config.hiddenSize])
        #expect(isFinite(depthHidden).all().item(Bool.self))
    }

    @Test func chunkStartsMatchPython() {
        #expect(chunkStarts(numFrames: 200) == [0])
        #expect(chunkStarts(numFrames: 250) == [0, 100])
    }

    @Test func tinyGenerateWritesWav() async throws {
        let modules = Music3Modules.tiny(seed: 8)
        let url = FileManager.default.temporaryDirectory.appending(path: "tiny-generate.wav")
        let out = try await generate(
            modules: modules,
            lyrics: "[verse]\nHi",
            caption: "pop",
            duration: 0.12,
            steps: 1,
            seed: 8,
            output: url
        )
        #expect(FileManager.default.fileExists(atPath: out.path))
        let data = try Data(contentsOf: out)
        #expect(data.count > 44)
    }
}

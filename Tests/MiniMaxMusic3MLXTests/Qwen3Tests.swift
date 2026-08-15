import Foundation
import MLX
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct Qwen3Tests {
    @Test func tinyMatchesPythonReference() throws {
        let fixtures = try fixtureDirectory()
        let model = Qwen3Model(Music3Config.tiny())
        try WeightLoader.load(module: model, file: fixtures.appending(path: "tiny_qwen3.safetensors"))
        let reference = try loadArrays(url: fixtures.appending(path: "tiny_qwen3_ref.safetensors"))
        guard let rawIds = reference["input_ids"],
            let expectedHidden = reference["hidden"],
            let expectedLast = reference["last_hidden"],
            let expectedLogits = reference["logits"],
            let expectedStep2 = reference["step2_hidden"]
        else {
            Issue.record("tiny_qwen3_ref missing tensors")
            return
        }
        let ids = rawIds.asType(.int32)
        let embeds = model.embedTokens(ids)

        let (hidden, cache) = qwen3Hidden(model, embeddings: embeds)
        eval(hidden)
        #expect(cache[0].offset == ids.dim(1))
        #expect(hidden.shape == expectedHidden.shape)
        #expect(cosine(hidden, expectedHidden) > 0.999)
        #expect(allClose(hidden, expectedHidden, rtol: 1e-4, atol: 1e-4).item(Bool.self))

        let last = lastToken(hidden)
        eval(last)
        #expect(cosine(last, expectedLast) > 0.999)

        let logits = model.logits(from: last)
        eval(logits)
        #expect(logits.shape == expectedLogits.shape)
        #expect(cosine(logits, expectedLogits) > 0.999)

        let lastIndex = ids.dim(1) - 1
        let lastID = ids[0..., lastIndex...lastIndex]
        let feedback = model.embedTokens(lastID)
        let (step2, cache2) = qwen3Hidden(model, embeddings: feedback, cache: cache)
        eval(step2)
        #expect(cache2[0].offset == ids.dim(1) + 1)
        #expect(step2.shape == expectedStep2.shape)
        #expect(cosine(step2, expectedStep2) > 0.999)
        #expect(allClose(step2, expectedStep2, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    @Test func official4BitLastHiddenMatchesPython() throws {
        guard ProcessInfo.processInfo.environment["MINIMUSIC_OFFICIAL_QWEN3"] == "1" else {
            return
        }
        let root = repoWeightsRoot()?.deletingLastPathComponent().appending(path: "mlx-4bit")
        guard let root,
            FileManager.default.fileExists(
                atPath: root.appending(path: "language_model/config.json").path)
        else { return }
        let fixtures = try fixtureDirectory()
        let refURL = fixtures.appending(path: "official_qwen3_4bit_ref.safetensors")
        guard FileManager.default.fileExists(atPath: refURL.path) else { return }

        let config = try Music3Config.fromConverted(root: root)
        let model = Qwen3Model(config)
        try WeightLoader.load(
            module: model,
            from: root.appending(path: "language_model"),
            quantization: Music3Config.quantization(at: root),
            quantized: true
        )
        let reference = try loadArrays(url: refURL)
        guard let rawIds = reference["input_ids"], let expected = reference["last_hidden"] else {
            Issue.record("official_qwen3_4bit_ref missing tensors")
            return
        }
        let ids = rawIds.asType(.int32)
        let (hidden, _) = qwen3Hidden(model, embeddings: model.embedTokens(ids))
        let last = lastToken(hidden).asType(.float32)
        eval(last)
        #expect(last.shape == expected.shape)
        #expect(cosine(last, expected) > 0.999)
    }
}

import Foundation
import MLX
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct ConditionEncoderTests {
    @Test func latentLengthMatchesPython() {
        #expect(latentLength(frames: 4, config: Music3Config()) == 13)
        #expect(latentLength(frames: 4, config: Music3Config.tiny()) == 13)
    }

    @Test func tinyMatchesPythonReference() throws {
        let fixtures = try fixtureDirectory()
        let encoder = ConditionEncoder(Music3Config.tiny())
        try WeightLoader.load(
            module: encoder,
            file: fixtures.appending(path: "tiny_condition.safetensors")
        )
        let reference = try loadArrays(
            url: fixtures.appending(path: "tiny_condition_ref.safetensors"))
        guard let hidden = reference["hidden_states"], let expected = reference["condition"] else {
            Issue.record("tiny_condition_ref missing tensors")
            return
        }
        let actual = encoder(hidden)
        eval(actual)
        #expect(actual.shape == expected.shape)
        #expect(cosine(actual, expected) > 0.999)
        #expect(allClose(actual, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    @Test func officialMatchesPythonReference() throws {
        guard let root = repoWeightsRoot() else {
            return
        }
        let fixtures = try fixtureDirectory()
        let config = try Music3Config.fromConverted(root: root)
        let encoder = ConditionEncoder(config)
        try WeightLoader.load(module: encoder, from: root.appending(path: "condition_encoder"))
        let reference = try loadArrays(
            url: fixtures.appending(path: "official_condition_ref.safetensors"))
        guard let hidden = reference["hidden_states"], let expected = reference["condition"] else {
            Issue.record("official_condition_ref missing tensors")
            return
        }
        let actual = encoder(hidden.asType(.bfloat16)).asType(.float32)
        eval(actual)
        #expect(actual.shape == expected.shape)
        #expect(cosine(actual, expected) > 0.999)
        #expect(allClose(actual, expected, rtol: 2e-2, atol: 2e-2).item(Bool.self))
    }
}

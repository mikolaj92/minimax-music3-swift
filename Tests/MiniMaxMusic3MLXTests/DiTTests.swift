import Foundation
import MLX
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct DiTTests {
    @Test func tinyMatchesPythonReference() throws {
        let fixtures = try fixtureDirectory()
        let transformer = FlowMatchingTransformer(Music3Config.tiny())
        try WeightLoader.load(
            module: transformer,
            file: fixtures.appending(path: "tiny_dit.safetensors")
        )
        let reference = try loadArrays(url: fixtures.appending(path: "tiny_dit_ref.safetensors"))
        guard let latents = reference["latents"],
            let timestep = reference["timestep"],
            let condition = reference["condition"],
            let expected = reference["velocity"]
        else {
            Issue.record("tiny_dit_ref missing tensors")
            return
        }
        let actual = transformer(latents, timestep, condition)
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
        let transformer = FlowMatchingTransformer(config)
        try WeightLoader.load(module: transformer, from: root.appending(path: "transformer"))
        let reference = try loadArrays(url: fixtures.appending(path: "official_dit_ref.safetensors"))
        guard let latents = reference["latents"],
            let timestep = reference["timestep"],
            let condition = reference["condition"],
            let expected = reference["velocity"]
        else {
            Issue.record("official_dit_ref missing tensors")
            return
        }
        let actual = transformer(
            latents.asType(.bfloat16),
            timestep.asType(.bfloat16),
            condition.asType(.bfloat16)
        ).asType(.float32)
        eval(actual)
        #expect(actual.shape == expected.shape)
        let score = cosine(actual, expected)
        let diff = MLX.abs(actual - expected)
        #expect(score > 0.999)
        #expect(diff.mean().item(Float.self) < 0.03)
        #expect(diff.max().item(Float.self) < 0.2)
    }
}

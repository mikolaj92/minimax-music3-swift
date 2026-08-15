import Foundation
import MLX
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct DepthTests {
    @Test func tinyMatchesPythonReference() throws {
        let fixtures = try fixtureDirectory()
        let depth = RVQDepthDecoder(Music3Config.tiny())
        try WeightLoader.load(module: depth, file: fixtures.appending(path: "tiny_depth.safetensors"))
        let reference = try loadArrays(url: fixtures.appending(path: "tiny_depth_ref.safetensors"))
        guard let embeds = reference["inputs_embeds"], let expected = reference["hidden"] else {
            Issue.record("tiny_depth_ref missing tensors")
            return
        }
        let actual = depth(embeds)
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
        let depth = RVQDepthDecoder(config)
        try WeightLoader.load(module: depth, from: root.appending(path: "rvq_depth_decoder"))
        let reference = try loadArrays(
            url: fixtures.appending(path: "official_depth_ref.safetensors"))
        guard let embeds = reference["inputs_embeds"], let expected = reference["hidden"] else {
            Issue.record("official_depth_ref missing tensors")
            return
        }
        let actual = depth(embeds.asType(.bfloat16)).asType(.float32)
        eval(actual)
        #expect(actual.shape == expected.shape)
        #expect(cosine(actual, expected) > 0.999)
        let diff = MLX.abs(actual - expected)
        #expect(diff.mean().item(Float.self) < 0.03)
    }
}

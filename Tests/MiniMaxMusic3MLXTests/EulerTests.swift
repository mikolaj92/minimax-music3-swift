import Foundation
import MLX
import MLXRandom
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct EulerTests {
    @Test func sigmaScheduleStartsAtZeroAndEndsAtOne() {
        let sigmas = makeSigmaSchedule(numInferenceSteps: 4)
        #expect(sigmas.first == 0)
        #expect(sigmas.last == 1)
        #expect(sigmas == [0, 0.25, 0.5, 0.75, 1])
    }

    @Test func eulerStepMatchesSigmaDeltaTimesVelocity() {
        let sample = MLXArray.ones([1, 4, 6])
        let velocity = MLXArray.full([1, 4, 6], values: MLXArray(2))
        let out = eulerStep(sample, velocity: velocity, sigma: 1, sigmaNext: 0.5)
        eval(out)
        let expected = 1 + (0.5 - 1) * 2
        #expect(allClose(out, MLXArray.full([1, 4, 6], values: MLXArray(expected))).item(Bool.self))
    }

    @Test func guidedVelocityIsUncondPlusScaleDelta() {
        let cond = MLXArray([Float(3)])
        let uncond = MLXArray([Float(1)])
        let out = guidedVelocity(cond, uncond: uncond, scale: 1.7)
        eval(out)
        #expect(abs(out.item(Float.self) - (1 + 1.7 * 2)) < 1e-5)
    }

    @Test func tinyOneStepMovesSampleAndPreservesShape() throws {
        let fixtures = try fixtureDirectory()
        let config = Music3Config.tiny()
        let encoder = ConditionEncoder(config)
        try WeightLoader.load(
            module: encoder, file: fixtures.appending(path: "tiny_condition.safetensors"))
        let transformer = FlowMatchingTransformer(config)
        try WeightLoader.load(
            module: transformer, file: fixtures.appending(path: "tiny_dit.safetensors"))
        let reference = try loadArrays(
            url: fixtures.appending(path: "tiny_condition_ref.safetensors"))
        guard let hidden = reference["hidden_states"] else {
            Issue.record("missing hidden_states")
            return
        }
        let condition = encoder(hidden)
        let latents = MLXRandom.normal([1, config.ditInChannels, condition.dim(1)])
        let (out, _) = denoiseChunk(
            transformer,
            latents: latents,
            condition: condition,
            numInferenceSteps: 1,
            guidanceScale: 1.7
        )
        eval(out)
        #expect(out.shape == latents.shape)
        #expect(isFinite(out).all().item(Bool.self))
        #expect(MLX.abs(out - latents).sum().item(Float.self) > 0)
    }
}

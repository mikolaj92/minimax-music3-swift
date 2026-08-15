import Foundation
import MLX

public func makeSigmaSchedule(numInferenceSteps: Int) -> [Float] {
    precondition(numInferenceSteps >= 1, "numInferenceSteps must be >= 1")
    let start: Float = 1
    let stop = 1 / Float(numInferenceSteps)
    var raw = [Float]()
    raw.reserveCapacity(numInferenceSteps)
    if numInferenceSteps == 1 {
        raw.append(start)
    } else {
        let denom = Float(numInferenceSteps - 1)
        for index in 0..<numInferenceSteps {
            raw.append(start + (stop - start) * Float(index) / denom)
        }
    }
    return raw.map { 1 - $0 } + [1]
}

public func guidedVelocity(_ cond: MLXArray, uncond: MLXArray, scale: Float = ditCFGScale) -> MLXArray
{
    uncond + scale * (cond - uncond)
}

public func eulerStep(_ sample: MLXArray, velocity: MLXArray, sigma: Float, sigmaNext: Float)
    -> MLXArray
{
    sample + (sigmaNext - sigma) * velocity
}

public func denoiseChunk(
    _ transformer: FlowMatchingTransformer,
    latents: MLXArray,
    condition: MLXArray,
    numInferenceSteps: Int = 30,
    guidanceScale: Float = ditCFGScale,
    previousLatent: MLXArray? = nil,
    previousCondition: MLXArray? = nil,
    progress: ((Int, Int) -> Void)? = nil
) -> (MLXArray, MLXArray) {
    var condition = condition
    var overlap = 0
    if let previousLatent, let previousCondition {
        overlap = min(previousLatent.dim(-1), condition.dim(1))
        if overlap > 0 {
            condition = concatenated(
                [previousCondition[0..., ..<overlap], condition[0..., overlap...]],
                axis: 1
            )
        }
    }
    let sigmas = makeSigmaSchedule(numInferenceSteps: numInferenceSteps)
    var x = latents
    let noisePrompt = overlap > 0 ? x[.ellipsis, ..<overlap] : nil
    let zeros = MLXArray.zeros(like: condition)
    for step in 0..<numInferenceSteps {
        let sigma = sigmas[step]
        let sigmaNext = sigmas[step + 1]
        if overlap > 0, let noisePrompt, let previousLatent {
            let blend =
                (1.0 - (1.0 - 1e-6) * sigma) * noisePrompt
                + sigma * previousLatent[.ellipsis, ..<overlap]
            x = concatenated([blend, x[.ellipsis, overlap...]], axis: -1)
        }
        let t = MLXArray.full([x.dim(0)], values: MLXArray(sigma), dtype: x.dtype)
        let condV = transformer(x, t, condition)
        let velocity: MLXArray
        if guidanceScale == 1 {
            velocity = condV
        } else {
            let uncondV = transformer(x, t, zeros)
            velocity = guidedVelocity(condV, uncond: uncondV, scale: guidanceScale)
        }
        x = eulerStep(x, velocity: velocity, sigma: sigma, sigmaNext: sigmaNext)
        eval(x)
        progress?(step + 1, numInferenceSteps)
    }
    if overlap > 0, let previousLatent {
        x = concatenated([previousLatent[.ellipsis, ..<overlap], x[.ellipsis, overlap...]], axis: -1)
        eval(x)
    }
    return (x, condition)
}

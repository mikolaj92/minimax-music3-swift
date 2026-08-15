import Foundation
import MLX
import Tokenizers

public struct Music3Tokenizer: Sendable {
    let tokenizer: any Tokenizer

    public init(directory: URL) async throws {
        self.tokenizer = try await AutoTokenizer.from(modelFolder: directory)
    }

    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    public func encodePair(_ text: String, config: Music3Config) -> MLXArray {
        let ids = encode(text)
        let cond = MLXArray(ids.map { Int32($0) }).reshaped([1, ids.count])
        var uncond = Array(ids)
        if uncond.count > 3 {
            for index in 1..<(uncond.count - 2) {
                uncond[index] = config.audioCFGTokenID
            }
        }
        let uncondArray = MLXArray(uncond.map { Int32($0) }).reshaped([1, uncond.count])
        return concatenated([cond, uncondArray], axis: 0)
    }
}

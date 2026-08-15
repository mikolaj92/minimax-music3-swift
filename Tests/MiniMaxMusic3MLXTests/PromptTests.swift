import Foundation
import MLX
import Testing

@testable import MiniMaxMusic3MLX

struct PromptRef: Decodable {
    var lyrics: String
    var caption: String
    var prompt: String
    var cleanCaption: String
    var normalizeLyrics: String
    var ids: [[Int]]

    enum CodingKeys: String, CodingKey {
        case lyrics, caption, prompt, ids
        case cleanCaption = "clean_caption"
        case normalizeLyrics = "normalize_lyrics"
    }
}

@Suite struct PromptTests {
    @Test func assembleMatchesPythonReference() throws {
        let ref = try loadPromptRef()
        #expect(cleanCaption(ref.caption) == ref.cleanCaption)
        #expect(normalizeLyrics(ref.lyrics) == ref.normalizeLyrics)
        #expect(assemblePrompt(caption: ref.caption, lyrics: ref.lyrics) == ref.prompt)
    }

    @Test func tokenizerMatchesPythonIds() async throws {
        guard let tokDir = repoWeightsRoot()?.appending(path: "tokenizer") else {
            return
        }
        let ref = try loadPromptRef()
        let tokenizer = try await Music3Tokenizer(directory: tokDir)
        let ids = tokenizer.encodePair(ref.prompt, config: Music3Config())
        eval(ids)
        #expect(ids.shape == [2, ref.ids[0].count])
        let cond = ids[0].asArray(Int32.self).map(Int.init)
        let uncond = ids[1].asArray(Int32.self).map(Int.init)
        #expect(cond == ref.ids[0])
        #expect(uncond == ref.ids[1])
    }
}

private func loadPromptRef() throws -> PromptRef {
    let url = try fixtureDirectory().appending(path: "prompt_ref.json")
    return try JSONDecoder().decode(PromptRef.self, from: Data(contentsOf: url))
}

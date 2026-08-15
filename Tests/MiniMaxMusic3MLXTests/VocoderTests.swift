import Foundation
import MLX
import MLXRandom
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct VocoderTests {
    @Test func tinyDecodeIsStereoAndNotSilent() {
        let config = Music3Config.tiny()
        let vocoder = Vocoder(config)
        eval(vocoder)
        let latents = MLXRandom.normal([1, config.ditInChannels, 4])
        let audio = vocoder(latents)
        eval(audio)
        #expect(audio.shape[0] == 1)
        #expect(audio.shape[1] == 2)
        #expect(audio.shape[2] > 0)
        #expect(isFinite(audio).all().item(Bool.self))
        #expect(MLX.abs(audio).max().item(Float.self) > 0)
    }

    @Test func tinyMatchesPythonReference() throws {
        let fixtures = try fixtureDirectory()
        let vocoder = Vocoder(Music3Config.tiny())
        try WeightLoader.load(
            module: vocoder,
            file: fixtures.appending(path: "tiny_vocoder.safetensors")
        )
        let reference = try loadArrays(url: fixtures.appending(path: "tiny_ref.safetensors"))
        guard let latents = reference["latents"], let expected = reference["audio"] else {
            Issue.record("tiny_ref.safetensors missing latents/audio")
            return
        }
        let audio = vocoder(latents)
        eval(audio)
        #expect(audio.shape == expected.shape)
        #expect(cosine(audio, expected) > 0.999)
        #expect(allClose(audio, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    @Test func officialMatchesPythonReference() throws {
        guard let root = repoWeightsRoot() else {
            return
        }
        let fixtures = try fixtureDirectory()
        let config = try Music3Config.fromConverted(root: root)
        let vocoder = Vocoder(config)
        try WeightLoader.load(module: vocoder, from: root.appending(path: "vocoder"))
        let reference = try loadArrays(url: fixtures.appending(path: "official_ref.safetensors"))
        guard let latents = reference["latents"], let expected = reference["audio"] else {
            Issue.record("official_ref.safetensors missing latents/audio")
            return
        }
        let audio = vocoder(latents.asType(.bfloat16))
        eval(audio)
        let actual = audio.asType(.float32)
        #expect(actual.shape == expected.shape)
        #expect(cosine(actual, expected) > 0.999)
        #expect(allClose(actual, expected, rtol: 2e-2, atol: 2e-2).item(Bool.self))
    }

    @Test func writesStereoWAV() throws {
        let config = Music3Config.tiny()
        let vocoder = Vocoder(config)
        eval(vocoder)
        let audio = vocoder(MLXRandom.normal([1, config.ditInChannels, 4]))
        eval(audio)
        let url = FileManager.default.temporaryDirectory.appending(path: "minimax-vocoder-test.wav")
        try WAV.write(url: url, audio: audio, sampleRate: config.samplingRate)
        let data = try Data(contentsOf: url)
        #expect(data.count > 44)
        #expect(String(data: data.prefix(4), encoding: .ascii) == "RIFF")
    }
}

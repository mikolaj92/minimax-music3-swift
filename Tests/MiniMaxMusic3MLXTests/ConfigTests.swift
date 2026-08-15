import Foundation
import Testing

@testable import MiniMaxMusic3MLX

@Suite struct ConfigTests {
    @Test func tinyMatchesPythonContract() {
        let config = Music3Config.tiny()
        #expect(config.ditInChannels == 16)
        #expect(config.vocoderHiddenDim == 32)
        #expect(config.vocoderUpsamplingRatios == [4, 2])
        #expect(config.residualCodebooks == 7)
    }

    @Test func officialConfigFromConvertedWeights() throws {
        guard let root = repoWeightsRoot() else {
            return
        }
        let config = try Music3Config.fromConverted(root: root)
        #expect(config.hiddenSize == 4096)
        #expect(config.ditInChannels == 128)
        #expect(config.vocoderInputDim == 1024)
        #expect(config.vocoderHiddenDim == 1536)
        #expect(config.vocoderUpsamplingRatios == [8, 8, 4, 2])
        #expect(config.samplingRate == 44_100)
        #expect(Music3Config.quantization(at: root) == nil)
    }

    @Test func downloadReadinessChecksRequiredFiles() {
        #expect(!ModelDownload.isReady(at: URL(fileURLWithPath: "/tmp/does-not-exist")))
        if let root = repoWeightsRoot(relative: "weights/mlx-4bit") {
            #expect(ModelDownload.isReady(at: root))
        }
    }
}

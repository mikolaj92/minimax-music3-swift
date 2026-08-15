import Foundation
import MLX

public enum WAVError: Error, LocalizedError {
    case badShape([Int])

    public var errorDescription: String? {
        switch self {
        case .badShape(let shape):
            "Expected stereo audio [B, 2, T] or [2, T], got \(shape)"
        }
    }
}

public enum WAV {
    public static func write(url: URL, audio: MLXArray, sampleRate: Int) throws {
        let samples = try pcm16(from: audio)
        let channels = 2
        var data = Data()
        data.append(contentsOf: Array("RIFF".utf8))
        data.append(u32(0))
        data.append(contentsOf: Array("WAVE".utf8))
        data.append(contentsOf: Array("fmt ".utf8))
        data.append(u32(16))
        data.append(u16(1))
        data.append(u16(UInt16(channels)))
        data.append(u32(UInt32(sampleRate)))
        data.append(u32(UInt32(sampleRate * channels * 2)))
        data.append(u16(UInt16(channels * 2)))
        data.append(u16(16))
        data.append(contentsOf: Array("data".utf8))
        data.append(u32(UInt32(samples.count * 2)))
        for sample in samples {
            var value = sample.littleEndian
            withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
        }
        let fileSize = UInt32(data.count - 8)
        data.replaceSubrange(4..<8, with: u32(fileSize))
        try data.write(to: url, options: .atomic)
    }

    static func pcm16(from audio: MLXArray) throws -> [Int16] {
        var wave = audio.asType(.float32)
        switch wave.ndim {
        case 3:
            guard wave.dim(1) == 2 else { throw WAVError.badShape(wave.shape) }
            wave = wave[0]
        case 2:
            guard wave.dim(0) == 2 else { throw WAVError.badShape(wave.shape) }
        default:
            throw WAVError.badShape(wave.shape)
        }
        eval(wave)
        let frames = wave.dim(1)
        let left = wave[0].asArray(Float.self)
        let right = wave[1].asArray(Float.self)
        var samples = [Int16]()
        samples.reserveCapacity(frames * 2)
        for index in 0..<frames {
            samples.append(quantize(left[index]))
            samples.append(quantize(right[index]))
        }
        return samples
    }

    static func quantize(_ sample: Float) -> Int16 {
        let clipped = min(max(sample, -1), 1)
        return Int16((clipped * 32767).rounded())
    }

    static func u16(_ value: UInt16) -> Data {
        var value = value.littleEndian
        return Data(bytes: &value, count: 2)
    }

    static func u32(_ value: UInt32) -> Data {
        var value = value.littleEndian
        return Data(bytes: &value, count: 4)
    }
}

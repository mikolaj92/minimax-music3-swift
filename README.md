# MiniMax Music 3 Swift

Swift/MLX package for [MiniMaxAI/MiniMax-Music3](https://huggingface.co/MiniMaxAI/MiniMax-Music3) on Apple Silicon.

Pipeline: Qwen3 global AR → RVQ depth decoder → fused hidden-state condition → Euler DiT → DAC vocoder → stereo WAV (44.1 kHz).

## SPM

```swift
dependencies: [
    .package(url: "https://github.com/mikolaj92/minimax-music3-swift", from: "0.1.0")
]
```

```swift
.product(name: "MiniMaxMusic3MLX", package: "minimax-music3-swift")
```

Weights are not in this repo. Download `mikoy92/MiniMax-Music3-MLX-4bit` from Hugging Face (or call `ModelDownload.download`).

## CLI

```bash
swift build -c release --product minimax-generate
.swift/build/release/minimax-generate <weights> <duration> <steps> <out.wav>
```

## License

Inference code is Apache-2.0. MiniMax-Music3 **weights** remain under the [MiniMax-Music3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-Music3). See `NOTICE`.

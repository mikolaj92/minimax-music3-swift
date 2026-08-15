// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "MiniMaxMusic3MLX",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "MiniMaxMusic3MLX", targets: ["MiniMaxMusic3MLX"]),
        .executable(name: "minimax-generate", targets: ["GenerateCLI"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.31.6")),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.0.0"),
    ],
    targets: [
        .target(
            name: "MiniMaxMusic3MLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "GenerateCLI",
            dependencies: ["MiniMaxMusic3MLX"]
        ),
        .testTarget(
            name: "MiniMaxMusic3MLXTests",
            dependencies: [
                "MiniMaxMusic3MLX"
            ],
            resources: [
                .copy("Fixtures")
            ]
        ),
    ]
)

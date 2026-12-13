// swift-tools-version: 6.4
// Package.swift - d3.1-nano (vllm-sr, Decision 3.0) multimodal decision model for Apple Silicon (MLX)
// Copyright 2026 Vincent Gourbin

import PackageDescription

let package = Package(
    name: "D3Swift",
    platforms: [.macOS(.v15), .iOS(.v27)],
    products: [
        // MARK: - Libraries
        /// Configuration, weights, Qwen3.5 text and vision towers, code readout, prompts and the System One API.
        .library(name: "D3Core", targets: ["D3Core"]),
        // MARK: - CLI Tools
        .executable(name: "d3", targets: ["D3CLI"]),
    ],
    dependencies: [
        // Lower bound: host apps (Fluxforge Studio) pin 0.31.6 exact. The full real-weight run was done on the
        // versions listed in docs/Benchmarks.md; widen the upper bound only after that run on the new version.
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.31.6"..<"0.34.0"),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.8.2"),
        // Tokenizers only (tokenizer.json of the checkpoint).
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.3"),
    ],
    targets: [
        // MARK: - Libraries
        .target(
            name: "D3Core",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        // MARK: - CLI Tools
        .executableTarget(
            name: "D3CLI",
            dependencies: [
                "D3Core",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        // MARK: - Tests
        .testTarget(
            name: "D3Tests",
            dependencies: ["D3Core"],
            resources: [.copy("Fixtures")]
        ),
    ]
)

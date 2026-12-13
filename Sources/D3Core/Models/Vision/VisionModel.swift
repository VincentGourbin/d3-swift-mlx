// VisionModel.swift - the Qwen3.5 vision tower (0.33 B): patches -> 24 ViT blocks -> 2 x 2 merger -> 2048
// Copyright 2026 Vincent Gourbin
//
// Port of `Qwen3_5VisionModel` and its blocks (transformers 5.17.0, Apache-2.0), with d3's linear patch
// embedding (`linearize_patch_embed`, d3_runtime.py: the Conv3d whose kernel equals its stride is the matrix
// product of each flattened (C, T, P, P) patch). Attention is bidirectional within each frame group
// (`cu_seqlens`: one segment per image, one per temporal patch of a video).

import Foundation
import MLX
import MLXFast
import MLXNN

struct VisionGrid: Sendable, Equatable {
    /// Temporal patches, patch rows, patch columns (before the 2 x 2 merge).
    let t: Int, h: Int, w: Int
    var patches: Int { t * h * w }
    func tokens(merge: Int) -> Int { patches / (merge * merge) }
}

final class VisionBlock {
    let norm1W: MLXArray, norm1B: MLXArray, norm2W: MLXArray, norm2B: MLXArray
    let qkv: Dense, proj: Dense, fc1: Dense, fc2: Dense

    init(_ store: WeightStore, _ p: String) throws {
        norm1W = try store.take("\(p).norm1.weight"); norm1B = try store.take("\(p).norm1.bias")
        norm2W = try store.take("\(p).norm2.weight"); norm2B = try store.take("\(p).norm2.bias")
        qkv = try store.dense("\(p).attn.qkv", bias: true)
        proj = try store.dense("\(p).attn.proj", bias: true)
        fc1 = try store.dense("\(p).mlp.linear_fc1", bias: true)
        fc2 = try store.dense("\(p).mlp.linear_fc2", bias: true)
    }

    var arrays: [MLXArray] { [norm1W, norm1B, norm2W, norm2B] + [qkv, proj, fc1, fc2].flatMap(\.arrays) }

    func callAsFunction(_ x: MLXArray, heads: Int, cos: MLXArray, sin: MLXArray, segments: [(start: Int, count: Int, length: Int)]) -> MLXArray {
        let n = x.dim(0)
        let qkvOut = qkv(MLXFast.layerNorm(x, weight: norm1W, bias: norm1B, eps: 1e-6)).reshaped([n, 3, heads, -1])
        let q = VisionModel.rotate(qkvOut[0..., 0], cos: cos, sin: sin)
        let k = VisionModel.rotate(qkvOut[0..., 1], cos: cos, sin: sin)
        let v = qkvOut[0..., 2]
        let scale = Float(pow(Double(q.dim(-1)), -0.5))
        // Runs of equal-length segments attend as one batch, each segment only to itself.
        let outputs = segments.map { s -> MLXArray in
            let range = s.start ..< s.start + s.count * s.length
            func shaped(_ t: MLXArray) -> MLXArray { t[range].reshaped([s.count, s.length, heads, -1]).transposed(0, 2, 1, 3) }
            let o = MLXFast.scaledDotProductAttention(queries: shaped(q), keys: shaped(k), values: shaped(v), scale: scale, mask: .none)
            return o.transposed(0, 2, 1, 3).reshaped([s.count * s.length, -1])
        }
        let attended = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
        let h = x + proj(attended)
        return h + fc2(geluApproximate(fc1(MLXFast.layerNorm(h, weight: norm2W, bias: norm2B, eps: 1e-6))))
    }
}

final class VisionModel {
    let config: VisionConfiguration
    let patchEmbed: Dense   // [1024, C * T * P * P]
    let posEmbed: MLXArray  // [2304, 1024]
    let blocks: [VisionBlock]
    let mergerNormW: MLXArray, mergerNormB: MLXArray
    let mergerFC1: Dense, mergerFC2: Dense

    init(_ store: WeightStore, _ c: VisionConfiguration) throws {
        config = c
        let w = try store.take("visual.patch_embed.proj.weight")
        patchEmbed = Dense(weight: w.reshaped([w.dim(0), -1]), bias: try store.take("visual.patch_embed.proj.bias"))
        posEmbed = try store.take("visual.pos_embed.weight")
        blocks = try (0 ..< c.depth).map { try VisionBlock(store, "visual.blocks.\($0)") }
        mergerNormW = try store.take("visual.merger.norm.weight")
        mergerNormB = try store.take("visual.merger.norm.bias")
        mergerFC1 = try store.dense("visual.merger.linear_fc1", bias: true)
        mergerFC2 = try store.dense("visual.merger.linear_fc2", bias: true)
    }

    var parts: [[MLXArray]] {
        [patchEmbed.arrays + [posEmbed, mergerNormW, mergerNormB] + mergerFC1.arrays + mergerFC2.arrays]
            + blocks.map(\.arrays)
    }

    /// `x * cos + rotate_half(x) * sin` in float32, cast back (`apply_rotary_pos_emb_vision`).
    static func rotate(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let f = x.asType(.float32), half = f.dim(-1) / 2
        let rotated = concatenated([-f[.ellipsis, half...], f[.ellipsis, ..<half]], axis: -1)
        return (f * cos + rotated * sin).asType(x.dtype)
    }

    /// `pixels [N, C*T*P*P]` (float32, the processor's patches) of `grids` -> merged features
    /// `[N / 4, 2048]`, in the order the grids are given.
    func callAsFunction(_ pixels: MLXArray, grids: [VisionGrid]) -> MLXArray {
        let layout = VisionLayout(grids: grids, config: config)
        // The working dtype from an unquantized tensor (a quantized weight would be uint32: MLX-009).
        var h = patchEmbed(pixels.asType(posEmbed.dtype))
        let taps = posEmbed[layout.taps.reshaped([-1])].reshaped([layout.count, 4, -1])
        h = h + (taps * layout.weights.expandedDimensions(axis: -1)).sum(axis: 1).asType(h.dtype)
        let (cos, sin) = layout.rotary(theta: config.ropeTheta, headDim: config.headDim)
        for block in blocks {
            h = block(h, heads: config.numHeads, cos: cos, sin: sin, segments: layout.segments)
        }
        let merged = MLXFast.layerNorm(h, weight: mergerNormW, bias: mergerNormB, eps: 1e-6)
            .reshaped([-1, config.hiddenSize * config.spatialMergeSize * config.spatialMergeSize])
        return mergerFC2(gelu(mergerFC1(merged)))
    }
}

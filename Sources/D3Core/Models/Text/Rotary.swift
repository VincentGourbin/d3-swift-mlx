// Rotary.swift - interleaved multimodal RoPE of the Qwen3.5 text tower, on the first 64 of 256 dimensions
// Copyright 2026 Vincent Gourbin
//
// Port of `Qwen3_5TextRotaryEmbedding` and `apply_rotary_pos_emb` (transformers 5.17.0, Apache-2.0). Each
// token has three positions (t, h, w); frequency pair i takes the h position when i % 3 == 1 and i < 33, the
// w position when i % 3 == 2 and i < 30, else the t position (`mrope_section` [11, 11, 10], interleaved).
// For text the three positions are equal and this is plain 1-D RoPE. Angles in float32, cos and sin cast to
// the activation dtype, rotation `x * cos + rotate_half(x) * sin` on the rotary part, the rest passed through.

import Foundation
import MLX

enum Rotary {
    /// cos and sin `[B, 1, L, rotaryDim]` for one batch of positions.
    struct Table {
        let cos: MLXArray
        let sin: MLXArray
        let rotaryDim: Int

        func apply(_ x: MLXArray) -> MLXArray {
            let rot = x[.ellipsis, ..<rotaryDim], pass = x[.ellipsis, rotaryDim...]
            let half = rotaryDim / 2
            let rotated = concatenated([-rot[.ellipsis, half...], rot[.ellipsis, ..<half]], axis: -1)
            return concatenated([rot * cos + rotated * sin, pass], axis: -1)
        }
    }

    /// Which axis (0 t, 1 h, 2 w) each frequency pair reads.
    static func axes(pairs: Int, section: [Int]) -> [Int32] {
        (0 ..< pairs).map { i in
            if i % 3 == 1, i < section[1] * 3 { return 1 }
            if i % 3 == 2, i < section[2] * 3 { return 2 }
            return 0
        }
    }

    /// `positions [3, B, L]` (Int32) -> the cos / sin table in `dtype`.
    static func table(positions: MLXArray, config c: TextConfiguration, dtype: DType) -> Table {
        let dim = c.rotaryDim, pairs = dim / 2
        let exponents = MLXArray(stride(from: 0, to: dim, by: 2).map { Float($0) / Float(dim) })
        let invFreq = 1 / MLX.pow(MLXArray(Float(c.ropeTheta)), exponents)  // [pairs], float32
        let picked = positions[MLXArray(axes(pairs: pairs, section: c.mropeSection))]  // [pairs, B, L]
        let freqs = picked.asType(.float32).transposed(1, 2, 0) * invFreq  // [B, L, pairs]
        let angles = concatenated([freqs, freqs], axis: -1).expandedDimensions(axis: 1)  // [B, 1, L, dim]
        return Table(cos: MLX.cos(angles).asType(dtype), sin: MLX.sin(angles).asType(dtype), rotaryDim: dim)
    }

    /// Text positions `start ..< start + length` on all three axes, for `batch` rows.
    static func textPositions(start: Int, length: Int, batch: Int = 1) -> MLXArray {
        let ramp = MLXArray(Int32(start) ..< Int32(start + length)).reshaped([1, 1, length])
        return broadcast(ramp, to: [3, batch, length])
    }
}

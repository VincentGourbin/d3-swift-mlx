// VisionLayout.swift - per-patch positions of the vision tower: learned-table taps, rotary angles, segments
// Copyright 2026 Vincent Gourbin
//
// Port of `get_vision_interpolation_indices_and_weights` (bilinear, align_corners=True), `get_vision_position_ids`
// and `get_vision_cu_seqlens` (transformers 5.17.0 vision_utils.py, Apache-2.0). Patches come in 2 x 2
// merge-block order (block row, block column, row in block, column in block), each frame of a grid in turn.

import Foundation
import MLX

struct VisionLayout {
    let count: Int
    /// `[N, 4]` indices into the 48 x 48 learned table and their bilinear weights (float32).
    let taps: MLXArray
    let weights: MLXArray
    /// `[N]` patch row and column, for the axial rotary angles.
    let rows: [Int32]
    let cols: [Int32]
    /// Attention segments: runs of `count` consecutive segments of `length` patches starting at `start`.
    let segments: [(start: Int, count: Int, length: Int)]

    init(grids: [VisionGrid], config: VisionConfiguration) {
        let side = config.gridPerSide, merge = config.spatialMergeSize
        var taps: [Int32] = [], weights: [Float] = [], rows: [Int32] = [], cols: [Int32] = []
        var segments: [(start: Int, count: Int, length: Int)] = []
        var at = 0
        for g in grids {
            // One frame's patches in merge-block order.
            var frame: [(Int, Int)] = []
            for br in 0 ..< g.h / merge {
                for bc in 0 ..< g.w / merge {
                    for ir in 0 ..< merge { for ic in 0 ..< merge { frame.append((br * merge + ir, bc * merge + ic)) } }
                }
            }
            let hTaps = frame.map { Self.axisTaps(index: $0.0, size: g.h, side: side) }
            let wTaps = frame.map { Self.axisTaps(index: $0.1, size: g.w, side: side) }
            for _ in 0 ..< g.t {
                for (n, (r, c)) in frame.enumerated() {
                    let (hi, hw) = hTaps[n], (wi, ww) = wTaps[n]
                    for a in 0 ..< 2 {
                        for b in 0 ..< 2 {
                            taps.append(Int32(hi[a] * side + wi[b]))
                            weights.append(hw[a] * ww[b])
                        }
                    }
                    rows.append(Int32(r))
                    cols.append(Int32(c))
                }
            }
            let length = g.h * g.w
            if let last = segments.last, last.length == length, last.start + last.count * last.length == at {
                segments[segments.count - 1].count += g.t
            } else {
                segments.append((at, g.t, length))
            }
            at += g.patches
        }
        count = at
        self.taps = MLXArray(taps).reshaped([at, 4])
        self.weights = MLXArray(weights).reshaped([at, 4])
        self.rows = rows
        self.cols = cols
        self.segments = segments
    }

    /// The two bilinear taps of target `index` on an axis of `size` patches, from a `side`-long table
    /// (`align_corners=True`: `src = index * (side - 1) / max(size - 1, 1)`), weights in float32.
    static func axisTaps(index: Int, size: Int, side: Int) -> ([Int], [Float]) {
        let src = Float(index) * Float(side - 1) / Float(max(size - 1, 1))
        let floor = src.rounded(.down)
        let raw = [Int(floor), Int(floor) + 1]
        let taps = raw.map { min(max($0, 0), side - 1) }
        let weights = (0 ..< 2).map { max(0, 1 - abs(src - floor - Float($0))) }
        return (taps, weights)
    }

    /// cos and sin `[N, 1, headDim]` (float32): 16 frequencies on the row, 16 on the column, twice.
    func rotary(theta: Double, headDim: Int) -> (MLXArray, MLXArray) {
        let spatial = headDim / 2
        let exponents = MLXArray(stride(from: 0, to: spatial, by: 2).map { Float($0) / Float(spatial) })
        let invFreq = 1 / MLX.pow(MLXArray(Float(theta)), exponents)
        let fr = MLXArray(rows).asType(.float32).expandedDimensions(axis: -1) * invFreq
        let fc = MLXArray(cols).asType(.float32).expandedDimensions(axis: -1) * invFreq
        let hw = concatenated([fr, fc], axis: -1)
        let angles = concatenated([hw, hw], axis: -1).expandedDimensions(axis: 1)
        return (MLX.cos(angles), MLX.sin(angles))
    }
}

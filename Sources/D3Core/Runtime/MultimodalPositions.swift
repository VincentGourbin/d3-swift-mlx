// MultimodalPositions.swift - 3-D rotary positions of a prompt with images and videos, and their features
// Copyright 2026 Vincent Gourbin
//
// Port of `Qwen3_5Model.get_rope_index` / `get_vision_position_ids` (transformers 5.17.0, Apache-2.0) and of
// d3's `image_embeddings` / `_video_state` (d3_runtime.py, vllm-sr/d3.1-nano @ 2235850, Apache-2.0). Text runs
// count up on all three axes; each run of image (or video-frame) tokens takes positions (start + t, start + row,
// start + col) on its merged grid, then the count moves on by max(rows, cols). Each temporal patch of a video is
// its own grid (the timestamps separate them).

import Foundation
import MLX

enum MultimodalPositions {
    /// `[3, 1, L]` Int32 positions of `ids` (the state block, media expanded).
    static func compute(ids: [Int], media: ProcessedMedia, configuration: ModelConfiguration) -> MLXArray {
        let merge = configuration.vision.spatialMergeSize
        var grids: [Int: [VisionGrid]] = [
            1: media.images.map(\.grid),
            2: media.videos.flatMap { v in Array(repeating: VisionGrid(t: 1, h: v.grid.h, w: v.grid.w), count: v.grid.t) },
        ]
        func type(_ id: Int) -> Int {
            id == configuration.imageTokenID ? 1 : id == configuration.videoTokenID ? 2 : 0
        }
        var t: [Int32] = [], h: [Int32] = [], w: [Int32] = []
        var current = 0, i = 0
        while i < ids.count {
            let kind = type(ids[i])
            var j = i
            while j < ids.count, type(ids[j]) == kind { j += 1 }
            if kind == 0 {
                for k in 0 ..< j - i { let p = Int32(current + k); t.append(p); h.append(p); w.append(p) }
                current += j - i
            } else {
                // A run of pads may hold several grids only if two media touch; consume grids until the run ends.
                var remaining = j - i
                while remaining > 0, let grid = grids[kind]?.first {
                    grids[kind]!.removeFirst()
                    let gh = grid.h / merge, gw = grid.w / merge
                    for tt in 0 ..< grid.t {
                        for r in 0 ..< gh {
                            for c in 0 ..< gw {
                                t.append(Int32(current + tt)); h.append(Int32(current + r)); w.append(Int32(current + c))
                            }
                        }
                    }
                    remaining -= grid.t * gh * gw
                    current += max(grid.h, grid.w) / merge
                }
            }
            i = j
        }
        return MLXArray(t + h + w).reshaped([3, 1, ids.count])
    }
}

extension D3Runtime {
    /// The state block's embeddings with each image's and video's vision features in place of its pads.
    func insertMedia(_ media: ProcessedMedia, ids: [Int], embeddings: MLXArray) throws -> MLXArray {
        let patchSize = model.configuration.vision.inChannels * model.configuration.vision.temporalPatchSize
            * model.configuration.vision.patchSize * model.configuration.vision.patchSize
        let tower = try model.vision()
        func features(_ items: [Patches]) -> MLXArray? {
            guard !items.isEmpty else { return nil }
            let pixels = MLXArray(items.flatMap(\.values)).reshaped([-1, patchSize])
            return tower(pixels, grids: items.map(\.grid)).asType(embeddings.dtype)
        }
        let imageFeatures = features(media.images), videoFeatures = features(media.videos)
        let text = embeddings[0]
        let length = ids.count
        var index = [Int32](), image = 0, video = 0
        let imageBase = length, videoBase = length + (imageFeatures?.dim(0) ?? 0)
        for (n, id) in ids.enumerated() {
            if id == model.configuration.imageTokenID, let f = imageFeatures, image < f.dim(0) {
                index.append(Int32(imageBase + image)); image += 1
            } else if id == model.configuration.videoTokenID, let f = videoFeatures, video < f.dim(0) {
                index.append(Int32(videoBase + video)); video += 1
            } else {
                index.append(Int32(n))
            }
        }
        guard image == (imageFeatures?.dim(0) ?? 0), video == (videoFeatures?.dim(0) ?? 0) else {
            throw D3Error.invalidRequest("image or video features and placeholder tokens do not match (\(image), \(video))")
        }
        let table = concatenated([text] + [imageFeatures, videoFeatures].compactMap { $0 }, axis: 0)
        return table[MLXArray(index)].expandedDimensions(axis: 0)
    }
}

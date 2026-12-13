// MediaProcessor.swift - a request's images and videos, decoded and processed once, shared by every question
// Copyright 2026 Vincent Gourbin
//
// Port of `load_images`, `load_videos` and the media part of `_prepare_images` / `_prepare_videos`
// (d3_runtime.py, vllm-sr/d3.1-nano @ 2235850, Apache-2.0) and of `Qwen3VLProcessor.replace_video_token`
// (transformers 5.17.0, Apache-2.0): each video placeholder becomes, per temporal patch,
// `<t.t seconds><|vision_start|><|video_pad|> x n<|vision_end|>`.

import Foundation

struct ProcessedMedia {
    var images: [Patches] = []
    var videos: [Patches] = []
    /// Input tokens of each image (its `<|image_pad|>` count).
    var imageTokens: [Int] = []
    /// Token ids each video placeholder expands to (timestamps, vision start / end, pads).
    var videoExpansions: [[Int]] = []

    var imageTokenTotal: Int { imageTokens.reduce(0, +) }
    var videoTokenTotal: Int { videoExpansions.reduce(0) { $0 + $1.count } }
}

enum MediaProcessor {
    /// All videos of one request take at most this many vision tokens.
    static let videoMaxTokens = 16_384

    static func process(images: [MediaSource], videos: [MediaSource], tokenizer: D3Tokenizer,
                        configuration: ModelConfiguration) throws -> ProcessedMedia {
        var media = ProcessedMedia()
        let mergeSize = configuration.vision.spatialMergeSize, merge = mergeSize * mergeSize
        let decodedImages = try images.enumerated().map { n, source in
            do { return try ImageDecoder.load(source) } catch let D3Error.invalidRequest(m) {
                throw D3Error.invalidRequest("images[\(n)]: \(m)")
            }
        }
        let decodedVideos = try videos.enumerated().map { n, source in
            do { return try VideoDecoder.load(source) } catch let D3Error.invalidRequest(m) {
                throw D3Error.invalidRequest("videos[\(n)]: \(m)")
            }
        }
        for image in decodedImages {
            let patches = try VisualProcessor.image(image)
            media.images.append(patches)
            media.imageTokens.append(patches.grid.tokens(merge: mergeSize))
        }
        var planned = 0
        for video in decodedVideos {
            let (h, w) = try VisualProcessor.videoSize(frames: video.frames.count, height: video.frames[0].height, width: video.frames[0].width)
            planned += (video.frames.count / 2) * (h / VisualProcessor.patch) * (w / VisualProcessor.patch) / merge
        }
        guard planned <= videoMaxTokens else {
            throw D3Error.invalidRequest("the videos take \(MediaBytes.grouped(planned)) input tokens, over the 16,384 tokens a request may spend on videos; send fewer or shorter videos")
        }
        guard let start = tokenizer.tokenID("<|vision_start|>"), let end = tokenizer.tokenID("<|vision_end|>") else {
            throw D3Error.invalidConfiguration("the tokenizer has no vision start / end tokens")
        }
        for video in decodedVideos {
            let patches = try VisualProcessor.video(video.frames)
            let perFrame = patches.grid.h * patches.grid.w / merge
            var ids: [Int] = []
            for (k, seconds) in video.timestamps.enumerated() where k < patches.grid.t {
                ids += tokenizer.encode(String(format: "<%.1f seconds>", seconds))
                ids += [start] + Array(repeating: configuration.videoTokenID, count: perFrame) + [end]
            }
            media.videos.append(patches)
            media.videoExpansions.append(ids)
        }
        return media
    }
}

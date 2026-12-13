// VisualProcessor.swift - images and video frames to the vision tower's patches (Qwen3-VL processors)
// Copyright 2026 Vincent Gourbin
//
// Port of `smart_resize` and `patchify` of `Qwen2VLImageProcessor` and `Qwen3VLVideoProcessor` (transformers
// 5.17.0, Apache-2.0) with d3's budgets (d3_runtime.py `load_processor`, `configure_video_processor`): images
// 65,536 to 1,638,400 pixels, video frames at most 200,704 pixels each; sizes multiples of 32; values
// (x - 127.5) / 127.5 in float32 (the fused rescale-and-normalize of mean 0.5, std 0.5); 16 x 16 patches,
// two frames per temporal patch (an image is repeated), in 2 x 2 merge-block order.

import Foundation

struct Patches {
    let grid: VisionGrid
    /// `grid.patches * 1536` float32 values, `(C, T, P, P)` per patch.
    let values: [Float]
}

enum VisualProcessor {
    static let patch = 16, merge = 2, temporal = 2, channels = 3
    static var factor: Int { patch * merge }
    static let imageMinPixels = 65_536, imageMaxPixels = 1_638_400
    static let videoMinPixels = 4_096, videoMaxPixels = 200_704

    /// Python's `round`: half to even.
    static func pyRound(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }

    /// The image processor's `smart_resize` -> (height, width).
    static func imageSize(height: Int, width: Int) throws -> (Int, Int) {
        let f = Double(factor), h = Double(height), w = Double(width)
        guard max(h, w) / min(h, w) <= 200 else {
            throw D3Error.invalidRequest("image rejected by the processor: absolute aspect ratio must be smaller than 200, got \(max(h, w) / min(h, w))")
        }
        var hBar = pyRound(h / f) * factor, wBar = pyRound(w / f) * factor
        if hBar * wBar > imageMaxPixels {
            let beta = ((h * w) / Double(imageMaxPixels)).squareRoot()
            hBar = max(factor, Int((h / beta / f).rounded(.down)) * factor)
            wBar = max(factor, Int((w / beta / f).rounded(.down)) * factor)
        } else if hBar * wBar < imageMinPixels {
            let beta = (Double(imageMinPixels) / (h * w)).squareRoot()
            hBar = Int((h * beta / f).rounded(.up)) * factor
            wBar = Int((w * beta / f).rounded(.up)) * factor
        }
        return (hBar, wBar)
    }

    /// The video processor's `smart_resize` with `cap_pixels_per_frame` -> (height, width).
    static func videoSize(frames: Int, height: Int, width: Int) throws -> (Int, Int) {
        let maxTokens = videoMaxPixels / (factor * factor)
        let longest = videoMaxPixels * 32  // VIDEO_MAX_PIXELS * VIDEO_MAX_FRAMES
        let perFrame = max(min(maxTokens * factor * factor, longest / frames), Int(Double(videoMinPixels) * 1.05))
        let maxPixels = perFrame * frames
        var h = Double(height), w = Double(width)
        let f = Double(factor)
        if height < factor || width < factor {
            let scale = max(f / h, f / w)
            h = Double(Int(h * scale)); w = Double(Int(w * scale))
        }
        guard max(h, w) / min(h, w) <= 200 else {
            throw D3Error.invalidRequest("video rejected by the processor: absolute aspect ratio must be smaller than 200")
        }
        var hBar = pyRound(h / f) * factor, wBar = pyRound(w / f) * factor
        let tBar = pyRound(Double(frames) / Double(temporal)) * temporal
        if tBar * hBar * wBar > maxPixels {
            let beta = ((Double(frames) * h * w) / Double(maxPixels)).squareRoot()
            hBar = max(factor, Int((h / beta / f).rounded(.down)) * factor)
            wBar = max(factor, Int((w / beta / f).rounded(.down)) * factor)
        } else if tBar * hBar * wBar < videoMinPixels {
            let beta = (Double(videoMinPixels) / (Double(frames) * h * w)).squareRoot()
            hBar = Int((h * beta / f).rounded(.up)) * factor
            wBar = Int((w * beta / f).rounded(.up)) * factor
        }
        return (hBar, wBar)
    }

    /// Image tokens of an image of this size, without resizing it (`visual_tokens`).
    static func imageTokens(width: Int, height: Int) throws -> Int {
        let (h, w) = try imageSize(height: height, width: width)
        return (h / patch) * (w / patch) / (merge * merge)
    }

    static func image(_ image: RGBImage) throws -> Patches {
        let (h, w) = try imageSize(height: image.height, width: image.width)
        return patchify([Resampler.resize(image, width: w, height: h)], repeatSingle: true)
    }

    /// `frames` (an even number, same size) -> one video's patches.
    static func video(_ frames: [RGBImage]) throws -> Patches {
        let (h, w) = try videoSize(frames: frames.count, height: frames[0].height, width: frames[0].width)
        var resized = frames.map { Resampler.resize($0, width: w, height: h) }
        if resized.count % temporal != 0 { resized.append(resized.last!) }
        return patchify(resized, repeatSingle: false)
    }

    /// Frames (resized) -> patches in `[t, block row, block col, row in block, col in block]` order, each patch
    /// `(C, T, P, P)`. `repeatSingle`: an image is its own two temporal frames.
    static func patchify(_ frames: [RGBImage], repeatSingle: Bool) -> Patches {
        let width = frames[0].width, height = frames[0].height
        let gh = height / patch, gw = width / patch
        let groups = repeatSingle ? 1 : frames.count / temporal
        let patchSize = channels * temporal * patch * patch
        var values = [Float](repeating: 0, count: groups * gh * gw * patchSize)
        var at = 0
        for t in 0 ..< groups {
            let pair = repeatSingle ? [frames[0], frames[0]] : [frames[2 * t], frames[2 * t + 1]]
            for br in 0 ..< gh / merge {
                for bc in 0 ..< gw / merge {
                    for ir in 0 ..< merge {
                        for ic in 0 ..< merge {
                            let row0 = (br * merge + ir) * patch, col0 = (bc * merge + ic) * patch
                            for c in 0 ..< channels {
                                for tp in 0 ..< temporal {
                                    let px = pair[tp].pixels
                                    for py in 0 ..< patch {
                                        let base = ((row0 + py) * width + col0) * 3 + c
                                        for pxx in 0 ..< patch {
                                            values[at] = (Float(px[base + pxx * 3]) - 127.5) / 127.5
                                            at += 1
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return Patches(grid: VisionGrid(t: groups, h: gh, w: gw), values: values)
    }
}

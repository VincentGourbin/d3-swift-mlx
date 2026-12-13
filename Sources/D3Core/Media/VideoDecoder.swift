// VideoDecoder.swift - a video input to its sampled RGB frames: 2 per second, 4 to 32 spread over the clip
// Copyright 2026 Vincent Gourbin
//
// Port of `load_video`, `video_sample_indices`, `_frames_video` and `_video` (d3_runtime.py, vllm-sr/d3.1-nano
// @ 2235850, Apache-2.0). The reference decodes with OpenCV (FFmpeg); this port decodes with AVFoundation, which
// reads MP4 and QuickTime (H.264, HEVC, ...) but not WebM or Matroska, and converts YUV to RGB with the matrix
// the file declares, so pixels can differ slightly from OpenCV's. Frame arrays bypass decoding and are exact.

import AVFoundation
import CoreVideo
import Foundation

struct DecodedVideo {
    /// An even number of frames (the last one repeated when needed).
    let frames: [RGBImage]
    let fps: Double
    /// Source frame number of each frame.
    let indices: [Int]
    let totalFrames: Int

    /// The processor's timestamp of each pair of frames: the mean of its first and last frame, in seconds.
    var timestamps: [Double] {
        stride(from: 0, to: indices.count, by: 2).map { (Double(indices[$0]) / fps + Double(indices[$0 + 1]) / fps) / 2 }
    }
}

enum VideoDecoder {
    static let samplingFPS = 2.0, minFrames = 4, maxFrames = 32
    static let unknownFPS = 24.0
    static let fpsRange = 0.1 ... 1000.0
    /// The server's limits on a video it receives.
    static let maxSourcePixels = 8_294_400, maxSeconds = 300.0

    /// `np.linspace(0, total - 1, count).round()` with count = clip(total / fps * 2, 4, 32, total).
    static func sampleIndices(total: Int, fps: Double) -> [Int] {
        let count = min(max(Int(Double(total) / fps * samplingFPS), minFrames), maxFrames, total)
        guard count > 1 else { return [0] }
        let step = Double(total - 1) / Double(count - 1)
        return (0 ..< count).map { i in
            // numpy linspace: start + i * step, the last value exactly `stop`; round half to even.
            Int((i == count - 1 ? Double(total - 1) : Double(i) * step).rounded(.toNearestOrEven))
        }
    }

    static func load(_ source: MediaSource) throws -> DecodedVideo {
        if case .frames(let frames) = source { return try fromFrames(frames) }
        let data: Data? = if case .file = source { nil } else { try MediaBytes.read(source, media: "video") }
        if case .file(let url) = source { return try decode(url) }
        var strict = false
        if case .checkedVideo = source { strict = true }
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent("d3-video-\(UUID().uuidString).mp4")
        try data!.write(to: temp)
        defer { try? FileManager.default.removeItem(at: temp) }
        return try decode(temp, strict: strict)
    }

    /// Frames given as images: sampled at 2 per second, thinned evenly to at most 32.
    static func fromFrames(_ frames: [RGBImage]) throws -> DecodedVideo {
        guard let first = frames.first else { throw D3Error.invalidRequest("a video given as frames needs at least one frame") }
        guard frames.allSatisfy({ $0.width == first.width && $0.height == first.height }) else {
            throw D3Error.invalidRequest("all frames of a video must have the same size")
        }
        let total = frames.count
        let indices = total > maxFrames
            ? (0 ..< maxFrames).map { i in Int((i == maxFrames - 1 ? Double(total - 1) : Double(i) * Double(total - 1) / Double(maxFrames - 1)).rounded(.toNearestOrEven)) }
            : Array(0 ..< total)
        return even(indices.map { frames[$0] }, indices: indices, fps: samplingFPS, total: total)
    }

    static func even(_ frames: [RGBImage], indices: [Int], fps: Double, total: Int) -> DecodedVideo {
        var frames = frames, indices = indices
        if frames.count % 2 == 1 {
            frames.append(frames.last!)
            indices.append(indices.last!)
        }
        return DecodedVideo(frames: frames, fps: fps, indices: indices, totalFrames: total)
    }

    static func decode(_ url: URL, strict: Bool = false) throws -> DecodedVideo {
        guard FileManager.default.fileExists(atPath: url.path) else { throw D3Error.invalidRequest("no video file at \(url.path)") }
        let asset = AVURLAsset(url: url)
        let semaphore = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var loaded: Result<(AVAssetTrack, Float, CGSize, CGAffineTransform), Error> = .failure(D3Error.invalidRequest("the video could not be opened"))
        Task {
            do {
                guard let track = try await asset.loadTracks(withMediaType: .video).first else {
                    throw D3Error.invalidRequest("the video has no video track (AVFoundation reads MP4 and QuickTime)")
                }
                loaded = .success((track, try await track.load(.nominalFrameRate), try await track.load(.naturalSize),
                                   try await track.load(.preferredTransform)))
            } catch { loaded = .failure(error) }
            semaphore.signal()
        }
        semaphore.wait()
        let (track, nominal, size, transform) = try loaded.get()
        // OpenCV (the reference) applies the rotation metadata (CAP_PROP_ORIENTATION_AUTO); AVAssetReader does not.
        let quarterTurns = ((Int((atan2(transform.b, transform.a) * 180 / .pi).rounded()) / 90) % 4 + 4) % 4
        var fps = Double(nominal)
        if !(fps.isFinite && fpsRange.contains(fps)) { fps = unknownFPS }
        if strict, Int(size.width) * Int(size.height) > maxSourcePixels {
            throw D3Error.invalidRequest("video frames must have at most \(MediaBytes.grouped(maxSourcePixels)) pixels")
        }

        // First pass: count the frames without decoding them.
        let total = try readFrames(asset: asset, track: track, decode: false) { _, _ in true }
        guard total > 0 else { throw D3Error.invalidRequest("the video has no frames") }
        if strict, Double(total) / fps > maxSeconds {
            throw D3Error.invalidRequest("each video must be at most \(Int(maxSeconds)) seconds long")
        }
        let indices = sampleIndices(total: total, fps: fps)
        let wanted = Set(indices)
        var frames: [RGBImage] = [], kept: [Int] = []
        _ = try readFrames(asset: asset, track: track, decode: true) { number, buffer in
            if wanted.contains(number), let buffer, let image = rgb(buffer) {
                frames.append(rotated(image, quarterTurns: quarterTurns))
                kept.append(number)
            }
            return number < indices.last!
        }
        guard !frames.isEmpty else { throw D3Error.invalidRequest("no frame of the video could be decoded") }
        return even(frames, indices: kept, fps: fps, total: total)
    }

    /// Reads the track in display order; `body(frame number, pixels)` returns false to stop. Returns the count read.
    private static func readFrames(asset: AVAsset, track: AVAssetTrack, decode: Bool,
                                   _ body: (Int, CVPixelBuffer?) -> Bool) throws -> Int {
        let reader = try AVAssetReader(asset: asset)
        let settings: [String: Any]? = decode ? [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA] : nil
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw D3Error.invalidRequest("the video could not be read (\(reader.error?.localizedDescription ?? "unknown"))") }
        defer { reader.cancelReading() }
        var number = 0
        while let sample = output.copyNextSampleBuffer() {
            guard CMSampleBufferGetNumSamples(sample) > 0 else { continue }
            let keepGoing = body(number, decode ? CMSampleBufferGetImageBuffer(sample) : nil)
            number += 1
            if !keepGoing { break }
        }
        return number
    }

    /// `image` turned clockwise by `quarterTurns` x 90 degrees (the track's display orientation).
    static func rotated(_ image: RGBImage, quarterTurns: Int) -> RGBImage {
        guard quarterTurns != 0 else { return image }
        let w = image.width, h = image.height
        let (nw, nh) = quarterTurns == 2 ? (w, h) : (h, w)
        var out = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0 ..< h {
            for x in 0 ..< w {
                let (dx, dy) = switch quarterTurns {
                case 1: (h - 1 - y, x)
                case 2: (w - 1 - x, h - 1 - y)
                default: (y, w - 1 - x)
                }
                let s = (y * w + x) * 3, d = (dy * nw + dx) * 3
                out[d] = image.pixels[s]; out[d + 1] = image.pixels[s + 1]; out[d + 2] = image.pixels[s + 2]
            }
        }
        return RGBImage(width: nw, height: nh, pixels: out)
    }

    private static func rgb(_ buffer: CVPixelBuffer) -> RGBImage? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let p = base + y * stride + x * 4, o = (y * width + x) * 3
                pixels[o] = p[2]; pixels[o + 1] = p[1]; pixels[o + 2] = p[0]
            }
        }
        return RGBImage(width: width, height: height, pixels: pixels)
    }
}

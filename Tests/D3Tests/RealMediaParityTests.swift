// RealMediaParityTests.swift - the image and video paths in float32 against the torch reference
// Copyright 2026 Vincent Gourbin
//
// Dumps: Scripts/reference/dump_media.py <package> $D3_PARITY_DIR. The vision tower is checked on the reference's
// own pixels (tight); preprocessing (Pillow-style resize vs torchvision, AVFoundation vs OpenCV) and the whole
// request are checked with this port's own decoding (looser, the gates say how much).

import Foundation
import MLX
import Testing
@testable import D3Core

@Suite(.enabled(if: Gate.hasParity, "needs D3_MODELS_DIR and D3_PARITY_DIR"), .serialized)
struct RealMediaParityTests {
    static let package = Gate.modelDirectory
    /// The README clip re-encoded in H.264 (Scripts/reference/dump_media.py): AVFoundation does not decode its
    /// MPEG-4 Part 2 original.
    static var clip: URL { Gate.parityDirectory!.appendingPathComponent("example-video-h264.mp4") }
    /// The reference's sampled frames of the clip, as RGB images.
    static func referenceFrames() throws -> [RGBImage] {
        let frames = try dump("video_frames").0["frames"]!
        let (n, h, w) = (frames.dim(0), frames.dim(1), frames.dim(2))
        let bytes = frames.asArray(UInt8.self), size = h * w * 3
        return (0 ..< n).map { RGBImage(width: w, height: h, pixels: Array(bytes[$0 * size ..< ($0 + 1) * size])) }
    }
    static func dump(_ name: String) throws -> ([String: MLXArray], JSONValue) {
        let dir = Gate.parityDirectory!
        return (try MLX.loadArrays(url: dir.appendingPathComponent("\(name).safetensors")),
                try JSONParser.parse(Data(contentsOf: dir.appendingPathComponent("\(name).json"))))
    }

    @Test func receiptPixelsMatchTheProcessor() throws {
        let (t, _) = try Self.dump("media_image")
        let image = try ImageDecoder.load(.file(Self.package!.appendingPathComponent("assets/example-receipt.png")))
        #expect(image.width == 900 && image.height == 1000)
        let patches = try VisualProcessor.image(image)
        #expect([patches.grid.t, patches.grid.h, patches.grid.w] == t["vision0.grids"]!.asArray(Int32.self).map(Int.init))
        let ours = MLXArray(patches.values).reshaped(t["vision0.pixels"]!.shape)
        let diff = abs(ours - t["vision0.pixels"]!)
        let maxDiff = diff.max().item(Float.self), share = (diff .> 1e-6).asType(.float32).mean().item(Float.self)
        print("PARITY pixels receipt max |Δ| \(maxDiff) (\(maxDiff * 127.5) levels), share differing \(share)")
        #expect(maxDiff <= 2.01 / 127.5)
        #expect(share < 1e-3)
    }

    @Test func visionTowerOnReferencePixels() async throws {
        let runtime = try await SharedRuntime.runtime(.float32)
        for name in ["media_image", "media_video"] {
            let (t, _) = try Self.dump(name)
            let g = t["vision0.grids"]!.asArray(Int32.self).map(Int.init)
            let grids = stride(from: 0, to: g.count, by: 3).map { VisionGrid(t: g[$0], h: g[$0 + 1], w: g[$0 + 2]) }
            let features = try runtime.model.vision()(t["vision0.pixels"]!, grids: grids)
            let r = relative(features, t["vision0.features"]!)
            print("PARITY vision \(name) features rel \(r)")
            #expect(r < 1e-3)
        }
    }

    @Test func videoFramesMatchOpenCV() throws {
        let (t, meta) = try Self.dump("video_frames")
        let video = try VideoDecoder.load(.file(Self.clip))
        #expect(video.indices == Fixture.ints(meta["indices"]))
        #expect(video.totalFrames == Fixture.ints(.array([meta["total"]!]))[0])
        #expect(abs(video.fps - Fixture.doubles(.array([meta["fps"]!]))[0]) < 1e-6)
        let ref = t["frames"]!
        let ours = MLXArray(video.frames.flatMap(\.pixels)).reshaped(ref.shape)
        let diff = abs(ours.asType(.int32) - ref.asType(.int32))
        let mean = diff.asType(.float32).mean().item(Float.self), maxDiff = diff.max().item(Int32.self)
        print("PARITY video frames AVFoundation vs OpenCV: mean |Δ| \(mean) levels, max \(maxDiff)")
        #expect(mean < 3)
    }

    /// Rotation metadata (90, 180, -90 degrees): the same orientation and pixels as OpenCV's auto-rotation.
    @Test(arguments: ["90", "180", "-90"])
    func rotatedVideosMatchOpenCV(_ rotation: String) throws {
        let ref = try MLX.loadArrays(url: Gate.parityDirectory!.appendingPathComponent("video_rotation.safetensors"))["rot\(rotation)"]!
        let video = try VideoDecoder.load(.file(Gate.parityDirectory!.appendingPathComponent("example-video-rot\(rotation).mp4")))
        let first = video.frames[0]
        let shape: [Int] = [first.height, first.width], refShape: [Int] = [ref.dim(0), ref.dim(1)]
        #expect(shape == refShape)
        guard first.height == ref.dim(0) else { return }
        let diff = abs(MLXArray(first.pixels).reshaped(ref.shape).asType(.int32) - ref.asType(.int32))
        let mean = diff.asType(.float32).mean().item(Float.self)
        print("PARITY video rotation \(rotation): \(first.width)x\(first.height), mean |Δ| \(mean) levels")
        #expect(mean < 3)
    }

    @Test(arguments: ["image", "video", "frames", "both"])
    func requestEndToEnd(_ name: String) async throws {
        let (t, meta) = try Self.dump("media_\(name)")
        let runtime = try await SharedRuntime.runtime(.float32)
        let receipt = MediaSource.file(Self.package!.appendingPathComponent("assets/example-receipt.png"))
        let clip = MediaSource.file(Self.clip)
        let request: SystemOneRequest = switch name {
        case "image": SystemOneRequest(
            state: "The customer says the blender arrived cracked and attached the receipt.",
            questions: ["route": caseQuestions("readme")["route"]!,
                        "on_receipt": ["type": "noul", "instructions": "Does the receipt list the blender?"],
                        "payment": ["type": "choice", "instructions": "How was the order paid?",
                                    "criteria": ["card": nil, "cash": nil, "gift card": nil]]],
            images: [receipt])
        case "video": SystemOneRequest(
            state: "A short clip from a test camera.",
            questions: ["direction": ["type": "choice", "instructions": "Which way does the square move?",
                                      "criteria": ["right": "From left to right", "left": "From right to left",
                                                   "still": "It does not move"]],
                        "color_change": ["type": "noul", "instructions": "Does the square change color?"]],
            videos: [clip])
        case "frames": SystemOneRequest(
            state: "A short clip from a test camera.",
            questions: ["color_change": ["type": "noul", "instructions": "Does the square change color?"]],
            videos: [.frames(try Self.referenceFrames())])
        default: SystemOneRequest(state: ["note": "receipt then clip"],
                                  questions: ["q": ["type": "noul", "instructions": "Is there a receipt?"]],
                                  images: [receipt], videos: [clip])
        }
        // State ids and positions, then the request.
        let media = try MediaProcessor.process(images: request.images, videos: request.videos,
                                               tokenizer: runtime.tokenizer, configuration: runtime.model.configuration)
        let prepared = try runtime.prepare(state: request.state, questions: request.questions, media: media, cap: nil,
                                           composed: false, references: [])
        let refIDs = Fixture.ints(meta["state_ids"])
        #expect(prepared.stateIDs == refIDs, "\(name) state ids \(prepared.stateIDs.count) vs \(refIDs.count)")
        guard prepared.stateIDs.count == refIDs.count else { return }
        let positions = MultimodalPositions.compute(ids: prepared.stateIDs, media: media, configuration: runtime.model.configuration)
        #expect(positions[0..., 0].asArray(Int32.self) == t["state.positions"]!.asArray(Int32.self), "\(name) positions")
        let response = try runtime.systemOne(request)
        var worst = 0.0
        for key in meta["keys"]!.arrayValue!.compactMap(\.stringValue) {
            let expected = Fixture.doubles(meta["probabilities"]![key]), got = probabilities(response, key)
            for (a, b) in zip(got, expected) { worst = max(worst, abs(a - b)) }
        }
        print("PARITY media \(name) float32 max |Δp| \(worst)")
        // Same input bytes (image, frame array): float32 noise only. Decoded video: AVFoundation's YUV->RGB vs OpenCV.
        #expect(worst < (name == "video" || name == "both" ? 2e-2 : 5e-3))
        #expect(response["usage"]?["input_tokens"] == meta["usage"])
    }
}

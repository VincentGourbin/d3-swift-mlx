// MediaMathTests.swift - image / video sizes and frame sampling against the upstream Python (weight-free)
// Copyright 2026 Vincent Gourbin

import Foundation
import Testing
@testable import D3Core

@Suite struct MediaMathTests {
    @Test func imageSizes() throws {
        for item in Fixture.items("image_sizes") {
            let h = Fixture.ints(.array([item["h"]!]))[0], w = Fixture.ints(.array([item["w"]!]))[0]
            if item["image_error"] != nil {
                #expect(throws: D3Error.self) { try VisualProcessor.imageSize(height: h, width: w) }
            } else {
                let (rh, rw) = try VisualProcessor.imageSize(height: h, width: w)
                #expect([rh, rw] == Fixture.ints(item["image"]), "\(h)x\(w)")
            }
        }
    }

    @Test func videoSizes() throws {
        for item in Fixture.items("video_sizes") {
            let v = Fixture.ints(.array([item["t"]!, item["h"]!, item["w"]!]))
            let (rh, rw) = try VisualProcessor.videoSize(frames: v[0], height: v[1], width: v[2])
            #expect([rh, rw] == Fixture.ints(item["size"]), "\(v)")
        }
    }

    @Test func frameSampling() {
        for item in Fixture.items("samples") {
            let total = Fixture.ints(.array([item["total"]!]))[0], fps = Fixture.doubles(.array([item["fps"]!]))[0]
            #expect(VideoDecoder.sampleIndices(total: total, fps: fps) == Fixture.ints(item["indices"]), "\(total) @ \(fps)")
        }
    }

    @Test func resamplerKeepsSizeAndConstantColour() {
        let image = RGBImage(width: 40, height: 30, pixels: Array(repeating: 77, count: 40 * 30 * 3))
        let up = Resampler.resize(image, width: 64, height: 96), down = Resampler.resize(image, width: 7, height: 5)
        #expect(up.width == 64 && up.height == 96 && up.pixels.allSatisfy { $0 == 77 })
        #expect(down.pixels.allSatisfy { $0 == 77 })
    }

    @Test func patchOrderAndNormalization() {
        // A 32 x 32 image: one merge block of 2 x 2 patches; patch (0, 1) starts at column 16.
        var pixels = [UInt8](repeating: 0, count: 32 * 32 * 3)
        for y in 0 ..< 32 { for x in 0 ..< 32 { pixels[(y * 32 + x) * 3] = UInt8(x * 8 % 256) } }
        let p = VisualProcessor.patchify([RGBImage(width: 32, height: 32, pixels: pixels)], repeatSingle: true)
        #expect(p.grid == VisionGrid(t: 1, h: 2, w: 2))
        #expect(p.values.count == 4 * 1536)
        // Second patch, channel R, temporal 0, row 0, column 0 -> x = 16 -> 128.
        #expect(p.values[1536] == Float(128 - 127.5) / Float(127.5))
        // Temporal copy: the second frame equals the first.
        #expect(Array(p.values[0 ..< 256]) == Array(p.values[256 ..< 512]))
    }
}

import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

@Suite struct ImageDecoderTests {
    /// PNG bytes of a `width` x `height` image with `channels` 8-bit channels (1 grey, 3 RGB, 4 RGBA).
    static func png(_ samples: [UInt8], width: Int, height: Int, channels: Int) -> Data {
        let space = channels == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateDeviceRGB()
        let info: CGBitmapInfo = channels == 4 ? CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
            : CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
        let provider = CGDataProvider(data: Data(samples) as CFData)!
        let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8 * channels,
                            bytesPerRow: width * channels, space: space, bitmapInfo: info, provider: provider,
                            decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let out = NSMutableData()
        let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, image, nil)
        CGImageDestinationFinalize(dest)
        return out as Data
    }

    @Test func rgbGreyAndOpaqueRGBAKeepTheirSamples() throws {
        let (w, h) = (7, 5)
        let rgb = (0 ..< w * h * 3).map { UInt8(($0 * 37) % 256) }
        #expect(try ImageDecoder.decode(Self.png(rgb, width: w, height: h, channels: 3)).pixels == rgb)
        let grey = (0 ..< w * h).map { UInt8(($0 * 53) % 256) }
        #expect(try ImageDecoder.decode(Self.png(grey, width: w, height: h, channels: 1)).pixels == grey.flatMap { [$0, $0, $0] })
        var rgba: [UInt8] = []
        for i in 0 ..< w * h { rgba += [rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], 255] }
        #expect(try ImageDecoder.decode(Self.png(rgba, width: w, height: h, channels: 4)).pixels == rgb)
    }

    @Test func dataURLsAsUpstream() throws {
        let (subtype, data) = try MediaBytes.dataURL("  DATA:image/PNG;base64,aGk=", media: "image")
        #expect(subtype == "png" && data == Data("hi".utf8))
        #expect(throws: D3Error.invalidRequest("expected a base64 data URL: data:image/<type>;base64,<data>")) {
            try MediaBytes.dataURL("data:image/png,aGk=", media: "image")
        }
        #expect(throws: D3Error.invalidRequest("the data URL does not hold valid base64")) {
            try MediaBytes.dataURL("data:image/png;base64,a Gk=", media: "image")
        }
        #expect(throws: D3Error.invalidRequest("the encoded data exceeds the 3 byte limit")) {
            try MediaBytes.dataURL("data:image/png;base64,aGloaQ==", media: "image", limit: 3)
        }
    }
}

@Suite struct ImageFormatTests {
    static let fixtures: JSONValue = {
        let url = Bundle.module.url(forResource: "Fixtures/images", withExtension: "json")!
        return try! JSONParser.parse(Data(contentsOf: url))
    }()

    /// Each layout against PIL's `convert("RGB")`: lossless formats exactly, JPEG within the decoders' rounding.
    @Test(arguments: ["palette.png", "grey_alpha.png", "rgba_alpha.png", "grey16.png", "photo.jpg", "cmyk.jpg", "photo.webp"])
    func decodesLikePIL(_ name: String) throws {
        let item = try #require(Self.fixtures[name])
        let file = Data(base64Encoded: item["file"]!.stringValue!)!
        let expected = [UInt8](Data(base64Encoded: item["rgb"]!.stringValue!)!)
        let image = try ImageDecoder.decode(file)
        #expect(image.width == 53 && image.height == 37)
        let diffs = zip(image.pixels, expected).map { abs(Int($0) - Int($1)) }
        let maxDiff = diffs.max() ?? 0, mean = Double(diffs.reduce(0, +)) / Double(diffs.count)
        print("DECODE \(name) (\(item["mode"]!.stringValue!)) max |Δ| \(maxDiff), mean \(mean)")
        if name.hasSuffix(".jpg") {
            #expect(mean < 2, "\(name)")
        } else if name == "rgba_alpha.png" || name == "grey_alpha.png" {
            #expect(maxDiff <= 1, "\(name): un-premultiplying rounds")
        } else {
            #expect(maxDiff == 0, "\(name)")
        }
    }
}

// ImageDecoder.swift - an image input (path, URL, data URL, bytes) to 8-bit RGB, as PIL's convert("RGB")
// Copyright 2026 Vincent Gourbin
//
// Port of `load_image` (d3_runtime.py, vllm-sr/d3.1-nano @ 2235850, Apache-2.0). Like PIL: no EXIF rotation,
// no colour management (the stored samples are read as they are), alpha dropped rather than composited,
// grey replicated to three channels. ImageIO decodes; the samples are read straight from the decoded bitmap.

import CoreGraphics
import Foundation
import ImageIO

enum ImageDecoder {
    static let downloadLimit = 64 << 20

    static func load(_ source: MediaSource) throws -> RGBImage {
        switch source {
        case .frames(let frames):
            guard frames.count == 1 else { throw D3Error.invalidRequest("an image is one frame") }
            return frames[0]
        default:
            return try decode(MediaBytes.read(source, media: "image"))
        }
    }

    /// (format as PIL names it, width, height) without decoding the pixels.
    static func probe(_ data: Data) throws -> (format: String?, width: Int, height: Int) {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil), CGImageSourceGetCount(source) > 0,
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int, let h = props[kCGImagePropertyPixelHeight] as? Int else {
            throw D3Error.invalidRequest("the image could not be identified")
        }
        let type = (CGImageSourceGetType(source) as String?) ?? ""
        let format: String? = switch type {
        case "public.png": "PNG"
        case "public.jpeg": "JPEG"
        case "org.webmproject.webp": "WEBP"
        case "": nil
        default: type.split(separator: ".").last.map { $0.uppercased() }
        }
        return (format, w, h)
    }

    static func decode(_ data: Data) throws -> RGBImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, [kCGImageSourceShouldCache: false] as CFDictionary),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else { throw D3Error.invalidRequest("cannot decode the image") }
        return try rgb(image)
    }

    /// The samples of `image` as RGB8, without any colour management, as PIL's `convert("RGB")` gives them:
    /// palettes expanded, grey replicated (16-bit grey clipped at 255, as PIL's I;16 -> L), 16-bit colour by its
    /// high byte, CMYK by Pillow's `cmyk2rgb`, alpha dropped (ImageIO's premultiplication undone).
    static func rgb(_ image: CGImage) throws -> RGBImage {
        let width = image.width, height = image.height
        guard width > 0, height > 0, let data = image.dataProvider?.data, let base = CFDataGetBytePtr(data) else {
            throw D3Error.invalidRequest("the image has no pixels")
        }
        let bpc = image.bitsPerComponent, bpp = image.bitsPerPixel, stride = image.bytesPerRow
        let model = image.colorSpace?.model
        if model == .indexed || bpc < 8 {
            return try lowBit(image, base: base, model: model)
        }
        guard bpc == 8 || bpc == 16 else { throw D3Error.invalidRequest("unsupported image sample size \(bpc) bits") }
        if model == .cmyk {
            guard bpc == 8, bpp == 32 else { throw D3Error.invalidRequest("unsupported CMYK layout (\(bpp) bits per pixel)") }
            return cmyk(width: width, height: height, base: base, stride: stride)
        }
        let bytesPerSample = bpc / 8
        let channels = bpp / bpc
        let alpha = image.alphaInfo
        let alphaFirst = [.first, .premultipliedFirst, .noneSkipFirst].contains(alpha)
        let hasAlpha = alpha != .none
        let premultiplied = alpha == .premultipliedFirst || alpha == .premultipliedLast
        let colorChannels = channels - (hasAlpha ? 1 : 0)
        let little16 = bpc == 16 && image.byteOrderInfo == .order16Little
        let little32 = image.byteOrderInfo == .order32Little  // BGRA / ABGR in memory
        guard colorChannels == 1 || colorChannels == 3 else {
            throw D3Error.invalidRequest("unsupported image layout (\(channels) channels)")
        }
        // Channel order in memory, the colour channels and the alpha channel (fixed per image).
        var order = Array(0 ..< channels)
        if little32, bpc == 8, channels == 4 { order.reverse() }
        let color = order.filter { hasAlpha ? (alphaFirst ? $0 != order[0] : $0 != order[channels - 1]) : true }
        let alphaIndex = premultiplied ? order.first { !color.contains($0) } : nil
        let c0 = color[0], c1 = color[min(1, color.count - 1)], c2 = color[min(2, color.count - 1)]
        let pixelBytes = channels * bytesPerSample
        let clip16 = bpc == 16 && channels == 1
        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        pixels.withUnsafeMutableBufferPointer { out in
            for y in 0 ..< height {
                let row = base + y * stride
                for x in 0 ..< width {
                    let p = row + x * pixelBytes
                    // 16-bit samples: the high byte; 16-bit grey without alpha: clipped at 255 (PIL's I;16).
                    @inline(__always) func sample(_ c: Int) -> UInt8 {
                        guard bpc == 16 else { return p[c] }
                        let hi = little16 ? p[c * 2 + 1] : p[c * 2], lo = little16 ? p[c * 2] : p[c * 2 + 1]
                        return clip16 ? (hi > 0 ? 255 : lo) : hi
                    }
                    // ImageIO premultiplies alpha; PIL keeps the stored colour: undo it (exact up to rounding).
                    let a = alphaIndex.map { Int(sample($0)) } ?? 255
                    @inline(__always) func straight(_ v: UInt8) -> UInt8 {
                        a == 255 || a == 0 ? v : UInt8(min(255, (Int(v) * 255 + a / 2) / a))
                    }
                    let o = (y * width + x) * 3
                    out[o] = straight(sample(c0))
                    out[o + 1] = straight(sample(c1))
                    out[o + 2] = straight(sample(c2))
                }
            }
        }
        return RGBImage(width: width, height: height, pixels: pixels)
    }

    /// Palette images (1 to 8 bits per index) and grey below 8 bits.
    static func lowBit(_ image: CGImage, base: UnsafePointer<UInt8>, model: CGColorSpaceModel?) throws -> RGBImage {
        let width = image.width, height = image.height, bpc = image.bitsPerComponent, stride = image.bytesPerRow
        guard [1, 2, 4, 8].contains(bpc), image.bitsPerPixel == bpc else {
            throw D3Error.invalidRequest("unsupported image layout (\(image.bitsPerPixel) bits per pixel, \(bpc) per sample)")
        }
        var table: [[UInt8]] = []
        if model == .indexed, let space = image.colorSpace {
            let comps = space.baseColorSpace?.numberOfComponents ?? 3
            guard comps == 1 || comps == 3, let raw = space.colorTable else {
                throw D3Error.invalidRequest("unsupported palette colour space")
            }
            for i in 0 ..< raw.count / comps {
                let entry: [UInt8] = comps == 3 ? [raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]] : [raw[i], raw[i], raw[i]]
                table.append(entry)
            }
        } else if model != .monochrome {
            throw D3Error.invalidRequest("unsupported image layout (\(bpc)-bit colour)")
        }
        let mask = (1 << bpc) - 1
        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0 ..< height {
            let row = base + y * stride
            for x in 0 ..< width {
                let bit = x * bpc
                let v = (Int(row[bit / 8]) >> (8 - bpc - bit % 8)) & mask
                let o = (y * width + x) * 3
                if table.isEmpty {
                    let g = UInt8(v * 255 / mask)
                    pixels[o] = g; pixels[o + 1] = g; pixels[o + 2] = g
                } else {
                    let c = v < table.count ? table[v] : [0, 0, 0]
                    pixels[o] = c[0]; pixels[o + 1] = c[1]; pixels[o + 2] = c[2]
                }
            }
        }
        return RGBImage(width: width, height: height, pixels: pixels)
    }

    /// Pillow's `cmyk2rgb` on inverted samples: each channel `(255 - k) - c·(255 - k) / 255`, rounded as `MULDIV255`.
    static func cmyk(width: Int, height: Int, base: UnsafePointer<UInt8>, stride: Int) -> RGBImage {
        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0 ..< height {
            let row = base + y * stride
            for x in 0 ..< width {
                // ImageIO hands Adobe JPEG CMYK over inverted (as stored); PIL reads it as "CMYK;I".
                let p = row + x * 4, nk = Int(p[3]), o = (y * width + x) * 3
                for c in 0 ..< 3 {
                    let t = (255 - Int(p[c])) * nk + 128
                    pixels[o + c] = UInt8(max(0, min(255, nk - (((t >> 8) + t) >> 8))))
                }
            }
        }
        return RGBImage(width: width, height: height, pixels: pixels)
    }
}

/// The bytes of a media input: a file, an http(s) download, a `data:<media>/...;base64,` URL or raw bytes.
enum MediaBytes {
    static func read(_ source: MediaSource, media: String) throws -> Data {
        switch source {
        case .data(let d): return d
        case .file(let url):
            do { return try Data(contentsOf: url) } catch {
                throw D3Error.invalidRequest("cannot read the \(media) \(url.path) (\(error.localizedDescription))")
            }
        case .url(let url): return try download(url, media: media)
        case .dataURL(let text): return try dataURL(text, media: media).data
        case .checkedVideo(let d): return d
        case .frames: throw D3Error.invalidRequest("frames are not encoded bytes")
        }
    }

    /// `data:<media>/<subtype>[;params];base64,<payload>` -> (subtype with its parameters, bytes), as
    /// `_split_data_url` / `_decode_base64`: the head before the first comma matched lower-cased and trimmed, the
    /// base64 strict (no whitespace). `limit`: refuse more decoded bytes than this (the server's caps).
    static func dataURL(_ text: String, media: String, limit: Int? = nil) throws -> (subtype: String, data: Data) {
        let parts = text.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: false)
        let head = parts[0].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let opening = "data:\(media)/", closing = ";base64"
        guard parts.count == 2, head.hasPrefix(opening), head.hasSuffix(closing), head.count >= opening.count + closing.count else {
            throw D3Error.invalidRequest("expected a base64 data URL: data:\(media)/<type>;base64,<data>")
        }
        let rest = String(head.dropFirst(opening.count).dropLast(closing.count))
        let payload = parts[1]
        if let limit, payload.utf8.count > (limit + 2) / 3 * 4 {
            throw D3Error.invalidRequest("the encoded data exceeds the \(grouped(limit)) byte limit")
        }
        guard let data = Data(base64Encoded: String(payload)) else {
            throw D3Error.invalidRequest("the data URL does not hold valid base64")
        }
        if let limit, data.count > limit {
            throw D3Error.invalidRequest("the decoded data has \(grouped(data.count)) bytes, over the \(grouped(limit)) byte limit")
        }
        return (rest, data)
    }

    /// `f"{n:,}"`.
    static func grouped(_ n: Int) -> String { n.formatted(.number.locale(Locale(identifier: "en_US"))) }

    static func download(_ url: URL, media: String) throws -> Data {
        let semaphore = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var result: Result<Data, Error> = .failure(D3Error.invalidRequest("download did not finish"))
        var request = URLRequest(url: url, timeoutInterval: 30)
        request.setValue("d3-swift-mlx", forHTTPHeaderField: "User-Agent")
        URLSession.shared.dataTask(with: request) { data, response, error in
            if let error { result = .failure(error) }
            else if let http = response as? HTTPURLResponse, !(200 ..< 300).contains(http.statusCode) {
                result = .failure(D3Error.invalidRequest("HTTP \(http.statusCode) for the \(media) \(url)"))
            } else if let data, data.count <= ImageDecoder.downloadLimit { result = .success(data) }
            else { result = .failure(D3Error.invalidRequest("the \(media) at \(url) is over \(ImageDecoder.downloadLimit) bytes")) }
            semaphore.signal()
        }.resume()
        semaphore.wait()
        return try result.get()
    }
}

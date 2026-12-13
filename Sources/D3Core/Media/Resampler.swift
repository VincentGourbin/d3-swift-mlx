// Resampler.swift - antialiased bicubic resize of 8-bit RGB images, as Pillow computes it
// Copyright 2026 Vincent Gourbin
//
// The reference resizes with torchvision (`resize(uint8, BICUBIC, antialias=True)`), whose uint8 path follows
// Pillow's `ImagingResample`: separable passes (horizontal, then vertical), a bicubic kernel with a = -0.5
// stretched by the scale when downsampling, weights normalized then turned into 22-bit fixed point, each pass
// rounded and clipped to 8 bits. Measured on this Mac: torchvision and Pillow differ by at most 2 levels on
// 0.02 % of the pixels of the README receipt; this is Pillow's algorithm (src/libImaging/Resample.c, HPND).

import Foundation

enum Resampler {
    private static let precisionBits = 32 - 8 - 2

    private static func bicubic(_ x: Double) -> Double {
        let a = -0.5, x = abs(x)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }

    /// Per output pixel: first input pixel and fixed-point weights (`precompute_coeffs` + `normalize_coeffs_8bpc`).
    private static func coefficients(inSize: Int, outSize: Int) -> [(start: Int, weights: [Int32])] {
        let scale = Double(inSize) / Double(outSize)
        let filterScale = max(scale, 1)
        let support = 2 * filterScale
        return (0 ..< outSize).map { xx in
            let center = (Double(xx) + 0.5) * scale
            let ss = 1 / filterScale
            let xmin = max(Int(center - support + 0.5), 0)
            let xmax = min(Int(center - (-support) + 0.5), inSize) - xmin
            var k = (0 ..< max(xmax, 0)).map { bicubic((Double($0 + xmin) - center + 0.5) * ss) }
            let total = k.reduce(0, +)
            if total != 0 { k = k.map { $0 / total } }
            let one = Double(1 << precisionBits)
            return (xmin, k.map { Int32($0 < 0 ? (-0.5 + $0 * one) : (0.5 + $0 * one)) })
        }
    }

    private static func clip8(_ v: Int64) -> UInt8 {
        let shifted = v >> Int64(precisionBits)
        return UInt8(clamping: shifted)
    }

    /// `image` resized to `width` x `height`.
    static func resize(_ image: RGBImage, width: Int, height: Int) -> RGBImage {
        if image.width == width, image.height == height { return image }
        var current = image.pixels
        var w = image.width
        let h = image.height
        // Horizontal pass.
        if width != image.width {
            let coeffs = coefficients(inSize: image.width, outSize: width)
            var out = [UInt8](repeating: 0, count: h * width * 3)
            current.withUnsafeBufferPointer { src in
                for y in 0 ..< h {
                    let row = y * w * 3
                    for (x, c) in coeffs.enumerated() {
                        for ch in 0 ..< 3 {
                            var acc = Int64(1) << Int64(precisionBits - 1)
                            for (i, weight) in c.weights.enumerated() {
                                acc += Int64(src[row + (c.start + i) * 3 + ch]) * Int64(weight)
                            }
                            out[(y * width + x) * 3 + ch] = clip8(acc)
                        }
                    }
                }
            }
            current = out
            w = width
        }
        // Vertical pass.
        if height != image.height {
            let coeffs = coefficients(inSize: h, outSize: height)
            var out = [UInt8](repeating: 0, count: height * w * 3)
            current.withUnsafeBufferPointer { src in
                for (y, c) in coeffs.enumerated() {
                    for x in 0 ..< w * 3 {
                        var acc = Int64(1) << Int64(precisionBits - 1)
                        for (i, weight) in c.weights.enumerated() {
                            acc += Int64(src[(c.start + i) * w * 3 + x]) * Int64(weight)
                        }
                        out[y * w * 3 + x] = clip8(acc)
                    }
                }
            }
            current = out
        }
        return RGBImage(width: width, height: height, pixels: current)
    }
}

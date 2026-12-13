// ReferenceProfiles.swift - named, measured settings: 4 / 8 / 16 bits x fast / lean
// Copyright 2026 Vincent Gourbin
//
// The reference-profile standard of the author's MLX Swift ports (yue2-mlx-swift, qwen38-mlx-swift): a profile
// fixes every setting that matters, and each field is a knob `D3Engine.Options` already has. Measurements:
// docs/Benchmarks.md (Apple M3 Max, 96 GB); the decision and its open points:
// docs/knowledge/decisions/reference-profiles.md.

import Foundation

public struct D3ReferenceProfile: Sendable, Identifiable, Equatable {
    public enum Bits: String, CaseIterable, Sendable { case four = "4", eight = "8", sixteen = "16" }
    /// `fast`: buffer cache kept between requests (2 GB), question blocks 64 per pass.
    /// `lean`: small buffer cache (256 MB) freed after each request, question blocks 16 per pass.
    public enum Kind: String, CaseIterable, Sendable { case fast, lean }

    public let bits: Bits
    public let kind: Kind
    /// Weights: the pinned bf16 checkpoint, text tower quantized at load for 8 and 4 bits (group 64; vision
    /// tower, norms, convolutions and readout keep their dtype), or the package's prequantized pack (`D3Pack`),
    /// which gives the same arrays.
    public let precision: D3Engine.Precision
    public let cacheLimitMB: Int?
    public let clearCacheAfterRequest: Bool
    public let maxRowsPerPass: Int
    /// false: text only, the vision tower is not loaded (`textOnlyVariant()`).
    public let loadVision: Bool
    public let summary: String

    public var id: String { "\(bits.rawValue)bit-\(kind.rawValue)" + (loadVision ? "" : "-text") }

    /// The engine options this profile fixes (permutation averaging stays the caller's choice).
    public var options: D3Engine.Options {
        var o = D3Engine.Options()
        o.precision = precision
        o.cacheLimit = cacheLimitMB.map { $0 << 20 }
        o.clearCacheAfterRequest = clearCacheAfterRequest
        o.maxRowsPerPass = maxRowsPerPass
        o.loadVision = loadVision
        return o
    }

    /// The same profile without the vision tower (0.67 GB less; requests with images or videos are refused).
    public func textOnlyVariant() -> D3ReferenceProfile {
        D3ReferenceProfile(bits: bits, kind: kind, precision: precision, cacheLimitMB: cacheLimitMB,
                           clearCacheAfterRequest: clearCacheAfterRequest, maxRowsPerPass: maxRowsPerPass,
                           loadVision: false, summary: summary + " Text only.")
    }

    /// A profile id (`8bit-fast`, `16bit-lean-text`, ...).
    public static func named(_ id: String) -> D3ReferenceProfile? {
        if id.hasSuffix("-text") { return named(String(id.dropLast(5)))?.textOnlyVariant() }
        return all.first { $0.id == id }
    }

    static func make(_ bits: Bits, _ kind: Kind, _ summary: String) -> D3ReferenceProfile {
        let precision: D3Engine.Precision = switch bits { case .four: .int4; case .eight: .int8; case .sixteen: .bf16 }
        return D3ReferenceProfile(bits: bits, kind: kind, precision: precision,
                                  cacheLimitMB: kind == .fast ? 2048 : 256, clearCacheAfterRequest: kind == .lean,
                                  maxRowsPerPass: kind == .fast ? 64 : 16, loadVision: true, summary: summary)
    }

    /// Measured on 2026-12-12 (docs/Benchmarks.md). Recommended default: 16bit-fast.
    public static let all: [D3ReferenceProfile] = [
        make(.four, .fast, "Smallest weights (1.7 GB); answers within 0.05 of bf16 on the README requests."),
        make(.four, .lean, "Smallest footprint: 4-bit text tower, cache freed after each request."),
        make(.eight, .fast, "Near-bf16 answers (within 0.003) with 1.8 GB less weight memory."),
        make(.eight, .lean, "Near-bf16 answers, cache freed after each request."),
        make(.sixteen, .fast, "The checkpoint as published (bf16): the reference numerics. Default."),
        make(.sixteen, .lean, "bf16 numerics, cache freed after each request."),
    ]
}

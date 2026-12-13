// PrequantizedPackTests.swift - prequantized packs: the format (no weights), then every local pack against
// quantizing its bf16 package at load (real weights)
// Copyright 2026 Vincent Gourbin

import Foundation
import MLX
import Testing
@testable import D3Core

@Suite(.serialized) struct PrequantizedPackFormatTests {
    @Test func metadata() throws {
        #expect(try D3PrequantizedPack.quantization(["format": "pt"]) == nil)
        #expect(try D3PrequantizedPack.quantization([:]) == nil)
        let q = try #require(try D3PrequantizedPack.quantization(
            ["format": D3PrequantizedPack.format, "bits": "4", "group_size": "64"]))
        #expect(q.bits == 4 && q.groupSize == 64)
        #expect(throws: D3Error.self) { try D3PrequantizedPack.quantization(["format": "d3-mlx-swift-prequantized-v9", "bits": "4", "group_size": "64"]) }
        #expect(throws: D3Error.self) { try D3PrequantizedPack.quantization(["format": D3PrequantizedPack.format, "bits": "3", "group_size": "64"]) }
    }

    /// A layer read back from a tagged file is the layer `Dense.quantize` made: same arrays, same output.
    @Test func quantizedLayerRoundTrip() throws {
        let w = MLXRandom.normal([128, 256]).asType(.bfloat16)
        let reference = Dense(weight: w)
        reference.quantize(bits: 4)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("d3-pack-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("model.safetensors")
        try MLX.save(arrays: reference.tensors("layer"), metadata: ["format": D3PrequantizedPack.format, "bits": "4", "group_size": "64"], url: url)

        let store = try WeightStore.load(url, dtype: .bfloat16)
        let dense = try store.dense("layer")
        #expect(dense.quantizationBits == 4 && store.remaining.isEmpty)
        for (a, b) in zip(dense.arrays, reference.arrays) { #expect(a.dtype == b.dtype && arrayEqual(a, b).item(Bool.self)) }
        let x = MLXRandom.normal([3, 256]).asType(.bfloat16)
        #expect(arrayEqual(dense(x), reference(x)).item(Bool.self))

        // The same tensors without the format tag are refused, not read as bf16.
        try MLX.save(arrays: reference.tensors("layer"), url: url)
        #expect(throws: D3Error.self) { try WeightStore.load(url, dtype: .bfloat16).dense("layer") }
    }
}

enum PackGate {
    static var root: URL? {
        guard let root = Gate.environment["D3_MODELS_DIR"], !root.isEmpty else { return nil }
        return URL(fileURLWithPath: (root as NSString).expandingTildeInPath)
    }

    /// `<package>/int<bits>` for every pack in the models directory whose bf16 package is there too.
    static var available: [String] {
        guard let root else { return [] }
        return D3Package.all.flatMap { p in [8, 4].map { (p, $0) } }.filter { p, bits in
            PackageGate.directory(p.id) != nil && FileManager.default.fileExists(
                atPath: D3Pack.directory(package: p.id, bits: bits, in: root).appendingPathComponent("model.safetensors").path)
        }.map { "\($0.0.id)/int\($0.1)" }
    }
}

@Suite(.enabled(if: !PackGate.available.isEmpty, "needs D3_MODELS_DIR with a pack (`d3 export-pack`) and its package"),
       .serialized)
struct RealPrequantizedPackTests {
    static func split(_ id: String) -> (String, Int) {
        let parts = id.split(separator: "/")
        return (String(parts[0]), Int(parts[1].dropFirst(3))!)
    }

    /// Every tensor of the pack equals quantizing the bf16 package at load, to the bit.
    @Test(arguments: PackGate.available)
    func sameTensors(_ id: String) throws {
        let (name, bits) = Self.split(id)
        let source = PackageGate.directory(name)!, pack = D3Pack.directory(package: name, bits: bits, in: PackGate.root!)
        let configuration = try ModelConfiguration.load(directory: source)
        try withError {
            let quantized = try D3Model(directory: source, configuration: configuration)
            quantized.quantize(bits: bits)
            let loaded = try D3Model(directory: pack, configuration: try ModelConfiguration.load(directory: pack))
            #expect(loaded.prequantizedBits == bits)
            var compared = 0
            for (a, b) in zip(quantized.parts, loaded.parts) {
                #expect(a.count == b.count)
                for (x, y) in zip(a, b) {
                    #expect(x.dtype == y.dtype && x.shape == y.shape && arrayEqual(x, y).item(Bool.self))
                    compared += 1
                }
                Memory.clearCache()
            }
            print("PACK \(id) tensors identical: \(compared)")
        }
        Memory.clearCache()
    }

    /// The engine on the pack answers exactly as the engine quantizing at load; the load peaks of both, printed.
    @Test(arguments: PackGate.available)
    func sameAnswers(_ id: String) async throws {
        let (name, bits) = Self.split(id)
        let dump = try #require(PackageGate.dump(name))
        let source = PackageGate.directory(name)!, pack = D3Pack.directory(package: name, bits: bits, in: PackGate.root!)
        var options = D3Engine.Options()
        options.precision = bits == 8 ? .int8 : .int4
        var answers: [[JSONValue]] = []
        for dir in [source, pack] {
            Memory.clearCache()
            Memory.peakMemory = 0
            let engine = try await D3Engine.load(directory: dir, options: options)
            let (active, peak, _) = await engine.memory(resetPeak: true)
            print(String(format: "PACK %@ load from %@: %.2f s, MLX active %.2f GB, peak %.2f GB", id,
                         dir == pack ? "pack" : "bf16", engine.loadSeconds, Double(active) / 1e9, Double(peak) / 1e9))
            var got: [JSONValue] = []
            for caseName in ["text", "json", "image"] {
                let body = Fixture.json(dump[caseName]!["request"])
                got.append(try await engine.systemOne(SystemOneRequest(
                    state: body["state"] ?? .null, questions: body["questions"]?.objectValue ?? [:],
                    images: body["images"] == nil ? [] : [.file(dir.appendingPathComponent("assets/example-receipt.png"))])))
            }
            answers.append(got)
        }
        #expect(answers[0] == answers[1], "\(id): the pack answers differently from quantizing at load")
        print("PACK \(id) answers identical: \(answers[0] == answers[1])")

        // A pack refuses another precision.
        var bf16 = D3Engine.Options()
        bf16.precision = .bf16
        await #expect(throws: D3Error.self) { _ = try await D3Engine.load(directory: pack, options: bf16) }
        Memory.clearCache()
    }
}

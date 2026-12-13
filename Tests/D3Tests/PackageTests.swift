// PackageTests.swift - the package catalogue, decision_config.json variants and sharded checkpoints (no weights)
// Copyright 2026 Vincent Gourbin

import Foundation
import MLX
import Testing
@testable import D3Core

@Suite(.serialized) struct PackageTests {
    static func decision(_ extra: [(String, JSONValue)]) -> JSONValue {
        let codes = Fixture.codes
        var o = JSONObject([("format_version", 1), ("prompt", "d3"), ("pooling", "last"), ("readout_dtype", "float32"),
                            ("codes", .array(codes.map { .string($0) })),
                            ("token_ids", .array(codes.indices.map { .int($0) }))])
        for (k, v) in extra { o[k] = v }
        return .object(o)
    }

    @Test func attentionModes() throws {
        let bidir = try DecisionConfiguration.parse(Self.decision([("attention_mode", "prefix_bidir")]))
        #expect(bidir.attentionMode == .prefixBidir)
        let noncausal = try DecisionConfiguration.parse(Self.decision([("attention_mode", "noncausal_full_attention")]))
        #expect(noncausal.attentionMode == .noncausalFullAttention)
        #expect(throws: D3Error.self) { try DecisionConfiguration.parse(Self.decision([("attention_mode", "causal")])) }
    }

    /// d3-turbo / d3-ultra features are refused at load, not answered differently from the reference.
    @Test func unportedFeaturesAreRefused() {
        let turbo: [(String, JSONValue)] = [("attention_mode", "prefix_bidir"),
                                            ("systemone", ["question_types": ["box", "track"], "image_placements": ["state", "criteria"]])]
        #expect(throws: D3Error.self) { try DecisionConfiguration.parse(Self.decision(turbo)) }
        #expect(throws: D3Error.self) {
            try DecisionConfiguration.parse(Self.decision([("attention_mode", "prefix_bidir"), ("prompt_layout", "header-v1")]))
        }
        #expect(throws: D3Error.self) {
            try DecisionConfiguration.parse(Self.decision([("attention_mode", "prefix_bidir"),
                                                           ("temperature_by_questions", ["max_questions": [1]])]))
        }
    }

    @Test func catalogue() throws {
        #expect(D3Package.all.first?.id == "d3.1-nano")
        #expect(D3Weights.revision == D3Package.d31Nano.revision)
        #expect(D3Package.named("vllm-sr/d3-lite")?.id == "d3-lite")
        #expect(D3Package.named("d3-turbo") == nil)
        for p in D3Package.all {
            #expect(p.files.allSatisfy { $0.sha256?.count == 64 && $0.size > 0 && $0.revision == p.revision })
            let weights = p.files.map(\.path).filter { $0.hasPrefix("model") && $0.hasSuffix(".safetensors") }
            let indexed = p.files.contains { $0.path == "model.safetensors.index.json" }
            #expect(weights == ["model.safetensors"] || (indexed && !weights.isEmpty), "\(p.id) weights \(weights)")
            #expect(p.files.contains { $0.path == "readout.safetensors" })
        }
    }

    @Test func shardedCheckpoint() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("d3-shards-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try MLX.save(arrays: ["a": MLXArray([1, 2] as [Float])], url: dir.appendingPathComponent("model-00001-of-00002.safetensors"))
        try MLX.save(arrays: ["b": MLXArray([3] as [Float])], url: dir.appendingPathComponent("model-00002-of-00002.safetensors"))
        let index = #"{"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#
        try Data(index.utf8).write(to: dir.appendingPathComponent("model.safetensors.index.json"))
        let store = try WeightStore.load(directory: dir, dtype: .float32)
        #expect(store.remaining == ["a", "b"])
        #expect(try store.take("b").asArray(Float.self) == [3])
        // An index naming a tensor no shard holds is an error, not a silently missing weight.
        let bad = #"{"weight_map": {"a": "model-00001-of-00002.safetensors", "c": "model-00002-of-00002.safetensors"}}"#
        try Data(bad.utf8).write(to: dir.appendingPathComponent("model.safetensors.index.json"))
        #expect(throws: D3Error.self) { try WeightStore.load(directory: dir, dtype: .float32) }
    }

    @Test func modelNameFromManifestOrDirectory() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("d3-lite")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(packageName(dir) == "d3-lite")
        try Data(#"{"model_name": "d3-edge"}"#.utf8).write(to: dir.appendingPathComponent("MODEL_MANIFEST.json"))
        #expect(packageName(dir) == "d3-edge")
    }
}

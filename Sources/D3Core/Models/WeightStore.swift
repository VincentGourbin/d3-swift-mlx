// WeightStore.swift - the checkpoint's tensors, taken by name, cast to the working dtype
// Copyright 2026 Vincent Gourbin
//
// Every tensor of model.safetensors must be taken by exactly one module (`remaining` is checked after the
// model is built): a renamed or missing tensor is an error at load, never a silently random weight. Arrays
// stay lazy until each module evaluates its own part (no global eval of every parameter at once).
//
// A prequantized pack (`D3PrequantizedPack`) stores the text tower's matrices as `<name>.weight` (packed uint32),
// `<name>.scales` and `<name>.biases`, tagged in the safetensors metadata with the format, bits and group size.

import Foundation
import MLX

public final class WeightStore {
    private var parameters: [String: MLXArray]
    /// The dtype matrices and embeddings are cast to (bf16 by default, the checkpoint's own).
    public let dtype: DType
    /// Set when the file is a prequantized pack: its matrices' bits and group size.
    public let quantization: (bits: Int, groupSize: Int)?
    /// The linear layers built so far (`dense(_:)`) with their checkpoint names: what a pack export quantizes.
    private(set) var taken: [(name: String, dense: Dense)] = []

    public init(parameters: [String: MLXArray], dtype: DType, quantization: (bits: Int, groupSize: Int)? = nil) {
        self.parameters = parameters
        self.dtype = dtype
        self.quantization = quantization
    }

    public static func load(_ url: URL, dtype: DType) throws -> WeightStore {
        guard FileManager.default.fileExists(atPath: url.path) else { throw D3Error.missingFile(url.lastPathComponent) }
        let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
        return WeightStore(parameters: arrays, dtype: dtype, quantization: try D3PrequantizedPack.quantization(metadata))
    }

    /// The checkpoint of a package: `model.safetensors`, else the shards `model.safetensors.index.json` names.
    public static func load(directory: URL, dtype: DType) throws -> WeightStore {
        let single = directory.appendingPathComponent("model.safetensors")
        if FileManager.default.fileExists(atPath: single.path) { return try load(single, dtype: dtype) }
        let index = directory.appendingPathComponent("model.safetensors.index.json")
        guard FileManager.default.fileExists(atPath: index.path) else {
            throw D3Error.missingFile("model.safetensors (or model.safetensors.index.json)")
        }
        guard case .object(let map)? = try JSONParser.parse(Data(contentsOf: index))["weight_map"] else {
            throw D3Error.weightMismatch("model.safetensors.index.json has no weight_map")
        }
        var parameters: [String: MLXArray] = [:]
        var expected = Set<String>()
        for shard in Set(map.members.compactMap { $0.value.stringValue }).sorted() {
            let url = directory.appendingPathComponent(shard)
            guard FileManager.default.fileExists(atPath: url.path) else { throw D3Error.missingFile(shard) }
            for (name, array) in try MLX.loadArrays(url: url) { parameters[name] = array }
        }
        for member in map { expected.insert(member.key) }
        guard Set(parameters.keys) == expected else {
            throw D3Error.weightMismatch("the shards do not hold exactly the tensors the index names")
        }
        return WeightStore(parameters: parameters, dtype: dtype)
    }

    /// Removes and returns one tensor in the working dtype.
    public func take(_ name: String) throws -> MLXArray {
        try takeRaw(name).asType(dtype)
    }

    /// Removes and returns one tensor as stored.
    public func takeRaw(_ name: String) throws -> MLXArray {
        guard let value = parameters.removeValue(forKey: name) else { throw D3Error.weightMismatch("no tensor \(name)") }
        return value
    }

    /// A zero-centred RMSNorm gain stored as `w`, returned as the float32 `1 + w` the norm multiplies by.
    public func takeGain(_ name: String) throws -> MLXArray {
        try takeRaw(name).asType(.float32) + 1
    }

    /// A linear layer `name.weight` (and `name.bias` when `bias`); quantized when the pack stores it so.
    func dense(_ name: String, bias: Bool = false) throws -> Dense {
        let b = bias ? try take("\(name).bias") : nil
        let dense: Dense
        if parameters["\(name).scales"] == nil {
            dense = Dense(weight: try take("\(name).weight"), bias: b)
        } else {
            guard let quantization else {
                throw D3Error.weightMismatch("\(name) is quantized but the file is not a tagged d3 pack")
            }
            // As stored: the packed uint32 weight, and the scales and biases in the dtype `MLX.quantized` gave them.
            dense = Dense(quantized: try takeRaw("\(name).weight"), scales: try takeRaw("\(name).scales"),
                          biases: try takeRaw("\(name).biases"), bias: b, bits: quantization.bits,
                          groupSize: quantization.groupSize)
        }
        taken.append((name, dense))
        return dense
    }

    /// Drops every tensor whose name starts with `prefix` (a part this run does not load), returning the count.
    @discardableResult
    func discard(prefix: String) -> Int {
        let names = parameters.keys.filter { $0.hasPrefix(prefix) }
        for n in names { parameters.removeValue(forKey: n) }
        return names.count
    }

    /// Every tensor not yet taken, as stored (a pack export starts from them).
    var tensors: [String: MLXArray] { parameters }

    /// Tensors not taken by any module (must be empty once the model is built).
    public var remaining: [String] { parameters.keys.sorted() }
}

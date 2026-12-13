// PrequantizedPack.swift - a d3 package whose text tower is already quantized (8 or 4 bits), loadable on its own
// Copyright 2026 Vincent Gourbin
//
// Quantizing at load reads the whole bf16 checkpoint first (4.4 GB for d3.1-nano): too much to download and to
// hold on an iPhone. A pack stores what `D3Model.quantize` produces, once: the text tower's matrices as packed
// uint32 weights with their scales and biases (affine, group 64), every other tensor as published. Loading it
// gives the same arrays as quantizing at load, so the same answers to the bit. The safetensors metadata names
// the format, the bits, the group size and the source package and revision. A pack directory holds every file
// the engine reads (config, decision config, tokenizer, manifest, readout, the example image), plus the source
// package's LICENSE and NOTICE (Apache-2.0).

import Foundation
import MLX

public enum D3PrequantizedPack {
    /// The `format` value of a pack's safetensors metadata.
    public static let format = "d3-mlx-swift-prequantized-v1"
    /// Files copied unchanged from the source package, next to the pack's `model.safetensors`.
    public static let copiedFiles = ["config.json", "decision_config.json", "tokenizer_config.json", "tokenizer.json",
                                     "MODEL_MANIFEST.json", "readout.safetensors", "assets/example-receipt.png",
                                     "LICENSE", "NOTICE"]

    /// The bits and group size a safetensors file's metadata declares; nil for a plain checkpoint. An unknown
    /// d3 pack format, or bits other than 4 or 8, is an error rather than a silent misread.
    static func quantization(_ metadata: [String: String]) throws -> (bits: Int, groupSize: Int)? {
        guard let tag = metadata["format"], tag.hasPrefix("d3-") else { return nil }
        guard tag == format else { throw D3Error.weightMismatch("unknown pack format \(tag) (this engine reads \(format))") }
        guard let bits = metadata["bits"].flatMap(Int.init), [4, 8].contains(bits),
              let group = metadata["group_size"].flatMap(Int.init), group > 0 else {
            throw D3Error.weightMismatch("the pack's metadata has no valid bits / group_size")
        }
        return (bits, group)
    }

    /// Writes the `bits` pack of the bf16 package in `source` to `destination` (created; replaced if present):
    /// the quantized `model.safetensors`, written atomically, and the files of `copiedFiles`. `repository` and
    /// `revision` name the source in the metadata.
    public static func export(from source: URL, bits: Int, to destination: URL, repository: String,
                              revision: String, groupSize: Int = 64) throws {
        guard [4, 8].contains(bits) else { throw D3Error.invalidRequest("a pack is 4 or 8 bits, not \(bits)") }
        let fm = FileManager.default
        for file in copiedFiles where !fm.fileExists(atPath: source.appendingPathComponent(file).path) {
            throw D3Error.missingFile(file)
        }
        try withError {
            let raw = try WeightStore.load(directory: source, dtype: .bfloat16)
            guard raw.quantization == nil else { throw D3Error.invalidRequest("\(source.lastPathComponent) is already a pack") }
            var tensors = raw.tensors
            let configuration = try ModelConfiguration.load(directory: source)
            let model = try D3Model(directory: source, configuration: configuration, dtype: .bfloat16, loadVision: true)
            model.quantize(bits: bits, groupSize: groupSize)
            for (name, dense) in model.textDense {
                guard tensors.removeValue(forKey: "\(name).weight") != nil else {
                    throw D3Error.weightMismatch("no tensor \(name).weight")
                }
                tensors.merge(dense.tensors(name)) { _, new in new }
            }
            // One tensor at a time, never the whole tree at once.
            for (_, value) in tensors { eval(value) }

            try fm.createDirectory(at: destination, withIntermediateDirectories: true)
            let target = destination.appendingPathComponent("model.safetensors")
            let temporary = destination.appendingPathComponent(".tmp-model.safetensors")
            try? fm.removeItem(at: temporary)
            try MLX.save(arrays: tensors, metadata: [
                "format": format, "bits": String(bits), "group_size": String(groupSize),
                "source_repository": repository, "source_revision": revision,
            ], url: temporary)
            _ = try fm.replaceItemAt(target, withItemAt: temporary)
        }
        for file in copiedFiles {
            let to = destination.appendingPathComponent(file)
            try fm.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? fm.removeItem(at: to)
            try fm.copyItem(at: source.appendingPathComponent(file), to: to)
        }
    }
}

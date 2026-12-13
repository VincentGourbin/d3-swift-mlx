// D3Model.swift - a d3 checkpoint: Qwen3.5 text tower, vision tower and the 255-way code readout
// Copyright 2026 Vincent Gourbin

import Foundation
import MLX

public final class D3Model {
    public let configuration: ModelConfiguration
    let text: TextModel
    /// nil when loaded text-only (`loadVision: false`): requests with images or videos are refused.
    let visionTower: VisionModel?
    /// `[255, hidden]` float32: one row per answer code (`readout.safetensors`).
    let readout: MLXArray
    /// The bits of a prequantized pack's text tower; nil for a bf16 checkpoint.
    public let prequantizedBits: Int?
    /// The text tower's linear layers by checkpoint name (embeddings first): what `quantize` and a pack export touch.
    let textDense: [(name: String, dense: Dense)]

    /// Loads `model.safetensors` or its shards (in `dtype`, bf16 by default as the checkpoint) and `readout.safetensors`
    /// (always float32). Every checkpoint tensor must be taken by one module. `loadVision: false` skips the
    /// vision tower (0.33 B parameters, 0.67 GB in bf16) for text-only use.
    public init(directory: URL, configuration: ModelConfiguration, dtype: DType = .bfloat16, loadVision: Bool = true) throws {
        self.configuration = configuration
        let store = try WeightStore.load(directory: directory, dtype: dtype)
        text = try TextModel(store, configuration.text)
        let named = store.taken.filter { $0.name.hasPrefix("language_model.") }
        guard Set(named.map { ObjectIdentifier($0.dense) }) == Set(text.dense.map(ObjectIdentifier.init)),
              named.count == text.dense.count else {
            throw D3Error.weightMismatch("the text tower's linear layers do not match the checkpoint's names")
        }
        textDense = named
        let bits = Set(text.dense.map(\.quantizationBits))
        guard bits.count == 1 else { throw D3Error.weightMismatch("the pack quantizes only part of the text tower") }
        prequantizedBits = bits.first!
        if loadVision {
            visionTower = try VisionModel(store, configuration.vision)
        } else {
            store.discard(prefix: "visual.")
            visionTower = nil
        }
        guard store.remaining.isEmpty else {
            throw D3Error.weightMismatch("unused tensors in the checkpoint: \(store.remaining.prefix(5))")
        }
        let readoutStore = try WeightStore.load(directory.appendingPathComponent("readout.safetensors"), dtype: .float32)
        readout = try readoutStore.take("weight")
        guard readout.shape == [D3Format.maxOptions, configuration.text.hiddenSize] else {
            throw D3Error.weightMismatch("readout weight has shape \(readout.shape)")
        }
    }

    /// Every array of the model (for a one-time evaluation per part after loading).
    var parts: [[MLXArray]] {
        [text.embedTokens.arrays] + text.layers.map { layer in
            layer.dense.flatMap(\.arrays) + [layer.inputNorm.gain, layer.postNorm.gain]
                + (layer.linear.map { [$0.convWeight, $0.aLog, $0.dtBias, $0.norm.weight] } ?? [])
                + (layer.attention.map { [$0.qNorm.gain, $0.kNorm.gain] } ?? [])
        } + [[text.norm.gain, readout]] + (visionTower?.parts ?? [])
    }

    /// The vision tower, or the error a text-only load gives a request with images or videos.
    func vision() throws -> VisionModel {
        guard let visionTower else {
            throw D3Error.invalidRequest("image and video inputs are not available: the model was loaded text-only")
        }
        return visionTower
    }

    /// Code logits (float32, `[B, 255]`) of final-norm hidden states `[B, H]`, codes past each row's option
    /// count masked to -inf; then the softmax at `temperature`.
    func probabilities(hidden: MLXArray, counts: [Int], temperature: Double) -> MLXArray {
        let logits = matmul(hidden.asType(.float32), readout.T)
        let codes = MLXArray(0 ..< Int32(D3Format.maxOptions)).reshaped([1, -1])
        let invalid = codes .>= MLXArray(counts.map(Int32.init)).reshaped([-1, 1])
        let masked = MLX.which(invalid, MLXArray(-Float.infinity), logits)
        return softmax(masked / Float(temperature), axis: -1)
    }

    /// Replaces the text tower's matrices by affine-quantized ones (`bits` 4 or 8, group 64); the vision tower,
    /// the norms, the convolutions and the readout stay in their dtype.
    public func quantize(bits: Int, groupSize: Int = 64) {
        precondition(prequantizedBits == nil, "a prequantized pack is quantized once")
        for dense in text.dense { dense.quantize(bits: bits, groupSize: groupSize) }
    }
}

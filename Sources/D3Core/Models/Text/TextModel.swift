// TextModel.swift - the Qwen3.5 text tower under d3's two layouts: prefix_bidir (state once) and noncausal prompts
// Copyright 2026 Vincent Gourbin
//
// Port of `StateOnce` (d3_runtime.py, vllm-sr/d3.1-nano @ 2235850, Apache-2.0). Under the block mask the state
// never attends to a question, so its hidden states are the same for every question of a request. The state
// pass runs the state block (images and videos included) as one row: full-attention layers attend within the
// state in both directions and keep its keys and values; Gated DeltaNet layers run their causal scan and keep
// their recurrent and convolution states. The question pass runs a batch of question blocks, right padded, on
// that state; `questions` returns the final-norm hidden state of each row's last token.
//
// `noncausal_full_attention` (`PromptEncoder`, vllm-sr/d3-lite @ 6c01fba): every question's whole prompt is one
// row, the full-attention layers read every prompt position of their row (earlier or later), the Gated DeltaNet
// layers scan causally. The reference left-pads; `prompts` right-pads instead, which gives the same values: RoPE
// scores depend only on position differences, and a causal scan never sees the padding after a row's tokens.

import Foundation
import MLX

/// What the state pass leaves for the question pass, per layer.
public final class StateCache {
    var delta: [Int: DeltaState] = [:]
    var attention: [Int: AttentionState] = [:]
    /// Tokens in the state block.
    public let length: Int
    /// The last state position on the text axis: question positions continue from `nextPosition`.
    public let nextPosition: Int

    init(length: Int, nextPosition: Int) {
        self.length = length
        self.nextPosition = nextPosition
    }

    var arrays: [MLXArray] {
        delta.values.flatMap { [$0.tail, $0.memory] } + attention.values.flatMap { [$0.keys, $0.values] }
    }
}

final class DecoderLayer {
    let inputNorm: GainRMSNorm, postNorm: GainRMSNorm
    let linear: GatedDeltaNet?
    let attention: GatedAttention?
    let mlp: SwiGLU

    init(_ store: WeightStore, index: Int, kind: TextConfiguration.LayerType, _ c: TextConfiguration) throws {
        let p = "language_model.layers.\(index)"
        inputNorm = GainRMSNorm(gain: try store.takeGain("\(p).input_layernorm.weight"), eps: c.rmsNormEps)
        postNorm = GainRMSNorm(gain: try store.takeGain("\(p).post_attention_layernorm.weight"), eps: c.rmsNormEps)
        linear = kind == .linearAttention ? try GatedDeltaNet(store, "\(p).linear_attn", c) : nil
        attention = kind == .fullAttention ? try GatedAttention(store, "\(p).self_attn", c) : nil
        mlp = try SwiGLU(store, "\(p).mlp")
    }

    var dense: [Dense] { mlp.dense + (linear?.dense ?? []) + (attention?.dense ?? []) }
}

public final class TextModel {
    let config: TextConfiguration
    let embedTokens: Dense
    let layers: [DecoderLayer]
    let norm: GainRMSNorm
    /// Hidden state after each layer of the last call, when set (parity tests).
    var record: ((Int, MLXArray) -> Void)?

    init(_ store: WeightStore, _ config: TextConfiguration) throws {
        self.config = config
        embedTokens = Dense(weight: try store.take("language_model.embed_tokens.weight"))
        layers = try config.layerTypes.enumerated().map { try DecoderLayer(store, index: $0.offset, kind: $0.element, config) }
        norm = GainRMSNorm(gain: try store.takeGain("language_model.norm.weight"), eps: config.rmsNormEps)
    }

    var dense: [Dense] { [embedTokens] + layers.flatMap(\.dense) }

    func embed(_ ids: MLXArray) -> MLXArray { embedTokens.rows(ids) }

    /// The state pass over `embeddings [1, S, H]` at `positions [3, 1, S]`.
    func state(_ embeddings: MLXArray, positions: MLXArray) -> StateCache {
        let rope = Rotary.table(positions: positions, config: config, dtype: embeddings.dtype)
        let last = positions[0, 0, -1].item(Int32.self)
        let cache = StateCache(length: embeddings.dim(1), nextPosition: Int(last) + 1)
        var h = embeddings
        for (i, layer) in layers.enumerated() {
            let normed = layer.inputNorm(h)
            let mixed: MLXArray
            if let linear = layer.linear {
                let (y, kept) = linear(normed, nil)
                cache.delta[i] = kept
                mixed = y
            } else {
                let (y, kept) = layer.attention!(normed, rope: rope, nil, mask: nil)
                cache.attention[i] = kept
                mixed = y
            }
            h = h + mixed
            h = h + layer.mlp(layer.postNorm(h))
            record?(i, h)
        }
        return cache
    }

    /// `noncausal_full_attention` over whole prompts `embeddings [B, L, H]` (right padded; `lengths` real tokens
    /// per row) at `positions [3, B, L]`. Returns the final-norm hidden state of each row's last real token.
    func prompts(_ embeddings: MLXArray, positions: MLXArray, lengths: [Int]) -> MLXArray {
        let batch = embeddings.dim(0), width = embeddings.dim(1)
        let rope = Rotary.table(positions: positions, config: config, dtype: embeddings.dtype)
        var h = embeddings
        var mask: MLXArray?
        if lengths.contains(where: { $0 < width }) {
            let present = MLXArray(0 ..< Int32(width)).reshaped([1, width]) .< MLXArray(lengths.map(Int32.init)).reshaped([batch, 1])
            h = h * present.expandedDimensions(axis: -1).asType(h.dtype)
            mask = present.reshaped([batch, 1, 1, width])
        }
        for (i, layer) in layers.enumerated() {
            let normed = layer.inputNorm(h)
            let mixed = if let linear = layer.linear {
                linear(normed, nil).0
            } else {
                layer.attention!(normed, rope: rope, nil, mask: mask).0
            }
            h = h + mixed
            h = h + layer.mlp(layer.postNorm(h))
            record?(i, h)
        }
        let last = MLXArray(lengths.map { Int32($0 - 1) })
        return norm(h[MLXArray(0 ..< Int32(batch)), last])
    }

    /// The question pass over `embeddings [B, T, H]` (right padded; `lengths` real tokens per row) on `cache`.
    /// Returns the final-norm hidden state of each row's last real token, `[B, H]`.
    func questions(_ cache: StateCache, embeddings: MLXArray, lengths: [Int]) -> MLXArray {
        let batch = embeddings.dim(0), width = embeddings.dim(1)
        let positions = Rotary.textPositions(start: cache.nextPosition, length: width, batch: batch)
        let rope = Rotary.table(positions: positions, config: config, dtype: embeddings.dtype)
        let padded = lengths.contains { $0 < width }
        var h = embeddings
        var mask: MLXArray?
        if padded {
            let present = MLXArray(0 ..< Int32(width)).reshaped([1, width]) .< MLXArray(lengths.map(Int32.init)).reshaped([batch, 1])
            h = h * present.expandedDimensions(axis: -1).asType(h.dtype)
            let keys = concatenated([MLXArray.ones([batch, cache.length], type: Bool.self), present], axis: 1)
            mask = keys.reshaped([batch, 1, 1, cache.length + width])
        }
        for (i, layer) in layers.enumerated() {
            let normed = layer.inputNorm(h)
            let mixed = if let linear = layer.linear {
                linear(normed, cache.delta[i]!).0
            } else {
                layer.attention!(normed, rope: rope, cache.attention[i]!, mask: mask).0
            }
            h = h + mixed
            h = h + layer.mlp(layer.postNorm(h))
            record?(i, h)
        }
        let last = MLXArray(lengths.map { Int32($0 - 1) })
        let picked = h[MLXArray(0 ..< Int32(batch)), last]  // [B, H]
        return norm(picked)
    }
}

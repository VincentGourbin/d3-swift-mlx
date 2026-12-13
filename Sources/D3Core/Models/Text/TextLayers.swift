// TextLayers.swift - norms, MLP, Gated DeltaNet and gated attention of the Qwen3.5 text tower
// Copyright 2026 Vincent Gourbin
//
// Port of `Qwen3_5RMSNorm`, `Qwen3_5RMSNormGated`, `Qwen3_5MLP`, `Qwen3_5GatedDeltaNet` and
// `Qwen3_5Attention` (transformers 5.17.0, Apache-2.0) as d3's `StateOnce` drives them (d3_runtime.py,
// vllm-sr/d3.1-nano @ 2235850, Apache-2.0): a state pass that keeps each layer's state, then a question pass
// that continues from it. Projections stay unfused, as stored.

import Foundation
import MLX
import MLXFast
import MLXNN

/// `Qwen3_5RMSNorm`: normalize in float32, multiply by the float32 gain `1 + w`, cast back.
struct GainRMSNorm {
    let gain: MLXArray
    let eps: Float
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: gain, eps: eps).asType(x.dtype)
    }
}

/// `Qwen3_5RMSNormGated`: float32 norm, cast back, times `w` in the input dtype, then times `silu(gate)` in
/// float32, cast back.
struct GatedRMSNorm {
    let weight: MLXArray
    let eps: Float
    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let normed = MLXFast.rmsNorm(x.asType(.float32), weight: MLXArray.ones([x.dim(-1)], dtype: .float32), eps: eps)
        let scaled = weight * normed.asType(x.dtype)
        return (scaled.asType(.float32) * silu(gate.asType(.float32))).asType(x.dtype)
    }
}

final class SwiGLU {
    let gate: Dense, up: Dense, down: Dense
    init(_ store: WeightStore, _ prefix: String) throws {
        gate = try store.dense("\(prefix).gate_proj")
        up = try store.dense("\(prefix).up_proj")
        down = try store.dense("\(prefix).down_proj")
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
    var dense: [Dense] { [gate, up, down] }
}

/// What a Gated DeltaNet layer keeps from the state pass.
struct DeltaState {
    var tail: MLXArray    // [1, kernel - 1, conv_dim]: the last inputs of the short convolution
    var memory: MLXArray  // [1, Hv, Dv, Dk] float32
}

final class GatedDeltaNet {
    let c: TextConfiguration
    let inQKV: Dense, inZ: Dense, inB: Dense, inA: Dense, outProj: Dense
    let convWeight: MLXArray  // [conv_dim, kernel, 1] (MLX channels-last depthwise layout)
    let aLog: MLXArray, dtBias: MLXArray
    let norm: GatedRMSNorm

    init(_ store: WeightStore, _ prefix: String, _ c: TextConfiguration) throws {
        self.c = c
        inQKV = try store.dense("\(prefix).in_proj_qkv")
        inZ = try store.dense("\(prefix).in_proj_z")
        inB = try store.dense("\(prefix).in_proj_b")
        inA = try store.dense("\(prefix).in_proj_a")
        outProj = try store.dense("\(prefix).out_proj")
        convWeight = try store.take("\(prefix).conv1d.weight").transposed(0, 2, 1)
        aLog = try store.takeRaw("\(prefix).A_log").asType(.float32)
        dtBias = try store.take("\(prefix).dt_bias")
        norm = GatedRMSNorm(weight: try store.take("\(prefix).norm.weight"), eps: c.rmsNormEps)
    }

    var dense: [Dense] { [inQKV, inZ, inB, inA, outProj] }

    /// `x [B, T, H]`; `state` nil for the state pass (zero history), else the state's tail and memory,
    /// broadcast to every row. Returns the layer output and, for the state pass, what it keeps.
    func callAsFunction(_ x: MLXArray, _ state: DeltaState?) -> (MLXArray, DeltaState?) {
        let batch = x.dim(0), steps = x.dim(1), window = c.linearConvKernelDim - 1
        let mixed = inQKV(x)
        let z = inZ(x).reshaped([batch, steps, c.linearValueHeads, c.linearValueHeadDim])
        let b = inB(x), a = inA(x)

        let history = state.map { broadcast($0.tail, to: [batch, window, c.convDim]) }
            ?? MLXArray.zeros([batch, window, c.convDim], dtype: mixed.dtype)
        let joined = concatenated([history, mixed], axis: 1)
        let conv = silu(conv1d(joined, convWeight, groups: c.convDim))
        let parts = split(conv, indices: [c.keyDim, 2 * c.keyDim], axis: -1)

        // The rule runs in float32 on L2-normalized queries and keys, queries scaled by 1/sqrt(Dk).
        func l2(_ t: MLXArray) -> MLXArray { t * rsqrt((t * t).sum(axis: -1, keepDims: true) + 1e-6) }
        let shapeK = [batch, steps, c.linearKeyHeads, c.linearKeyHeadDim]
        let q = l2(parts[0].reshaped(shapeK).asType(.float32)) * Float(pow(Double(c.linearKeyHeadDim), -0.5))
        let k = l2(parts[1].reshaped(shapeK).asType(.float32))
        let v = parts[2].reshaped([batch, steps, c.linearValueHeads, c.linearValueHeadDim]).asType(.float32)
        let beta = sigmoid(b).asType(.float32)
        let g = -exp(aLog) * softplus(a.asType(.float32) + dtBias.asType(.float32))
        let memory = state.map { broadcast($0.memory, to: [batch] + Array($0.memory.shape.dropFirst())) }
            ?? MLXArray.zeros([batch, c.linearValueHeads, c.linearValueHeadDim, c.linearKeyHeadDim], dtype: .float32)
        let (y, final) = GatedDeltaRule.apply(q, k, v, exp(g), beta, memory)

        let out = norm(y.asType(x.dtype).reshaped([-1, c.linearValueHeadDim]), gate: z.reshaped([-1, c.linearValueHeadDim]))
        let result = outProj(out.reshaped([batch, steps, -1]))
        guard state == nil else { return (result, nil) }
        // The convolution's last inputs (zero-padded on the left when the state is shorter than the window).
        let tail = joined[0..., (joined.dim(1) - window)...]
        return (result, DeltaState(tail: tail, memory: final))
    }
}

/// `nn.softplus` in float32: log(1 + e^x), as torch computes it (linear above 20).
func softplus(_ x: MLXArray) -> MLXArray {
    MLX.which(x .> 20, x, log1p(exp(x)))
}

/// Keys and values (RoPE applied) a full-attention layer keeps from the state pass.
struct AttentionState {
    let keys: MLXArray    // [1, KV, S, D]
    let values: MLXArray  // [1, KV, S, D]
}

final class GatedAttention {
    let c: TextConfiguration
    let qProj: Dense, kProj: Dense, vProj: Dense, oProj: Dense
    let qNorm: GainRMSNorm, kNorm: GainRMSNorm
    let scale: Float

    init(_ store: WeightStore, _ prefix: String, _ c: TextConfiguration) throws {
        self.c = c
        qProj = try store.dense("\(prefix).q_proj")
        kProj = try store.dense("\(prefix).k_proj")
        vProj = try store.dense("\(prefix).v_proj")
        oProj = try store.dense("\(prefix).o_proj")
        qNorm = GainRMSNorm(gain: try store.takeGain("\(prefix).q_norm.weight"), eps: c.rmsNormEps)
        kNorm = GainRMSNorm(gain: try store.takeGain("\(prefix).k_norm.weight"), eps: c.rmsNormEps)
        scale = Float(pow(Double(c.headDim), -0.5))
    }

    var dense: [Dense] { [qProj, kProj, vProj, oProj] }

    /// State pass (`state` nil): the state attends to itself in both directions. Question pass: each row's
    /// queries read the state's keys and every key of their own block (both directions); `mask` [B, 1, 1, S + T]
    /// excludes right padding.
    func callAsFunction(_ x: MLXArray, rope: Rotary.Table, _ state: AttentionState?, mask: MLXArray?)
        -> (MLXArray, AttentionState?)
    {
        let batch = x.dim(0), steps = x.dim(1)
        let qg = split(qProj(x).reshaped([batch, steps, c.numAttentionHeads, 2 * c.headDim]), parts: 2, axis: -1)
        let gate = qg[1].reshaped([batch, steps, -1])
        var q = qNorm(qg[0]).transposed(0, 2, 1, 3)
        var k = kNorm(kProj(x).reshaped([batch, steps, c.numKeyValueHeads, c.headDim])).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped([batch, steps, c.numKeyValueHeads, c.headDim]).transposed(0, 2, 1, 3)
        q = rope.apply(q)
        k = rope.apply(k)
        var keys = k, values = v
        if let state {
            let shape = [batch] + Array(state.keys.shape.dropFirst())
            keys = concatenated([broadcast(state.keys, to: shape), k], axis: 2)
            values = concatenated([broadcast(state.values, to: shape), v], axis: 2)
        }
        let out = MLXFast.scaledDotProductAttention(
            queries: q, keys: keys, values: values, scale: scale, mask: mask.map { .array($0) } ?? .none)
        let attended = out.transposed(0, 2, 1, 3).reshaped([batch, steps, -1])
        return (oProj(attended * sigmoid(gate)), state == nil ? AttentionState(keys: k, values: v) : nil)
    }
}

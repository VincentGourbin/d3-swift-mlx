// ModelConfiguration.swift - config.json (Qwen3_5Model: text tower + vision tower) and decision_config.json
// Copyright 2026 Vincent Gourbin

import Foundation

public struct TextConfiguration: Sendable, Equatable {
    public enum LayerType: String, Sendable { case linearAttention = "linear_attention", fullAttention = "full_attention" }

    public var hiddenSize = 2048
    public var intermediateSize = 6144
    public var layerTypes: [LayerType] = []
    public var numAttentionHeads = 8
    public var numKeyValueHeads = 2
    public var headDim = 256
    public var linearKeyHeads = 16
    public var linearValueHeads = 16
    public var linearKeyHeadDim = 128
    public var linearValueHeadDim = 128
    public var linearConvKernelDim = 4
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Double = 10_000_000
    public var partialRotaryFactor: Double = 0.25
    /// Rotary frequency pairs per axis (t, h, w), interleaved (`mrope_interleaved`).
    public var mropeSection = [11, 11, 10]
    public var vocabSize = 248_320

    public var keyDim: Int { linearKeyHeads * linearKeyHeadDim }
    public var valueDim: Int { linearValueHeads * linearValueHeadDim }
    public var convDim: Int { 2 * keyDim + valueDim }
    public var rotaryDim: Int { Int(Double(headDim) * partialRotaryFactor) }
}

public struct VisionConfiguration: Sendable, Equatable {
    public var depth = 24
    public var hiddenSize = 1024
    public var intermediateSize = 4096
    public var numHeads = 16
    public var inChannels = 3
    public var patchSize = 16
    public var temporalPatchSize = 2
    public var spatialMergeSize = 2
    public var numPositionEmbeddings = 2304
    public var outHiddenSize = 2048
    public var ropeTheta: Double = 10_000

    public var headDim: Int { hiddenSize / numHeads }
    public var gridPerSide: Int { Int(Double(numPositionEmbeddings).squareRoot()) }
}

public struct ModelConfiguration: Sendable, Equatable {
    public var text = TextConfiguration()
    public var vision = VisionConfiguration()
    public var imageTokenID = 248_056
    public var videoTokenID = 248_057
    public var visionStartTokenID = 248_053
    public var visionEndTokenID = 248_054

    public static func load(directory: URL) throws -> ModelConfiguration {
        let url = directory.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: url.path) else { throw D3Error.missingFile("config.json") }
        return try parse(JSONParser.parse(Data(contentsOf: url)))
    }

    public static func parse(_ json: JSONValue) throws -> ModelConfiguration {
        guard json["model_type"]?.stringValue == "qwen3_5", let t = json["text_config"], let v = json["vision_config"] else {
            throw D3Error.invalidConfiguration("config.json is not a qwen3_5 checkpoint with text and vision towers")
        }
        func int(_ o: JSONValue, _ k: String) throws -> Int {
            guard case .int(let i)? = o[k] else { throw D3Error.invalidConfiguration("config.json: \(k) missing") }
            return i
        }
        func double(_ o: JSONValue?, _ k: String) throws -> Double {
            switch o?[k] {
            case .int(let i)?: return Double(i)
            case .double(let d)?: return d
            default: throw D3Error.invalidConfiguration("config.json: \(k) missing")
            }
        }
        var c = ModelConfiguration()
        c.text.hiddenSize = try int(t, "hidden_size")
        c.text.intermediateSize = try int(t, "intermediate_size")
        c.text.numAttentionHeads = try int(t, "num_attention_heads")
        c.text.numKeyValueHeads = try int(t, "num_key_value_heads")
        c.text.headDim = try int(t, "head_dim")
        c.text.linearKeyHeads = try int(t, "linear_num_key_heads")
        c.text.linearValueHeads = try int(t, "linear_num_value_heads")
        c.text.linearKeyHeadDim = try int(t, "linear_key_head_dim")
        c.text.linearValueHeadDim = try int(t, "linear_value_head_dim")
        c.text.linearConvKernelDim = try int(t, "linear_conv_kernel_dim")
        c.text.rmsNormEps = Float(try double(t, "rms_norm_eps"))
        c.text.vocabSize = try int(t, "vocab_size")
        let rope = t["rope_parameters"]
        c.text.ropeTheta = try double(rope, "rope_theta")
        c.text.partialRotaryFactor = try double(rope, "partial_rotary_factor")
        if let section = rope?["mrope_section"]?.arrayValue {
            c.text.mropeSection = section.compactMap { if case .int(let i) = $0 { i } else { nil } }
        }
        guard rope?["mrope_interleaved"] == .bool(true) else {
            throw D3Error.invalidConfiguration("config.json: only interleaved MRoPE is ported")
        }
        guard let types = t["layer_types"]?.arrayValue else { throw D3Error.invalidConfiguration("config.json: layer_types missing") }
        c.text.layerTypes = try types.map {
            guard let s = $0.stringValue, let l = TextConfiguration.LayerType(rawValue: s) else {
                throw D3Error.invalidConfiguration("config.json: unknown layer type")
            }
            return l
        }
        guard c.text.layerTypes.count == (try int(t, "num_hidden_layers")) else {
            throw D3Error.invalidConfiguration("config.json: layer_types and num_hidden_layers differ")
        }
        c.vision.depth = try int(v, "depth")
        c.vision.hiddenSize = try int(v, "hidden_size")
        c.vision.intermediateSize = try int(v, "intermediate_size")
        c.vision.numHeads = try int(v, "num_heads")
        c.vision.inChannels = try int(v, "in_channels")
        c.vision.patchSize = try int(v, "patch_size")
        c.vision.temporalPatchSize = try int(v, "temporal_patch_size")
        c.vision.spatialMergeSize = try int(v, "spatial_merge_size")
        c.vision.numPositionEmbeddings = try int(v, "num_position_embeddings")
        c.vision.outHiddenSize = try int(v, "out_hidden_size")
        c.vision.ropeTheta = try double(v["rope_parameters"], "rope_theta")
        guard v["deepstack_visual_indexes"]?.arrayValue?.isEmpty ?? true else {
            throw D3Error.invalidConfiguration("config.json: deepstack vision layers are not ported")
        }
        c.imageTokenID = try int(json, "image_token_id")
        c.videoTokenID = try int(json, "video_token_id")
        c.visionStartTokenID = try int(json, "vision_start_token_id")
        c.visionEndTokenID = try int(json, "vision_end_token_id")
        return c
    }
}

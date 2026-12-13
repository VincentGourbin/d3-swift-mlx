// DecisionConfiguration.swift - decision_config.json: prompt family, answer codes, attention mode, limits
// Copyright 2026 Vincent Gourbin
//
// Port of the checks in `D3.__init__` (d3_runtime.py, vllm-sr/d3.1-nano @ 2235850 and vllm-sr/d3-lite @ 6c01fba,
// Apache-2.0). Prompt "d3", pooling "last", and the two attention modes of the Qwen3.5 packages: "prefix_bidir"
// (d3.1-nano, d3-turbo, d3-ultra) and "noncausal_full_attention" (d3-edge, d3-lite, d3-nano, d3-mini, d3-flash, d3).

import Foundation

public struct DecisionConfiguration: Sendable, Equatable {
    /// How the full-attention layers read a prompt (the Gated DeltaNet layers are causal in both).
    public enum AttentionMode: String, Sendable {
        /// The state block once, bidirectional within itself; each question block reads it and itself.
        case prefixBidir = "prefix_bidir"
        /// Every question's whole prompt as one row, each position reading every other one.
        case noncausalFullAttention = "noncausal_full_attention"
    }

    public let attentionMode: AttentionMode
    public let codes: [String]
    public let tokenIDs: [Int]
    public let temperature: Double
    /// The package's own per-question cap (nil: none).
    public let contextLimit: Int?
    /// The per-question length the model was validated at (nil: not declared).
    public let validatedLength: Int?
    /// Question types beyond choice / noul / score the card answers (`systemone.question_types`).
    public let extraQuestionTypes: [String]
    /// Where images may sit besides the state (`systemone.image_placements`).
    public let imagePlacements: [String]

    /// The per-question token cap (`question_cap`).
    public func questionCap(longContext: Bool) -> Int? {
        guard let validatedLength else { return contextLimit }
        if longContext { return contextLimit ?? 262_144 }
        return min(validatedLength, contextLimit ?? validatedLength)
    }

    public static func load(directory: URL) throws -> DecisionConfiguration {
        let url = directory.appendingPathComponent("decision_config.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw D3Error.missingFile("decision_config.json (not a Decision model)")
        }
        return try parse(JSONParser.parse(Data(contentsOf: url)))
    }

    public static func parse(_ json: JSONValue) throws -> DecisionConfiguration {
        func fail(_ m: String) -> D3Error { .invalidConfiguration("decision_config.json: \(m)") }
        guard json["format_version"] == .int(1) else { throw fail("format_version must be 1") }
        guard (json["prompt"] ?? "d3") == "d3" else { throw fail("only the d3 prompt family is ported") }
        guard let mode = json["attention_mode"]?.stringValue.flatMap(AttentionMode.init(rawValue:)) else {
            throw fail("attention_mode must be prefix_bidir or noncausal_full_attention (causal packages are not ported)")
        }
        guard (json["pooling"] ?? "last") == "last" else { throw fail("pooling must be last") }
        guard (json["readout_dtype"] ?? "float32") == "float32" else { throw fail("only a float32 readout is ported") }
        let codes = json["codes"]?.arrayValue?.compactMap(\.stringValue) ?? []
        let ids: [Int] = json["token_ids"]?.arrayValue?.compactMap { value -> Int? in
            if case .int(let i) = value { return i }
            return nil
        } ?? []
        guard codes.count == D3Format.maxOptions, ids.count == codes.count else { throw fail("needs 255 codes and token ids") }
        let temperature: Double = switch json["temperature"] {
        case .int(let i)?: Double(i)
        case .double(let d)?: d
        default: 1
        }
        guard temperature.isFinite, temperature > 0 else { throw fail("temperature must be finite and positive") }
        func optionalInt(_ k: String) -> Int? { if case .int(let i)? = json[k], i > 0 { i } else { nil } }
        let systemone = json["systemone"]
        let types = systemone?["question_types"]?.arrayValue?.compactMap(\.stringValue) ?? []
        let places = systemone?["image_placements"]?.arrayValue?.compactMap(\.stringValue) ?? []
        // d3-turbo / d3-ultra features (Box and track answers, images in questions, header prompt layout,
        // per-count temperature): refused at load rather than answered differently from the reference.
        guard types.isEmpty, places.allSatisfy({ $0 == "state" }) else {
            throw fail("Box / track questions and images in questions are not ported (d3-turbo, d3-ultra)")
        }
        guard json["prompt_layout"] == nil, json["temperature_by_questions"] == nil else {
            throw fail("prompt_layout and temperature_by_questions are not ported (d3-ultra)")
        }
        return DecisionConfiguration(
            attentionMode: mode, codes: codes, tokenIDs: ids, temperature: temperature, contextLimit: optionalInt("max_length"),
            validatedLength: optionalInt("validated_length"),
            extraQuestionTypes: ["box", "track"].filter(types.contains),
            imagePlacements: ["instructions", "criteria"].filter(places.contains))
    }
}

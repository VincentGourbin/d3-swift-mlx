// Answer.swift - the public answer object of one question from its option probabilities
// Copyright 2026 Vincent Gourbin
//
// Port of `normalized`, `to_answer` (d3_format.py) and `product_answer`, `_confidence`, `_canonical`,
// `average_orders`, `with_reasons` (d3_runtime.py), vllm-sr/d3.1-nano @ 2235850, Apache-2.0.

import Foundation

public enum Answer {
    /// Error kinds of a question that cannot be answered, and their default reasons.
    public static let defaultReasons = [
        "invalid_question": "question_malformed",
        "max_length_exceeded": "question_tokens",
        "invalid_model_output": "model_output",
    ]

    /// One score per option (finite, non-negative, positive total), scaled to sum to one.
    static func normalized(_ probabilities: [Double], expected: Int) throws -> [Double] {
        guard probabilities.count == expected else {
            throw D3Error.invalidRequest("expected \(expected) option probabilities, got \(probabilities.count)")
        }
        guard probabilities.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw D3Error.invalidRequest("option probabilities must be finite and non-negative")
        }
        // Python's sum: left to right.
        let total = probabilities.reduce(0, +)
        guard total > 0 else { throw D3Error.invalidRequest("option probabilities sum to zero") }
        return probabilities.map { $0 / total }
    }

    /// One minus the normalized Shannon entropy of a distribution, in [0, 1].
    static func confidence(_ values: [Double]) -> Double {
        guard values.count >= 2 else { return 1 }
        let entropy = -values.filter { $0 > 0 }.reduce(0) { $0 + $1 * Foundation.log($1) }
        return max(0, min(1, 1 - entropy / Foundation.log(Double(values.count))))
    }

    /// Per-option mean of the original-order and reversed-order distributions, in original option order.
    static func averageOrders(_ forward: [Double], _ backward: [Double]) -> [Double] {
        zip(forward, backward.reversed()).map { ($0 + $1) / 2 }
    }

    /// Stable text of a score level: strings verbatim, anything else as compact key-sorted JSON.
    static func canonical(_ value: JSONValue) -> String {
        if case .string(let s) = value { return s }
        return PythonJSON.dumps(value, sortKeys: true, compact: true)
    }

    /// `product_answer`: the answer object of `question` from its option probabilities (prompt order).
    static func make(_ question: Question, probabilities: [Double]) throws -> JSONValue {
        let shares = try normalized(probabilities, expected: question.keys.count)
        let distribution = JSONValue.object(JSONObject(zip(question.keys, shares.map { .double($0) }).map { ($0, $1) }))
        switch question.kind {
        case .score:
            let score = shares.enumerated().reduce(0.0) { $0 + Double($1.offset) * $1.element }
            let legend = JSONObject(zip(question.keys, question.descriptions).map { ($0, .string(canonical($1))) })
            return ["type": "score", "score": .double(score), "probabilities": distribution,
                    "confidence": .double(confidence(shares)), "legend": .object(legend)]
        case .noul:
            return ["type": "noul", "noul": .double(shares[1])]
        case .choice:
            var best = 0
            for i in 1 ..< shares.count where shares[i] > shares[best] { best = i }
            return ["type": "choice", "choice": .string(question.keys[best]), "probabilities": distribution,
                    "confidence": .double(confidence(shares))]
        }
    }

    /// `{"type", "error", "message"}` plus the error's default reason (or `reason`).
    static func error(type: JSONValue, error: String, message: String, reason: String? = nil) -> JSONValue {
        ["type": type, "error": .string(error), "message": .string(message),
         "reason": .string(reason ?? defaultReasons[error] ?? "question_malformed")]
    }
}

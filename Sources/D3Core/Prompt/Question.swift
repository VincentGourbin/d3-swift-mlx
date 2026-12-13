// Question.swift - one validated System One question and the choice / noul question its prompt renders
// Copyright 2026 Vincent Gourbin
//
// Port of `Question`, `normalize_question` and `reversed_question` (d3_runtime.py) and `options`
// (d3_format.py), vllm-sr/d3.1-nano @ 2235850, Apache-2.0.

import Foundation

/// The question as the prompt shows it: a choice or noul question in the d3_format contract.
public struct RenderedQuestion: Sendable, Equatable {
    /// `instructions` when truthy (the prompt then shows `describe(instructions)`), else nil.
    public let instructions: JSONValue?
    /// The text after each code, in prompt order.
    public let optionTexts: [String]
}

public struct Question: Sendable, Equatable {
    public enum Kind: String, Sendable { case choice, noul, score }

    public let kind: Kind
    public let rendered: RenderedQuestion
    /// Option keys of the answer: criteria keys (choice), "false"/"true" (noul), "0"... (score).
    public let keys: [String]
    /// What each option stands for in the answer (score: the original level values, for the legend).
    public let descriptions: [JSONValue]
    /// Criteria as the prompt shows them, in order (choice and score), kept to build the reversed order.
    let criteria: [(key: String, description: JSONValue)]

    public static let scoreLevels = 2 ... 10

    public static func == (a: Question, b: Question) -> Bool {
        a.kind == b.kind && a.rendered == b.rendered && a.keys == b.keys && a.descriptions == b.descriptions
    }

    /// `normalize_question`: validates one question; throws `D3Error.invalidRequest` with the reference's reason.
    public init(_ question: JSONValue) throws {
        guard case .object(let object) = question else {
            throw D3Error.invalidRequest("a question is an object with a type")
        }
        let instructions: JSONValue? = object["instructions"].flatMap { $0.isTruthy ? $0 : Optional<JSONValue>.none }  // not `nil`: JSONValue is ExpressibleByNilLiteral
        let criteria = object["criteria"]
        switch object["type"]?.stringValue {
        case "choice":
            guard case .object(let options)? = criteria, (1 ... D3Format.maxOptions).contains(options.count) else {
                throw D3Error.invalidRequest("choice criteria must map 1 to \(D3Format.maxOptions) option keys to descriptions")
            }
            guard options.keys.allSatisfy({ !$0.isEmpty }) else {
                throw D3Error.invalidRequest("choice option keys must be nonempty strings")
            }
            self.init(kind: .choice, instructions: instructions, criteria: options.members.map { ($0.key, $0.value) },
                      keys: options.keys, descriptions: options.members.map(\.value))
        case "noul":
            var given = JSONObject()
            if let criteria, criteria != .null {
                guard case .object(let o) = criteria, Set(o.keys).isSubset(of: ["false", "true"]) else {
                    throw D3Error.invalidRequest("noul criteria may only describe \"false\" and \"true\"")
                }
                given = o
            }
            // `criteria if criteria else {}`, then `description if description else fallback`.
            let texts = [("false", D3Format.noulDescriptions.0), ("true", D3Format.noulDescriptions.1)].map { key, fallback in
                given[key].flatMap { $0.isTruthy ? D3Format.describe($0) : nil } ?? fallback
            }
            self.init(kind: .noul, rendered: RenderedQuestion(instructions: instructions, optionTexts: texts),
                      keys: ["false", "true"], descriptions: texts.map { .string($0) }, criteria: [])
        case "score":
            guard case .array(let levels)? = criteria, Self.scoreLevels.contains(levels.count) else {
                throw D3Error.invalidRequest("score criteria must be an ordered list of \(Self.scoreLevels.lowerBound) to \(Self.scoreLevels.upperBound) levels")
            }
            let texts = levels.map(D3Format.describe)
            guard texts.allSatisfy({ !$0.isEmpty }), Set(texts).count == texts.count else {
                throw D3Error.invalidRequest("score levels must be distinct and nonempty")
            }
            // The ordered levels are the options, each shown by its text alone (code order = level order).
            self.init(kind: .score, instructions: instructions, criteria: texts.map { ($0, .null) },
                      keys: levels.indices.map(String.init), descriptions: levels)
        default:
            let kind = object["type"].map { PythonRepr.of($0) } ?? "None"
            throw D3Error.invalidRequest("unsupported question type \(kind) (choice, noul or score)")
        }
    }

    private init(kind: Kind, instructions: JSONValue?, criteria: [(String, JSONValue)], keys: [String],
                 descriptions: [JSONValue]) {
        let criteria = criteria.map { (key: $0.0, description: $0.1) }
        self.init(kind: kind, rendered: RenderedQuestion(instructions: instructions, optionTexts: Self.choiceTexts(criteria)),
                  keys: keys, descriptions: descriptions, criteria: criteria)
    }

    private init(kind: Kind, rendered: RenderedQuestion, keys: [String], descriptions: [JSONValue],
                 criteria: [(key: String, description: JSONValue)]) {
        self.kind = kind
        self.rendered = rendered
        self.keys = keys
        self.descriptions = descriptions
        self.criteria = criteria
    }

    static func choiceTexts(_ criteria: [(key: String, description: JSONValue)]) -> [String] {
        criteria.map { $0.description == .null ? $0.key : $0.key + ": " + D3Format.describe($0.description) }
    }

    /// The rendered choice question with its options in reverse order (`reversed_question`); nil for noul and
    /// score questions and for a single option.
    public var reversed: RenderedQuestion? {
        guard kind == .choice, keys.count >= 2 else { return nil }
        return RenderedQuestion(instructions: rendered.instructions, optionTexts: Self.choiceTexts(criteria.reversed()))
    }
}

/// Python's `repr` of a JSON value in an error message (`{kind!r}`).
enum PythonRepr {
    static func of(_ value: JSONValue) -> String {
        switch value {
        case .null: "None"
        case .bool(let b): b ? "True" : "False"
        case .string(let s): "'" + s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "'", with: "\\'") + "'"
        default: PythonJSON.dumps(value)
        }
    }
}

// Compose.swift - System One assets: image references inside the state, hoisted after the request's images
// Copyright 2026 Vincent Gourbin
//
// Port of `check_references`, `split_string`, `hoist_state` (d3_compose.py) and `mentions` (d3_runtime.py),
// vllm-sr/d3.1-nano @ 2235850, Apache-2.0. Each use of a reference inside a string of the state becomes an image
// after the request's `images` (in reading order) and its text the label `[image k]`. Only string values are
// searched, never object keys; a value equal to a reference is replaced whole, otherwise references are replaced
// left to right without overlap, the longest first at one position. d3.1-nano reads images in the state only:
// a reference inside a question is refused (`question_images_unsupported`), so Box rendering is not ported.

import Foundation

enum Compose {
    static let maxReferenceBytes = 1024
    static let maxReferencesBytes = 65536
    private static let reserved: [Character] = ["\u{E000}", "\u{E001}", "\u{E002}"]

    /// Validated references, longest first (then by code point).
    static func checkReferences(_ references: [String]) throws -> [String] {
        var total = 0
        for ref in references {
            guard !ref.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw D3Error.invalidRequest("an asset reference must be a non-blank string")
            }
            let size = ref.utf8.count
            guard size <= maxReferenceBytes else {
                throw D3Error.invalidRequest("an asset reference has \(size) bytes, over \(maxReferenceBytes)")
            }
            guard !ref.contains(where: reserved.contains) else {
                throw D3Error.invalidRequest("an asset reference contains a reserved character")
            }
            total += size
        }
        guard total <= maxReferencesBytes else {
            throw D3Error.invalidRequest("asset references have \(total) bytes, over \(maxReferencesBytes)")
        }
        // Python compares str by code point; Swift's < on String is by Unicode canonical order.
        return references.sorted {
            $0.unicodeScalars.count != $1.unicodeScalars.count
                ? $0.unicodeScalars.count > $1.unicodeScalars.count
                : $0.unicodeScalars.map(\.value).lexicographicallyPrecedes($1.unicodeScalars.map(\.value))
        }
    }

    enum Part: Equatable { case text(String), image(String) }

    /// `split_string`: text and reference parts of one string (positions in Unicode scalars, as Python).
    static func split(_ text: String, references: [String]) -> [Part] {
        if references.contains(text) { return [.image(text)] }
        let scalars = Array(text.unicodeScalars)
        let refs = references.map { Array($0.unicodeScalars) }
        var parts: [Part] = [], at = 0, start = 0
        func string(_ s: ArraySlice<Unicode.Scalar>) -> String { String(String.UnicodeScalarView(s)) }
        while at < scalars.count {
            guard let hit = refs.first(where: { !$0.isEmpty && at + $0.count <= scalars.count && Array(scalars[at ..< at + $0.count]) == $0 })
            else { at += 1; continue }
            if at > start { parts.append(.text(string(scalars[start ..< at]))) }
            parts.append(.image(string(hit[...])))
            at += hit.count
            start = at
        }
        if start < scalars.count { parts.append(.text(string(scalars[start...]))) }
        return parts
    }

    /// `hoist_state`: the state with each reference use replaced by `[image k]` (k counted after `front`
    /// request images), and the references in reading order.
    static func hoist(_ state: JSONValue, references: [String], front: Int) -> (JSONValue, [String]) {
        var hoisted: [String] = []
        func walk(_ value: JSONValue) -> JSONValue {
            switch value {
            case .string(let s):
                let parts = split(s, references: references)
                guard parts.contains(where: { if case .image = $0 { true } else { false } }) else { return value }
                return .string(parts.map { part -> String in
                    switch part {
                    case .text(let t): return t
                    case .image(let r):
                        hoisted.append(r)
                        return "[image \(front + hoisted.count)]"
                    }
                }.joined())
            case .object(let o): return .object(JSONObject(o.members.map { ($0.key, walk($0.value)) }))
            case .array(let a): return .array(a.map(walk))
            default: return value
            }
        }
        return (walk(state), hoisted)
    }

    /// Whether a string inside `value` (strings, lists and object values; never object keys) holds a reference.
    static func mentions(_ value: JSONValue, _ references: [String]) -> Bool {
        switch value {
        case .string(let s): references.contains { s.range(of: $0, options: .literal) != nil }
        case .object(let o): o.members.contains { mentions($0.value, references) }
        case .array(let a): a.contains { mentions($0, references) }
        default: false
        }
    }
}

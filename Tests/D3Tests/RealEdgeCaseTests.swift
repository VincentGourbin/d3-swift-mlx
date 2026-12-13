// RealEdgeCaseTests.swift - assets, refusals, invalid questions, placeholders, permutation average vs the reference
// Copyright 2026 Vincent Gourbin
//
// Dumps: Scripts/reference/dump_cases.py <package> $D3_PARITY_DIR/cases_float32.json (float32 torch). Error
// answers must match byte for byte (Python JSON text), answered questions within 1e-4, usage exactly.

import Foundation
import MLX
import Testing
@testable import D3Core

@Suite(.enabled(if: Gate.hasParity, "needs D3_MODELS_DIR and D3_PARITY_DIR"), .serialized)
struct RealEdgeCaseTests {
    static let cases: JSONValue? = Gate.parityDirectory.flatMap {
        try? JSONParser.parse(Data(contentsOf: $0.appendingPathComponent("cases_float32.json")))
    }

    @Test(arguments: ["assets", "box_only_text", "mixed_invalid", "literal_pad_text", "literal_pad_image",
                      "empty_questions", "empty_key", "unknown_asset", "permutation"])
    func matchesReference(_ name: String) async throws {
        let entry = try #require(Self.cases?[name])
        let body = Fixture.json(entry["request"])
        let package = Gate.modelDirectory!
        func source(_ v: JSONValue) -> MediaSource { .file(package.appendingPathComponent(v.stringValue!)) }
        let request = SystemOneRequest(
            state: body["state"] ?? .null, questions: body["questions"]?.objectValue ?? [:],
            images: body["images"]?.arrayValue?.map(source) ?? [],
            assets: body["assets"]?.objectValue?.members.map { (reference: $0.key, image: source($0.value)) } ?? [])
        let runtime = try await SharedRuntime.runtime(.float32)
        runtime.permutationAverage = name == "permutation"
        defer { runtime.permutationAverage = false }

        if let error = entry["error"]?.stringValue {
            let message = String(error.drop { $0 != ":" }.dropFirst(2))
            #expect(throws: D3Error.invalidRequest(message)) { try runtime.systemOne(request) }
            return
        }
        let expected = Fixture.json(entry["response"])
        let got = try runtime.systemOne(request)
        #expect(got["model"] == expected["model"])
        #expect(got["usage"] == expected["usage"], "\(name) usage")
        let want = expected["answers"]!.objectValue!, have = got["answers"]!.objectValue!
        #expect(have.keys == want.keys)
        for (key, answer) in want.members {
            let mine = try #require(have[key])
            if answer["error"] != nil {
                #expect(PythonJSON.dumps(mine) == PythonJSON.dumps(answer), "\(name).\(key)")
                continue
            }
            #expect(mine["type"] == answer["type"])
            #expect(mine["choice"] == answer["choice"], "\(name).\(key) choice")
            let a = probabilities(got, key), b = probabilities(expected, key)
            #expect(a.count == b.count)
            for (x, y) in zip(a, b) { #expect(abs(x - y) < 1e-4, "\(name).\(key) \(a) vs \(b)") }
        }
    }
}

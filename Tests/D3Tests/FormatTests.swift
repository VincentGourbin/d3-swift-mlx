// FormatTests.swift - prompts, questions, answers and JSON text against the upstream Python (weight-free)
// Copyright 2026 Vincent Gourbin

import Foundation
import Testing
@testable import D3Core

@Suite struct FormatTests {
    @Test func renderedPromptsMatchPython() throws {
        var checked = 0
        for item in Fixture.items("prompts") {
            let state = Fixture.json(item["state"]), raw = Fixture.json(item["question"])
            if let error = item["error"]?.stringValue {
                #expect(throws: D3Error.invalidRequest(error)) { try Question(raw) }
                continue
            }
            let q = try Question(raw)
            #expect(q.kind.rawValue == item["kind"]?.stringValue)
            #expect(q.keys == item["keys"]?.arrayValue?.compactMap(\.stringValue))
            let text = D3Format.render(state: state, question: q.rendered, codes: Fixture.codes,
                                       images: Fixture.ints(.array([item["images"]!])).first!,
                                       videos: Fixture.ints(.array([item["videos"]!])).first!)
            #expect(text == item["text"]?.stringValue, "state \(item["state"]!) question \(item["question"]!)")
            if let reversed = item["reversed_text"]?.stringValue {
                #expect(D3Format.render(state: state, question: q.reversed!, codes: Fixture.codes) == reversed)
            }
            checked += 1
        }
        #expect(checked > 80)
    }

    @Test func pythonJSONText() throws {
        for item in Fixture.items("json") {
            let value = try JSONParser.parse(item["in"]!.stringValue!)
            #expect(PythonJSON.dumps(value) == item["py"]?.stringValue)
            #expect(PythonJSON.dumps(value, sortKeys: true, compact: true) == item["canonical"]?.stringValue)
        }
    }

    @Test func objectOrderAndRepeatedKeys() throws {
        let v = try JSONParser.parse(#"{"z": 1, "a": 2, "z": 3}"#)
        #expect(v.objectValue?.keys == ["z", "a"])
        #expect(v["z"] == .int(3))
        #expect(PythonJSON.dumps(v) == #"{"z": 3, "a": 2}"#)
        #expect(throws: D3Error.self) { try JSONParser.parse("NaN") }
        #expect(throws: D3Error.self) { try JSONParser.parse("[1,]") }
    }

    @Test func answersMatchPython() throws {
        for item in Fixture.items("answers") {
            let q = try Question(Fixture.json(item["question"]))
            let answer = try Answer.make(q, probabilities: Fixture.doubles(item["probabilities"]))
            #expect(PythonJSON.dumps(answer) == item["answer"]?.stringValue)
        }
    }

    @Test func composeHoisting() throws {
        for item in Fixture.items("compose") {
            let refs = item["refs"]!.arrayValue!.compactMap(\.stringValue)
            let sorted = try Compose.checkReferences(refs)
            #expect(sorted == item["sorted"]?.arrayValue?.compactMap(\.stringValue))
            let (hoisted, uses) = Compose.hoist(Fixture.json(item["state"]), references: sorted, front: 1)
            #expect(PythonJSON.dumps(hoisted) == item["hoisted"]?.stringValue)
            #expect(uses == item["uses"]?.arrayValue?.compactMap(\.stringValue))
        }
    }

    @Test func candidateCodesStartLikeTheConfig() {
        let codes = D3Format.candidateCodes()
        #expect(codes.count == 26 + 26 * 26)
        #expect(Array(codes.prefix(27)) == Array(Fixture.codes.prefix(27)))
        #expect(Set(Fixture.codes).isSubset(of: Set(codes)))
    }
}

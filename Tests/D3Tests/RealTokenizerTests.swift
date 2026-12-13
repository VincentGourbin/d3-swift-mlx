// RealTokenizerTests.swift - token ids and state block sizes against transformers (needs the tokenizer files)
// Copyright 2026 Vincent Gourbin

import Foundation
import Testing
@testable import D3Core

@Suite(.enabled(if: Gate.hasModel, "needs D3_MODELS_DIR")) struct RealTokenizerTests {
    @Test func idsAndStateBlocksMatchTransformers() async throws {
        let tokenizer = try await D3Tokenizer.load(directory: Gate.modelDirectory!)
        var checked = 0
        for item in Fixture.items("prompts") where item["text"] != nil {
            let text = item["text"]!.stringValue!
            let (ids, state) = try tokenizer.encodeSplit(text, state: Fixture.json(item["state"]))
            #expect(ids == Fixture.ints(item["ids"]), "\(item["state"]!)")
            #expect(state == Fixture.ints(.array([item["state_tokens"]!]))[0], "\(item["state"]!)")
            checked += 1
        }
        #expect(checked > 80)
    }

    @Test func answerCodesAreSingleTokens() async throws {
        let directory = Gate.modelDirectory!
        let tokenizer = try await D3Tokenizer.load(directory: directory)
        let decision = try DecisionConfiguration.load(directory: directory)
        for (code, id) in zip(decision.codes, decision.tokenIDs) { #expect(tokenizer.encode(code) == [id], "\(code)") }
    }
}

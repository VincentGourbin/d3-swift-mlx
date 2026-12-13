// RealTextParityTests.swift - the text path in float32 against the torch reference, tensor by tensor
// Copyright 2026 Vincent Gourbin
//
// Dumps: Scripts/reference/dump_text.py <package> $D3_PARITY_DIR (float32 torch on the CPU). Gates: every
// layer's hidden state of the state pass and of each question pass within a relative 1e-3 (max |Δ| / max |ref|),
// code logits within 1e-3 absolute, option probabilities within 1e-4.

import Foundation
import MLX
import Testing
@testable import D3Core

/// Loads a runtime once per process and dtype (the model is 8.8 GB in float32); the real suites are serialized.
enum SharedRuntime {
    nonisolated(unsafe) private static var cache: [String: D3Runtime] = [:]

    static func runtime(_ dtype: DType) async throws -> D3Runtime {
        if let r = cache["\(dtype)"] { return r }
        cache.removeAll()
        let dir = Gate.modelDirectory!
        let tokenizer = try await D3Tokenizer.load(directory: dir)
        let model = try D3Model(directory: dir, configuration: ModelConfiguration.load(directory: dir), dtype: dtype)
        let r = try D3Runtime(model: model, decision: DecisionConfiguration.load(directory: dir), tokenizer: tokenizer)
        cache["\(dtype)"] = r
        return r
    }
}

func relative(_ a: MLXArray, _ b: MLXArray) -> Float {
    let d = abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    return d / max(abs(b).max().item(Float.self), 1e-12)
}

@Suite(.enabled(if: Gate.hasParity, "needs D3_MODELS_DIR and D3_PARITY_DIR"), .serialized)
struct RealTextParityTests {
    @Test(arguments: ["readme", "json", "empty"])
    func textPathFloat32(_ name: String) async throws {
        let dir = Gate.parityDirectory!
        let tensors = try MLX.loadArrays(url: dir.appendingPathComponent("text_\(name)_float32.safetensors"))
        let meta = try JSONParser.parse(Data(contentsOf: dir.appendingPathComponent("text_\(name)_float32.json")))
        let runtime = try await SharedRuntime.runtime(.float32)
        let keys = meta["keys"]!.arrayValue!.compactMap(\.stringValue)
        let stateCount = Fixture.ints(.array([meta["state"]!]))[0]
        let firstIDs = Fixture.ints(meta["ids"]![keys[0]])
        let text = runtime.model.text

        var layers: [Int: MLXArray] = [:]
        text.record = { layers[$0] = $1 }
        defer { text.record = nil }
        let embeds = text.embed(MLXArray(firstIDs[..<stateCount].map(Int32.init)).reshaped([1, -1]))
        #expect(relative(embeds[0], tensors["state.embeds"]!) < 1e-6)
        let cache = text.state(embeds, positions: Rotary.textPositions(start: 0, length: stateCount))
        var worst: Float = 0
        for i in 0 ..< 24 {
            let r = relative(layers[i]![0], tensors["state.layer\(i)"]!)
            worst = max(worst, r)
            #expect(r < 1e-3, "\(name) state layer \(i): \(r)")
        }
        print("PARITY text \(name) state worst layer rel \(worst)")
        for (n, key) in keys.enumerated() {
            let ids = Fixture.ints(meta["ids"]![key])
            let piece = Array(ids[stateCount...])
            layers = [:]
            let hidden = text.questions(cache, embeddings: text.embed(MLXArray(piece.map(Int32.init)).reshaped([1, -1])),
                                        lengths: [piece.count])
            for i in 0 ..< 24 {
                let r = relative(layers[i]![0], tensors["q\(n).layer\(i)"]!)
                #expect(r < 1e-3, "\(name) \(key) layer \(i): \(r)")
            }
            let logits = matmul(hidden.asType(.float32), runtime.model.readout.T)
            let dl = abs(logits[0] - tensors["q\(n).logits"]!).max().item(Float.self)
            #expect(dl < 1e-3, "\(name) \(key) logits Δ \(dl)")
            print("PARITY text \(name) \(key) hidden rel \(relative(hidden[0], tensors["q\(n).hidden"]!)) logits maxΔ \(dl)")
        }
        // End to end through the runtime (batched question pass, answers).
        let request = SystemOneRequest(state: try JSONParser.parse(PythonJSON.dumps(caseState(name))), questions: caseQuestions(name))
        let response = try runtime.systemOne(request)
        for key in keys {
            let expected = Fixture.doubles(meta["probabilities"]![key])
            let got = probabilities(response, key)
            for (a, b) in zip(got, expected) { #expect(abs(a - b) < 1e-4, "\(name) \(key) \(got) vs \(expected)") }
        }
        #expect(response["usage"]?["input_tokens"] == meta["usage"])
    }
}

/// Option probabilities of one answer in option order (noul: [1 - p, p]).
func probabilities(_ response: JSONValue, _ key: String) -> [Double] {
    let answer = response["answers"]![key]!
    if case .double(let p)? = answer["noul"] { return [1 - p, p] }
    return answer["probabilities"]!.objectValue!.members.map { if case .double(let d) = $0.value { d } else { .nan } }
}

/// The requests of Scripts/reference/cases.py (same names).
func caseState(_ name: String) -> JSONValue {
    switch name {
    case "readme": "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today."
    case "json": ["user": "Écris une fonction Python qui fusionne deux listes triées.", "lang": "fr",
                  "history": [1, 2.5, nil, true], "nested": ["b": "z", "a": "ü—é"]]
    default: ""
    }
}

func caseQuestions(_ name: String) -> JSONObject {
    switch name {
    case "readme": [
        "route": ["type": "choice", "instructions": "Which team should handle this request?",
                  "criteria": ["returns": "Refunds, replacements and damaged deliveries",
                               "billing": "Payments, invoices and charges", "technical": "Product setup and faults"]],
        "receipt": ["type": "noul", "instructions": "Does the customer have a receipt?"],
        "urgency": ["type": "score", "instructions": "How urgent is this request?", "criteria": ["Routine", "Soon", "Today"]]]
    case "json": [
        "kind": ["type": "choice", "instructions": "What kind of work is this?",
                 "criteria": ["code": "Writing or fixing code", "math": "Mathematics", "chat": "Anything else"]],
        "reasoning": ["type": "noul", "instructions": "Does answering this need multi-step reasoning?",
                      "criteria": ["true": "Yes, several steps", "false": nil]],
        "lang": ["type": "choice", "criteria": ["fr": nil, "en": nil, "de": nil]]]
    default: ["q": ["type": "noul"]]
    }
}

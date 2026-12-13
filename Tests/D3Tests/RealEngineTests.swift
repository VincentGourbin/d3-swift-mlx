// RealEngineTests.swift - the README requests through the public D3Engine API, per precision, vs torch bf16
// Copyright 2026 Vincent Gourbin
//
// Reference: Scripts/reference/readme_requests.py <package> $D3_PARITY_DIR/readme_bf16.json <H.264 clip>
// (torch bf16 on the CPU). Gates: every answer's top option unchanged; max |Δp| over all options below the
// precision's bar (bf16 0.02, int8 0.05, int4 0.15: measured values are printed and recorded in
// docs/Benchmarks.md).

import Foundation
import Testing
@testable import D3Core

@Suite(.enabled(if: Gate.hasParity, "needs D3_MODELS_DIR and D3_PARITY_DIR"), .serialized)
struct RealEngineTests {
    static func requests(_ package: URL) -> [(String, SystemOneRequest)] {
        let receipt = MediaSource.file(package.appendingPathComponent("assets/example-receipt.png"))
        let clip = MediaSource.file(Gate.parityDirectory!.appendingPathComponent("example-video-h264.mp4"))
        let route = caseQuestions("readme")["route"]!
        return [
            ("text", SystemOneRequest(state: caseState("readme"), questions: caseQuestions("readme"))),
            ("image", SystemOneRequest(
                state: "The customer says the blender arrived cracked and attached the receipt.",
                questions: ["route": route,
                            "on_receipt": ["type": "noul", "instructions": "Does the receipt list the blender?"],
                            "payment": ["type": "choice", "instructions": "How was the order paid?",
                                        "criteria": ["card": nil, "cash": nil, "gift card": nil]]],
                images: [receipt])),
            ("video", SystemOneRequest(
                state: "A short clip from a test camera.",
                questions: ["direction": ["type": "choice", "instructions": "Which way does the square move?",
                                          "criteria": ["right": "From left to right", "left": "From right to left",
                                                       "still": "It does not move"]],
                            "color_change": ["type": "noul", "instructions": "Does the square change color?"]],
                videos: [clip])),
        ]
    }

    @Test(arguments: [D3Engine.Precision.bf16, .int8, .int4])
    func readmeRequests(_ precision: D3Engine.Precision) async throws {
        let reference = try JSONParser.parse(Data(contentsOf: Gate.parityDirectory!.appendingPathComponent("readme_bf16.json")))
        var options = D3Engine.Options()
        options.precision = precision
        let engine = try await D3Engine.load(directory: Gate.modelDirectory!, options: options)
        let bar = switch precision { case .bf16, .fp32: 0.02; case .int8: 0.05; case .int4: 0.15 }
        for (name, request) in Self.requests(engine.directory) {
            let got = try await engine.systemOne(request), want = reference[name]!
            var worst = 0.0
            for key in want["answers"]!.objectValue!.keys {
                let a = probabilities(got, key), b = probabilities(want, key)
                #expect(a.indices.max { a[$0] < a[$1] } == b.indices.max { b[$0] < b[$1] }, "\(precision) \(name).\(key) top option")
                for (x, y) in zip(a, b) { worst = max(worst, abs(x - y)) }
            }
            print("PARITY engine \(precision) \(name) max |Δp| \(worst)")
            #expect(worst < bar, "\(precision) \(name) max |Δp| \(worst)")
            #expect(got["usage"] == want["usage"], "\(precision) \(name) usage")
        }
    }
}

@Suite(.enabled(if: Gate.hasModel, "needs D3_MODELS_DIR"), .serialized)
struct RealServiceTests {
    @Test func httpContract() async throws {
        let engine = try await D3Engine.load(directory: Gate.modelDirectory!)
        let open = SystemOneService(engine: engine, apiKey: nil)
        let keyed = SystemOneService(engine: engine, apiKey: "s3cret")
        func body(_ r: HTTPReply) throws -> JSONValue { try JSONParser.parse(r.body) }

        let health = await open.handle(method: "GET", target: "/health", headers: [:], body: Data())
        #expect(health.status == 200)
        #expect(PythonJSON.dumps(try body(health), compact: true)
            == #"{"status":"ready","model":"d3.1-nano","max_input_tokens":null,"modalities":["text","image","video"],"authentication":false}"#)
        #expect(await open.handle(method: "GET", target: "/nope", headers: [:], body: Data()).status == 404)
        let wrong = await open.handle(method: "GET", target: "/v1/systemone", headers: [:], body: Data())
        #expect(wrong.status == 405 && wrong.headers.contains { $0 == ("Allow", "POST") })
        let slash = await open.handle(method: "GET", target: "/health/?x=1", headers: ["host": "127.0.0.1:8000"], body: Data())
        #expect(slash.status == 307 && slash.headers.contains { $0 == ("Location", "http://127.0.0.1:8000/health?x=1") })

        #expect(await keyed.handle(method: "GET", target: "/v1/models", headers: [:], body: Data()).status == 401)
        #expect(await keyed.handle(method: "GET", target: "/v1/models", headers: ["authorization": "Bearer nope"], body: Data()).status == 401)
        #expect(await keyed.handle(method: "GET", target: "/v1/models", headers: ["authorization": "Bearer s3cret"], body: Data()).status == 200)
        #expect(try body(await keyed.handle(method: "GET", target: "/health", headers: [:], body: Data()))["authentication"] == true)

        func post(_ text: String) async -> HTTPReply {
            await open.handle(method: "POST", target: "/v1/systemone", headers: [:], body: Data(text.utf8))
        }
        let notJSON = await post("{")
        #expect(notJSON.status == 422)
        let extra = try body(await post(#"{"questions":{"q":{"type":"noul"}},"assets":{}}"#))
        #expect(extra["detail"] == "'assets' not understood; a request may carry state, questions, images, videos, model")
        let invalid = await post(#"{"state":"x","questions":{"ok":{"type":"noul"},"bad":{"type":"ranking"}}}"#)
        #expect(invalid.status == 422)
        #expect(try body(invalid)["detail"]?["invalid_questions"]?["bad"] != nil)
        #expect(try body(invalid)["detail"]?["invalid_questions"]?["ok"] == nil)
        let path = try body(await post(#"{"questions":{"q":{"type":"noul"}},"images":["/etc/hosts"]}"#))
        #expect(path["detail"]?.stringValue?.hasPrefix("images[0]: strict mode: images must be given as a data: URL") == true)

        let png = try Data(contentsOf: engine.directory.appendingPathComponent("assets/example-receipt.png")).base64EncodedString()
        let ok = await post(#"{"state":"The customer attached the receipt.","questions":{"paid":{"type":"choice","criteria":{"card":null,"cash":null}}},"images":["data:image/png;base64,\#(png)"],"model":"any"}"#)
        #expect(ok.status == 200)
        let reply = try body(ok)
        #expect(reply["answers"]?["paid"]?["choice"] == "card")
        #expect(String(data: ok.body, encoding: .utf8)!.hasPrefix(#"{"model":"d3.1-nano","answers":"#))
    }
}

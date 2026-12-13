// AskCommand.swift - `d3 ask`: one System One request, answers printed as JSON
// Copyright 2026 Vincent Gourbin

import ArgumentParser
import D3Core
import Foundation

struct Ask: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Answer one System One request and print the response JSON.",
        discussion: """
        Either --request (a JSON file shaped like the HTTP body, `-` for stdin; images and videos as paths, URLs or \
        data URLs), or --state with one --question per question (`id=JSON`). Examples:

          d3 ask --state "The parcel arrived broken." \\
                 --question 'route={"type":"choice","criteria":{"returns":"Refunds","billing":"Payments"}}' \\
                 --question 'urgent={"type":"noul","instructions":"Is it urgent?"}'
          d3 ask --state "See the attached receipt." --image receipt.png --question 'paid={"type":"noul"}'
        """)

    @OptionGroup var model: ModelOptions

    @Option(help: "A request JSON file (`-`: stdin).")
    var request: String?

    @Option(help: "The state: text, or JSON with --state-json.")
    var state: String?

    @Flag(help: "Read --state as JSON instead of text.")
    var stateJson = false

    @Option(name: .customLong("question"), help: "A question as id=JSON (repeat; request order).")
    var questions: [String] = []

    @Option(name: .customLong("image"), help: "An image every question sees (path, URL or data URL; repeat).")
    var images: [String] = []

    @Option(name: .customLong("video"), help: "A video every question sees (MP4 / QuickTime path, URL or data URL; repeat).")
    var videos: [String] = []

    @Option(name: .customLong("asset"), help: "A reference used in the state, as reference=image (repeat).")
    var assets: [String] = []

    @Flag(help: "Lift the per-question cap to the long-context limit.")
    var longContext = false

    @Flag(help: "Print timings to stderr.")
    var timings = false

    func run() async throws {
        let built = try buildRequest()
        let engine = try await model.load()
        let started = Date()
        let response = try await engine.systemOne(built)
        print(PythonJSON.dumps(response))
        if timings {
            FileHandle.standardError.write(Data(String(format: "load %.2f s, request %.3f s\n", engine.loadSeconds,
                                                       Date().timeIntervalSince(started)).utf8))
        }
    }

    func buildRequest() throws -> SystemOneRequest {
        if let request {
            let data = request == "-" ? FileHandle.standardInput.readDataToEndOfFile()
                : try Data(contentsOf: URL(fileURLWithPath: (request as NSString).expandingTildeInPath))
            return try SystemOneRequest(json: JSONParser.parse(data))
        }
        guard !questions.isEmpty else { throw ValidationError("give --request, or at least one --question id=JSON") }
        var object = JSONObject()
        for item in questions {
            guard let eq = item.firstIndex(of: "=") else { throw ValidationError("--question takes id=JSON, got \(item)") }
            object[String(item[..<eq])] = try JSONParser.parse(Data(item[item.index(after: eq)...].utf8))
        }
        let stateValue: JSONValue = try state.map { stateJson ? try JSONParser.parse(Data($0.utf8)) : .string($0) } ?? .null
        let pairs = try assets.map { item -> (reference: String, image: MediaSource) in
            guard let eq = item.firstIndex(of: "=") else { throw ValidationError("--asset takes reference=image, got \(item)") }
            return (String(item[..<eq]), MediaSource(String(item[item.index(after: eq)...])))
        }
        return SystemOneRequest(state: stateValue, questions: object, images: images.map(MediaSource.init),
                                videos: videos.map(MediaSource.init), assets: pairs, longContext: longContext)
    }
}

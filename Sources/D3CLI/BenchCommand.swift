// BenchCommand.swift - `d3 bench`: load time, request latency and peak memory on the README requests
// Copyright 2026 Vincent Gourbin

import ArgumentParser
import D3Core
import Foundation

struct Bench: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Time the README requests (text, receipt image, synthetic 8 s video) and report memory.",
        discussion: "Prints one BENCH line per request kind (median of --runs after one warm-up) and a JSON summary.")

    @OptionGroup var model: ModelOptions

    @Option(help: "Timed runs per request after one warm-up.")
    var runs = 5

    @Option(help: "Image for the image request (default: the package's assets/example-receipt.png).")
    var image: String?

    @Option(help: "Write the JSON summary to this file.")
    var output: String?

    func run() async throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        let engine = try await model.load()
        let loaded = await engine.memory(resetPeak: true)
        print(String(format: "BENCH load %.2f s, weights %.2f GB (%@)", engine.loadSeconds, Double(loaded.active) / 1e9,
                     model.label))
        let receipt = image.map(MediaSource.init) ?? .file(engine.directory.appendingPathComponent("assets/example-receipt.png"))
        var requests: [(String, SystemOneRequest)] = [
            ("text", SystemOneRequest(state: Examples.state, questions: Examples.textQuestions)),
            ("image", SystemOneRequest(state: Examples.imageState, questions: Examples.imageQuestions, images: [receipt])),
            ("video", SystemOneRequest(state: "A short clip from a test camera.", questions: Examples.videoQuestions,
                                       videos: [.frames(Examples.movingSquare())])),
        ]
        if !engine.options.loadVision { requests = [requests[0]] }
        var summary = JSONObject()
        summary["profile"] = .string(model.label)
        summary["load_seconds"] = .double(engine.loadSeconds)
        summary["weights_gb"] = .double(Double(loaded.active) / 1e9)
        for (name, request) in requests {
            let first = try await engine.systemOne(request)
            var times: [Double] = []
            _ = await engine.memory(resetPeak: true)
            for _ in 0 ..< runs {
                let t = Date()
                _ = try await engine.systemOne(request)
                times.append(Date().timeIntervalSince(t))
            }
            let peak = await engine.memory().peak
            times.sort()
            let median = times[times.count / 2]
            let tokens = first["usage"]?["input_tokens"].flatMap { if case .int(let i) = $0 { i } else { nil } } ?? 0
            print(String(format: "BENCH %@ median %.3f s (min %.3f), %d input tokens, %.0f tok/s, peak %.2f GB", name, median,
                         times[0], tokens, Double(tokens) / median, Double(peak) / 1e9))
            print("      \(PythonJSON.dumps(first["answers"] ?? .null))")
            summary[name] = ["median_seconds": .double(median), "min_seconds": .double(times[0]),
                             "input_tokens": .int(tokens), "peak_gb": .double(Double(peak) / 1e9),
                             "answers": first["answers"] ?? .null]
        }
        if let output {
            try Data(PythonJSON.dumps(.object(summary)).utf8).write(to: URL(fileURLWithPath: (output as NSString).expandingTildeInPath))
        }
    }
}

/// The README's requests, and a synthetic clip like its example video (a square moving right, turning red).
enum Examples {
    static let state: JSONValue = "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today."
    static let route: JSONValue = ["type": "choice", "instructions": "Which team should handle this request?",
                                   "criteria": ["returns": "Refunds, replacements and damaged deliveries",
                                                "billing": "Payments, invoices and charges", "technical": "Product setup and faults"]]
    static let textQuestions: JSONObject = [
        "route": route,
        "receipt": ["type": "noul", "instructions": "Does the customer have a receipt?"],
        "urgency": ["type": "score", "instructions": "How urgent is this request?", "criteria": ["Routine", "Soon", "Today"]],
    ]
    static let imageState: JSONValue = "The customer says the blender arrived cracked and attached the receipt."
    static let imageQuestions: JSONObject = [
        "route": route,
        "on_receipt": ["type": "noul", "instructions": "Does the receipt list the blender?"],
        "payment": ["type": "choice", "instructions": "How was the order paid?", "criteria": ["card": nil, "cash": nil, "gift card": nil]],
    ]
    static let videoQuestions: JSONObject = [
        "direction": ["type": "choice", "instructions": "Which way does the square move?",
                      "criteria": ["right": "From left to right", "left": "From right to left", "still": "It does not move"]],
        "color_change": ["type": "noul", "instructions": "Does the square change color?"],
    ]

    /// 16 frames (8 s at 2 per second) of 640 x 360: a 80 px square crossing left to right, blue then red.
    static func movingSquare(frames: Int = 16, width: Int = 640, height: Int = 360) -> [RGBImage] {
        (0 ..< frames).map { f in
            var pixels = [UInt8](repeating: 235, count: width * height * 3)
            let x0 = 20 + f * (width - 120) / max(frames - 1, 1), y0 = height / 2 - 40
            let color: [UInt8] = f < frames / 2 ? [30, 60, 220] : [220, 40, 30]
            for y in y0 ..< y0 + 80 { for x in x0 ..< x0 + 80 { for c in 0 ..< 3 { pixels[(y * width + x) * 3 + c] = color[c] } } }
            return RGBImage(width: width, height: height, pixels: pixels)
        }
    }
}

// RealPackageParityTests.swift - every ported package against its own Python runtime (float32, CPU)
// Copyright 2026 Vincent Gourbin
//
// Dumps: Scripts/reference/dump_package.py <package dir> $D3_PARITY_DIR -> package_<name>.json (after
// dump_media.py, whose video frames and H.264 clip it reads). A package runs when its weights are under
// $D3_MODELS_DIR and its dump is in $D3_PARITY_DIR. Error answers and request errors must match byte for byte,
// usage and model name exactly, the same top choice everywhere, probabilities within 1e-4 on text, 1e-3 with
// images or frames (the vision tower's float32 error, ~5e-4 relative, weighs more on the small packages: d3-edge
// 2.3e-4 on the frames), 5e-2 on the clip (decoded by AVFoundation here, OpenCV there).

import Foundation
import MLX
import Testing
@testable import D3Core

enum PackageGate {
    static let names = D3Package.all.map(\.id)

    static func directory(_ name: String) -> URL? {
        guard let root = Gate.environment["D3_MODELS_DIR"], !root.isEmpty, let p = D3Package.named(name) else { return nil }
        let dir = p.directory(in: URL(fileURLWithPath: (root as NSString).expandingTildeInPath))
        return (try? p.status(in: URL(fileURLWithPath: (root as NSString).expandingTildeInPath)).isComplete) == true ? dir : nil
    }

    static func dump(_ name: String) -> JSONValue? {
        Gate.parityDirectory.flatMap { try? JSONParser.parse(Data(contentsOf: $0.appendingPathComponent("package_\(name).json"))) }
    }

    /// Packages with weights and a dump (at least one, or the suite is off).
    static var available: [String] { names.filter { directory($0) != nil && dump($0) != nil } }
}

@Suite(.enabled(if: !PackageGate.available.isEmpty, "needs D3_MODELS_DIR, D3_PARITY_DIR and a package_<name>.json dump"),
       .serialized)
struct RealPackageParityTests {
    nonisolated(unsafe) static var loaded: (String, D3Runtime)?

    static func runtime(_ name: String) async throws -> D3Runtime {
        if let (n, r) = loaded, n == name { return r }
        loaded = nil
        Memory.clearCache()
        let dir = PackageGate.directory(name)!
        let tokenizer = try await D3Tokenizer.load(directory: dir)
        let model = try D3Model(directory: dir, configuration: ModelConfiguration.load(directory: dir), dtype: .float32)
        let r = try D3Runtime(model: model, decision: DecisionConfiguration.load(directory: dir), tokenizer: tokenizer,
                              modelName: packageName(dir))
        loaded = (name, r)
        return r
    }

    @Test(arguments: PackageGate.available)
    func matchesItsRuntime(_ name: String) async throws {
        let dump = try #require(PackageGate.dump(name))
        let runtime = try await Self.runtime(name)
        let dir = PackageGate.directory(name)!, parity = Gate.parityDirectory!
        func source(_ v: JSONValue) throws -> MediaSource {
            switch v.stringValue {
            case "receipt": return .file(dir.appendingPathComponent("assets/example-receipt.png"))
            case "clip": return .file(parity.appendingPathComponent("example-video-h264.mp4"))
            default: return .frames(try RealMediaParityTests.referenceFrames())
            }
        }
        for (caseName, entry) in dump.objectValue!.members {
            let body = Fixture.json(entry["request"])
            let request = SystemOneRequest(
                state: body["state"] ?? .null, questions: body["questions"]?.objectValue ?? [:],
                images: try body["images"]?.arrayValue?.map(source) ?? [],
                videos: try body["videos"]?.arrayValue?.map(source) ?? [])
            runtime.permutationAverage = caseName == "permutation"
            defer { runtime.permutationAverage = false }
            let label = "\(name) \(caseName)"
            if let error = entry["error"]?.stringValue {
                // A Python crash (d3.1-nano's composed path on a non-object question next to a Box question:
                // AttributeError) is an upstream bug, not a contract: the port answers per question instead.
                guard error.hasPrefix("ValueError") || error.hasPrefix("TypeError") else {
                    print("PARITY package \(label): upstream raised \(error.prefix(80)); the port answers \(PythonJSON.dumps(try runtime.systemOne(request)).prefix(200))")
                    continue
                }
                let message = String(error.drop { $0 != ":" }.dropFirst(2))
                #expect(throws: D3Error.invalidRequest(message), "\(label)") { try runtime.systemOne(request) }
                continue
            }
            let expected = Fixture.json(entry["response"])
            let got = try runtime.systemOne(request)
            #expect(got["model"] == expected["model"], "\(label) model")
            #expect(got["usage"] == expected["usage"], "\(label) usage \(got["usage"]!) vs \(expected["usage"]!)")
            let want = expected["answers"]!.objectValue!, have = got["answers"]!.objectValue!
            #expect(have.keys == want.keys, "\(label) keys")
            let bar = caseName == "clip" ? 5e-2 : body["images"] != nil || body["videos"] != nil ? 1e-3 : 1e-4
            var worst = 0.0
            for (key, answer) in want.members {
                guard let mine = have[key] else { continue }
                if answer["error"] != nil {
                    #expect(PythonJSON.dumps(mine) == PythonJSON.dumps(answer), "\(label).\(key)")
                    continue
                }
                #expect(mine["type"] == answer["type"])
                #expect(mine["choice"] == answer["choice"], "\(label).\(key) choice")
                let a = probabilities(got, key), b = probabilities(expected, key)
                #expect(a.count == b.count)
                for (x, y) in zip(a, b) { worst = max(worst, abs(x - y)) }
            }
            print("PARITY package \(label): max |Δp| \(worst)")
            #expect(worst < bar, "\(label) max |Δp| \(worst)")
        }
    }

    /// bf16 / int8 / int4 through `D3Engine` against the package's float32 reference: the same top option where
    /// the reference's margin is over 0.1, max |Δp| within the d3.1-nano bars (0.02 / 0.05 / 0.15).
    @Test(arguments: PackageGate.available.flatMap { n in [D3Engine.Precision.bf16, .int8, .int4].map { (n, $0) } })
    func precisions(_ name: String, _ precision: D3Engine.Precision) async throws {
        Self.loaded = nil
        let dump = try #require(PackageGate.dump(name))
        let dir = PackageGate.directory(name)!
        var options = D3Engine.Options()
        options.precision = precision
        let engine = try await D3Engine.load(directory: dir, options: options)
        let bar = switch precision { case .bf16, .fp32: 0.02; case .int8: 0.05; case .int4: 0.15 }
        // Below the package's lowest recommended precision: measured and printed, not gated.
        let gated = (precision == .int4 ? 4 : precision == .int8 ? 8 : 16) >= D3Package.named(name)!.lowestBits
        for caseName in ["text", "json", "image"] {
            let entry = dump[caseName]!, body = Fixture.json(entry["request"])
            let request = SystemOneRequest(
                state: body["state"] ?? .null, questions: body["questions"]?.objectValue ?? [:],
                images: body["images"] == nil ? [] : [.file(dir.appendingPathComponent("assets/example-receipt.png"))])
            let got = try await engine.systemOne(request), want = Fixture.json(entry["response"])
            var worst = 0.0
            for key in want["answers"]!.objectValue!.keys {
                let a = probabilities(got, key), b = probabilities(want, key)
                let sorted = b.sorted(by: >)
                if gated, sorted.count > 1, sorted[0] - sorted[1] > 0.1 {
                    #expect(a.indices.max { a[$0] < a[$1] } == b.indices.max { b[$0] < b[$1] }, "\(name) \(precision) \(caseName).\(key) top")
                }
                for (x, y) in zip(a, b) { worst = max(worst, abs(x - y)) }
            }
            print("PARITY package-engine \(name) \(precision) \(caseName) max |Δp| \(worst)\(gated ? "" : " (below the lowest recommended precision, not gated)")")
            #expect(!gated || worst < bar, "\(name) \(precision) \(caseName) max |Δp| \(worst)")
        }
    }

    /// One row per pass (the passes split and reordered by length): the same answers as the single-pass dump.
    @Test(arguments: PackageGate.available)
    func splitPasses(_ name: String) async throws {
        let dump = try #require(PackageGate.dump(name))
        let runtime = try await Self.runtime(name)
        runtime.maxRowsPerPass = 1
        defer { runtime.maxRowsPerPass = 64; runtime.permutationAverage = false }
        for caseName in ["text", "permutation"] {
            let entry = dump[caseName]!, body = Fixture.json(entry["request"])
            runtime.permutationAverage = caseName == "permutation"
            let got = try runtime.systemOne(SystemOneRequest(state: body["state"] ?? .null,
                                                             questions: body["questions"]?.objectValue ?? [:]))
            let want = Fixture.json(entry["response"])
            #expect(got["usage"] == want["usage"])
            var worst = 0.0
            for key in want["answers"]!.objectValue!.keys {
                for (x, y) in zip(probabilities(got, key), probabilities(want, key)) { worst = max(worst, abs(x - y)) }
            }
            print("PARITY package-split \(name) \(caseName) max |Δp| \(worst)")
            #expect(worst < 1e-4)
        }
    }
}

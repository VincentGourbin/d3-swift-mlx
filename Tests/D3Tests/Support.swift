// Support.swift - fixtures and gates shared by the test suites
// Copyright 2026 Vincent Gourbin

import Foundation
@testable import D3Core

enum Fixture {
    /// Tests/D3Tests/Fixtures/reference.json (Scripts/reference/make_fixtures.py), parsed once.
    static let reference: JSONValue = {
        let url = Bundle.module.url(forResource: "Fixtures/reference", withExtension: "json")!
        return try! JSONParser.parse(Data(contentsOf: url))
    }()

    static func items(_ key: String) -> [JSONValue] { reference[key]?.arrayValue ?? [] }
    static var codes: [String] { items("codes").compactMap(\.stringValue) }
    static func json(_ v: JSONValue?) -> JSONValue { try! JSONParser.parse(v!.stringValue!) }
    static func ints(_ v: JSONValue?) -> [Int] { v?.arrayValue?.compactMap { if case .int(let i) = $0 { i } else { nil } } ?? [] }
    static func doubles(_ v: JSONValue?) -> [Double] {
        v?.arrayValue?.compactMap { switch $0 { case .int(let i): Double(i); case .double(let d): d; default: nil } } ?? []
    }
}

enum Gate {
    static let environment = ProcessInfo.processInfo.environment
    /// `$D3_MODELS_DIR/vllm-sr/d3.1-nano` when the variable is set and the package is there.
    static var modelDirectory: URL? {
        guard let root = environment["D3_MODELS_DIR"], !root.isEmpty else { return nil }
        let dir = D3Weights.directory(in: URL(fileURLWithPath: (root as NSString).expandingTildeInPath))
        return FileManager.default.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path) ? dir : nil
    }
    /// `$D3_PARITY_DIR`: the dumps of Scripts/reference/dump_*.py.
    static var parityDirectory: URL? {
        guard let p = environment["D3_PARITY_DIR"], !p.isEmpty else { return nil }
        return URL(fileURLWithPath: (p as NSString).expandingTildeInPath)
    }
    static var hasModel: Bool { modelDirectory != nil }
    static var hasParity: Bool { modelDirectory != nil && parityDirectory != nil }
}

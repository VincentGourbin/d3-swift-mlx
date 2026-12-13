// D3Engine.swift - the public entry point: load d3.1-nano once, answer System One requests from any thread
// Copyright 2026 Vincent Gourbin
//
// One `MLXWorker` thread owns the model and runs every MLX call (arrays never cross threads). MLX errors are
// raised as Swift errors (`withError`), never as a `fatalError` in the host. The MLX buffer cache is capped
// (default 2 GB) so a host app does not keep every request's peak memory.

import Foundation
import MLX

public final class D3Engine: @unchecked Sendable {
    public enum Precision: String, Sendable, CaseIterable {
        /// The checkpoint's own numerics: bf16 towers, float32 readout.
        case bf16
        /// Text tower matrices in 8-bit affine (group 64); vision tower and readout as in bf16.
        case int8
        /// Text tower matrices in 4-bit affine (group 64).
        case int4
        /// Everything in float32 (parity runs).
        case fp32
    }

    public struct Options: Sendable {
        public var precision: Precision = .bf16
        /// Score choice questions in both option orders and average (as the Decision Index engine); 2x the passes.
        public var permutationAverage = false
        /// MLX buffer cache cap in bytes, set at load (`Memory.cacheLimit`); nil leaves the host's setting.
        public var cacheLimit: Int? = 2 << 30
        /// Free the MLX buffer cache after each request.
        public var clearCacheAfterRequest = false
        /// Question blocks per pass at most (the reference's 64).
        public var maxRowsPerPass = 64
        /// false: skip the vision tower (text-only requests).
        public var loadVision = true
        public init() {}

        /// The options of a reference profile (`D3ReferenceProfile.named("8bit-fast")`).
        public init(profile: D3ReferenceProfile) { self = profile.options }
    }

    private let worker: MLXWorker
    private let runtime: D3Runtime
    public let directory: URL
    public let options: Options
    /// Seconds spent loading.
    public let loadSeconds: Double

    private init(worker: MLXWorker, runtime: D3Runtime, directory: URL, options: Options, loadSeconds: Double) {
        self.worker = worker
        self.runtime = runtime
        self.directory = directory
        self.options = options
        self.loadSeconds = loadSeconds
    }

    /// Loads the package in `directory` (default `$D3_MODELS_DIR/vllm-sr/d3.1-nano`).
    public static func load(directory: URL = D3Weights.directory(), options: Options = Options()) async throws -> D3Engine {
        let started = Date()
        let tokenizer = try await D3Tokenizer.load(directory: directory)
        // The thread that loads the model is the one that runs it.
        let worker = MLXWorker(name: "d3-mlx")
        let runtime = try await worker.run { () throws -> D3Runtime in
            try withError {
                if let limit = options.cacheLimit { Memory.cacheLimit = limit }
                let configuration = try ModelConfiguration.load(directory: directory)
                let decision = try DecisionConfiguration.load(directory: directory)
                let model = try D3Model(directory: directory, configuration: configuration,
                                        dtype: options.precision == .fp32 ? .float32 : .bfloat16,
                                        loadVision: options.loadVision)
                if let bits = model.prequantizedBits {
                    // A pack is quantized once, when it was made: its bits are the precision.
                    let packPrecision: Precision = bits == 8 ? .int8 : .int4
                    guard options.precision == packPrecision else {
                        throw D3Error.invalidRequest("\(directory.lastPathComponent) is a \(bits)-bit pack: load it with "
                                                     + "precision \(packPrecision.rawValue), not \(options.precision.rawValue)")
                    }
                } else {
                    switch options.precision {
                    case .int8: model.quantize(bits: 8)
                    case .int4: model.quantize(bits: 4)
                    default: break
                    }
                }
                for part in model.parts { eval(part) }
                let runtime = try D3Runtime(model: model, decision: decision, tokenizer: tokenizer,
                                            modelName: packageName(directory))
                runtime.permutationAverage = options.permutationAverage
                runtime.maxRowsPerPass = max(1, options.maxRowsPerPass)
                runtime.clearCacheAfterRequest = options.clearCacheAfterRequest
                return runtime
            }
        }
        return D3Engine(worker: worker, runtime: runtime, directory: directory, options: options,
                        loadSeconds: Date().timeIntervalSince(started))
    }

    /// Typed Choice / Noul / Score answers about one state: `{"model", "answers", "usage"}`.
    public func systemOne(_ request: SystemOneRequest) async throws -> JSONValue {
        let runtime = runtime
        return try await worker.run { try withError { try runtime.systemOne(request) } }
    }

    func systemOne(_ request: SystemOneRequest, rejectInvalidQuestions: Bool) async throws -> JSONValue {
        let runtime = runtime
        return try await worker.run { try withError { try runtime.systemOne(request, strict: rejectInvalidQuestions) } }
    }

    /// The same, from a JSON request body (`POST /v1/systemone`).
    public func systemOne(json: JSONValue) async throws -> JSONValue {
        try await systemOne(SystemOneRequest(json: json))
    }

    /// MLX memory now: (active, peak since the last reset, cache) in bytes.
    public func memory(resetPeak: Bool = false) async -> (active: Int, peak: Int, cache: Int) {
        (try? await worker.run {
            let m = (Memory.activeMemory, Memory.peakMemory, Memory.cacheMemory)
            if resetPeak { Memory.peakMemory = 0 }
            return m
        }) ?? (0, 0, 0)
    }

    public var modelName: String { runtime.modelName }
    public var configuration: ModelConfiguration { runtime.model.configuration }
    public var decision: DecisionConfiguration { runtime.decision }
}

/// The reference's `model_name`: the manifest's, else the package directory's name.
func packageName(_ directory: URL) -> String {
    let manifest = directory.appendingPathComponent("MODEL_MANIFEST.json")
    if let data = try? Data(contentsOf: manifest), let name = (try? JSONParser.parse(data))?["model_name"]?.stringValue,
       !name.isEmpty {
        return name
    }
    return directory.standardizedFileURL.lastPathComponent
}

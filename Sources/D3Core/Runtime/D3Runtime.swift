// D3Runtime.swift - a loaded d3 package answering System One requests (synchronous, one MLX thread)
// Copyright 2026 Vincent Gourbin
//
// Port of `D3.system_one`, `_system_one_composed`, `_run_state_once` and `respond` (d3_runtime.py,
// vllm-sr/d3.1-nano @ 2235850, Apache-2.0). Every request takes the state-once path: the state block once, then
// the question blocks in batches on it. A request with assets or Box / track questions takes the composed rules
// (refusals, score refused); its questions still share one state block, since d3.1-nano reads images in the
// state only. Call from one thread (`D3Engine` owns one); MLX arrays never cross threads.
//
// `noncausal_full_attention` packages (d3-edge, d3-lite, d3-nano, d3-mini, d3-flash; runtime of vllm-sr/d3-lite @
// 6c01fba) run every question's whole prompt as its own row, count each whole prompt in `usage.input_tokens`,
// have no composed path (no assets; Box / track questions are invalid questions) and no `reason` on errors.

import Foundation
import MLX

public final class D3Runtime {
    public let model: D3Model
    public let decision: DecisionConfiguration
    let tokenizer: D3Tokenizer
    public let modelName: String
    /// Also score every choice question with its options reversed and average the two (off, as AutoModel).
    public var permutationAverage = false

    /// Question blocks per pass at most (the reference's 64; lower bounds the pass's activations).
    public var maxRowsPerPass = 64
    /// Free the MLX buffer cache after each request (the `lean` profiles).
    public var clearCacheAfterRequest = false

    // State-once question passes: at most this many keys and attention scores per pass.
    static let maxRows = 64
    static let maxKeys = 1 << 18
    static let maxScores = 1 << 27

    public init(model: D3Model, decision: DecisionConfiguration, tokenizer: D3Tokenizer, modelName: String = "d3.1-nano") throws {
        self.model = model
        self.decision = decision
        self.tokenizer = tokenizer
        self.modelName = modelName
        // `answer_codes`: each code must be one token of its own, the one decision_config.json names.
        for (code, id) in zip(decision.codes, decision.tokenIDs) where tokenizer.encode(code) != [id] {
            throw D3Error.invalidConfiguration("answer code \(code) is not the single token \(id) for this tokenizer")
        }
    }

    /// Typed Choice / Noul / Score answers about one state: `{"model", "answers", "usage"}`. `strict`: the HTTP
    /// server's rules (`Decider.answer`): no composed path, and malformed questions fail the whole request with
    /// `InvalidQuestions` before anything runs.
    public func systemOne(_ request: SystemOneRequest) throws -> JSONValue { try systemOne(request, strict: false) }

    func systemOne(_ request: SystemOneRequest, strict: Bool) throws -> JSONValue {
        guard !request.questions.isEmpty else {
            throw D3Error.invalidRequest("questions must be a nonempty mapping of question IDs to questions")
        }
        guard request.questions.keys.allSatisfy({ !$0.isEmpty }) else {
            throw D3Error.invalidRequest("question IDs must be nonempty strings")
        }
        let cap = decision.questionCap(longContext: request.longContext)
        let noncausal = decision.attentionMode == .noncausalFullAttention
        if noncausal, !request.assets.isEmpty {
            throw D3Error.invalidRequest("\(modelName) takes no assets (images go in images, in front of the state)")
        }
        let composed = !noncausal && (!strict && !request.assets.isEmpty || !strict && request.questions.contains {
            ["box", "track"].contains($0.value["type"]?.stringValue ?? "")
        })
        var state = request.state
        var references: [String] = []
        var images = request.images
        if composed {
            references = try Compose.checkReferences(request.assets.map(\.reference))
            let (hoisted, uses) = Compose.hoist(state, references: references, front: images.count)
            state = hoisted
            let lookup = Dictionary(request.assets.map { ($0.reference, $0.image) }, uniquingKeysWith: { _, last in last })
            images += uses.map { lookup[$0]! }
        }
        if !(images.isEmpty && request.videos.isEmpty) { _ = try model.vision() }
        defer { if clearCacheAfterRequest { Memory.clearCache() } }
        let media = images.isEmpty && request.videos.isEmpty ? nil : try MediaProcessor.process(
            images: images, videos: request.videos, tokenizer: tokenizer, configuration: model.configuration)
        let prepared = try prepare(state: state, questions: request.questions, media: media, cap: cap,
                                   composed: composed, references: references)
        if strict {
            var invalid = JSONObject()
            for key in prepared.keys {
                if let e = prepared.errors[key], e["error"] == "invalid_question" { invalid[key] = e["message"] ?? .null }
            }
            if !invalid.isEmpty { throw InvalidQuestions(messages: invalid) }
        }
        let (probabilities, tokens) = try run(prepared)
        return respond(prepared, probabilities: probabilities, tokens: tokens)
    }

    /// Probabilities per runnable question and the input tokens (the state once plus each question block).
    func run(_ prepared: PreparedRequest) throws -> ([String: [Double]], Int) {
        guard !prepared.blocks.isEmpty else { return ([:], 0) }
        if decision.attentionMode == .noncausalFullAttention { return try runPrompts(prepared) }
        let state = try encodeState(prepared)
        let lengths = prepared.blocks.map(\.ids.count)
        var probabilities = Array(repeating: [Double](), count: prepared.blocks.count)
        for batch in Self.batches(lengths: lengths, state: state.length, maxRows: maxRowsPerPass) {
            let rows = batch.map { prepared.blocks[$0].ids }
            let width = rows.map(\.count).max()!
            let pad = tokenizer.tokenID("<|endoftext|>") ?? 0
            let ids = MLXArray(rows.flatMap { $0.map(Int32.init) + Array(repeating: Int32(pad), count: width - $0.count) })
                .reshaped([rows.count, width])
            let embeddings = model.text.embed(ids)
            let hidden = model.text.questions(state, embeddings: embeddings, lengths: rows.map(\.count))
            let counts = batch.map { prepared.questions[prepared.blocks[$0].key]!.keys.count }
            let p = model.probabilities(hidden: hidden, counts: counts, temperature: decision.temperature)
            eval(p)
            let values = p.asArray(Float.self)
            for (r, i) in batch.enumerated() {
                probabilities[i] = values[r * D3Format.maxOptions ..< r * D3Format.maxOptions + counts[r]].map(Double.init)
            }
        }
        var out: [String: [Double]] = [:]
        for (block, p) in zip(prepared.blocks, probabilities) where !block.reversed { out[block.key] = p }
        for (block, p) in zip(prepared.blocks, probabilities) where block.reversed {
            out[block.key] = Answer.averageOrders(out[block.key]!, p)
        }
        return (out, state.length + lengths.reduce(0, +))
    }

    /// The state pass: token embeddings with the media features in place, at their 3-D positions.
    func encodeState(_ prepared: PreparedRequest) throws -> StateCache {
        let ids = prepared.stateIDs
        var embeddings = model.text.embed(MLXArray(ids.map(Int32.init)).reshaped([1, -1]))
        let positions: MLXArray
        if let media = prepared.media {
            embeddings = try insertMedia(media, ids: ids, embeddings: embeddings)
            positions = MultimodalPositions.compute(ids: ids, media: media, configuration: model.configuration)
        } else {
            positions = Rotary.textPositions(start: 0, length: ids.count)
        }
        let cache = model.text.state(embeddings, positions: positions)
        eval(cache.arrays)
        return cache
    }

    /// The state block's embeddings (media features in place) and 3-D positions, `[1, S, H]` and `[3, 1, S]`.
    func stateInputs(_ prepared: PreparedRequest) throws -> (MLXArray, MLXArray) {
        let ids = prepared.stateIDs
        var embeddings = model.text.embed(MLXArray(ids.map(Int32.init)).reshaped([1, -1]))
        guard let media = prepared.media else { return (embeddings, Rotary.textPositions(start: 0, length: ids.count)) }
        embeddings = try insertMedia(media, ids: ids, embeddings: embeddings)
        return (embeddings, MultimodalPositions.compute(ids: ids, media: media, configuration: model.configuration))
    }

    /// `noncausal_full_attention`: each block's whole prompt (the shared state tokens, then the block) as one
    /// row; the media features are computed once. Input tokens: every whole prompt.
    func runPrompts(_ prepared: PreparedRequest) throws -> ([String: [Double]], Int) {
        let (stateEmbeddings, statePositions) = try stateInputs(prepared)
        eval(stateEmbeddings, statePositions)
        let stateLength = stateEmbeddings.dim(1), hidden = stateEmbeddings.dim(2)
        let next = Int(statePositions[0..., 0, -1].max().item(Int32.self)) + 1
        let lengths = prepared.blocks.map(\.ids.count)
        let pad = tokenizer.tokenID("<|endoftext|>") ?? 0
        var probabilities = Array(repeating: [Double](), count: prepared.blocks.count)
        for batch in Self.batches(lengths: lengths.map { $0 + stateLength }, state: 0, maxRows: maxRowsPerPass) {
            let rows = batch.map { prepared.blocks[$0].ids }
            let width = rows.map(\.count).max()!, count = rows.count
            let ids = MLXArray(rows.flatMap { $0.map(Int32.init) + Array(repeating: Int32(pad), count: width - $0.count) })
                .reshaped([count, width])
            let embeddings = concatenated(
                [broadcast(stateEmbeddings, to: [count, stateLength, hidden]), model.text.embed(ids)], axis: 1)
            let positions = concatenated(
                [broadcast(statePositions, to: [3, count, stateLength]),
                 Rotary.textPositions(start: next, length: width, batch: count)], axis: 2)
            let h = model.text.prompts(embeddings, positions: positions, lengths: rows.map { stateLength + $0.count })
            let counts = batch.map { prepared.questions[prepared.blocks[$0].key]!.keys.count }
            let p = model.probabilities(hidden: h, counts: counts, temperature: decision.temperature)
            eval(p)
            let values = p.asArray(Float.self)
            for (r, i) in batch.enumerated() {
                probabilities[i] = values[r * D3Format.maxOptions ..< r * D3Format.maxOptions + counts[r]].map(Double.init)
            }
        }
        var out: [String: [Double]] = [:]
        for (block, p) in zip(prepared.blocks, probabilities) where !block.reversed { out[block.key] = p }
        for (block, p) in zip(prepared.blocks, probabilities) where block.reversed {
            out[block.key] = Answer.averageOrders(out[block.key]!, p)
        }
        return (out, lengths.reduce(0) { $0 + stateLength + $1 })
    }

    /// `state_once_batches`: question-block indices per pass, shortest blocks first.
    static func batches(lengths: [Int], state: Int, maxRows: Int = maxRows) -> [[Int]] {
        var batches: [[Int]] = [], current: [Int] = []
        for i in lengths.indices.sorted(by: { lengths[$0] < lengths[$1] }) {
            let rows = current.count + 1, widest = lengths[i]
            if !current.isEmpty, rows > maxRows || rows * (state + widest) > maxKeys || rows * widest * (state + widest) > maxScores {
                batches.append(current)
                current = []
            }
            current.append(i)
        }
        if !current.isEmpty { batches.append(current) }
        return batches
    }

    func respond(_ prepared: PreparedRequest, probabilities: [String: [Double]], tokens: Int) -> JSONValue {
        var answers = JSONObject()
        for key in prepared.keys {
            if var error = prepared.errors[key] {
                // The noncausal packages' runtime predates `with_reasons`.
                if decision.attentionMode == .noncausalFullAttention, case .object(var o) = error {
                    o["reason"] = nil
                    error = .object(o)
                }
                answers[key] = error
                continue
            }
            let question = prepared.questions[key]!
            do {
                answers[key] = try Answer.make(question, probabilities: probabilities[key] ?? [])
            } catch {
                var e = Answer.error(type: .string(question.kind.rawValue), error: "invalid_model_output",
                                     message: (error as? D3Error).map(\.message) ?? "\(error)")
                if decision.attentionMode == .noncausalFullAttention, case .object(var o) = e { o["reason"] = nil; e = .object(o) }
                answers[key] = e
            }
        }
        return ["model": .string(modelName), "answers": .object(answers),
                "usage": ["input_tokens": .int(tokens), "output_tokens": 0]]
    }
}

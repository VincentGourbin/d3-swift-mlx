// PreparedRequest.swift - a validated, tokenized request: the shared state block and one block per question
// Copyright 2026 Vincent Gourbin
//
// Port of `D3.prepare`, `_prepare_images`, `_prepare_videos` and `state_block` (d3_runtime.py,
// vllm-sr/d3.1-nano @ 2235850, Apache-2.0), for the state-once path every prefix_bidir request takes.

import Foundation

struct PreparedRequest {
    /// Question IDs in request order.
    var keys: [String] = []
    var questions: [String: Question] = [:]
    /// Per-question errors (`{"type", "error", "message", "reason"}`), answered as is.
    var errors: [String: JSONValue] = [:]
    /// Token ids of the state block, media placeholders expanded.
    var stateIDs: [Int] = []
    /// Question blocks: original order first, then the reversed-option prompts (permutation average).
    var blocks: [(key: String, reversed: Bool, ids: [Int])] = []
    var media: ProcessedMedia?

    var runnable: [String] { keys.filter { questions[$0] != nil && errors[$0] == nil } }
}

extension D3Runtime {
    /// Renders and tokenizes every question of `request` on the state `state` (hoisted for assets), with
    /// `media` in front. `scoreRefused`: the composed path's "score questions take no images here".
    func prepare(state: JSONValue, questions: JSONObject, media: ProcessedMedia?, cap: Int?,
                 composed: Bool, references: [String]) throws -> PreparedRequest {
        var prepared = PreparedRequest(keys: questions.keys, media: media)
        let images = media?.imageTokens.count ?? 0, videos = media?.videoExpansions.count ?? 0
        let visual = (media?.imageTokenTotal ?? 0) + (media?.videoTokenTotal ?? 0)
        let mediaExtra = visual - images - videos
        var stateTokens: [Int]?
        for (key, raw) in questions {
            let kind = raw["type"] ?? .null
            if composed, let refused = refusal(kind: kind, question: raw, references: references) {
                prepared.errors[key] = refused
                continue
            }
            do {
                let question = try Question(raw)
                if composed, question.kind == .score {
                    throw D3Error.invalidRequest("score questions take no images here")
                }
                var rendered = [(false, question.rendered)]
                if permutationAverage, let reversed = question.reversed { rendered.append((true, reversed)) }
                var pieces: [(Bool, [Int])] = []
                for (isReversed, r) in rendered {
                    let text = D3Format.render(state: state, question: r, codes: decision.codes, images: images, videos: videos)
                    if media != nil, text.components(separatedBy: D3Tokenizer.imagePad).count - 1 != images
                        || text.components(separatedBy: D3Tokenizer.videoPad).count - 1 != videos {
                        throw D3Error.invalidRequest("the state or question contains a literal image or video placeholder token")
                    }
                    let (ids, count) = try tokenizer.encodeSplit(text, state: state)
                    let length = ids.count + mediaExtra
                    if let cap, length > cap {
                        let detail = media == nil ? "" : videos == 0 ? " (\(visual) for \(images) image(s))"
                            : " (\(visual) for \(images) image(s) and \(videos) video(s))"
                        prepared.errors[key] = Answer.error(
                            type: .string(question.kind.rawValue), error: "max_length_exceeded",
                            message: "the question prompt has \(length) tokens\(detail), over the maximum context length of \(cap) tokens; nothing was truncated")
                        break
                    }
                    let head = expand(Array(ids[..<count]), media: media)
                    if let stateTokens, stateTokens != head {
                        throw D3Error.invalidConfiguration("the questions of a request do not share the state block's tokens")
                    }
                    stateTokens = head
                    pieces.append((isReversed, Array(ids[count...])))
                }
                if prepared.errors[key] != nil { continue }
                prepared.questions[key] = question
                prepared.blocks += pieces.map { (key, $0.0, $0.1) }
            } catch D3Error.invalidRequest(let message) {
                prepared.errors[key] = Answer.error(type: kind, error: "invalid_question", message: message)
            }
        }
        // Original-order blocks first, then the reversed ones, as the reference runs them.
        prepared.blocks.sort { !$0.reversed && $1.reversed }
        prepared.stateIDs = stateTokens ?? []
        return prepared
    }

    /// The refusal of a feature this card does not answer (`refusal`): Box / track questions, and images
    /// inside a question's instructions or options.
    func refusal(kind: JSONValue, question: JSONValue, references: [String]) -> JSONValue? {
        if let k = kind.stringValue, ["box", "track"].contains(k), !decision.extraQuestionTypes.contains(k) {
            return ["type": kind, "error": "invalid_question", "reason": .string("\(k)_unsupported"),
                    "message": .string("\(modelName) does not answer \(k) questions")]
        }
        guard case .object(let o) = question, !references.isEmpty else { return nil }
        for place in ["instructions", "criteria"] where !decision.imagePlacements.contains(place) {
            if let value = o[place], Compose.mentions(value, references) {
                return ["type": kind, "error": "invalid_question", "reason": "question_images_unsupported",
                        "message": .string("\(modelName) reads images in the state only, not in a question's \(place)")]
            }
        }
        return nil
    }

    /// Replaces each image placeholder token by its image's tokens and each video placeholder by its
    /// timestamps and frame tokens (the processor's expansion), in order.
    func expand(_ ids: [Int], media: ProcessedMedia?) -> [Int] {
        guard let media else { return ids }
        var image = 0, video = 0
        var out: [Int] = []
        out.reserveCapacity(ids.count + media.imageTokens.reduce(0, +))
        for id in ids {
            if id == model.configuration.imageTokenID, image < media.imageTokens.count {
                out += Array(repeating: id, count: media.imageTokens[image])
                image += 1
            } else if id == model.configuration.videoTokenID, video < media.videoExpansions.count {
                out += media.videoExpansions[video]
                video += 1
            } else {
                out.append(id)
            }
        }
        return out
    }
}

// D3Tokenizer.swift - the checkpoint's Qwen BPE tokenizer, with the byte span of every token
// Copyright 2026 Vincent Gourbin
//
// The reference splits each prompt at the end of its state with the tokenizer's offset mapping
// (`return_offsets_mapping=True`). swift-transformers gives no offsets, but a byte-level BPE token is a string
// of byte symbols (GPT-2's `bytes_to_unicode`), so the bytes each token covers follow from the tokens
// themselves; added tokens (`<|im_start|>`, `<|image_pad|>`, ...) cover their own UTF-8 text.

import Foundation
import Tokenizers

public struct D3Tokenizer: Sendable {
    let tokenizer: any Tokenizer
    private let addedTokens: [Int: String]
    private static let byteDecoder: [Character: UInt8] = {
        var bytes = Array(UInt8(ascii: "!") ... UInt8(ascii: "~")) + Array(0xA1 ... 0xAC) + Array(0xAE ... 0xFF)
        var codes = bytes.map(UInt32.init)
        var n: UInt32 = 0
        for b in 0 ... 255 where !bytes.contains(UInt8(b)) {
            bytes.append(UInt8(b))
            codes.append(256 + n)
            n += 1
        }
        return Dictionary(uniqueKeysWithValues: zip(codes.map { Character(Unicode.Scalar($0)!) }, bytes))
    }()

    public static let imagePad = "<|image_pad|>"
    public static let videoPad = "<|video_pad|>"

    /// Loads `tokenizer.json` and `tokenizer_config.json`; a missing file is an error, never a fallback.
    public static func load(directory: URL) async throws -> D3Tokenizer {
        for file in ["tokenizer.json", "tokenizer_config.json"]
        where !FileManager.default.fileExists(atPath: directory.appendingPathComponent(file).path) {
            throw D3Error.missingFile(file)
        }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let data = try Data(contentsOf: directory.appendingPathComponent("tokenizer.json"))
        var added: [Int: String] = [:]
        if case .object(let root) = try JSONParser.parse(data), case .array(let tokens)? = root["added_tokens"] {
            for token in tokens {
                if case .int(let id)? = token["id"], let content = token["content"]?.stringValue { added[id] = content }
            }
        }
        return D3Tokenizer(tokenizer: tokenizer, addedTokens: added)
    }

    /// Token ids of `text` as rendered (no special tokens added).
    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    public func tokenID(_ token: String) -> Int? { tokenizer.convertTokenToId(token) }

    /// The UTF-8 bytes token `id` stands for.
    func bytes(of id: Int) -> [UInt8] {
        if let added = addedTokens[id] { return Array(added.utf8) }
        guard let token = tokenizer.convertIdToToken(id) else { return [] }
        return token.compactMap { Self.byteDecoder[$0] }
    }

    /// Token ids of `text` and the end byte offset of each token (the offset mapping's `stop`, in bytes).
    func encodeWithEnds(_ text: String) -> (ids: [Int], ends: [Int]) {
        let ids = encode(text)
        var at = 0
        let ends = ids.map { id -> Int in
            at += bytes(of: id).count
            return at
        }
        return (ids, ends)
    }

    /// Ids and state block size of one rendered prompt (`d3_format.encode_split`); the text is NFC-normalized
    /// first, as the tokenizer's own normalizer does, so the byte offsets and the tokens agree.
    func encodeSplit(_ text: String, state: JSONValue) throws -> (ids: [Int], state: Int) {
        let normalized = text.precomposedStringWithCanonicalMapping
        let (ids, ends) = encodeWithEnds(normalized)
        guard ends.last == normalized.utf8.count else {
            throw D3Error.invalidRequest("the tokenizer's byte spans do not cover the prompt (\(ends.last ?? 0) of \(normalized.utf8.count) bytes)")
        }
        let end = try D3Format.stateEndByte(text: normalized, state: normalizedState(state))
        let count = try D3Format.stateTokenCount(tokenEnds: ends, end: end)
        guard count < ids.count else { throw D3Error.invalidRequest("prompt has no question tokens after the state segment") }
        return (ids, count)
    }

    private func normalizedState(_ state: JSONValue) -> JSONValue {
        if case .string(let s) = state { return .string(s.precomposedStringWithCanonicalMapping) }
        return .string(D3Format.stateBody(state).precomposedStringWithCanonicalMapping)
    }
}

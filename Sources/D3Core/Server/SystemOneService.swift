// SystemOneService.swift - the System One HTTP contract, transport-free: a request in, a status and body out
// Copyright 2026 Vincent Gourbin
//
// Port of `Decider` and `SystemOneHandler.route` (d3_server.py, vllm-sr/d3.1-nano @ 2235850, Apache-2.0):
// GET /health, GET /v1/models, POST /v1/systemone; 422 {"detail": ...} for a body it cannot read or for
// malformed questions (nothing runs then); a bearer key (DECISION_API_KEY) compared in constant time; media as
// data URLs only (PNG, JPEG or WebP images up to 8 MB and 16 MP; MP4 or QuickTime videos up to 32 MB, 8.3 MP a
// frame and 300 s). The transport (`d3 serve`) binds to the loopback interface only.

import CryptoKit
import Foundation

public struct HTTPReply: Sendable {
    public var status: Int
    public var headers: [(String, String)]
    public var body: Data

    public init(status: Int, headers: [(String, String)], body: Data) {
        self.status = status
        self.headers = headers
        self.body = body
    }

    static func json(_ status: Int, _ value: JSONValue, headers: [(String, String)] = []) -> HTTPReply {
        HTTPReply(status: status, headers: [("Content-Type", "application/json")] + headers,
                  body: Data(PythonJSON.dumps(value, compact: true).utf8))
    }

    static func detail(_ status: Int, _ detail: JSONValue, headers: [(String, String)] = []) -> HTTPReply {
        json(status, ["detail": detail], headers: headers)
    }

    /// `send_text`: `"<status>: <text>\n"`, plain text.
    static func text(_ status: Int, _ text: String) -> HTTPReply {
        HTTPReply(status: status, headers: [("Content-Type", "text/plain; charset=utf-8")], body: Data("\(status): \(text)\n".utf8))
    }
}

public final class SystemOneService: Sendable {
    public static let description = "Typed decisions with a probability for every option"
    public static let keyVariable = "DECISION_API_KEY"
    static let routes = ["/health": "GET", "/v1/models": "GET", "/v1/systemone": "POST"]
    static let protected: Set<String> = ["/v1/models", "/v1/systemone"]
    static let acceptedFields = ["state", "questions", "images", "videos", "model"]
    static let maxImageBytes = 8_000_000, maxImageSourcePixels = 16_000_000
    static let maxVideoBytes = 32_000_000

    let engine: D3Engine
    let keyDigest: Data?
    let modelName: String

    /// `apiKey`: require `Authorization: Bearer <key>` on /v1/models and /v1/systemone (nil or empty: open).
    /// `modelName`: the name the server reports (default: the engine's).
    public init(engine: D3Engine, apiKey: String?, modelName: String? = nil) {
        self.engine = engine
        self.modelName = modelName ?? engine.modelName
        keyDigest = apiKey.flatMap { $0.isEmpty ? nil : Data(SHA256.hash(data: Data($0.utf8))) }
    }

    public var requiresKey: Bool { keyDigest != nil }

    /// One request. `target`: the request target as sent (path and optional query).
    public func handle(method: String, target: String, headers: [String: String], body: Data) async -> HTTPReply {
        let parts = target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)
        let path = String(parts[0]), query = parts.count > 1 ? "?" + parts[1] : ""
        guard let allowed = Self.routes[path] else {
            let trimmed = String(path.reversed().drop { $0 == "/" }.reversed())
            if path.hasSuffix("/"), Self.routes[trimmed] != nil {
                let host = headers["host"] ?? "127.0.0.1"
                return HTTPReply(status: 307, headers: [("Location", "http://\(host)\(trimmed)\(query)")], body: Data())
            }
            return .detail(404, .string("nothing is served at \(path)"))
        }
        guard method == allowed else {
            return .detail(405, .string("\(path) answers \(allowed) only"), headers: [("Allow", allowed)])
        }
        if Self.protected.contains(path), !authorized(headers["authorization"]) {
            return .detail(401, "a valid bearer key is required", headers: [("WWW-Authenticate", "Bearer")])
        }
        switch path {
        case "/health": return .json(200, health)
        case "/v1/models": return .json(200, models)
        default: return await answer(body)
        }
    }

    func authorized(_ header: String?) -> Bool {
        guard let keyDigest else { return true }
        let header = header ?? ""
        guard let space = header.firstIndex(of: " "), header[..<space] == "Bearer" else { return false }
        let offered = Data(SHA256.hash(data: Data(header[header.index(after: space)...].utf8)))
        // Constant time over the 32-byte digests.
        return zip(offered, keyDigest).reduce(UInt8(0)) { $0 | ($1.0 ^ $1.1) } == 0
    }

    var maxInputTokens: JSONValue { engine.decision.contextLimit.map { .int($0) } ?? .null }

    var health: JSONValue {
        ["status": "ready", "model": .string(modelName), "max_input_tokens": maxInputTokens,
         "modalities": ["text", "image", "video"], "authentication": .bool(requiresKey)]
    }

    var models: JSONValue {
        ["models": [[
            "name": .string(modelName), "description": .string(Self.description),
            "max_input_tokens": maxInputTokens, "modalities": ["text", "image", "video"],
            "image_max_pixels": .int(VisualProcessor.imageMaxPixels),
            "video": ["fps": .double(VideoDecoder.samplingFPS), "max_frames": .int(VideoDecoder.maxFrames),
                      "max_pixels_per_frame": .int(VisualProcessor.videoMaxPixels),
                      "max_tokens_per_request": .int(MediaProcessor.videoMaxTokens), "max_bytes": .int(Self.maxVideoBytes)],
        ]]]
    }

    func answer(_ body: Data) async -> HTTPReply {
        let value: JSONValue
        do { value = try JSONParser.parse(body) } catch {
            return .detail(422, .string("could not read the body as JSON (\((error as? D3Error)?.message ?? "\(error)"))"))
        }
        let request: SystemOneRequest
        do { request = try arguments(value) } catch {
            return .detail(422, .string((error as? D3Error)?.message ?? "\(error)"))
        }
        do {
            var reply = try await engine.systemOne(request, rejectInvalidQuestions: true)
            if case .object(var o) = reply, modelName != engine.modelName {
                o["model"] = .string(modelName)
                reply = .object(o)
            }
            return .json(200, reply)
        } catch let refusal as InvalidQuestions {
            return .detail(422, ["invalid_questions": .object(refusal.messages)])
        } catch let error as D3Error {
            if case .invalidRequest(let m) = error { return .detail(422, .string(m)) }
            return .text(500, "the server failed on this request (\(error))")
        } catch {
            return .text(500, "the server failed on this request (\(type(of: error)))")
        }
    }

    /// `Decider.arguments`: fields checked, media decoded under the server's limits (nothing run yet).
    func arguments(_ body: JSONValue) throws -> SystemOneRequest {
        guard case .object(let o) = body else {
            throw D3Error.invalidRequest(#"expected a JSON object such as {"questions": {...}, "state": ...}"#)
        }
        let unknown = o.keys.filter { !Self.acceptedFields.contains($0) }.sorted()
        if !unknown.isEmpty {
            throw D3Error.invalidRequest("\(unknown.map { "'\($0)'" }.joined(separator: ", ")) not understood; a request may carry \(Self.acceptedFields.joined(separator: ", "))")
        }
        guard case .object(let questions)? = o["questions"], !questions.isEmpty else {
            throw D3Error.invalidRequest("questions is required: an object of one or more question IDs, each to a question")
        }
        var media: [String: [MediaSource]] = [:]
        for name in ["images", "videos"] {
            guard let items = o[name], items != .null else { continue }
            guard case .array(let list) = items else { throw D3Error.invalidRequest("\(name) takes a list of base64 data URLs") }
            media[name] = try list.enumerated().map { n, item in
                do { return try name == "images" ? Self.strictImage(item) : Self.strictVideo(item) } catch let D3Error.invalidRequest(m) {
                    throw D3Error.invalidRequest("\(name)[\(n)]: \(m)")
                }
            }
        }
        return SystemOneRequest(state: o["state"] ?? .null, questions: questions, images: media["images"] ?? [],
                                videos: media["videos"] ?? [])
    }

    /// `_checked_image`: a PNG, JPEG or WebP data URL within the byte and pixel caps, decoded now.
    static func strictImage(_ value: JSONValue) throws -> MediaSource {
        guard let text = value.stringValue, text.hasPrefix("data:") else {
            throw D3Error.invalidRequest("strict mode: images must be given as a data: URL string, not a file path, web address or PIL image")
        }
        let (subtype, data) = try MediaBytes.dataURL(text, media: "image", limit: maxImageBytes)
        guard ["png", "jpeg", "jpg", "webp"].contains(subtype) else {
            throw D3Error.invalidRequest("image data URLs take the types png, jpeg, jpg, webp, got '\(subtype)'")
        }
        let (format, width, height) = try ImageDecoder.probe(data)
        guard ["PNG", "JPEG", "WEBP"].contains(format) else {
            throw D3Error.invalidRequest("the image is \(format ?? "of an unknown format"); send PNG, JPEG or WebP")
        }
        guard width * height <= maxImageSourcePixels else {
            throw D3Error.invalidRequest("the image has \(MediaBytes.grouped(width * height)) pixels; at most \(MediaBytes.grouped(maxImageSourcePixels)) are accepted")
        }
        return .frames([try ImageDecoder.decode(data)])
    }

    /// A video data URL of an accepted type within the byte cap; frame size and length are checked when decoded.
    static func strictVideo(_ value: JSONValue) throws -> MediaSource {
        guard let text = value.stringValue, text.hasPrefix("data:") else {
            throw D3Error.invalidRequest("strict mode: videos must be given as a data: URL string")
        }
        let (rest, data) = try MediaBytes.dataURL(text, media: "video", limit: maxVideoBytes)
        let subtype = rest.split(separator: ";").first.map(String.init) ?? ""
        guard ["mp4", "webm", "quicktime", "x-matroska"].contains(subtype) else {
            throw D3Error.invalidRequest("video data URLs take the types mp4, webm, quicktime, x-matroska, got '\(subtype)'")
        }
        return .checkedVideo(data)
    }
}

/// Malformed questions of a server request: the server answers 422 and runs nothing.
struct InvalidQuestions: Error {
    let messages: JSONObject
}

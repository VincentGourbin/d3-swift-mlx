// SystemOneRequest.swift - one System One request: a state, questions, images, videos, assets
// Copyright 2026 Vincent Gourbin

import Foundation

public struct SystemOneRequest: Sendable {
    /// The input the questions are about: a string, or any JSON value (shown as Python's `json.dumps`).
    public var state: JSONValue
    /// Question IDs to questions, in request order (`{"type": "choice" | "noul" | "score", ...}`).
    public var questions: JSONObject
    /// Images every question sees, placed before the text.
    public var images: [MediaSource]
    /// Videos every question sees, placed after the images.
    public var videos: [MediaSource]
    /// Reference string -> image, for references inside the state (hoisted after `images`).
    public var assets: [(reference: String, image: MediaSource)]
    /// Lift the per-question cap from the validated length to the long-context limit.
    public var longContext: Bool

    public init(state: JSONValue, questions: JSONObject, images: [MediaSource] = [], videos: [MediaSource] = [],
                assets: [(reference: String, image: MediaSource)] = [], longContext: Bool = false) {
        self.state = state
        self.questions = questions
        self.images = images
        self.videos = videos
        self.assets = assets
        self.longContext = longContext
    }

    /// The JSON body of `POST /v1/systemone` (`state`, `questions`, `images`, `videos`, `assets`,
    /// `long_context`); images and videos as data URLs, http(s) URLs or paths.
    public init(json: JSONValue) throws {
        guard case .object(let body) = json else { throw D3Error.invalidRequest("a request is a JSON object") }
        guard case .object(let questions)? = body["questions"], !questions.isEmpty else {
            throw D3Error.invalidRequest("questions must be a nonempty mapping of question IDs to questions")
        }
        func sources(_ key: String) throws -> [MediaSource] {
            guard let value = body[key], value != .null else { return [] }
            guard case .array(let items) = value else { throw D3Error.invalidRequest("\(key) must be a list") }
            return try items.map {
                guard let s = $0.stringValue, !s.isEmpty else { throw D3Error.invalidRequest("\(key): each item is a string") }
                return MediaSource(s)
            }
        }
        var assets: [(String, MediaSource)] = []
        if let value = body["assets"], value != .null {
            guard case .object(let o) = value else { throw D3Error.invalidRequest("assets must map references to images") }
            assets = try o.members.map {
                guard let s = $0.value.stringValue else { throw D3Error.invalidRequest("assets: each image is a string") }
                return ($0.key, MediaSource(s))
            }
        }
        self.init(state: body["state"] ?? .null, questions: questions, images: try sources("images"),
                  videos: try sources("videos"), assets: assets.map { (reference: $0.0, image: $0.1) },
                  longContext: body["long_context"] == .bool(true))
    }
}

/// Where an image or a video comes from.
public enum MediaSource: Sendable {
    case file(URL)
    case url(URL)
    /// `data:<type>;base64,...` text.
    case dataURL(String)
    case data(Data)
    /// Decoded RGB frames (uint8, `[height, width, 3]` each), sampled at 2 per second for a video.
    case frames([RGBImage])
    /// Encoded video bytes read under the HTTP server's limits (8,294,400 pixels a frame, 300 seconds).
    case checkedVideo(Data)

    /// A path (`~` expanded), an http(s) URL or a data URL.
    public init(_ text: String) {
        if text.hasPrefix("data:") { self = .dataURL(text) }
        else if text.hasPrefix("http://") || text.hasPrefix("https://"), let u = URL(string: text) { self = .url(u) }
        else { self = .file(URL(fileURLWithPath: (text as NSString).expandingTildeInPath)) }
    }
}

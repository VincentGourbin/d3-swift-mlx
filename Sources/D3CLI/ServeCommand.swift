// ServeCommand.swift - `d3 serve`: System One over HTTP on the loopback interface (Network.framework)
// Copyright 2026 Vincent Gourbin
//
// The contract is `SystemOneService` (d3_server.py's); this file is the HTTP/1.1 transport: Content-Length or
// chunked bodies, keep-alive, one request at a time on the model. It binds to 127.0.0.1 only: the reference
// lets `--host` widen it, this port does not (put a reverse proxy in front to expose it).

import ArgumentParser
import D3Core
import Foundation
import Network

struct Serve: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Serve /health, /v1/models and POST /v1/systemone on http://127.0.0.1:<port>.",
        discussion: "Set DECISION_API_KEY to require `Authorization: Bearer <key>` on /v1/models and /v1/systemone.")

    @OptionGroup var model: ModelOptions

    @Option(help: "TCP port on 127.0.0.1.")
    var port: UInt16 = 8000

    @Option(help: "Model name the server reports.")
    var name: String?

    func run() async throws {
        setvbuf(stdout, nil, _IOLBF, 0)  // the ready line reaches a log file or a pipe at once
        let engine = try await model.load()
        let key = ProcessInfo.processInfo.environment[SystemOneService.keyVariable]
        let service = SystemOneService(engine: engine, apiKey: key, modelName: name)
        // Warm-up: the kernels (text, and vision when loaded) compile here, not on a client's first request.
        _ = await service.handle(method: "POST", target: "/v1/systemone", headers: [:],
                                 body: Data(#"{"state":"warm-up","questions":{"q":{"type":"noul"}}}"#.utf8))
        if engine.options.loadVision {
            let frames = Examples.movingSquare(frames: 4, width: 256, height: 256)
            _ = try? await engine.systemOne(SystemOneRequest(state: "warm-up", questions: ["q": ["type": "noul"]],
                                                             images: [.frames([frames[0]])], videos: [.frames(frames)]))
        }
        let server = try HTTPServer(port: port, service: service)
        try await server.start()
        let access = service.requiresKey ? "bearer key required" : "open (set \(SystemOneService.keyVariable) to require a bearer key)"
        print("d3 System One server: \(name ?? engine.modelName) on http://127.0.0.1:\(port)/v1/systemone; \(access)")
        try await Task.sleep(for: .seconds(Double(Int32.max)))
    }
}

/// A minimal HTTP/1.1 server on 127.0.0.1.
final class HTTPServer: @unchecked Sendable {
    static let maxHeaderBytes = 1 << 16
    static let maxBodyBytes = 64 << 20

    let listener: NWListener
    let service: SystemOneService
    let queue = DispatchQueue(label: "d3-http")

    init(port: UInt16, service: SystemOneService) throws {
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!)
        parameters.allowLocalEndpointReuse = true
        listener = try NWListener(using: parameters)
        self.service = service
    }

    func start() async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            nonisolated(unsafe) var resumed = false
            listener.stateUpdateHandler = { state in
                switch state {
                case .ready where !resumed: resumed = true; continuation.resume()
                case .failed(let error) where !resumed: resumed = true; continuation.resume(throwing: error)
                default: break
                }
            }
            listener.newConnectionHandler = { [weak self] connection in
                guard let self else { return }
                connection.start(queue: self.queue)
                Connection(connection, server: self).next()
            }
            listener.start(queue: queue)
        }
    }
}

/// One client connection: reads requests one after the other.
final class Connection: @unchecked Sendable {
    let connection: NWConnection
    let server: HTTPServer
    var buffer = Data()

    init(_ connection: NWConnection, server: HTTPServer) {
        self.connection = connection
        self.server = server
    }

    func next() {
        if let request = parse() {
            switch request {
            case .failure(let error):
                send(HTTPReply(status: 400, headers: [("Content-Type", "text/plain; charset=utf-8")],
                               body: Data("400: \(error.message)\n".utf8)), method: "GET", close: true)
            case .success(let (method, target, headers, body)):
                let close = headers["connection"]?.lowercased() == "close"
                Task {
                    let reply = await server.service.handle(method: method == "HEAD" ? "GET" : method, target: target,
                                                            headers: headers, body: body)
                    send(reply, method: method, close: close)
                }
            }
            return
        }
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [self] data, _, complete, error in
            if let data { buffer.append(data) }
            if error != nil || (complete && data == nil) { connection.cancel(); return }
            if buffer.count > HTTPServer.maxHeaderBytes + HTTPServer.maxBodyBytes {
                send(HTTPReply(status: 413, headers: [], body: Data("413: request too large\n".utf8)), method: "GET", close: true)
                return
            }
            next()
        }
    }

    typealias Request = (String, String, [String: String], Data)

    static let reasons = [200: "OK", 307: "Temporary Redirect", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
                          405: "Method Not Allowed", 413: "Content Too Large", 422: "Unprocessable Entity",
                          500: "Internal Server Error"]

    /// A complete request at the start of the buffer (consumed), a framing error, or nil (need more bytes).
    func parse() -> Result<Request, FramingError>? {
        guard let end = buffer.range(of: Data("\r\n\r\n".utf8)) else {
            return buffer.count > HTTPServer.maxHeaderBytes ? .failure(FramingError("the request head is too long")) : nil
        }
        guard let head = String(data: buffer[buffer.startIndex ..< end.lowerBound], encoding: .utf8) else {
            return .failure(FramingError("the request head is not UTF-8"))
        }
        var lines = head.components(separatedBy: "\r\n")
        let parts = lines.removeFirst().split(separator: " ")
        guard parts.count == 3, parts[2].hasPrefix("HTTP/1.") else { return .failure(FramingError("malformed request line")) }
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":") else { return .failure(FramingError("malformed header line")) }
            headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let bodyStart = end.upperBound
        var body = Data(), consumed = bodyStart
        if let coding = headers["transfer-encoding"] {
            guard headers["content-length"] == nil, coding.lowercased() == "chunked" else {
                return .failure(FramingError("use either Content-Length or Transfer-Encoding: chunked"))
            }
            var at = bodyStart
            while true {
                guard let lineEnd = buffer[at...].range(of: Data("\r\n".utf8)) else { return nil }
                let sizeText = String(decoding: buffer[at ..< lineEnd.lowerBound], as: UTF8.self).split(separator: ";").first ?? ""
                guard let size = Int(sizeText.trimmingCharacters(in: .whitespaces), radix: 16) else {
                    return .failure(FramingError("a chunk must start with its size in hexadecimal"))
                }
                at = lineEnd.upperBound
                if size == 0 {
                    guard let trailerEnd = buffer[at...].range(of: Data("\r\n".utf8)) else { return nil }
                    consumed = trailerEnd.upperBound
                    break
                }
                guard buffer.distance(from: at, to: buffer.endIndex) >= size + 2 else { return nil }
                body.append(buffer[at ..< at + size])
                at += size + 2
            }
        } else if let length = headers["content-length"] {
            guard let n = Int(length), n >= 0 else { return .failure(FramingError("Content-Length must be a byte count")) }
            guard buffer.distance(from: bodyStart, to: buffer.endIndex) >= n else { return nil }
            body = buffer[bodyStart ..< bodyStart + n]
            consumed = bodyStart + n
        }
        buffer = Data(buffer[consumed...])
        return .success((String(parts[0]), String(parts[1]), headers, Data(body)))
    }

    func send(_ reply: HTTPReply, method: String, close: Bool) {
        var head = "HTTP/1.1 \(reply.status) \(Self.reasons[reply.status] ?? "Status")\r\n"
        for (k, v) in reply.headers { head += "\(k): \(v)\r\n" }
        head += "Content-Length: \(reply.body.count)\r\n"
        if close { head += "Connection: close\r\n" }
        head += "\r\n"
        var data = Data(head.utf8)
        if method != "HEAD" { data.append(reply.body) }
        connection.send(content: data, completion: .contentProcessed { [self] _ in
            if close { connection.cancel() } else { next() }
        })
    }
}

struct FramingError: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

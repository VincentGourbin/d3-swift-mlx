// D3CLI.swift - `d3`: d3.1-nano decisions from the command line
// Copyright 2026 Vincent Gourbin

import ArgumentParser
import D3Core
import Foundation

@main
struct D3CLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "d3",
        abstract: "vllm-sr's d3 decision models on Apple Silicon with MLX: typed decisions with a probability for every answer.",
        subcommands: [Info.self, Download.self, Packages.self, References.self, Ask.self, Serve.self, Bench.self])
}

/// The package to use: `--package` (a name from `d3 packages`), d3.1-nano by default.
struct PackageOption: ParsableArguments {
    @Option(help: "Package from `d3 packages` (default d3.1-nano): d3-edge, d3-lite, d3-nano, d3-mini, d3-flash.")
    var package = "d3.1-nano"

    @Option(help: "Models directory (default: $D3_MODELS_DIR, else ~/Library/Caches/models).")
    var modelsDir: String?

    var resolved: D3Package {
        get throws {
            guard let p = D3Package.named(package) else { throw ValidationError("unknown package \(package); see `d3 packages`") }
            return p
        }
    }

    var root: URL { modelsDir.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) } ?? ModelsDirectory.resolve() }
}

struct Packages: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "List the ported d3 packages and whether each is downloaded.")

    @Option(help: "Models directory (default: $D3_MODELS_DIR, else ~/Library/Caches/models).")
    var modelsDir: String?

    func run() throws {
        let root = modelsDir.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) } ?? ModelsDirectory.resolve()
        for p in D3Package.all {
            let local = (try? p.status(in: root).isComplete) == true ? "downloaded" : "not downloaded"
            print("\(p.id.padding(toLength: 10, withPad: " ", startingAt: 0)) \(String(format: "%5.1f GB", Double(p.totalBytes) / 1e9))  \(p.summary), \(p.lowestBits) bits or more — \(local)")
        }
        print("d3 download --package <name> fetches one; d3-turbo, d3-ultra and d3 (27B) are not ported")
    }
}

/// Options shared by the commands that load the model.
struct ModelOptions: ParsableArguments {
    @Option(help: "Package directory (default: the --package's folder under $D3_MODELS_DIR, else ~/Library/Caches/models).")
    var model: String?

    @OptionGroup var package: PackageOption

    @Option(help: "Reference profile (`d3 references`): 16bit-fast (default), 8bit-lean, 4bit-fast-text, ...")
    var profile = "16bit-fast"

    @Option(help: "Override the profile's precision: bf16, int8, int4 or fp32.")
    var precision: D3Engine.Precision?

    @Flag(help: "Text only: do not load the vision tower.")
    var textOnly = false

    @Flag(help: "Score choice questions in both option orders and average (2x the question passes).")
    var permutationAverage = false

    var resolvedProfile: D3ReferenceProfile {
        get throws {
            guard var p = D3ReferenceProfile.named(profile) else {
                throw ValidationError("unknown profile \(profile); see `d3 references`")
            }
            if textOnly { p = p.textOnlyVariant() }
            return p
        }
    }

    var label: String {
        let base = (try? resolvedProfile.id) ?? profile
        return precision.map { "\(base), \($0.rawValue)" } ?? base
    }

    var directory: URL {
        get throws {
            try model.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath, isDirectory: true) }
                ?? package.resolved.directory(in: package.root)
        }
    }

    func load() async throws -> D3Engine {
        var options = D3Engine.Options(profile: try resolvedProfile)
        if let precision { options.precision = precision }
        let bits = switch options.precision { case .int4: 4; case .int8: 8; default: 16 }
        if model == nil, let p = try? package.resolved, bits < p.lowestBits {
            throw ValidationError("\(p.id) changes top answers below \(p.lowestBits) bits (measured against its float32 reference); "
                + "use an \(p.lowestBits)bit or 16bit profile")
        }
        options.permutationAverage = permutationAverage
        return try await D3Engine.load(directory: try directory, options: options)
    }
}

extension D3Engine.Precision: ExpressibleByArgument {}

struct References: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "List the reference profiles and what each one fixes.")

    func run() {
        for p in D3ReferenceProfile.all {
            print("\(p.id.padding(toLength: 11, withPad: " ", startingAt: 0)) precision \(p.precision.rawValue), cache \(p.cacheLimitMB.map { "\($0) MB" } ?? "host"), "
                + "clear after request \(p.clearCacheAfterRequest ? "yes" : "no"), \(p.maxRowsPerPass) blocks per pass — \(p.summary)")
        }
        print("append -text (or pass --text-only) for the text-only variant of any profile (no vision tower)")
        print("weights: d3 download [--package <name>] (`d3 packages`); 8 and 4 bits are quantized at load")
    }
}

struct Info: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Check the local package and print what it holds.")

    @OptionGroup var package: PackageOption

    func run() async throws {
        let pkg = try package.resolved, root = package.root
        let directory = pkg.directory(in: root)
        let status = try pkg.status(in: root)
        print("package      \(pkg.repository) @ \(pkg.revision.prefix(8))")
        print("directory    \(directory.path)")
        guard status.isComplete else {
            print("missing      \(status.missing.map(\.path).joined(separator: ", ")) — run `d3 download --package \(pkg.id)`")
            throw ExitCode(1)
        }
        let config = try ModelConfiguration.load(directory: directory)
        let decision = try DecisionConfiguration.load(directory: directory)
        let t = config.text, v = config.vision
        let attention = t.layerTypes.filter { $0 == .fullAttention }.count
        print("text tower   \(t.layerTypes.count) layers (\(t.layerTypes.count - attention) Gated DeltaNet, \(attention) attention), hidden \(t.hiddenSize), vocab \(t.vocabSize)")
        print("vision tower \(v.depth) blocks, hidden \(v.hiddenSize), patch \(v.patchSize), merge \(v.spatialMergeSize)")
        print("readout      \(decision.codes.count) codes, temperature \(decision.temperature), \(decision.attentionMode.rawValue), last-token pooling")
        print("context      \(decision.contextLimit.map(String.init) ?? "no declared limit")")
        print("INFO OK")
    }
}

struct Download: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Download a package's pinned files (d3.1-nano by default, 4.4 GB), or check the local copies with --verify.")

    @OptionGroup var package: PackageOption

    @Flag(help: "Check the SHA-256 of every local file (reads every byte) instead of sizes only.")
    var verify = false

    func run() async throws {
        let pkg = try package.resolved, root = package.root
        let status = try pkg.status(in: root, verify: verify)
        let checked = verify ? "SHA-256 verified" : "sizes checked"
        guard !status.isComplete else {
            print("DOWNLOAD OK (\(pkg.id): \(pkg.files.count) files present, \(checked), revision \(pkg.revision.prefix(8)))")
            return
        }
        print(String(format: "downloading %d files (%.2f GB) into %@", status.missing.count,
                     Double(status.missingBytes) / 1e9, pkg.directory(in: root).path))
        let reporter = ProgressReporter()
        try await HubDownloader(root: root).download(status.missing) { reporter.report($0) }
        print("DOWNLOAD OK (\(status.missing.count) files downloaded and SHA-256 verified)")
    }
}

/// Prints one line per file at every 10 % (stdout stays readable in logs). From haru-swift-mlx.
final class ProgressReporter: @unchecked Sendable {
    private var lastDecile: [String: Int] = [:]
    private let lock = NSLock()

    func report(_ p: DownloadProgress) {
        guard p.totalBytes > 0 else { return }
        let decile = Int(10 * p.writtenBytes / p.totalBytes)
        lock.lock(); defer { lock.unlock() }
        guard decile != lastDecile[p.file] else { return }
        lastDecile[p.file] = decile
        print(String(format: "  [%d/%d] %@ %3d %%", p.fileIndex + 1, p.fileCount, p.file, decile * 10))
    }
}

import SwiftUI
import AVFoundation
import CryptoKit
import UniformTypeIdentifiers

struct Model: Decodable, Identifiable {
    let name, method, file: String
    var id: String { method + ":" + file }
    var family: String { ["mdx":"MDX", "vr":"VR", "demucs":"Demucs"][method] ?? method }
}

struct Option: Decodable, Identifiable {
    let key, initial: String
    let toggle, integer: Bool
    let choices: [String]
    let limits: [Double]?
    let special: String?
    var id: String { key }
    var title: String {
        let words = key.split(separator: "_").filter { $0 != "is" }
        return words.map { ["mdx","vr","gpu","tta","wav","mp3","flac","onnx"].contains($0.lowercased())
            ? $0.uppercased() : $0.capitalized }.joined(separator: " ")
    }
    func valid(_ text: String) -> Bool {
        if text == special || text == initial { return true }
        if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return false }
        if !choices.isEmpty { return choices.contains(text) }
        if integer || limits != nil {
            guard let n = Double(text), n.isFinite, !integer || Int(text) != nil else { return false }
            if let limits { return n <= limits[1] && (special == nil ? n >= limits[0] : n > limits[0]) }
            return n > 0
        }
        return true
    }
}

struct Catalog: Decodable {
    let models: [Model]
    let folder: String
    let groups: [String:[Option]]
}

struct Event: Decodable {
    let catalog: Catalog?
    let progress: Double?
    let message: String?
    let files: [String]?
}

struct StudioError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

@MainActor final class Studio: ObservableObject {
    static let bandOverrides: Set<String> = ["demucs_stems", "is_primary_stem_only_Demucs", "is_secondary_stem_only_Demucs",
        "is_primary_stem_only", "is_secondary_stem_only", "mdx_stems"]
    static let band = "htdemucs_6s"
    static let starter = "UVR-MDX-NET-Inst_HQ_5"
    @Published var catalog: Catalog?
    @Published var inputs: [URL] = []
    @Published var outputs: [URL] = []
    @Published var output = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("UVR Conversions")
    @Published var modelID = ""
    @Published var format = "WAV"
    @Published var stems = "Both"
    private var pending = [URL]()
    @Published var values: [String:String] = [:]
    @Published var busy = false
    @Published var cancelling = false
    @Published var progress = 0.0
    @Published var status = ""
    @Published var failure: String?
    @Published var log = ""
    @Published var playing: URL?
    private var player: AVAudioPlayer?
    private var worker: Process?
    private var task: Task<Void, Never>?
    private let helper: URL
    init(bundle: URL = Bundle.main.bundleURL) {
        helper = bundle.appendingPathComponent("Contents/Helpers/Ultimate Vocal Remover.app")
    }
    var model: Model? { catalog?.models.first { $0.id == modelID } }
    var groups: [String] { ["Processing", model?.method ?? "mdx", "Stems", "Output"] }
    var options: [Option] { groups.flatMap { catalog?.groups[$0] ?? [] } }
    var invalid: Option? { options.first { !$0.valid(values[$0.key] ?? $0.initial) } }

    func choose(folder: Bool = false) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = folder
        panel.canChooseFiles = !folder
        panel.allowsMultipleSelection = !folder
        panel.canCreateDirectories = folder
        if !folder { panel.allowedContentTypes = [.audio, .movie] }
        if panel.runModal() == .OK {
            if folder, let url = panel.url { output = url } else { add(panel.urls) }
        }
    }

    func openStems() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "Open stems"
        panel.directoryURL = output
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        do {
            let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil,
                                                                    options: .skipsHiddenFiles).filter {
                let name = $0.deletingPathExtension().lastPathComponent
                return ["wav", "flac", "mp3"].contains($0.pathExtension.lowercased()) &&
                       name.contains("_(") && name.hasSuffix(")")
            }
            guard !files.isEmpty else { throw StudioError("Choose a folder containing UVR stems such as Song_(Vocals).wav.") }
            stopAudio()
            outputs = files
            status = "Opened \(files.count) stems"
        } catch { failure = error.localizedDescription }
    }

    func add(_ urls: [URL]) {
        let media = urls.filter { url in
            guard url.isFileURL, let type = UTType(filenameExtension: url.pathExtension) else { return false }
            return type.conforms(to: .audio) || type.conforms(to: .movie)
        }
        guard !media.isEmpty else { failure = "Choose an audio or video file."; return }
        // Accept Finder events even before the catalog worker starts.
        if busy && worker?.arguments?.contains("separate") == true {
            pending.append(contentsOf: media)
            return
        }
        stopAudio()
        outputs = []
        for url in media where !inputs.contains(url) { inputs.append(url) }
        if !busy { status = "" }
    }

    func stopAudio() { player?.stop(); player = nil; playing = nil }
    func listen(_ url: URL) {
        let same = playing == url
        stopAudio()
        guard !same else { return }
        do {
            let sound = try AVAudioPlayer(contentsOf: url)
            guard sound.play() else { throw StudioError("This file cannot be previewed.") }
            player = sound
            playing = url
            Task {
                while self.player === sound && sound.isPlaying { try? await Task.sleep(for: .milliseconds(200)) }
                if self.player === sound { self.stopAudio() }
            }
        } catch { failure = error.localizedDescription }
    }

    func fullWorkspace() {
        let config = NSWorkspace.OpenConfiguration()
        config.arguments = inputs.map(\.path)
        NSWorkspace.shared.openApplication(at: helper, configuration: config) { _, error in
            if let error { Task { @MainActor in self.failure = error.localizedDescription } }
        }
    }

    func refresh() {
        guard !busy else { return }
        launch("Checking models…") { try await self.engine(["list-models"]); self.status = "" }
    }

    func install(instruments: Bool = false) {
        guard let catalog else { return }
        let target = instruments ? Self.band : Self.starter
        let title = instruments ? "Demucs 6 · 55 MB" : "Inst HQ 5 · 59 MB"
        launch("Downloading " + title) {
            let folder = URL(fileURLWithPath: catalog.folder).appendingPathComponent(
                instruments ? "Demucs_Models/v3_v4_repo" : "MDX_Net_Models")
            let repo = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            if instruments {
                // Register the YAML only once its checkpoint is present.
                try await Self.fetch("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th",
                    folder: folder, checksum: "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd")
                try await Self.fetch(repo + target + ".yaml", folder: folder,
                    checksum: "207405151270af8fd81c2373c25d27950916682ac91dca7884a11ce13dad6f58")
            } else {
                try await Self.fetch(repo + target + ".onnx", folder: folder,
                    checksum: "811cb24095d865763752310848b7ec86aeede0626cb05749ab35350e46897000")
            }
            try await self.engine(["list-models"])
            guard let installed = self.catalog?.models.first(where: { $0.file == target }) else {
                throw StudioError("The model is missing from the library. Refresh Models to try again.")
            }
            self.modelID = installed.id
            self.status = "Model installed"
        }
    }

    nonisolated private static func fetch(_ address: String, folder: URL, checksum: String) async throws {
        let source = URL(string: address)!
        let destination = folder.appendingPathComponent(source.lastPathComponent)
        func matches(_ url: URL) throws -> Bool {
            let digest = SHA256.hash(data: try Data(contentsOf: url, options: .mappedIfSafe))
            return digest.map { String(format: "%02x", $0) }.joined() == checksum
        }
        if FileManager.default.fileExists(atPath: destination.path) {
            guard try matches(destination) else {
                throw StudioError("A different file already exists at " + destination.path + ". Check it before retrying.")
            }
            return
        }
        let (tmp, response) = try await URLSession.shared.download(from: source)
        defer { try? FileManager.default.removeItem(at: tmp) }
        guard (response as? HTTPURLResponse)?.statusCode == 200, try matches(tmp) else {
            throw StudioError("Could not download and verify " + source.lastPathComponent + ". Try again or use the full Download Center.")
        }
        try Task.checkCancellation()
        try FileManager.default.moveItem(at: tmp, to: destination)
    }

    func separate(expert: Bool) {
        guard let model, !busy, !inputs.isEmpty else { return }
        stopAudio()
        outputs = []
        let stamp = Date.now.formatted(.iso8601.year().month().day().time(includingFractionalSeconds: true))
            .replacingOccurrences(of: ":", with: "-")
        let folder = output.appendingPathComponent("Stems " + stamp)
        var args = ["separate", "--defaults", "--method", model.method, "--model", model.name,
                    "--output", folder.path, "--format", format]
        if model.file == Self.starter && stems != "Both" {
            args += ["--set", stems == "Vocals" ? "is_secondary_stem_only=true" : "is_primary_stem_only=true"]
        }
        if expert {
            for option in options {
                if model.file == Self.starter && option.key.contains("_stem_only") { continue }
                if model.file == Self.band && Self.bandOverrides.contains(option.key) { continue }
                if let v = values[option.key], v != option.initial {
                    guard option.valid(v) else { failure = "Check " + option.title; return }
                    args += ["--set", option.key + "=" + v]
                }
            }
        }
        args += ["--"] + inputs.map(\.path)
        launch("Loading model…") {
            try await self.engine(args)
            self.status = "Saved \(self.outputs.count) files"
        }
    }

    func cancel() {
        cancelling = true
        status = "Stopping…"
        if let worker, worker.isRunning { worker.terminate() } else { task?.cancel() }
    }

    private func launch(_ title: String, work: @escaping () async throws -> Void) {
        guard !busy else { return }
        busy = true
        progress = 0
        status = title
        log = ""
        task = Task {
            defer {
                busy = false
                cancelling = false
                task = nil
                if !pending.isEmpty {
                    let files = pending
                    pending.removeAll()
                    for url in files where !inputs.contains(url) { inputs.append(url) }
                }
            }
            do { try await work() }
            catch {
                if cancelling { status = "Stopped" }
                else { status = ""; failure = error.localizedDescription }
            }
        }
    }

    private func engine(_ arguments: [String]) async throws {
        try Task.checkCancellation()
        let child = Process()
        child.executableURL = helper.appendingPathComponent("Contents/MacOS/Ultimate Vocal Remover")
        child.arguments = ["--native-engine"] + arguments
        let pipe = Pipe()
        child.standardOutput = pipe
        child.standardError = pipe
        try child.run()
        worker = child
        defer { worker = nil }
        var written: [URL]?
        let decoder = JSONDecoder()
        for try await line in pipe.fileHandleForReading.bytes.lines {
            guard let event = try? decoder.decode(Event.self, from: Data(line.utf8)) else {
                log += line + "\n"
                continue
            }
            if let info = event.catalog {
                catalog = info
                if model == nil { modelID = (info.models.first { $0.file == Self.starter } ?? info.models.first)?.id ?? "" }
            }
            if let files = event.files { written = files.map { URL(fileURLWithPath: $0) } }
            if let p = event.progress { progress = min(100, max(0, p)) }
            if let message = event.message, !message.isEmpty {
                log += message + "\n"
                if !cancelling { status = message }
            }
        }
        child.waitUntilExit()
        if let written { outputs = written }
        if cancelling { throw CancellationError() }
        if child.terminationStatus != 0 {
            throw StudioError(log.isEmpty ? "The separation engine stopped unexpectedly." : String(log.suffix(900)))
        }
    }
}

import SwiftUI
import AVFoundation

struct Project: Identifiable, Hashable {
    let id: URL
    let name: String
    let stems: [URL]
    let created: Date

    init(_ folder: URL) throws {
        id = folder
        name = try String(contentsOf: folder.appendingPathComponent("title.txt"), encoding: .utf8)
        created = try folder.resourceValues(forKeys: [.creationDateKey]).creationDate ?? .distantPast
        stems = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            .filter { $0.deletingPathExtension().lastPathComponent.hasSuffix(")") }
        guard !stems.isEmpty else { throw StudioError("No stems in this project.") }
    }

    static var library: URL { URL.applicationSupportDirectory.appendingPathComponent("Projects") }

    static func create(files: [URL], stems: Bool, mode: SeparationMode = .two, progress: (Double) -> Void) throws -> Project {
        let fm = FileManager.default
        let folder = library.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        do {
            let name: String
            if stems {
                guard (2...12).contains(files.count) else { throw StudioError("Select 2–12 stems from one song.") }
                let groups = Mix.songs(files)
                name = groups.count == 1 ? groups[0].title : "Imported stems"
                var names = Set<String>()
                for url in files {
                    let part = Channel(url: url).parts.stem
                    guard names.insert(part.lowercased()).inserted else { throw StudioError("Choose distinct stems from a single song.") }
                    let target = folder.appendingPathComponent("1_Song_(\(part)).wav")
                    try access(url) { try Separator.convert(url, to: target) }
                    progress(Double(names.count) / Double(files.count))
                }
            } else {
                let input = folder.appendingPathComponent("input.wav")
                if let file = files.first {
                    name = file.deletingPathExtension().lastPathComponent
                    try access(file) { try Separator.convert(file, to: input) }
                } else {
                    name = "Night Drive"
                    try demo(input)
                }
                guard let model = Bundle.main.url(forResource: mode.rawValue, withExtension: "mlmodelc") else {
                    throw StudioError("The selected model is missing from the app build.")
                }
                _ = try Separator.split(input, folder: folder, modelURL: model, mode: mode, progress: progress)
                try fm.removeItem(at: input)
            }
            try Task.checkCancellation()
            try name.write(to: folder.appendingPathComponent("title.txt"), atomically: true, encoding: .utf8)
            return try Project(folder)
        } catch {
            try? fm.removeItem(at: folder)
            throw error
        }
    }

    private static func access(_ url: URL, _ read: () throws -> Void) throws {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        try read()
    }

    // A short original synth loop lets users try the actual separator without an import.
    private static func demo(_ url: URL) throws {
        let output = try Separator.writer(url)
        let buffer = AVAudioPCMBuffer(pcmFormat: Separator.format, frameCapacity: 44100 * 12)!
        buffer.frameLength = buffer.frameCapacity
        let melody = [440.0, 523.25, 659.25, 784, 587.33, 523.25, 392, 329.63]
        for i in 0..<Int(buffer.frameLength) {
            let t = Double(i) / Separator.rate
            let beat = t.truncatingRemainder(dividingBy: 0.5)
            let phase = Double.pi * 2 * beat
            let lead = sin(phase * melody[Int(t * 2) % 8]) * exp(-beat * 6)
            let kick = sin(phase * 52 + 6 * (1 - exp(-beat * 32))) * exp(-beat * 15)
            let bass = sin(phase * (Int(t) % 4 < 2 ? 110 : 98)) * exp(-beat * 3)
            let fade = min(1, beat * 100, (0.5 - beat) * 80)
            for c in 0..<2 {
                buffer.floatChannelData![c][i] = Float(fade * (0.23 * kick + 0.14 * bass + (c == 0 ? 0.12 : 0.09) * lead))
            }
        }
        try output.write(from: buffer)
    }
}

@MainActor final class Library: ObservableObject {
    @Published var projects: [Project] = []
    @Published var selection: Project?
    @Published var progress: Double?
    @Published var error: String?
    private var work: Task<Project, Error>?

    init() {
        let folders = try? FileManager.default.contentsOfDirectory(at: Project.library, includingPropertiesForKeys: nil)
        projects = (folders ?? []).compactMap { try? Project($0) }.sorted { $0.created > $1.created }
    }

    func create(_ files: [URL], stems: Bool = false, mode: SeparationMode = .two) {
        guard work == nil else { return }
        progress = 0
        let job = Task.detached(priority: .userInitiated) {
            try Project.create(files: files, stems: stems, mode: mode) { value in
                Task { @MainActor in if self.work != nil { self.progress = value } }
            }
        }
        work = job
        Task {
            defer { work = nil; progress = nil }
            do {
                let project = try await job.value
                projects.insert(project, at: 0)
                selection = project
            } catch is CancellationError {} catch { self.error = error.localizedDescription }
        }
    }

    func cancel() { work?.cancel() }

    func remove(_ project: Project) {
        do {
            try FileManager.default.removeItem(at: project.id)
            if selection == project { selection = nil }
            projects.removeAll { $0.id == project.id }
        } catch { self.error = error.localizedDescription }
    }
}

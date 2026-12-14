import SwiftUI
import AVFoundation

struct Channel: Identifiable, Sendable {
    let url: URL
    var id: URL { url }
    var muted = false
    var solo = false
    var volume: Float = 1
    var pan: Float = 0

    // UVR writes <input index>_<song>_(<stem>).wav. Split only the final suffix.
    var parts: (song: String, stem: String) {
        let name = url.deletingPathExtension().lastPathComponent
        guard name.hasSuffix(")"), let range = name.range(of: "_(", options: .backwards) else {
            return (name, name)
        }
        return (String(name[..<range.lowerBound]), String(name[range.upperBound...].dropLast()))
    }
}

struct Mix: Identifiable, Sendable {
    let id: String
    var channels: [Channel]
    var master: Float = 1
    var title: String {
        guard let split = id.firstIndex(of: "_"), Int(id[..<split]) != nil else { return id }
        return String(id[id.index(after: split)...])
    }
    var levels: [Float] {
        let soloing = channels.contains(where: \.solo)
        return channels.map { $0.muted || (soloing && !$0.solo) ? 0 : $0.volume * master }
    }

    static func songs(_ files: [URL]) -> [Mix] {
        let groups = Dictionary(grouping: files.map { Channel(url: $0) }) { $0.parts.song }
        let order = ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"]
        return groups.keys.sorted { $0.localizedStandardCompare($1) == .orderedAscending }.map { key in
            Mix(id: key, channels: groups[key, default: []].sorted {
                (order.firstIndex(of: $0.parts.stem) ?? 99) < (order.firstIndex(of: $1.parts.stem) ?? 99)
            })
        }
    }
}

/// One graph per song. Live playback and offline export use identical routing and gains.
private final class AudioGraph {
    let engine = AVAudioEngine()
    let files: [AVAudioFile]
    let players: [AVAudioPlayerNode]
    let rate: Double
    let frames: AVAudioFramePosition
    var duration: Double { Double(frames) / rate }

    init(_ mix: Mix) throws {
        files = try mix.channels.map { try AVAudioFile(forReading: $0.url) }
        guard let first = files.first, first.length > 0,
              files.allSatisfy({ $0.processingFormat.sampleRate == first.processingFormat.sampleRate && $0.length > 0 }) else {
            throw StudioError("The mixer needs nonempty stems with a shared sample rate.")
        }
        rate = first.processingFormat.sampleRate
        frames = files.map(\.length).max()!
        players = files.map { _ in AVAudioPlayerNode() }
        for (player, file) in zip(players, files) {
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: file.processingFormat)
        }
        apply(mix)
    }

    func apply(_ mix: Mix) {
        let levels = mix.levels
        for (i, player) in players.enumerated() {
            player.volume = levels[i]
            player.pan = mix.channels[i].pan
        }
    }

    func start(seconds: Double, offline: Bool = false) throws {
        let frame = AVAudioFramePosition(seconds * rate)
        for (player, file) in zip(players, files) where file.length > frame {
            guard let count = AVAudioFrameCount(exactly: file.length - frame) else {
                throw StudioError("This stem is too long to play.")
            }
            player.scheduleSegment(file, startingFrame: frame, frameCount: count, at: nil)
        }
        engine.prepare()
        try engine.start()
        // Schedule all players on the same hardware clock, including muted channels.
        let start = offline ? nil : AVAudioTime(hostTime: mach_absolute_time() + AVAudioTime.hostTime(forSeconds: 0.075))
        for player in players { player.play(at: start) }
    }

    func stop() {
        engine.stop()
        players.forEach { $0.stop() }
    }

    func render(_ url: URL) throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 4096)
        defer { stop() }
        try start(seconds: 0, offline: true)
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        let file = try AVAudioFile(forWriting: url, settings: settings)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4096)!
        var remaining = frames
        var retries = 0
        while remaining > 0 {
            try Task.checkCancellation()
            let status = try engine.renderOffline(AVAudioFrameCount(min(4096, remaining)), to: buffer)
            if status == .cannotDoInCurrentContext && retries < 10 { retries += 1; continue }
            guard status == .success, buffer.frameLength > 0 else { throw StudioError("Could not render the mix.") }
            retries = 0
            try file.write(from: buffer)
            remaining -= Int64(buffer.frameLength)
        }
    }
}

@MainActor final class Mixer: ObservableObject {
    @Published private(set) var songs: [Mix] = []
    @Published private(set) var index = 0
    @Published private(set) var playing = false
    @Published private(set) var position = 0.0
    @Published private(set) var duration = 0.0
    @Published var error: String?
    @Published var exporting = false
    private var graph: AudioGraph?
    private var clock: Task<Void, Never>?
    private var offset = 0.0
    var mix: Mix {
        get { songs[index] }
        set { songs[index] = newValue; graph?.apply(newValue) }
    }

    func load(_ files: [URL]) {
        stop()
        graph = nil
        duration = 0
        index = 0
        songs = Mix.songs(files)
        if !songs.isEmpty { select(0) }
    }

    func select(_ song: Int) {
        stop()
        graph = nil
        index = song
        duration = 0
        do {
            graph = try AudioGraph(mix)
            duration = graph!.duration
        } catch { self.error = "Unable to preview these stems. Try WAV output. " + error.localizedDescription }
    }

    func toggle() {
        if playing { pause(); return }
        guard let graph else { return }
        if position >= duration { position = 0 }
        offset = position
        do {
            try graph.start(seconds: position)
            playing = true
            clock = Task { [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(50))
                    guard let self, !Task.isCancelled, self.playing else { return }
                    self.tick()
                }
            }
        } catch {
            graph.stop()
            self.error = error.localizedDescription
        }
    }

    private func tick() {
        guard let graph, graph.engine.isRunning else { pause(); return }
        guard let player = graph.players.first, let time = player.lastRenderTime,
              let head = player.playerTime(forNodeTime: time), head.sampleTime >= 0 else { return }
        position = min(duration, offset + Double(head.sampleTime) / head.sampleRate)
        if position >= duration { stop() }
    }

    func pause() {
        clock?.cancel()
        clock = nil
        graph?.stop()
        playing = false
    }
    func stop() { pause(); position = 0 }
    func seek(_ seconds: Double) {
        let resume = playing
        pause()
        position = min(duration, max(0, seconds))
        if resume && position < duration { toggle() }
    }
    func reset() { mix = Mix(id: mix.id, channels: mix.channels.map { Channel(url: $0.url) }) }

    nonisolated static func export(_ mix: Mix, to url: URL) throws {
        // Only publish complete files. A mix can never replace an existing stem.
        let temp = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: temp) }
        try AudioGraph(mix).render(temp)
        try FileManager.default.moveItem(at: temp, to: url)
    }

    func bounce() {
        let snapshot = mix
        let folder = snapshot.channels[0].url.deletingLastPathComponent()
        let url = folder.appendingPathComponent("\(snapshot.id) Mix \(UUID().uuidString.prefix(6)).wav")
        exporting = true
        Task {
            defer { exporting = false }
            do {
                try await Task.detached { try Self.export(snapshot, to: url) }.value
                NSWorkspace.shared.activateFileViewerSelecting([url])
            } catch { self.error = error.localizedDescription }
        }
    }
}

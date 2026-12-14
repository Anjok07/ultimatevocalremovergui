import SwiftUI
import AVFoundation

struct LiveChannel: Identifiable {
    let id: String
    var muted = false
    var solo = false
    var volume: Float = 1
    var pan: Float = 0
}

@MainActor final class LiveStream: ObservableObject {
    static let names = ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"]
    @Published var channels = names.map { LiveChannel(id: $0) } { didSet { apply() } }
    @Published var master: Float = 0.75 { didSet { apply() } }
    @Published private(set) var running = false
    @Published private(set) var status = ""
    @Published private(set) var playing = false
    @Published private(set) var received = 0
    @Published private(set) var queued = 0
    private let engine = AVAudioEngine()
    private let format = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 2)!
    private let players = names.map { _ in AVAudioPlayerNode() }
    private var worker: Process?
    private var task: Task<Void, Never>?
    private var generation = 0

    init() {
        for player in players {
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: format)
        }
        apply()
    }

    var levels: [Float] {
        let solo = channels.contains(where: \.solo)
        return channels.map { $0.muted || (solo && !$0.solo) ? 0 : $0.volume * master }
    }

    private func apply() {
        let gains = levels
        for (i, player) in players.enumerated() {
            player.volume = gains[i]
            player.pan = channels[i].pan
        }
    }

    func stop(_ message: String = "") {
        generation += 1
        task?.cancel()
        task = nil
        if let worker, worker.isRunning { worker.terminate() }
        worker = nil
        engine.stop()
        players.forEach { $0.stop() }
        queued = 0
        running = false
        playing = false
        status = message
    }

    func start(_ address: String, bundle: URL = Bundle.main.bundleURL) {
        guard !running else { return }
        let text = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard text.utf8.count <= 4096, !text.contains(where: \.isNewline),
              let url = URL(string: text), let host = url.host?.lowercased(), !host.isEmpty,
              url.user == nil, url.password == nil,
              url.scheme == "https" || (url.scheme == "http" && ["localhost", "127.0.0.1", "[::1]"].contains(host)) else {
            status = "Enter a direct HTTPS link to an MP3 stream."
            return
        }
        if host == "music.apple.com" || host == "spotify.com" || host.hasSuffix(".spotify.com") {
            status = "Use the song picker for Apple Music and Spotify links."
            return
        }
        let process = Process()
        process.executableURL = bundle.appendingPathComponent("Contents/Helpers/Ultimate Vocal Remover.app/Contents/MacOS/Ultimate Vocal Remover")
        process.arguments = ["--native-engine", "stream"]
        let input = Pipe(), audio = Pipe()
        process.standardInput = input
        process.standardOutput = audio
        process.standardError = FileHandle.nullDevice
        do {
            try input.fileHandleForWriting.write(contentsOf: Data((text + "\n").utf8))
            try input.fileHandleForWriting.close()
            try process.run()
        } catch { status = error.localizedDescription; return }
        worker = process
        running = true
        received = 0
        status = "Loading Demucs and buffering audio…"
        let reader = audio.fileHandleForReading
        task = Task {
            do {
                // At most two scheduled blocks. Pipe backpressure limits a fast source.
                while true {
                    while queued >= 2 { try await Task.sleep(for: .milliseconds(50)) }
                    try Task.checkCancellation()
                    let data = try await Self.readBlock(reader)
                    try Task.checkCancellation()
                    guard let data else { break }
                    try schedule(data)
                }
                try Task.checkCancellation()
                while process.isRunning { try await Task.sleep(for: .milliseconds(50)) }
                guard process.terminationStatus != 3 else { throw StudioError("Couldn’t load Demucs 6. Check the installed model.") }
                guard process.terminationStatus == 0, received > 0 else {
                    throw StudioError("Stream unavailable or interrupted. Check the direct MP3 link and connection.")
                }
                if queued > 0 && !players[0].isPlaying { playBufferedAudio() }
                while queued > 0 { try await Task.sleep(for: .milliseconds(50)) }
                try Task.checkCancellation()
                stop("Stream ended")
            } catch {
                if !Task.isCancelled { stop(error.localizedDescription) }
            }
        }
    }

    nonisolated private static func readBlock(_ reader: FileHandle) async throws -> Data? {
        // Blocking pipe reads stay off the UI thread. Stop terminates the writer.
        try await Task.detached {
            func read(_ count: Int) throws -> Data {
                var bytes = Data()
                while bytes.count < count, let part = try reader.read(upToCount: count - bytes.count), !part.isEmpty {
                    bytes.append(part)
                }
                return bytes
            }
            let header = try read(4)
            if header.isEmpty { return nil }
            let invalid = StudioError("Incomplete audio from the stream engine. Check the app build.")
            guard header.count == 4 else { throw invalid }
            let frames = header.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))) }
            guard (1...264600).contains(frames) else { throw invalid }
            let size = frames * 6 * 2 * MemoryLayout<Float>.size
            let data = try read(size)
            guard data.count == size else { throw invalid }
            return data
        }.value
    }

    private func schedule(_ data: Data) throws {
        let stride = data.count / (players.count * 2)
        let frames = AVAudioFrameCount(stride / MemoryLayout<Float>.size)
        let token = generation
        if queued == 0 { players.forEach { $0.stop() } }
        if !engine.isRunning { try engine.start() }
        for (i, player) in players.enumerated() {
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else {
                throw StudioError("Couldn’t allocate playback buffers.")
            }
            buffer.frameLength = frames
            data.withUnsafeBytes { bytes in
                for side in 0..<2 {
                    memcpy(buffer.floatChannelData![side], bytes.baseAddress! + (2 * i + side) * stride, stride)
                }
            }
            if i == 0 {
                player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                    Task { @MainActor in
                        guard let self, self.generation == token else { return }
                        self.queued -= 1
                        if self.queued == 0 { self.playing = false; self.status = "Buffering…" }
                    }
                }
            } else { player.scheduleBuffer(buffer) }
        }
        queued += 1
        received += Int(frames)
        // Keep a full block in reserve for variable network and decoder read sizes.
        if queued == 2 && !players[0].isPlaying { playBufferedAudio() }
    }

    private func playBufferedAudio() {
        let time = AVAudioTime(hostTime: mach_absolute_time() + AVAudioTime.hostTime(forSeconds: 0.08))
        players.forEach { $0.play(at: time) }
        playing = true
        status = "Playing · Demucs 6"
    }
}

struct StreamSheet: View {
    @ObservedObject var studio: Studio
    @Environment(\.dismiss) private var dismiss
    @StateObject private var stream = LiveStream()
    @State private var address = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Label("Stream mixer", systemImage: "waveform").font(.title.bold())
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            Text("Use a direct MP3 stream you have permission to process. Playback starts after buffering about 12 seconds of audio. Apple Music and Spotify links belong in the song picker.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                TextField("https://…/stream.mp3", text: $address).textFieldStyle(.roundedBorder)
                    .disabled(stream.running)
                if studio.catalog?.models.contains(where: { $0.file == Studio.band }) != true {
                    Button("Get Demucs 6 · 55 MB") { studio.install(instruments: true) }
                        .disabled(studio.busy || studio.catalog == nil)
                } else if stream.running {
                    Button("Stop", systemImage: "stop.fill") { stream.stop() }
                } else {
                    Button("Start stream", systemImage: "play.fill") {
                        studio.stopAudio()
                        stream.start(address)
                    }.buttonStyle(.borderedProminent).disabled(studio.busy || address.isEmpty)
                }
            }
            HStack {
                if studio.busy || (stream.running && !stream.playing) { ProgressView().controlSize(.small) }
                Text(studio.busy ? studio.status : stream.status.isEmpty ? "Ready · No recording is saved" : stream.status)
                    .foregroundStyle(.secondary)
                Spacer()
            }.frame(minHeight: 20)
            Divider()
            Grid(horizontalSpacing: 12, verticalSpacing: 12) {
                GridRow {
                    Text("Channel").gridColumnAlignment(.leading)
                    Color.clear.frame(width: 1, height: 1)
                    Color.clear.frame(width: 1, height: 1)
                    Text("Level")
                    Text("Pan")
                }.font(.caption).foregroundStyle(.secondary)
                ForEach($stream.channels) { $channel in
                    GridRow {
                        Text(channel.id).fontWeight(.medium)
                        Toggle("Mute", isOn: $channel.muted).toggleStyle(.button).tint(.red)
                            .accessibilityLabel("Mute " + channel.id)
                        Toggle("Solo", isOn: $channel.solo).toggleStyle(.button).tint(.orange)
                            .accessibilityLabel("Solo " + channel.id)
                        Slider(value: $channel.volume, in: 0...1).frame(width: 160)
                            .accessibilityLabel(channel.id + " level")
                        Slider(value: $channel.pan, in: -1...1).frame(width: 110)
                            .accessibilityLabel(channel.id + " pan")
                    }
                }
            }
            Divider()
            HStack {
                Label("Master", systemImage: "speaker.wave.2")
                Slider(value: $stream.master, in: 0...1).accessibilityLabel("Master volume")
                Text("\(Int((stream.master * 100).rounded()))%").monospacedDigit().frame(width: 45)
                Button("Reset channels") { stream.channels = LiveStream.names.map { LiveChannel(id: $0) } }
            }
        }
        .padding(24).frame(width: 610)
        .onDisappear { stream.stop() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in stream.stop() }
    }
}

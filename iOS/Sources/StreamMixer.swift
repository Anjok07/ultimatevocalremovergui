import SwiftUI
import AVFoundation
import YouTubeKit

private extension Video {
    func audioURL() async throws -> URL {
        let streams = try await YouTube(videoID: id, methods: [.local]).streams
        guard let stream = streams.filterAudioOnly().filter({
            $0.fileExtension == .m4a && ($0.bitrate ?? 0) < 180000 && $0.url.scheme == "https"
        }).highestAudioBitrateStream() else { throw StudioError("No compatible public audio stream for this video.") }
        try await stream.waitUntilAvailable()
        return stream.url
    }
}

@MainActor final class StreamMixer: ObservableObject {
    struct Strip: Identifiable {
        let id: String
        var muted = false
        var solo = false
        var volume: Float = 1
        var pan: Float = 0
    }

    @Published var channels: [Strip] { didSet { apply() } }
    @Published var master: Float = 0.75 { didSet { apply() } }
    @Published private(set) var status = "Connecting…"
    @Published private(set) var active = true
    private let engine = AVAudioEngine()
    private let players: [AVAudioPlayerNode]
    private let mode: SeparationMode
    private var queued = 0
    private var received = false

    init(mode: SeparationMode) {
        self.mode = mode
        channels = mode.names.map { Strip(id: $0) }
        players = mode.names.map { _ in AVAudioPlayerNode() }
        for player in players {
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: Separator.format)
        }
        apply()
    }

    private func apply() {
        let solo = channels.contains(where: \.solo)
        for (player, channel) in zip(players, channels) {
            player.volume = channel.muted || (solo && !channel.solo) ? 0 : channel.volume * master
            player.pan = channel.pan
        }
    }

    func stop(_ message: String = "Stopped") {
        active = false
        engine.stop()
        players.forEach { $0.stop() }
        status = message
    }

    func play(_ video: Video) async {
        do {
            let url = try await video.audioURL()
            try Task.checkCancellation()
            guard active else { return }
            status = "Buffering and separating…"
            guard let model = Bundle.main.url(forResource: mode.rawValue, withExtension: "mlmodelc") else {
                throw StudioError("The selected model is missing from this build.")
            }
            try await Self.process(url, model: model, mode: mode) { buffers in
                try await self.enqueue(buffers)
            }
            guard active else { return }
            guard received else { throw StudioError("No audio received.") }
            if queued > 0 && !players[0].isPlaying { startPlayers() }
            while active && queued > 0 { try await Task.sleep(for: .milliseconds(50)) }
            if active { stop("Stream ended") }
        } catch {
            if active {
                stop((error as? StudioError)?.localizedDescription ?? "Couldn’t stream this video. Check your connection or try another public video.")
            }
        }
    }

    // Decode and run Core ML off the UI thread. Await the player before fetching more.
    nonisolated static func process(_ url: URL, model: URL, mode: SeparationMode,
                                    send: ([AVAudioPCMBuffer]) async throws -> Void) async throws {
        let splitter = try StemWindows(mode: mode, modelURL: model)
        try await YouTubeAudio.stream(url) { pcm in
            splitter.append(pcm)
            while let buffers = try splitter.next(ended: false) { try await send(buffers) }
        }
        while let buffers = try splitter.next(ended: true) { try await send(buffers) }
    }

    private func enqueue(_ buffers: [AVAudioPCMBuffer]) async throws {
        while active && queued >= 3 { try await Task.sleep(for: .milliseconds(50)) }
        try Task.checkCancellation()
        guard active else { throw CancellationError() }
        try schedule(buffers)
    }

    private func schedule(_ buffers: [AVAudioPCMBuffer]) throws {
        if queued == 0 { players.forEach { $0.stop() } }
        if !engine.isRunning { try engine.start() }
        for (i, player) in players.enumerated() {
            if i == 0 {
                player.scheduleBuffer(buffers[i], completionCallbackType: .dataPlayedBack) { [weak self] _ in
                    Task { @MainActor in
                        guard let self, self.active else { return }
                        self.queued -= 1
                        if self.queued == 0 { self.status = "Buffering…" }
                    }
                }
            } else { player.scheduleBuffer(buffers[i], completionHandler: nil) }
        }
        queued += 1
        received = true
        if queued == 2 && !players[0].isPlaying { startPlayers() }
    }

    private func startPlayers() {
        let time = AVAudioTime(hostTime: mach_absolute_time() + AVAudioTime.hostTime(forSeconds: 0.08))
        players.forEach { $0.play(at: time) }
        status = "Playing"
    }
}

struct YouTubeSheet: View {
    @Binding var mode: SeparationMode
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var hits: [Video] = []
    @State private var message = ""
    @State private var task: Task<Void, Never>?
    @State private var selected: Video?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Picker("Separation", selection: $mode) {
                        Text("2 stems").tag(SeparationMode.two)
                        Text("6 stems").tag(SeparationMode.six)
                    }.pickerStyle(.segmented)
                    HStack {
                        TextField("Song, artist or YouTube link", text: $query)
                            .autocorrectionDisabled().textInputAutocapitalization(.never)
                            .submitLabel(.search).onSubmit(search)
                        Button("Search", action: search).buttonStyle(.borderless)
                            .disabled(query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                } footer: {
                    Text("Stream public videos you have permission to process. Audio is separated on this device and isn’t added to your library.")
                }
                if task != nil { ProgressView("Searching YouTube…") }
                if !message.isEmpty { Text(message).foregroundStyle(.secondary) }
                ForEach(hits) { hit in
                    Button { selected = hit } label: {
                        HStack(spacing: 12) {
                            Image(systemName: "play.circle.fill").font(.title2)
                            VStack(alignment: .leading, spacing: 5) {
                                Text(hit.title).font(.headline).foregroundStyle(.primary).lineLimit(2)
                                Text(hit.channel).font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            Text(hit.duration).font(.caption.monospacedDigit())
                        }.contentShape(Rectangle())
                    }.buttonStyle(.plain)
                }
            }
            .navigationTitle("YouTube")
            .toolbar { Button("Done") { dismiss() } }
            .navigationDestination(item: $selected) { video in
                LiveMixView(video: video, mode: mode)
            }
        }
        .onDisappear { task?.cancel() }
    }

    private func search() {
        task?.cancel()
        hits = []
        message = ""
        task = Task { [query] in
            do {
                let found = try await Video.search(query)
                try Task.checkCancellation()
                hits = found
                if found.isEmpty { message = "No videos found. Try another title or artist." }
            } catch {
                if Task.isCancelled { return }
                message = error.localizedDescription
            }
            task = nil
        }
    }
}

private struct LiveMixView: View {
    let video: Video
    @StateObject private var stream: StreamMixer
    @State private var expert = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase

    init(video: Video, mode: SeparationMode) {
        self.video = video
        _stream = StateObject(wrappedValue: StreamMixer(mode: mode))
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 16) {
                Text(video.title).font(.headline)
                Text(stream.status).foregroundStyle(.secondary)
                HStack {
                    Button(stream.active ? "Stop" : "Back to results", systemImage: "stop.fill") {
                        stream.stop()
                        dismiss()
                    }.buttonStyle(.bordered)
                    Spacer()
                    Toggle("Expert", isOn: $expert).toggleStyle(.button)
                }
                if expert {
                    HStack {
                        Text("Master")
                        Slider(value: $stream.master, in: 0...1).accessibilityLabel("Master volume")
                    }
                }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 300), spacing: 14)], spacing: 14) {
                    ForEach(stream.channels.indices, id: \.self) { i in
                        let channel = $stream.channels[i]
                        ChannelStrip(stem: channel.wrappedValue.id, index: i, expert: expert, url: nil,
                                     muted: channel.muted, solo: channel.solo, volume: channel.volume, pan: channel.pan)
                    }
                }.disabled(!stream.active)
            }.padding()
        }
        .background(Color.canvas)
        .navigationTitle("Stream mixer").navigationBarTitleDisplayMode(.inline)
        .task(id: stream.active) { if stream.active { await stream.play(video) } }
        .onDisappear { stream.stop() }
        .onChange(of: phase) { _, value in if value == .background { stream.stop() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in stream.stop() }
    }
}

import SwiftUI
import AVFoundation

struct Player: View {
    let project: Project
    @StateObject private var mixer = Mixer()
    @State private var expert = false
    @State private var scrub: Double?
    @State private var resume = false
    @State private var export: URL?
    @State private var peaks: [Double] = []
    @Environment(\.scenePhase) private var phase

    var body: some View {
        ScrollView {
            if !mixer.songs.isEmpty {
                VStack(spacing: 18) {
                    transport
                    HStack {
                        Text("Channels").font(.title2.bold())
                        Spacer()
                        Button("Reset") { mixer.reset() }
                        Toggle("Expert", isOn: $expert).toggleStyle(.button)
                    }
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 310), spacing: 14)], spacing: 14) {
                        ForEach(mixer.mix.channels.indices, id: \.self) { i in
                            let channel = $mixer.mix.channels[i]
                            ChannelStrip(stem: channel.wrappedValue.parts.stem, index: i, expert: expert,
                                         url: channel.wrappedValue.url, muted: channel.muted, solo: channel.solo,
                                         volume: channel.volume, pan: channel.pan)
                        }
                    }
                    if expert {
                        HStack {
                            Label("Master", systemImage: "speaker.wave.2")
                            Slider(value: $mixer.mix.master, in: 0...1).accessibilityLabel("Master volume")
                        }
                    }
                    Button(action: render) {
                        Label(mixer.exporting ? "Exporting…" : "Export mix", systemImage: "square.and.arrow.up")
                            .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 7)
                    }.buttonStyle(.borderedProminent).foregroundStyle(Color.canvas)
                        .disabled(!mixer.mix.levels.contains(where: { $0 > 0 }) || mixer.duration == 0)
                }.disabled(mixer.exporting).padding(20).frame(maxWidth: 950).frame(maxWidth: .infinity)
            }
        }
        .background(Color.canvas).navigationTitle(project.name).navigationBarTitleDisplayMode(.inline)
        .onAppear { mixer.load(project.stems) }
        .onDisappear { mixer.stop() }
        .onChange(of: phase) { _, value in if value == .background { mixer.pause() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in mixer.pause() }
        .alert("Mixer", isPresented: Binding(get: { mixer.error != nil }, set: { if !$0 { mixer.error = nil } })) {
            Button("OK") {}
        } message: { Text(mixer.error ?? "") }
        .sheet(isPresented: Binding(get: { export != nil }, set: { if !$0 { export = nil } })) {
            if let export {
                VStack(spacing: 22) {
                    Image(systemName: "checkmark.circle.fill").font(.largeTitle).foregroundStyle(.mint)
                    Text("Mix ready").font(.title.bold())
                    ShareLink(item: export) { Label("Share WAV", systemImage: "square.and.arrow.up") }.buttonStyle(.borderedProminent)
                    Button("Done") { self.export = nil }
                }.presentationDetents([.medium])
            }
        }
        .task(id: project.id) {
            let stems = project.stems
            peaks = await Task.detached { Self.waveform(stems) }.value
        }
    }

    private func render() {
        let mix = mixer.mix
        let url = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString).appendingPathComponent(project.name + " Mix.wav")
        mixer.pause()
        mixer.exporting = true
        Task {
            defer { mixer.exporting = false }
            do {
                try await Task.detached {
                    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try Mixer.export(mix, to: url)
                }.value
                export = url
            } catch { mixer.error = error.localizedDescription }
        }
    }

    nonisolated static func waveform(_ stems: [URL]) -> [Double] {
        var levels = [Double](repeating: 0, count: 78)
        for stem in stems {
            guard let file = try? AVAudioFile(forReading: stem),
                  let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 2048) else { continue }
            for i in levels.indices {
                file.framePosition = Int64(i) * file.length / Int64(levels.count)
                try? file.read(into: buffer, frameCount: 2048)
                guard let data = buffer.floatChannelData, buffer.frameLength > 0 else { continue }
                let samples = UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength))
                levels[i] += Double(samples.reduce(Float.zero) { max($0, abs($1)) })
            }
        }
        let maxLevel = max(levels.max() ?? 0, 0.001)
        return levels.map { sqrt($0 / maxLevel) }
    }

    private func clock(_ time: Double) -> String { String(format: "%d:%02d", Int(time) / 60, Int(time) % 60) }

    private var transport: some View {
        VStack(spacing: 8) {
            Canvas { context, size in
                for (i, peak) in peaks.enumerated() {
                    let step = size.width / Double(peaks.count)
                    let h = max(3, size.height * peak)
                    let rect = CGRect(x: Double(i) * step, y: (size.height - h) / 2, width: step * 0.63, height: h)
                    let played = Double(i) / Double(peaks.count) * mixer.duration < (scrub ?? mixer.position)
                    context.fill(Path(roundedRect: rect, cornerRadius: 3), with: .color(played ? .mint : .indigo))
                }
            }.frame(height: 78).accessibilityHidden(true)
            Slider(value: Binding(get: { scrub ?? mixer.position }, set: { scrub = $0 }), in: 0...max(0.001, mixer.duration)) { Text("Position") } onEditingChanged: { dragging in
                if dragging { resume = mixer.playing; mixer.pause() }
                else { mixer.seek(scrub ?? mixer.position); scrub = nil; if resume { mixer.toggle() } }
            }.labelsHidden()
            HStack { Text(clock(scrub ?? mixer.position)); Spacer(); Text(clock(mixer.duration)) }
                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            HStack(spacing: 30) {
                Button { mixer.seek(max(0, mixer.position - 10)) } label: { Image(systemName: "gobackward.10").font(.title2).frame(width: 44, height: 44) }
                Button(action: mixer.toggle) {
                    Image(systemName: mixer.playing ? "pause.circle.fill" : "play.circle.fill").font(.system(size: 58))
                }.accessibilityLabel(mixer.playing ? "Pause" : "Play")
                Button { mixer.seek(min(mixer.duration, mixer.position + 10)) } label: { Image(systemName: "goforward.10").font(.title2).frame(width: 44, height: 44) }
            }
        }.padding(18).background(Color.panel, in: RoundedRectangle(cornerRadius: 24))
    }
}

struct ChannelStrip: View {
    let stem: String
    let index: Int
    let expert: Bool
    let url: URL?
    @Binding var muted: Bool
    @Binding var solo: Bool
    @Binding var volume: Float
    @Binding var pan: Float

    var body: some View {
        let colors: [Color] = [.pink, .mint, .orange, .cyan, .purple, .yellow]
        let tint = colors[index % colors.count]
        return VStack(spacing: 10) {
            HStack {
                Image(systemName: stem == "Vocals" ? "mic.fill" : "waveform").foregroundStyle(tint)
                Text(stem).font(.headline).lineLimit(1).minimumScaleFactor(0.75)
                Spacer()
                Toggle("Mute", isOn: $muted).toggleStyle(.button).tint(.red).accessibilityLabel("Mute " + stem)
                Toggle("Solo", isOn: $solo).toggleStyle(.button).tint(.orange).accessibilityLabel("Solo " + stem)
            }
            HStack {
                Slider(value: $volume, in: 0...1).tint(tint).accessibilityLabel(stem + " volume")
                Text(volume, format: .percent.precision(.fractionLength(0))).font(.caption.monospacedDigit()).frame(width: 42)
            }
            if expert {
                HStack {
                    Button("Pan") { pan = 0 }.accessibilityLabel("Center " + stem)
                    Slider(value: $pan, in: -1...1).accessibilityLabel(stem + " pan")
                    if let url { ShareLink(item: url) { Image(systemName: "square.and.arrow.up") }.accessibilityLabel("Share " + stem) }
                }
            }
        }.padding(16).background(Color.panel, in: RoundedRectangle(cornerRadius: 18))
    }
}

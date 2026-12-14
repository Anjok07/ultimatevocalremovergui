import SwiftUI

struct MixView: View {
    @ObservedObject var mixer: Mixer
    let back: () -> Void
    @State private var seeking: Double?
    @State private var resume = false

    private func time(_ seconds: Double) -> String {
        String(format: "%d:%02d", Int(seconds) / 60, Int(seconds) % 60)
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Button("Setup", systemImage: "chevron.left", action: back)
                Text("Mixer").font(.title2.bold())
                Spacer()
                if mixer.songs.count > 1 {
                    Picker("Song", selection: Binding(get: { mixer.index }, set: mixer.select)) {
                        ForEach(mixer.songs.indices, id: \.self) { i in
                            Text("\(i + 1). " + mixer.songs[i].title).tag(i)
                        }
                    }.labelsHidden().frame(maxWidth: 340)
                } else {
                    Text(mixer.mix.title).font(.headline).lineLimit(1).truncationMode(.middle)
                }
                Button("Reset", action: mixer.reset).help("Restore all channels and master level")
            }.padding(.horizontal, 20).padding(.top, 16)
            HStack(spacing: 12) {
                Button(action: mixer.stop) { Image(systemName: "backward.end.fill") }.help("Return to start")
                Button(action: mixer.toggle) {
                    Image(systemName: mixer.playing ? "pause.circle.fill" : "play.circle.fill")
                        .font(.system(size: 36)).foregroundStyle(Color.accentColor)
                }.buttonStyle(.plain).keyboardShortcut(.space, modifiers: []).help("Play or pause (Space)")
                Text(time(seeking ?? mixer.position))
                Slider(value: Binding(get: { seeking ?? mixer.position }, set: { seeking = $0 }),
                       in: 0...max(0.001, mixer.duration)) { Text("Song position") } onEditingChanged: { editing in
                    if editing {
                        resume = mixer.playing
                        mixer.pause()
                    } else {
                        mixer.seek(seeking ?? mixer.position)
                        seeking = nil
                        if resume { mixer.toggle() }
                    }
                }.labelsHidden()
                Text(time(mixer.duration))
            }.monospacedDigit().padding(.horizontal, 20).padding(.vertical, 12).disabled(mixer.duration == 0)
            Divider()
            ScrollView {
                VStack(spacing: 8) {
                    ForEach(mixer.mix.channels.indices, id: \.self) { i in
                        Strip(channel: $mixer.mix.channels[i], audible: mixer.mix.levels[i] > 0,
                              playhead: (seeking ?? mixer.position) / max(mixer.duration, 0.001))
                    }
                }.padding(16).id(mixer.mix.id)
            }
            Divider()
            HStack(spacing: 12) {
                Label("Master", systemImage: "speaker.wave.2.fill")
                Slider(value: $mixer.mix.master, in: 0...1).frame(maxWidth: 170).accessibilityLabel("Master volume")
                Text("\(Int((mixer.mix.master * 100).rounded()))%").monospacedDigit().frame(width: 42)
                Spacer()
                Button("Stems", systemImage: "folder") {
                    NSWorkspace.shared.activateFileViewerSelecting(mixer.mix.channels.map(\.url))
                }
                if mixer.exporting { ProgressView().controlSize(.small) }
                Button("Export mix", systemImage: "square.and.arrow.up", action: mixer.bounce)
                    .buttonStyle(.borderedProminent).controlSize(.large)
                    .disabled(!mixer.mix.levels.contains(where: { $0 > 0 }) || mixer.duration == 0)
                    .help("Save a new stereo WAV next to the stems and reveal it in Finder")
            }.padding(16)
        }
        .disabled(mixer.exporting)
        .onDisappear { mixer.pause() }
    }
}

private struct Strip: View {
    @Binding var channel: Channel
    let audible: Bool
    let playhead: Double

    private func switchButton(_ title: String, _ enabled: Binding<Bool>, _ color: Color) -> some View {
        Button { enabled.wrappedValue.toggle() } label: {
            Text(title).font(.caption.bold()).frame(width: 46, height: 23)
                .foregroundStyle(enabled.wrappedValue ? Color.white : Color.primary)
                .background(enabled.wrappedValue ? color : Color.secondary.opacity(0.13), in: RoundedRectangle(cornerRadius: 6))
                .contentShape(Rectangle())
        }.buttonStyle(.plain)
            .accessibilityLabel(title + " " + channel.parts.stem)
            .accessibilityValue(enabled.wrappedValue ? "On" : "Off")
    }

    var body: some View {
        let name = channel.parts.stem
        let style: (String, Color) = switch name {
        case "Vocals": ("mic.fill", .pink)
        case "Bass": ("waveform", .indigo)
        case "Drums": ("metronome.fill", .orange)
        case "Guitar": ("guitars.fill", .teal)
        case "Piano": ("pianokeys", .blue)
        default: ("music.note.list", .purple)
        }
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 7) {
                Label(name, systemImage: style.0).font(.headline).lineLimit(1).foregroundStyle(style.1).help(name)
                HStack(spacing: 6) {
                    switchButton("Mute", $channel.muted, .red)
                    switchButton("Solo", $channel.solo, .orange)
                }
            }.frame(width: 112, alignment: .leading)
            GeometryReader { geo in
                Waveform(url: channel.url, tint: style.1)
                    .opacity(audible ? 1 : 0.20)
                    .overlay(alignment: .leading) {
                        Rectangle().frame(width: 1.5).offset(x: playhead * geo.size.width)
                    }
            }.frame(height: 44)
            VStack(spacing: 5) {
                HStack {
                    Text("Level")
                    Slider(value: $channel.volume, in: 0...1).accessibilityLabel(name + " level")
                    Text("\(Int((channel.volume * 100).rounded()))%").frame(width: 40, alignment: .trailing)
                }
                HStack {
                    Text("Pan").frame(width: 27, alignment: .leading)
                    Slider(value: $channel.pan, in: -1...1).accessibilityLabel(name + " pan")
                    Button(abs(channel.pan) < 0.01 ? "C" : String(format: "%d%@", Int(abs(channel.pan * 100).rounded()), channel.pan < 0 ? "L" : "R")) {
                        channel.pan = 0
                    }.buttonStyle(.plain).frame(width: 40, alignment: .trailing).help("Center pan")
                }
            }.font(.caption).monospacedDigit().frame(width: 190)
        }.padding(.horizontal, 14).padding(.vertical, 10)
            .background(style.1.opacity(0.045), in: RoundedRectangle(cornerRadius: 12))
            .overlay { RoundedRectangle(cornerRadius: 12).stroke(style.1.opacity(0.17)) }
    }
}

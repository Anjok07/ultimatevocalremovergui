import Foundation
import AVFoundation

/// Run with a separate UVR_USER_DATA_DIR. Downloads the 55 MB six-stem model if missing.
@main struct MixerSmoke {
    @MainActor static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 4 else { throw StudioError("Supply the app, a short stereo WAV and an output folder") }
        let studio = Studio(bundle: URL(fileURLWithPath: args[1]))
        func wait() async throws {
            while studio.busy { try await Task.sleep(for: .milliseconds(100)) }
            if let error = studio.failure { throw StudioError(error) }
        }
        studio.refresh()
        try await wait()
        studio.install(instruments: true)
        try await wait()
        precondition(studio.model?.file == Studio.band)
        studio.output = URL(fileURLWithPath: args[3])
        studio.add([URL(fileURLWithPath: args[2])])
        studio.separate(expert: false)
        try await wait()
        let mixer = Mixer()
        mixer.load(studio.outputs)
        precondition(mixer.songs.count == 1)
        precondition(mixer.mix.channels.map { $0.parts.stem } == ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"])
        let folder = studio.outputs[0].deletingLastPathComponent()
        let grouped = Mix.songs(studio.outputs + [folder.appendingPathComponent("2_song_(Vocals).wav")])
        precondition(grouped.map { $0.channels.count } == [6, 1])

        // Use a silent master during the real-time transport check.
        mixer.mix.master = 0
        mixer.toggle()
        try await Task.sleep(for: .milliseconds(450))
        precondition(mixer.playing && mixer.position > 0)
        mixer.seek(1)
        mixer.mix.channels[0].muted = true
        try await Task.sleep(for: .milliseconds(350))
        mixer.pause()
        precondition(!mixer.playing && mixer.position > 1)
        mixer.stop()
        precondition(mixer.position == 0)
        mixer.reset()

        mixer.mix.channels[0].solo = true
        mixer.mix.channels[1].solo = true
        mixer.mix.channels[1].muted = true
        mixer.mix.channels[0].volume = 0.5
        mixer.mix.master = 0.5
        precondition(mixer.mix.levels == [0.25, 0, 0, 0, 0, 0])
        let target = folder.appendingPathComponent("Test Mix.wav")
        try Mixer.export(mixer.mix, to: target)
        let rendered = try AVAudioFile(forReading: target)
        let vocal = try AVAudioFile(forReading: mixer.mix.channels[0].url)
        precondition(rendered.length == vocal.length && rendered.fileFormat.channelCount == 2)
        let a = AVAudioPCMBuffer(pcmFormat: vocal.processingFormat, frameCapacity: 4096)!
        let b = AVAudioPCMBuffer(pcmFormat: rendered.processingFormat, frameCapacity: 4096)!
        while vocal.framePosition < vocal.length {
            try vocal.read(into: a)
            try rendered.read(into: b)
            precondition(a.frameLength == b.frameLength && a.frameLength > 0)
            for channel in 0..<2 {
                for frame in 0..<Int(a.frameLength) {
                    let expected = a.floatChannelData![channel][frame] * 0.25
                    precondition(abs(b.floatChannelData![channel][frame] - expected) < 0.00001)
                }
            }
        }
        mixer.mix.channels[0].pan = -1
        let panned = folder.appendingPathComponent("Left Mix.wav")
        try Mixer.export(mixer.mix, to: panned)
        let left = try AVAudioFile(forReading: panned)
        var peaks = [Float.zero, Float.zero]
        while left.framePosition < left.length {
            try left.read(into: b)
            for channel in 0..<2 {
                let samples = UnsafeBufferPointer(start: b.floatChannelData![channel], count: Int(b.frameLength))
                peaks[channel] = samples.reduce(peaks[channel]) { max($0, abs($1)) }
            }
        }
        guard peaks[0] > peaks[1] else { throw StudioError("Expected more signal on the left: " + String(describing: peaks)) }
        print("Verified six channels, batch grouping, transport, mute, solo, channel and master gain, pan, stereo WAV export.")
    }
}

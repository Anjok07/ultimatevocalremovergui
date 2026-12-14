import Foundation
import AVFoundation

/// Exercise the same import and offline mixer used by the app with six desktop WAVs.
@main struct ImportSmoke {
    static func main() throws {
        let files = CommandLine.arguments.dropFirst().map { URL(fileURLWithPath: $0) }
        guard files.count == 6 else { throw StudioError("Supply the six Demucs WAV files.") }
        let project = try Project.create(files: files, stems: true) { _ in }
        defer { try? FileManager.default.removeItem(at: project.id) }
        let songs = Mix.songs(project.stems)
        precondition(songs.count == 1)
        var mix = songs[0]
        precondition(mix.channels.map { $0.parts.stem } == ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"])
        mix.channels[1].solo = true
        let target = project.id.appendingPathComponent("solo.wav")
        try Mixer.export(mix, to: target)
        let actual = try AVAudioFile(forReading: target)
        let expected = try AVAudioFile(forReading: mix.channels[1].url)
        precondition(actual.length == expected.length && actual.length > 0)
        let a = AVAudioPCMBuffer(pcmFormat: actual.processingFormat, frameCapacity: 4096)!
        let b = AVAudioPCMBuffer(pcmFormat: expected.processingFormat, frameCapacity: 4096)!
        while actual.framePosition < actual.length {
            try actual.read(into: a)
            try expected.read(into: b)
            for c in 0..<2 {
                for i in 0..<Int(a.frameLength) {
                    precondition(abs(a.floatChannelData![c][i] - b.floatChannelData![c][i]) < 0.00001)
                }
            }
        }
        print("Verified six imported stems and a solo drum export.")
    }
}

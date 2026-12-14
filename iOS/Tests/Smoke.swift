import Foundation
import AVFoundation

@main struct Smoke {
    static func main() throws {
        let args = CommandLine.arguments
        let folder = URL(fileURLWithPath: args[3])
        let source = folder.appendingPathComponent("source.wav")
        try Separator.convert(URL(fileURLWithPath: args[1]), to: source)
        let mode: SeparationMode = args.dropFirst(4).first == "six" ? .six : .two
        var last = 0.0
        let paths = try Separator.split(source, folder: folder, modelURL: URL(fileURLWithPath: args[2]), mode: mode) {
            precondition($0 > last && $0 <= 1)
            last = $0
            print($0)
        }
        precondition(last == 1 && paths.count == mode.names.count)
        let files = try ([source] + paths).map { try AVAudioFile(forReading: $0) }
        precondition(files.allSatisfy { $0.length == files[0].length && $0.length > 0 })
        let buffers = files.map { AVAudioPCMBuffer(pcmFormat: $0.processingFormat, frameCapacity: 4096)! }
        var error: Float = 0
        while files[0].framePosition < files[0].length {
            for (file, buffer) in zip(files, buffers) { try file.read(into: buffer) }
            for c in 0..<2 {
                let b = buffers.map { $0.floatChannelData![c] }
                for i in 0..<Int(buffers[0].frameLength) {
                    let mix = b.dropFirst().reduce(Float.zero) { $0 + $1[i] }
                    precondition(mix.isFinite)
                    error = max(error, abs(b[0][i] - mix))
                }
            }
        }
        print("Frames", files[0].length, "maximum reconstruction error", error)
        precondition(error < 0.00001)
    }
}

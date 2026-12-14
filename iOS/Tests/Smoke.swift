import Foundation
import AVFoundation

@main struct Smoke {
    static func main() throws {
        let args = CommandLine.arguments
        let folder = URL(fileURLWithPath: args[3])
        let source = folder.appendingPathComponent("source.wav")
        try Separator.convert(URL(fileURLWithPath: args[1]), to: source)
        let paths = try Separator.split(source, folder: folder, modelURL: URL(fileURLWithPath: args[2])) { print($0) }
        let files = try ([source] + paths).map { try AVAudioFile(forReading: $0) }
        precondition(files.allSatisfy { $0.length == files[0].length && $0.length > 0 })
        let buffers = files.map { AVAudioPCMBuffer(pcmFormat: $0.processingFormat, frameCapacity: 4096)! }
        var error: Float = 0
        while files[0].framePosition < files[0].length {
            for (file, buffer) in zip(files, buffers) { try file.read(into: buffer) }
            for c in 0..<2 {
                let b = buffers.map { $0.floatChannelData![c] }
                for i in 0..<Int(buffers[0].frameLength) {
                    error = max(error, abs(b[0][i] - (b[1][i] + b[2][i])))
                }
            }
        }
        print("Frames", files[0].length, "maximum reconstruction error", error)
        precondition(error < 0.00001)
    }
}

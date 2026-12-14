import Foundation
import AVFoundation

/// Exercise the same @MainActor state, options, JSON stream and embedded worker used by the window.
@main
struct Smoke {
    @MainActor static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 4 else { throw StudioError("Supply the app, a test WAV and an output folder") }
        let studio = Studio(bundle: URL(fileURLWithPath: args[1]))
        let audio = URL(fileURLWithPath: args[2])
        studio.output = URL(fileURLWithPath: args[3])
        func wait() async throws {
            while studio.busy { try await Task.sleep(for: .milliseconds(100)) }
            if let error = studio.failure { throw StudioError(error) }
        }
        studio.refresh()
        studio.add([audio, audio])
        try await wait()
        guard studio.inputs.count == 1, studio.model?.file == Studio.starter else {
            throw StudioError("Install Inst HQ 5 before running the smoke test")
        }
        studio.values["model_sample_mode_duration"] = "0"
        precondition(studio.invalid != nil)
        studio.values["model_sample_mode_duration"] = "1"
        studio.values["model_sample_mode"] = "True"
        precondition(studio.invalid == nil)
        for expert in [false, true] {
            studio.stems = expert ? "Vocals" : "Both"
            studio.separate(expert: expert)
            try await wait()
            print(studio.status, studio.outputs)
            guard studio.outputs.count == (expert ? 1 : 2) else { throw StudioError(studio.log) }
            for output in studio.outputs {
                let file = try AVAudioFile(forReading: output)
                let seconds = Double(file.length) / file.fileFormat.sampleRate
                print(output.lastPathComponent, seconds)
                if expert { precondition(output.lastPathComponent.contains("Vocals") && seconds <= 1.01) }
                else { precondition(seconds > 1.01) }
            }
        }
    }
}

import Accelerate
import AVFoundation
import CoreML

struct StudioError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

enum SeparationMode: String {
    case two = "InstHQ5"
    case six = "Demucs6"

    // The order here matches the trained model. Mix.songs orders channels for display.
    var names: [String] {
        self == .six ? ["Drums", "Bass", "Other", "Vocals", "Guitar", "Piano"] : ["Vocals", "Instrumental"]
    }
}

enum Separator {
    static let rate = 44100.0
    static var format: AVAudioFormat { AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)! }
    static func writer(_ url: URL) throws -> AVAudioFile {
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        return try AVAudioFile(forWriting: url, settings: settings)
    }

    // Decode and resample incrementally. A seekable PCM copy keeps RAM usage independent of song length.
    static func convert(_ url: URL, to target: URL) throws {
        let input = try AVAudioFile(forReading: url)
        guard let converter = AVAudioConverter(from: input.processingFormat, to: format),
              let src = AVAudioPCMBuffer(pcmFormat: input.processingFormat, frameCapacity: 16384),
              let dst = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16384) else {
            throw StudioError("Unsupported audio format.")
        }
        let output = try writer(target)
        var readError: Error?
        var finished = false
        while true {
            try Task.checkCancellation()
            var error: NSError?
            let status = converter.convert(to: dst, error: &error) { count, state in
                if finished { state.pointee = .endOfStream; return nil }
                let requested = min(count, src.frameCapacity)
                do { try input.read(into: src, frameCount: requested); finished = src.frameLength < requested }
                catch let failure as NSError where failure.domain == NSOSStatusErrorDomain && failure.code == -39 {
                    finished = true; state.pointee = .endOfStream; return nil
                }
                catch { readError = error; state.pointee = .endOfStream; return nil }
                state.pointee = src.frameLength == 0 ? .endOfStream : .haveData
                return src.frameLength == 0 ? nil : src
            }
            if let readError { throw readError }
            if let error { throw error }
            if status == .error { throw StudioError("Audio conversion failed.") }
            if dst.frameLength > 0 { try output.write(from: dst) }
            if status == .endOfStream || dst.frameLength == 0 { break }
        }
        guard output.length > 0 else { throw StudioError("This song contains no audio.") }
    }

    static func split(_ input: URL, folder: URL, modelURL: URL, mode: SeparationMode = .two, progress: (Double) -> Void) throws -> [URL] {
        let file = try AVAudioFile(forReading: input)
        let splitter = try StemWindows(mode: mode, modelURL: modelURL)
        let paths = mode.names.map { folder.appendingPathComponent("1_Song_(\($0)).wav") }
        let writers = try paths.map(writer)
        let input = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 65536)!
        var written = 0
        while file.framePosition < file.length {
            try Task.checkCancellation()
            try file.read(into: input)
            guard input.frameLength > 0 else { throw StudioError("Incomplete audio file.") }
            splitter.append((0..<2).map {
                Array(UnsafeBufferPointer(start: input.floatChannelData![$0], count: Int(input.frameLength)))
            })
            while let buffers = try splitter.next(ended: file.framePosition == file.length) {
                for (writer, buffer) in zip(writers, buffers) { try writer.write(from: buffer) }
                written += Int(buffers[0].frameLength)
                progress(Double(written) / Double(file.length))
            }
        }
        return paths
    }
}

/// Keep context and crossfade tails across arbitrary file reads or network fragments.
final class StemWindows {
    private let model: MLModel
    private let fft: Transform
    private let context = 8192
    private let overlap: Int
    private var tails: [[Float]]
    private var pcm: [[Float]]

    init(mode: SeparationMode, modelURL: URL) throws {
        let configuration = MLModelConfiguration()
        if mode == .six { configuration.computeUnits = .cpuAndGPU }
        model = try MLModel(contentsOf: modelURL, configuration: configuration)
        fft = try Transform(mode)
        overlap = mode == .six ? 32768 : 8192
        tails = Array(repeating: [], count: mode.names.count * 2)
        pcm = Array(repeating: Array(repeating: 0, count: context), count: 2)
    }

    func append(_ samples: [[Float]]) {
        for c in 0..<2 { pcm[c].append(contentsOf: samples[c]) }
    }

    func next(ended: Bool) throws -> [AVAudioPCMBuffer]? {
        try Task.checkCancellation()
        let remaining = pcm[0].count - context
        guard remaining > 0, ended || pcm[0].count >= fft.size else { return nil }
        let useful = fft.size - 2 * context
        let final = ended && remaining <= useful
        let emit = final ? remaining : useful - overlap
        let audio = pcm.map { Array($0.prefix(fft.size)) + Array(repeating: Float.zero, count: max(0, fft.size - $0.count)) }
        let estimate = try autoreleasepool { try fft.infer(audio, using: model) }
        var buffers: [AVAudioPCMBuffer] = []
        for stem in 0..<(tails.count / 2) {
            let output = AVAudioPCMBuffer(pcmFormat: Separator.format, frameCapacity: AVAudioFrameCount(emit))!
            output.frameLength = output.frameCapacity
            for c in 0..<2 {
                let channel = 2 * stem + c
                let samples = estimate[channel]
                for i in 0..<emit {
                    var value = samples[i + context]
                    if i < tails[channel].count {
                        let amount = Float(i) / Float(overlap)
                        value = tails[channel][i] * (1 - amount) + value * amount
                    }
                    guard value.isFinite else { throw StudioError("Invalid model output.") }
                    output.floatChannelData![c][i] = value
                }
                if !final { tails[channel] = Array(samples[context+emit..<context+useful]) }
            }
            buffers.append(output)
        }
        for c in 0..<2 { pcm[c].removeFirst(emit) }
        return buffers
    }
}

// Both models use periodic Hann windows and [L.real, L.imag, R.real, R.imag].
private final class Transform {
    let hop = 1024
    let n: Int, bins: Int, frames: Int, size: Int
    let demucs: Bool
    let forward: vDSP_DFT_Setup
    let inverse: vDSP_DFT_Setup
    let window: [Float]

    init(_ mode: SeparationMode) throws {
        demucs = mode == .six
        let width = demucs ? 4096 : 5120
        n = width
        bins = width / 2
        frames = demucs ? 160 : 256
        size = hop * (demucs ? frames : frames - 1)
        guard let f = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(width), .FORWARD),
              let r = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(width), .INVERSE) else {
            throw StudioError("Cannot initialize the audio transform.")
        }
        forward = f
        inverse = r
        window = (0..<width).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(width))) }
    }
    deinit { vDSP_DFT_DestroySetup(forward); vDSP_DFT_DestroySetup(inverse) }

    func infer(_ audio: [[Float]], using model: MLModel) throws -> [[Float]] {
        let input = try MLMultiArray(shape: [1, 4, NSNumber(value: bins), NSNumber(value: frames)], dataType: .float32)
        let x = input.dataPointer.assumingMemoryBound(to: Float.self)
        let zeros = [Float](repeating: 0, count: n)
        var real = zeros, imag = zeros, time = zeros, unused = zeros
        // Demucs trims two padded frames at each end and normalizes both transforms by sqrt(4096).
        let padding = demucs ? 1536 : bins
        let scale: Float = demucs ? 1 / 64 : 1
        var norm = [Float](repeating: 0, count: size)
        for c in 0..<2 {
            for t in 0..<frames {
                let base = t * hop - padding
                for j in 0..<n {
                    let i = base + j
                    let reflected = i < 0 ? -i : (i >= size ? 2 * size - 2 - i : i)
                    time[j] = audio[c][reflected] * window[j]
                    if c == 0 && i >= 0 && i < size { norm[i] += window[j] * window[j] }
                }
                vDSP_DFT_Execute(forward, time, zeros, &real, &imag)
                for k in 0..<bins {
                    let i = (2 * c * bins + k) * frames + t
                    x[i] = !demucs && k < 3 ? 0 : real[k] * scale
                    x[i + bins * frames] = !demucs && k < 3 ? 0 : imag[k] * scale
                }
            }
        }
        var values = ["spectrum": input]
        if demucs {
            let pcm = try MLMultiArray(shape: [1, 2, NSNumber(value: size)], dataType: .float32)
            let data = pcm.dataPointer.assumingMemoryBound(to: Float.self)
            for c in 0..<2 { data.advanced(by: c * size).update(from: audio[c], count: size) }
            values["audio"] = pcm
        }
        try Task.checkCancellation()
        let prediction = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: values))
        let expected = demucs ? [1, 6, 4, bins, frames] : [1, 4, bins, frames]
        guard let output = prediction.featureValue(for: demucs ? "estimates" : "instrumental")?.multiArrayValue,
              output.dataType == .float32, output.shape.map(\.intValue) == expected else {
            throw StudioError("Unexpected spectrum output.")
        }
        let channels = demucs ? 12 : 2
        var result = [[Float]](repeating: [Float](repeating: 0, count: size), count: channels)
        try output.withUnsafeBufferPointer(ofType: Float.self) { y in
            let stride = Array(output.strides.map(\.intValue).suffix(4))
            for c in 0..<channels {
                try Task.checkCancellation()
                let offset = (c / 2) * stride[0] + 2 * (c % 2) * stride[1]
                for t in 0..<frames {
                    real[bins] = 0
                    imag[bins] = 0
                    for k in 0..<bins {
                        let i = offset + k * stride[2] + t * stride[3]
                        real[k] = y[i]
                        imag[k] = y[i + stride[1]]
                        if k > 0 { real[n-k] = real[k]; imag[n-k] = -imag[k] }
                    }
                    vDSP_DFT_Execute(inverse, real, imag, &time, &unused)
                    let base = t * hop - padding
                    for j in max(0, -base)..<min(n, size - base) {
                        result[c][base+j] += time[j] * window[j]
                    }
                }
                // Demucs includes zero frames in the overlap denominator (four Hann windows).
                for i in 0..<size { result[c][i] *= demucs ? scale / 1.5 : 1.01 / (norm[i] * Float(n)) }
            }
        }
        if !demucs {
            let vocals = (0..<2).map { c in zip(audio[c], result[c]).map(-) }
            return vocals + result
        }
        guard let wave = prediction.featureValue(for: "waveform")?.multiArrayValue,
              wave.dataType == .float32, wave.shape.map(\.intValue) == [1, 6, 2, size] else {
            throw StudioError("Unexpected waveform output.")
        }
        wave.withUnsafeBufferPointer(ofType: Float.self) { samples in
            let stride = wave.strides.map(\.intValue)
            for c in 0..<channels {
                let offset = (c / 2) * stride[1] + (c % 2) * stride[2]
                for i in 0..<size { result[c][i] += samples[offset + i * stride[3]] }
            }
        }
        // Route the unassigned residual to Other so the default mix reconstructs the source.
        for c in 0..<2 {
            result[4 + c] = audio[c]
            for stem in 0..<6 where stem != 2 {
                for i in 0..<size { result[4 + c][i] -= result[2 * stem + c][i] }
            }
        }
        return result
    }
}

import Accelerate
import AVFoundation
import CoreML

struct StudioError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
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

    static func split(_ input: URL, folder: URL, modelURL: URL, progress: (Double) -> Void) throws -> [URL] {
        let file = try AVAudioFile(forReading: input)
        let model = try MLModel(contentsOf: modelURL)
        let fft = try Transform()
        let paths = ["Vocals", "Instrumental"].map { folder.appendingPathComponent("1_Song_(\($0)).wav") }
        let writers = try paths.map(writer)
        let size = Transform.hop * 255
        let context = 8192, overlap = 8192
        let useful = size - 2 * context
        let length = Int(file.length)
        var start = 0
        var tails = [[Float]](repeating: [], count: 2)
        while start < length {
            try Task.checkCancellation()
            let count = min(useful, length - start)
            let final = start + count == length
            let emit = final ? count : count - overlap
            let offset = max(0, context - start)
            file.framePosition = Int64(max(0, start - context))
            let block = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(size))!
            try file.read(into: block, frameCount: AVAudioFrameCount(size - offset))
            var audio = [[Float]](repeating: [Float](repeating: 0, count: size), count: 2)
            for c in 0..<2 {
                let samples = UnsafeBufferPointer(start: block.floatChannelData![c], count: Int(block.frameLength))
                audio[c].replaceSubrange(offset..<offset+samples.count, with: samples)
            }
            let estimate = try autoreleasepool { try fft.infer(audio, using: model) }
            let vocal = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(emit))!
            let backing = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(emit))!
            vocal.frameLength = vocal.frameCapacity
            backing.frameLength = backing.frameCapacity
            for c in 0..<2 {
                for i in 0..<emit {
                    var value = estimate[c][i + context]
                    if i < tails[c].count {
                        let amount = Float(i) / Float(overlap)
                        value = tails[c][i] * (1 - amount) + value * amount
                    }
                    guard value.isFinite else { throw StudioError("Invalid model output.") }
                    backing.floatChannelData![c][i] = value
                    vocal.floatChannelData![c][i] = audio[c][i + context] - value
                }
                if !final { tails[c] = Array(estimate[c][context+emit..<context+count]) }
            }
            try writers[0].write(from: vocal)
            try writers[1].write(from: backing)
            start += emit
            progress(Double(start) / Double(length))
        }
        return paths
    }
}

// Match UVR's Inst HQ 5 periodic Hann STFT and [L.real, L.imag, R.real, R.imag] layout.
private final class Transform {
    static let hop = 1024
    let n = 5120, bins = 2560, frames = 256
    let forward: vDSP_DFT_Setup
    let inverse: vDSP_DFT_Setup
    let window: [Float]

    init() throws {
        guard let f = vDSP_DFT_zop_CreateSetup(nil, 5120, .FORWARD),
              let r = vDSP_DFT_zop_CreateSetup(nil, 5120, .INVERSE) else {
            throw StudioError("Cannot initialize the audio transform.")
        }
        forward = f
        inverse = r
        window = (0..<5120).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / 5120)) }
    }
    deinit { vDSP_DFT_DestroySetup(forward); vDSP_DFT_DestroySetup(inverse) }

    func infer(_ audio: [[Float]], using model: MLModel) throws -> [[Float]] {
        let input = try MLMultiArray(shape: [1, 4, 2560, 256], dataType: .float32)
        let x = input.dataPointer.assumingMemoryBound(to: Float.self)
        let zeros = [Float](repeating: 0, count: n)
        var real = zeros, imag = zeros, time = zeros, unused = zeros
        let length = audio[0].count
        var norm = [Float](repeating: 0, count: length)
        for c in 0..<2 {
            for t in 0..<frames {
                let base = t * Self.hop - bins
                for j in 0..<n {
                    let i = base + j
                    let reflected = i < 0 ? -i : (i >= length ? 2 * length - 2 - i : i)
                    time[j] = audio[c][reflected] * window[j]
                    if c == 0 && i >= 0 && i < length { norm[i] += window[j] * window[j] }
                }
                vDSP_DFT_Execute(forward, time, zeros, &real, &imag)
                for k in 0..<bins {
                    let i = (2 * c * bins + k) * frames + t
                    x[i] = k < 3 ? 0 : real[k]
                    x[i + bins * frames] = k < 3 ? 0 : imag[k]
                }
            }
        }
        try Task.checkCancellation()
        let features = try MLDictionaryFeatureProvider(dictionary: ["spectrum": input])
        guard let output = try model.prediction(from: features).featureValue(for: "instrumental")?.multiArrayValue,
              output.dataType == .float32, output.shape == input.shape else { throw StudioError("Unexpected model output.") }
        var result = [[Float]](repeating: [Float](repeating: 0, count: length), count: 2)
        output.withUnsafeBufferPointer(ofType: Float.self) { y in
            let stride = output.strides.map(\.intValue)
            for c in 0..<2 {
                for t in 0..<frames {
                    real[bins] = 0
                    imag[bins] = 0
                    for k in 0..<bins {
                        let i = 2 * c * stride[1] + k * stride[2] + t * stride[3]
                        real[k] = y[i]
                        imag[k] = y[i + stride[1]]
                        if k > 0 { real[n-k] = real[k]; imag[n-k] = -imag[k] }
                    }
                    vDSP_DFT_Execute(inverse, real, imag, &time, &unused)
                    let base = t * Self.hop - bins
                    for j in max(0, -base)..<min(n, length - base) {
                        result[c][base+j] += time[j] * window[j]
                    }
                }
                for i in 0..<length { result[c][i] *= 1.01 / (norm[i] * Float(n)) }
            }
        }
        return result
    }
}

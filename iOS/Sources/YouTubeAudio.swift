import AVFoundation

/// Read complete DASH fragments, keeping only the initialization data and one prior fragment.
/// Decoding the prior fragment again preserves AAC priming and avoids losing frames at joins.
struct YouTubeAudio {
    private var header = Data()
    private var previous = Data()
    private var pending = Data()
    private var fragment = Data()
    private var previousFrames = 0
    private let invalid = StudioError("Unsupported or incomplete YouTube audio. Try another video.")

    mutating func append(_ bytes: Data) throws -> [[[Float]]] {
        pending.append(bytes)
        var blocks = [[[Float]]]()
        while pending.count >= 8 {
            let size = pending.prefix(4).reduce(0) { $0 * 256 + Int($1) }
            guard (8...2_000_000).contains(size) else { throw invalid }
            if pending.count < size { break }
            let box = pending.prefix(size)
            switch String(decoding: box.dropFirst(4).prefix(4), as: UTF8.self) {
            case "ftyp", "moov":
                guard header.count + size < 256_000 else { throw invalid }
                header.append(box)
            case "moof":
                guard fragment.isEmpty else { throw invalid }
                fragment = Data(box)
            case "mdat":
                guard !header.isEmpty, !fragment.isEmpty else { throw invalid }
                fragment.append(box)
                let block = try decode()
                blocks.append(block)
                previous = fragment
                fragment = Data()
            default: break // sidx refers to the complete file, not the current pair.
            }
            pending.removeFirst(size)
        }
        return blocks
    }

    func finish() throws {
        guard pending.isEmpty, fragment.isEmpty, !previous.isEmpty else { throw invalid }
    }

    private mutating func decode() throws -> [[Float]] {
        let url = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".m4a")
        defer { try? FileManager.default.removeItem(at: url) }
        try (header + previous + fragment).write(to: url)
        func open() throws -> AVAudioFile {
            let file = try AVAudioFile(forReading: url)
            guard file.processingFormat == Separator.format, (1...1_500_000).contains(file.length) else { throw invalid }
            return file
        }
        let file = try open()
        guard file.length > previousFrames,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else { throw invalid }
        try file.read(into: buffer)
        guard buffer.frameLength == file.length else { throw invalid }
        let skip = previousFrames
        if !previous.isEmpty {
            try (header + fragment).write(to: url, options: .atomic)
            previousFrames = Int(try open().length)
        } else { previousFrames = Int(file.length) }
        return (0..<2).map { Array(UnsafeBufferPointer(start: buffer.floatChannelData![$0] + skip,
                                                       count: Int(buffer.frameLength) - skip)) }
    }

    static func stream(_ url: URL, consume: ([[Float]]) async throws -> Void) async throws {
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        var audio = YouTubeAudio()
        var offset = 0, total = 0
        repeat {
            try Task.checkCancellation()
            var request = URLRequest(url: url, timeoutInterval: 25)
            request.setValue("bytes=\(offset)-\(offset + 196607)", forHTTPHeaderField: "Range")
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse, http.statusCode == 206,
                  let range = http.value(forHTTPHeaderField: "Content-Range"),
                  let size = range.split(separator: "/").last.flatMap({ Int($0) }),
                  size > offset, total == 0 || total == size,
                  range == "bytes \(offset)-\(offset + data.count - 1)/\(size)",
                  (1...196608).contains(data.count) else {
                throw StudioError("YouTube interrupted this stream. Try another public video.")
            }
            total = size
            offset += data.count
            for block in try audio.append(data) { try await consume(block) }
        } while offset < total
        try audio.finish()
    }
}

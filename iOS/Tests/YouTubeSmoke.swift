import AVFoundation

@main struct YouTubeSmoke {
    static func main() throws {
        let id = "abc_XYZ-123"
        for link in ["https://youtu.be/\(id)?t=30", "https://music.youtube.com/watch?v=\(id)&list=example",
                     "https://www.youtube.com/shorts/\(id)"] {
            let video = try Video.link(link)
            precondition(video?.id == id)
        }
        for link in ["https://youtube.com.example/watch?v=\(id)", "https://youtu.be/invalid", "http://youtu.be/\(id)"] {
            precondition((try? Video.link(link)) == nil)
        }
        let video = #"{"videoRenderer":{"videoId":"abc_XYZ-123","title":{"runs":[{"text":"A"},{"text":" song"}]},"ownerText":{"simpleText":"Artist"},"lengthText":{"simpleText":"2:10"}}}"#
        let html = """
        <script>var ytInitialData = {"contents":{"twoColumnSearchResultsRenderer":{"primaryContents":{"sectionListRenderer":{"contents":[{"itemSectionRenderer":{"contents":[\(video),{},\(video)]}}]}}}}};</script>
        """
        let hits = try Video.results(html)
        precondition(hits == [Video(id: id, title: "A song", channel: "Artist", duration: "2:10")])
        precondition((try? Video.results("Unavailable")) == nil)

        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let data = try Data(contentsOf: url)
        var decoder = YouTubeAudio()
        var blocks = [[[Float]]]()
        for i in stride(from: 0, to: data.count, by: 509) {
            blocks += try decoder.append(data[i..<min(i + 509, data.count)])
        }
        try decoder.finish()
        precondition(blocks.count >= 3)
        let file = try AVAudioFile(forReading: url)
        let reference = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: reference)
        for c in 0..<2 {
            let samples = blocks.flatMap { $0[c] }
            precondition(samples.count == reference.frameLength)
            let expected = reference.floatChannelData![c]
            let error = samples.indices.map { abs(samples[$0] - expected[$0]) }.max()!
            print("Channel", c, "frames", samples.count, "maximum error", error)
            precondition(error < 0.001)
        }
        var truncated = YouTubeAudio()
        _ = try truncated.append(data.prefix(7))
        precondition((try? truncated.finish()) == nil)
    }
}

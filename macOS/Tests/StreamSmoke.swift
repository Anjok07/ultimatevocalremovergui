import Foundation

/// Supply a packaged app and a finite MP3 stream lasting at least twelve seconds.
@main struct StreamSmoke {
    @MainActor static func main() async throws {
        let args = CommandLine.arguments
        let bundle = URL(fileURLWithPath: args[1])
        let stream = LiveStream()
        stream.master = 0
        stream.start("https://open.spotify.com/track/abc", bundle: bundle)
        precondition(!stream.running && stream.status.contains("song picker"))
        stream.start("file:///song.mp3", bundle: bundle)
        precondition(!stream.running)
        let canonical = "https://www.youtube.com/watch?v=abc_123-XyZ"
        for link in ["https://music.youtube.com/watch?v=abc_123-XyZ&list=ignored",
                     "https://youtu.be/abc_123-XyZ?si=discard", "https://youtube.com/shorts/abc_123-XyZ", canonical] {
            let video = try YouTubeVideo.parse(URL(string: link)!)
            precondition(video?.url.absoluteString == canonical)
        }
        let other = try YouTubeVideo.parse(URL(string: "https://youtube.com.example.org/watch?v=abc_123-XyZ")!)
        precondition(other == nil)
        for link in ["https://youtube.com/playlist?list=abc", "https://youtu.be/bad"] {
            stream.start(link, bundle: bundle)
            precondition(!stream.running && stream.status.contains("individual"))
        }
        let tools = args.count > 3 ? args[3] : ""
        let start = Date()
        stream.start(args[2], toolsFolder: tools, bundle: bundle)
        var blocks = 0, last = 0
        var gaps = 0, pendingGap = 0
        while stream.running {
            try await Task.sleep(for: .milliseconds(50))
            if Date().timeIntervalSince(start) > 90 { stream.stop(); throw StudioError("Stream timed out") }
            precondition(stream.queued <= 2)
            if stream.received > last {
                gaps += pendingGap
                pendingGap = 0
                blocks += 1
                last = stream.received
                print("Block", blocks, "at", Date().timeIntervalSince(start), "seconds. Frames", last)
                stream.channels[0].muted = true
                stream.channels[1].solo = true
                stream.channels[1].pan = -0.5
            }
            if stream.queued == 0 && stream.running && blocks > 0 { pendingGap += 1 }
        }
        print(stream.status, "Buffering ticks after start", gaps)
        guard stream.status == "Stream ended", blocks >= 3, gaps == 0 else { throw StudioError(stream.status) }
        stream.master = 0.5
        precondition(stream.levels == [0, 0.5, 0, 0, 0, 0])
        stream.master = 0
        stream.start(args[2], toolsFolder: tools, bundle: bundle)
        try await Task.sleep(for: .milliseconds(300))
        stream.stop()
        precondition(!stream.running && stream.queued == 0)
    }
}

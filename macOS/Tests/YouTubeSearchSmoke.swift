import Foundation

/// Run with a tools folder, a packaged app and an installed Demucs 6 model.
@main struct SearchSmoke {
    @MainActor static func main() async throws {
        let args = CommandLine.arguments
        let search = YouTubeSearch()
        let hit = YouTubeHit(#"{"id":"abc_123-XyZ","ie_key":"Youtube","title":"Sample","uploader":"Artist","duration":3661}"#)
        precondition(hit?.length == "1:01:01" && hit?.channel == "Artist")
        precondition(YouTubeHit(#"{"id":"abc_123-XyZ","ie_key":"YoutubeTab","title":"Playlist"}"#) == nil)
        search.submit("   ", folder: args[1])
        precondition(!search.searching)
        search.submit("Beethoven", folder: args[1])
        search.submit("Big Buck Bunny Blender", folder: args[1])
        let start = Date()
        while search.searching && Date().timeIntervalSince(start) < 30 {
            try await Task.sleep(for: .milliseconds(50))
        }
        guard !search.searching, let result = search.hits.first(where: { $0.id == "YE7VzlLtp-4" }) else {
            search.clear()
            throw StudioError("Expected the Blender sample in live search results")
        }
        print("Found", search.hits.count, "results. Selected", result.title, result.channel, result.length)
        precondition(result.url.absoluteString == "https://www.youtube.com/watch?v=YE7VzlLtp-4")
        search.clear()
        precondition(search.hits.isEmpty)
        let stream = LiveStream()
        stream.master = 0
        stream.start(result.url.absoluteString, toolsFolder: args[1], bundle: URL(fileURLWithPath: args[2]))
        defer { stream.stop() }
        while stream.running && !stream.playing && Date().timeIntervalSince(start) < 60 {
            try await Task.sleep(for: .milliseconds(50))
        }
        guard stream.playing, stream.channels.count == 6 else { throw StudioError(stream.status) }
        print("Playback started with six channels and", stream.received, "frames.")
    }
}

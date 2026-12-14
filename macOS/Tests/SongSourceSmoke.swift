import Foundation

/// A network smoke test using public metadata and a caller-supplied local audio file.
/// Does not open the user's Music library or require streaming account credentials.
@main struct SongSourceSmoke {
    @MainActor static func main() async throws {
        let spotify = try SongLink("https://open.spotify.com/intl-fi/track/4cOdK2wGLETKBW3PvgPWqT?si=discard")
        let uri = try SongLink("spotify:track:4cOdK2wGLETKBW3PvgPWqT")
        precondition(spotify.lookupURL == uri.lookupURL && !spotify.lookupURL.absoluteString.contains("discard"))
        let apple = try SongLink("https://music.apple.com/us/album/in-between-dreams/1440857781?i=1440857786&app=music")
        let direct = try SongLink("https://music.apple.com/us/song/better-together/1440857786")
        precondition(apple.lookupURL == direct.lookupURL)
        for link in ["https://open.spotify.com/album/4cOdK2wGLETKBW3PvgPWqT",
                     "https://music.apple.com/us/album/in-between-dreams/1440857781",
                     "https://open.spotify.com.example.com/track/4cOdK2wGLETKBW3PvgPWqT",
                     "spotify:track:invalid", "file:///tmp/song.wav",
                     "https://music.apple.com/us/song/bad/1%26bad"] {
            precondition((try? SongLink(link)) == nil)
        }
        let song = LibrarySong(id: 1, title: "Ääni", artist: "The Artist", album: "Record", purchased: false, protected: false, file: nil)
        precondition(song.matches("artist ÄÄNI") && !song.matches("Other"))
        let purchase = LibrarySong(id: 2, title: "Song", artist: "The Artist", album: "Record",
                                   purchased: true, protected: false, file: nil)
        precondition(!song.matches("Record", purchasedOnly: true))
        precondition(purchase.matches("Record", purchasedOnly: true) && purchase.availability == "Download in Music")
        let local = URL(fileURLWithPath: CommandLine.arguments[1])
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let protected = tmp.appendingPathComponent("song.m4p")
        try FileManager.default.copyItem(at: local, to: protected)
        for invalid in [spotify.publicURL, apple.publicURL, protected, tmp.appendingPathComponent("missing.wav")] {
            do {
                try await LibrarySong.validate(invalid)
                fatalError("Unexpectedly accepted \(invalid)")
            } catch {}
        }
        try await LibrarySong.validate(local)
        let studio = Studio()
        studio.add([local])
        precondition(studio.inputs == [local])
        let first = try await spotify.lookup()
        let second = try await apple.lookup()
        guard first.title == "Never Gonna Give You Up", second.title == "Better Together",
              second.artist == "Jack Johnson" else { throw StudioError("Unexpected metadata") }
        print("Verified Spotify and Apple Music metadata, search, rejected links and local audio selection.")
    }
}

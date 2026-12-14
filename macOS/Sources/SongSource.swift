import Foundation
import AVFoundation
import iTunesLibrary
import UniformTypeIdentifiers

enum SongService: String, CaseIterable, Identifiable {
    case apple = "Apple Music"
    case spotify = "Spotify"
    var id: String { rawValue }
    var home: URL {
        URL(string: self == .apple ? "https://music.apple.com/search" : "https://open.spotify.com/search")!
    }
}

/// Parse a shared song identifier locally. Never request the pasted URL or forward tracking parameters.
struct SongLink: Sendable {
    let service: SongService
    let id: String
    let country: String?

    init(_ input: String) throws {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        let invalid = StudioError("Paste an Apple Music or Spotify song link. Albums and playlists need an individual track.")
        if text.hasPrefix("spotify:track:") {
            let code = String(text.dropFirst("spotify:track:".count))
            guard Self.validSpotifyID(code) else { throw invalid }
            service = .spotify
            id = code
            country = nil
            return
        }
        guard let url = URL(string: text), url.scheme?.lowercased() == "https",
              url.user == nil, url.password == nil, url.port == nil else { throw invalid }
        var path = Array(url.pathComponents.dropFirst())
        switch url.host?.lowercased() {
        case "open.spotify.com":
            if path.first?.hasPrefix("intl-") == true { path.removeFirst() }
            guard path.count == 2, path[0] == "track", Self.validSpotifyID(path[1]) else { throw invalid }
            service = .spotify
            id = path[1]
            country = nil
        case "music.apple.com":
            guard path.count >= 3, path[0].count == 2, path[0].allSatisfy({ $0.isASCII && $0.isLetter }) else { throw invalid }
            let item = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?.first { $0.name == "i" }?.value
            let code = path[1] == "song" ? path.last : (path[1] == "album" ? item : nil)
            guard let code, let number = Int64(code), number > 0, String(number) == code else { throw invalid }
            service = .apple
            id = code
            country = path[0].lowercased()
        default: throw invalid
        }
    }

    private static func validSpotifyID(_ code: String) -> Bool {
        code.count == 22 && code.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber) }
    }

    var publicURL: URL {
        if let country { return URL(string: "https://music.apple.com/\(country)/song/\(id)")! }
        return URL(string: "https://open.spotify.com/track/\(id)")!
    }

    var lookupURL: URL {
        if let country { return URL(string: "https://itunes.apple.com/lookup?id=\(id)&country=\(country)")! }
        var components = URLComponents(string: "https://open.spotify.com/oembed")!
        components.queryItems = [URLQueryItem(name: "url", value: publicURL.absoluteString)]
        return components.url!
    }

    struct Info: Sendable {
        let title: String
        let artist: String?
    }

    func lookup() async throws -> Info {
        struct Spotify: Decodable { let title: String }
        struct Apple: Decodable {
            struct Track: Decodable {
                let trackId: Int64?
                let trackName, artistName, kind: String?
            }
            let results: [Track]
        }
        let (data, response) = try await URLSession.shared.data(for: URLRequest(url: lookupURL, timeoutInterval: 15))
        let missing = StudioError("Couldn’t find this song. Copy a public song link or choose a local audio file.")
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw missing }
        let decoder = JSONDecoder()
        switch service {
        case .spotify:
            guard let result = try? decoder.decode(Spotify.self, from: data), !result.title.isEmpty else { throw missing }
            return Info(title: result.title, artist: nil)
        case .apple:
            guard let result = try? decoder.decode(Apple.self, from: data),
                  let song = result.results.first(where: { $0.trackId == Int64(id) && $0.kind == "song" }),
                  let name = song.trackName, !name.isEmpty else { throw missing }
            return Info(title: name, artist: song.artistName)
        }
    }
}

struct LibrarySong: Identifiable, Sendable {
    let id: UInt64
    let title, artist, album: String
    let purchased: Bool
    let protected: Bool
    let file: URL?

    var availability: String {
        if protected { return "Protected" }
        if file != nil { return "Local" }
        return purchased ? "Download in Music" : "Needs file"
    }

    static func read() async throws -> [LibrarySong] {
        try await Task.detached(priority: .userInitiated) {
            let library = try ITLibrary(apiVersion: "1.0")
            return library.allMediaItems.compactMap { item -> LibrarySong? in
                guard item.mediaKind == .kindSong else { return nil }
                let local = item.locationType == .file && !item.isDRMProtected && item.location?.isFileURL == true
                return LibrarySong(id: item.persistentID.uint64Value, title: item.title,
                                   artist: item.artist?.name ?? "", album: item.album.title ?? "",
                                   purchased: item.isPurchased, protected: item.isDRMProtected,
                                   file: local ? item.location : nil)
            }.sorted { $0.title.localizedStandardCompare($1.title) == .orderedAscending }
        }.value
    }

    func matches(_ query: String, purchasedOnly: Bool = false) -> Bool {
        guard !purchasedOnly || purchased else { return false }
        let fields = [title, artist, album]
        return query.split(whereSeparator: \.isWhitespace).allSatisfy { word in
            fields.contains { $0.localizedStandardContains(String(word)) }
        }
    }

    static func validate(_ url: URL) async throws {
        guard url.isFileURL, let type = UTType(filenameExtension: url.pathExtension), type.conforms(to: .audio),
              FileManager.default.isReadableFile(atPath: url.path),
              !["m4p", "movpkg"].contains(url.pathExtension.lowercased()) else {
            throw StudioError("Choose a readable, unprotected audio file saved on this Mac.")
        }
        let asset = AVURLAsset(url: url)
        guard try await !asset.load(.hasProtectedContent),
              try await !asset.loadTracks(withMediaType: .audio).isEmpty else {
            throw StudioError("This file is protected or has no readable audio. Choose another copy.")
        }
    }
}

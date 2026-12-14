import Foundation
import Combine

/// Only forward a canonical, individual video URL to the optional provider.
struct YouTubeVideo {
    let url: URL

    static func parse(_ url: URL) throws -> YouTubeVideo? {
        guard let host = url.host?.lowercased(),
              ["youtube.com", "www.youtube.com", "music.youtube.com", "m.youtube.com", "youtu.be"].contains(host)
        else { return nil }
        let invalid = StudioError("Paste an individual YouTube or YouTube Music song link.")
        guard url.scheme == "https", url.port == nil, url.user == nil, url.password == nil else { throw invalid }
        let path = url.pathComponents.dropFirst()
        let id: String?
        if host == "youtu.be" && path.count == 1 {
            id = path.first
        } else if host != "youtu.be" && url.path == "/watch" {
            id = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?.first { $0.name == "v" }?.value
        } else if host != "youtu.be" && path.count == 2 && ["shorts", "live"].contains(path.first ?? "") {
            id = path.last
        } else { throw invalid }
        guard let id, id.count == 11,
              id.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }),
              let link = URL(string: "https://www.youtube.com/watch?v=" + id) else { throw invalid }
        return YouTubeVideo(url: link)
    }

    static func provider(folder: String) throws -> (Process, URL?) {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let paths = [folder, "/opt/homebrew/bin", "/usr/local/bin", home + "/.local/bin", "/usr/bin", "/bin"]
            .filter { !$0.isEmpty }
        func tool(_ name: String) -> URL? {
            paths.map { URL(fileURLWithPath: $0).appendingPathComponent(name) }
                .first { FileManager.default.isExecutableFile(atPath: $0.path) }
        }
        guard let downloader = tool("yt-dlp") else {
            throw StudioError("Install yt-dlp and FFmpeg or choose their tools folder. Homebrew users can run brew install yt-dlp ffmpeg deno.")
        }
        let source = Process()
        source.executableURL = downloader
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = paths.joined(separator: ":")
        source.environment = environment
        var args = ["--ignore-config", "--no-plugin-dirs", "--no-cache-dir", "--no-remote-components",
                    "--no-playlist", "--no-progress", "--socket-timeout", "15", "--retries", "1"]
        if tool("deno") == nil, let node = tool("node") { args += ["--js-runtimes", "node:" + node.path] }
        source.arguments = args
        source.standardInput = FileHandle.nullDevice
        source.standardError = FileHandle.nullDevice
        return (source, tool("ffmpeg"))
    }

    /// The caller owns all processes and terminates them together on cancellation.
    func pipeline(folder: String, output: Pipe) throws -> [Process] {
        let (source, decoder) = try Self.provider(folder: folder)
        guard let decoder else { throw StudioError("Install FFmpeg or choose its tools folder to play this song.") }
        let stream = Pipe(), convert = Process()
        source.arguments = (source.arguments ?? []) + [
            "--downloader", "m3u8:ffmpeg", "--ffmpeg-location", decoder.path,
            "--fragment-retries", "1", "--no-part", "-f", "bestaudio/best", "-o", "-", "--", url.absoluteString]
        source.standardOutput = stream
        convert.executableURL = decoder
        convert.arguments = ["-nostdin", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0",
                             "-map", "0:a:0", "-ac", "2", "-ar", "44100", "-f", "f32le", "pipe:1"]
        convert.standardInput = stream
        convert.standardOutput = output
        convert.standardError = FileHandle.nullDevice
        return [convert, source]
    }
}

struct YouTubeHit: Identifiable {
    let id: String
    let title: String
    let channel: String
    let length: String
    let url: URL

    init?(_ line: String) {
        struct Item: Decodable {
            let id, title, ie_key: String
            let channel, uploader, live_status: String?
            let duration: Double?
        }
        guard let item = try? JSONDecoder().decode(Item.self, from: Data(line.utf8)),
              item.ie_key == "Youtube", !item.title.isEmpty,
              let link = URL(string: "https://youtu.be/" + item.id),
              let video = try? YouTubeVideo.parse(link) else { return nil }
        id = item.id
        title = item.title
        channel = item.channel ?? item.uploader ?? "YouTube"
        url = video.url
        if let duration = item.duration, (0..<1_000_000_000).contains(duration) {
            let n = Int(duration)
            length = n >= 3600 ? String(format: "%d:%02d:%02d", n / 3600, n / 60 % 60, n % 60)
                               : String(format: "%d:%02d", n / 60, n % 60)
        } else {
            length = item.live_status == "is_live" ? "Live" : ""
        }
    }
}

@MainActor final class YouTubeSearch: ObservableObject {
    @Published private(set) var hits: [YouTubeHit] = []
    @Published private(set) var message = ""
    @Published private(set) var searching = false
    private var worker: Process?

    func clear() {
        if let worker, worker.isRunning { worker.terminate() }
        worker = nil
        searching = false
        hits = []
        message = ""
    }

    func submit(_ text: String, folder: String) {
        clear()
        let query = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return }
        guard query.count <= 256 else { message = "Use a shorter song title or artist name."; return }
        do {
            let (source, _) = try YouTubeVideo.provider(folder: folder)
            let pipe = Pipe()
            source.standardOutput = pipe
            source.arguments = (source.arguments ?? []) + [
                "--flat-playlist", "--skip-download", "--print",
                "%(.{id,title,channel,uploader,duration,ie_key,live_status})j", "--", "ytsearch12:" + query]
            try source.run()
            worker = source
            searching = true
            Task {
                // Older searches may finish after a replacement query or dismissal.
                do {
                    for try await line in pipe.fileHandleForReading.bytes.lines {
                        guard worker === source else { return }
                        if let hit = YouTubeHit(line), !hits.contains(where: { $0.id == hit.id }) {
                            hits.append(hit)
                        }
                    }
                    while source.isRunning { try await Task.sleep(for: .milliseconds(50)) }
                    guard worker === source else { return }
                    if hits.isEmpty {
                        message = source.terminationStatus == 0 ? "No videos found. Try another title or artist."
                            : "YouTube search failed. Check your connection and update yt-dlp."
                    }
                } catch {
                    guard worker === source else { return }
                    clear()
                    message = error.localizedDescription
                    return
                }
                worker = nil
                searching = false
            }
        } catch { message = error.localizedDescription }
    }
}

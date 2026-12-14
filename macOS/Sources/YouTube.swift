import Foundation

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

    /// The caller owns all processes and terminates them together on cancellation.
    func pipeline(folder: String, output: Pipe) throws -> [Process] {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let paths = [folder, "/opt/homebrew/bin", "/usr/local/bin", home + "/.local/bin", "/usr/bin", "/bin"]
            .filter { !$0.isEmpty }
        func tool(_ name: String) -> URL? {
            paths.map { URL(fileURLWithPath: $0).appendingPathComponent(name) }
                .first { FileManager.default.isExecutableFile(atPath: $0.path) }
        }
        guard let downloader = tool("yt-dlp"), let decoder = tool("ffmpeg") else {
            throw StudioError("Install yt-dlp and FFmpeg or choose their tools folder. Homebrew users can run brew install yt-dlp ffmpeg deno.")
        }
        let stream = Pipe()
        let source = Process(), convert = Process()
        source.executableURL = downloader
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = paths.joined(separator: ":")
        source.environment = environment
        var args = ["--ignore-config", "--no-plugin-dirs", "--no-cache-dir", "--no-remote-components",
                    "--no-playlist", "--no-progress", "--socket-timeout", "15", "--retries", "1",
                    "--downloader", "m3u8:ffmpeg", "--ffmpeg-location", decoder.path,
                    "--fragment-retries", "1", "--no-part", "-f", "bestaudio/best", "-o", "-"]
        if tool("deno") == nil, let node = tool("node") { args += ["--js-runtimes", "node:" + node.path] }
        source.arguments = args + ["--", url.absoluteString]
        source.standardInput = FileHandle.nullDevice
        source.standardOutput = stream
        source.standardError = FileHandle.nullDevice
        convert.executableURL = decoder
        convert.arguments = ["-nostdin", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0",
                             "-map", "0:a:0", "-ac", "2", "-ar", "44100", "-f", "f32le", "pipe:1"]
        convert.standardInput = stream
        convert.standardOutput = output
        convert.standardError = FileHandle.nullDevice
        return [convert, source]
    }
}

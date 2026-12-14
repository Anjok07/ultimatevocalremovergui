import Foundation

struct Video: Identifiable, Hashable {
    let id: String
    let title: String
    let channel: String
    let duration: String

    static func valid(_ id: String) -> Bool {
        id.utf8.count == 11 && id.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
    }

    static func link(_ text: String) throws -> Video? {
        guard let url = URLComponents(string: text), url.scheme != nil else { return nil }
        let invalid = StudioError("Paste an individual YouTube or YouTube Music video link.")
        guard url.scheme == "https", url.user == nil, url.password == nil, url.port == nil,
              let host = url.host?.lowercased() else { throw invalid }
        let path = url.path.split(separator: "/")
        var id: String?
        if host == "youtu.be", path.count == 1 {
            id = String(path[0])
        } else if ["youtube.com", "www.youtube.com", "music.youtube.com", "m.youtube.com"].contains(host) {
            if url.path == "/watch" { id = url.queryItems?.first { $0.name == "v" }?.value }
            if path.count == 2, path[0] == "shorts" { id = String(path[1]) }
        }
        guard let id, valid(id) else { throw invalid }
        return Video(id: id, title: "YouTube video", channel: id, duration: "")
    }

    static func search(_ text: String) async throws -> [Video] {
        let term = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let video = try link(term) { return [video] }
        guard (1...256).contains(term.count) else { throw StudioError("Enter a title or artist up to 256 characters.") }
        var url = URLComponents(string: "https://www.youtube.com/results")!
        url.queryItems = [URLQueryItem(name: "search_query", value: term), URLQueryItem(name: "hl", value: "en")]
        url.percentEncodedQuery = url.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        var request = URLRequest(url: url.url!, timeoutInterval: 20)
        request.setValue("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15", forHTTPHeaderField: "User-Agent")
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let (data, response) = try await session.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw StudioError("YouTube search is unavailable.") }
        return try results(String(decoding: data, as: UTF8.self))
    }

    static func results(_ page: String) throws -> [Video] {
        typealias Object = [String: Any]
        let failure = StudioError("Couldn’t read YouTube results. Try pasting a video link.")
        guard let start = page.range(of: "var ytInitialData = ")?.upperBound,
              let end = page[start...].range(of: ";</script>")?.lowerBound,
              let root = try? JSONSerialization.jsonObject(with: Data(page[start..<end].utf8)) as? Object,
              let contents = root["contents"] as? Object,
              let search = contents["twoColumnSearchResultsRenderer"] as? Object,
              let primary = search["primaryContents"] as? Object,
              let list = primary["sectionListRenderer"] as? Object,
              let sections = list["contents"] as? [Object] else { throw failure }
        func label(_ field: Any?) -> String {
            guard let object = field as? Object else { return "" }
            return object["simpleText"] as? String ?? (object["runs"] as? [Object])?.compactMap { $0["text"] as? String }.joined() ?? ""
        }
        var hits: [Video] = []
        for section in sections {
            guard let items = section["itemSectionRenderer"] as? Object else { continue }
            for item in items["contents"] as? [Object] ?? [] {
                guard let video = item["videoRenderer"] as? Object, let id = video["videoId"] as? String,
                      valid(id), !hits.contains(where: { $0.id == id }), !label(video["title"]).isEmpty else { continue }
                hits.append(Video(id: id, title: label(video["title"]), channel: label(video["ownerText"]),
                                  duration: label(video["lengthText"])))
                if hits.count == 12 { return hits }
            }
        }
        return hits
    }
}

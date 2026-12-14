import SwiftUI
import UniformTypeIdentifiers

struct SongPicker: View {
    @ObservedObject var studio: Studio
    @Environment(\.dismiss) private var dismiss
    @State private var service: SongService
    @State private var text: String
    @State private var reference: SongLink?
    @State private var info: SongLink.Info?
    @State private var library: [LibrarySong]?
    @State private var purchasedOnly = false
    @State private var query = ""
    @State private var selection: LibrarySong?
    @State private var file: URL?
    @State private var activity = ""
    @State private var problem: String?
    @State private var operation: Task<Void, Never>?

    init(studio: Studio, service: SongService, link: String = "") {
        self.studio = studio
        _service = State(initialValue: service)
        _text = State(initialValue: link)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text("Choose a song").font(.title.bold())
                Spacer()
                Picker("Service", selection: $service) {
                    ForEach(SongService.allCases) { Text($0.rawValue).tag($0) }
                }.pickerStyle(.segmented).labelsHidden().frame(width: 235)
                    .disabled(!activity.isEmpty)
            }
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Link(destination: service.home) {
                        Label("Find a song on " + service.rawValue, systemImage: "arrow.up.right.square")
                    }
                    Spacer()
                    Text("Share → Copy Song Link").foregroundStyle(.secondary)
                }
                HStack {
                    TextField("Paste a song link", text: $text).textFieldStyle(.roundedBorder)
                        .onSubmit { lookup() }
                    Button("Look up") { lookup() }.disabled(text.isEmpty)
                }
                if service == .spotify && text.isEmpty {
                    HStack {
                        Button("Use current Spotify track", systemImage: "music.note") { currentSpotifyTrack() }
                        Text("Reads track details from Spotify for Mac.").font(.caption).foregroundStyle(.secondary)
                        Spacer()
                    }
                }
                if let info, let reference {
                    HStack {
                        Image(systemName: "music.note").foregroundStyle(.tint)
                        Text(info.title).fontWeight(.semibold).lineLimit(1)
                        if let artist = info.artist { Text(artist).foregroundStyle(.secondary).lineLimit(1) }
                        Spacer()
                        Link("Open in " + reference.service.rawValue, destination: reference.publicURL)
                    }
                }
                Text("Links identify the song. Separation needs an unprotected audio file on this Mac. Subscription downloads and streams can’t be used.")
                    .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Divider()
                if let library {
                    libraryList(library)
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "music.note.house").font(.largeTitle).foregroundStyle(.secondary)
                        Text(service == .apple && info == nil ? "Choose directly from Music" : "Find your own copy").font(.headline)
                        Text("Browse songs in your Mac’s Music library or select a file in Finder.")
                            .foregroundStyle(.secondary)
                        HStack {
                            Button("Browse Music library…") { purchasedOnly = false; loadLibrary() }
                            if service == .apple {
                                Button("Purchased…") { purchasedOnly = true; loadLibrary() }
                            }
                            Button("Choose audio file…") { chooseFile() }
                        }
                    }.frame(maxWidth: .infinity, minHeight: 152)
                        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
                }
                if let file {
                    Label(file.path(percentEncoded: false), systemImage: "doc.badge.checkmark")
                        .foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).help(file.path)
                } else if let selection, !selection.purchased || selection.protected {
                    Text("“\(selection.title)” is protected or unavailable locally. Choose an unprotected copy in Finder.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }.disabled(!activity.isEmpty)
            if let problem {
                Text(problem).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                if !activity.isEmpty {
                    ProgressView().controlSize(.small)
                    Text(activity).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Add song") { add() }.buttonStyle(.borderedProminent)
                    .disabled(file == nil || !activity.isEmpty || studio.busy)
            }
        }
        .padding(24).frame(width: 610)
        .onChange(of: service) { _, _ in text = ""; clearReference() }
        .onChange(of: text) { _, _ in clearReference() }
        .onDisappear { operation?.cancel() }
        .dropDestination(for: URL.self) { urls, _ in
            guard activity.isEmpty, let url = urls.first, let link = try? SongLink(url.absoluteString),
                  link.service == service else { return false }
            text = url.absoluteString
            return true
        }
    }

    private func libraryList(_ songs: [LibrarySong]) -> some View {
        let matches = Array(songs.lazy.filter { $0.matches(query, purchasedOnly: purchasedOnly) }.prefix(150))
        return VStack(spacing: 8) {
            HStack {
                TextField("Search title, artist or album", text: $query).textFieldStyle(.roundedBorder)
                    .onChange(of: query) { _, _ in selection = nil; file = nil; problem = nil }
                Button("Choose audio file…") { chooseFile() }
            }
            HStack {
                Toggle("Purchased only", isOn: $purchasedOnly)
                    .onChange(of: purchasedOnly) { _, _ in selection = nil; file = nil; problem = nil }
                Spacer()
                Button("Open Music") {
                    NSWorkspace.shared.open(URL(fileURLWithPath: "/System/Applications/Music.app"))
                }
                Button("Refresh", systemImage: "arrow.clockwise") { loadLibrary() }
            }
            if purchasedOnly || selection?.purchased == true {
                Text("Missing an album? In Music, choose Account → Purchased (or Family Purchases), download it, then click Refresh.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            ScrollView {
                LazyVStack(spacing: 0) {
                    if matches.isEmpty {
                        Text("No matching songs. Try a shorter search or choose a file.")
                            .foregroundStyle(.secondary).padding()
                    }
                    ForEach(matches) { song in
                        Button {
                            selection = song
                            file = song.file
                            problem = nil
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(song.title).fontWeight(.medium)
                                    Text([song.artist, song.album].filter { !$0.isEmpty }.joined(separator: " · "))
                                        .font(.caption).foregroundStyle(.secondary)
                                }.lineLimit(1)
                                Spacer()
                                Text(song.availability).font(.caption).foregroundStyle(.secondary)
                                Image(systemName: selection?.id == song.id ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(Color.accentColor)
                            }.padding(9).contentShape(Rectangle())
                                .background(selection?.id == song.id ? Color.accentColor.opacity(0.12) : .clear)
                        }.buttonStyle(.plain)
                        Divider()
                    }
                }
            }.frame(height: 208).background(.background, in: RoundedRectangle(cornerRadius: 9))
            if matches.count == 150 { Text("Showing the first 150 matches. Type to narrow the list.").font(.caption) }
        }
    }

    private func clearReference() {
        reference = nil
        info = nil
        query = ""
        file = nil
        selection = nil
        problem = nil
    }

    private func perform(_ message: String, _ work: @escaping @MainActor () async throws -> Void) {
        guard activity.isEmpty else { return }
        problem = nil
        activity = message
        operation = Task {
            defer { activity = "" }
            do { try await work() }
            catch { if !Task.isCancelled { problem = error.localizedDescription } }
        }
    }

    private func currentSpotifyTrack() {
        // Only a user click requests Automation permission. Never launch or control playback.
        guard !NSRunningApplication.runningApplications(withBundleIdentifier: "com.spotify.client").isEmpty else {
            problem = "Open Spotify for Mac and select a track, or paste its link above."
            return
        }
        let script = NSAppleScript(source: """
            with timeout of 8 seconds
                tell application id "com.spotify.client"
                    set t to current track
                    return {name of t, artist of t, spotify url of t}
                end tell
            end timeout
            """)
        var error: NSDictionary?
        guard let result = script?.executeAndReturnError(&error),
              let title = result.atIndex(1)?.stringValue, !title.isEmpty,
              let address = result.atIndex(3)?.stringValue,
              let link = try? SongLink(address), link.service == .spotify else {
            problem = "Couldn’t read the current track. Paste a public Spotify song link or check Automation access in System Settings."
            return
        }
        clearReference()
        reference = link
        info = SongLink.Info(title: title, artist: result.atIndex(2)?.stringValue)
        query = title
    }

    private func lookup() {
        perform("Looking up song…") {
            let link = try SongLink(text)
            guard link.service == service else { throw StudioError("Switch to \(link.service.rawValue) for this link.") }
            let song = try await link.lookup()
            reference = link
            info = song
            query = song.title
            selection = nil
            file = nil
        }
    }

    private func loadLibrary() {
        perform("Reading Music library…") {
            library = try await LibrarySong.read()
            selection = nil
            file = nil
        }
    }

    private func chooseFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.message = "Choose your audio file for “\(info?.title ?? selection?.title ?? "this song")”."
        if panel.runModal() == .OK {
            file = panel.url
            selection = nil
            problem = nil
        }
    }

    private func add() {
        guard let file else { return }
        perform("Checking audio…") {
            try await LibrarySong.validate(file)
            try Task.checkCancellation()
            studio.add([file])
            dismiss()
        }
    }
}

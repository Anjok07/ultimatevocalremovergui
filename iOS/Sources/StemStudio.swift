import SwiftUI
import AVFoundation
import UniformTypeIdentifiers

@main struct StemStudio: App {
    var body: some Scene {
        WindowGroup { Home().preferredColorScheme(.dark).tint(.mint) }
    }
}

extension Color {
    static let canvas = Color(red: 0.052, green: 0.058, blue: 0.094)
    static let panel = Color(red: 0.102, green: 0.113, blue: 0.166)
}

struct Home: View {
    @StateObject private var library = Library()
    @AppStorage("separationMode") private var mode = SeparationMode.two
    @State private var youtube = false
    @State private var importing = false
    @State private var stems = false
    @State private var deletion: Project?
    @Environment(\.horizontalSizeClass) private var size

    var body: some View {
        Group {
            if size == .regular {
                NavigationSplitView {
                    projects.navigationTitle("Library")
                } detail: {
                    if let project = library.selection { Player(project: project).id(project.id) }
                    else { landing }
                }.navigationSplitViewStyle(.balanced)
            } else {
                NavigationStack {
                    ScrollView { VStack(spacing: 24) {
                        intro
                        if !library.projects.isEmpty {
                            Text("Recent mixes").font(.title2.bold()).frame(maxWidth: .infinity, alignment: .leading)
                            ForEach(library.projects) { row($0) }
                        }
                    }.padding(20) }
                    .background(Color.canvas)
                    .navigationTitle("Stem Studio")
                    .navigationDestination(item: $library.selection) { Player(project: $0) }
                }
            }
        }
        .sheet(isPresented: $youtube) { YouTubeSheet(mode: $mode) }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.audio], allowsMultipleSelection: stems) { result in
            do {
                let urls = try result.get()
                if !urls.isEmpty { library.create(urls, stems: stems, mode: mode) }
            } catch { library.error = error.localizedDescription }
        }
        .alert("Stem Studio", isPresented: Binding(get: { library.error != nil }, set: { if !$0 { library.error = nil } })) {
            Button("OK") {}
        } message: { Text(library.error ?? "") }
        .confirmationDialog("Delete this mix and its stems?", isPresented: Binding(get: { deletion != nil }, set: { if !$0 { deletion = nil } }), titleVisibility: .visible, presenting: deletion) { project in
            Button("Delete mix", role: .destructive) { library.remove(project) }
        }
        .sheet(isPresented: Binding(get: { library.progress != nil }, set: { _ in })) {
            VStack(spacing: 18) {
                Text(stems ? "Preparing stems" : "Separating \(mode.names.count) stems").font(.title2.bold())
                ProgressView(value: library.progress ?? 0)
                Text("Keep Stem Studio open while it works.").foregroundStyle(.secondary)
                Button("Cancel", role: .cancel) { library.cancel() }
            }.padding(32).presentationDetents([.height(240)]).interactiveDismissDisabled()
        }
        .task {
            do { try AVAudioSession.sharedInstance().setCategory(.playback) }
            catch { library.error = error.localizedDescription }
        }
    }

    private var projects: some View {
        List {
            Button("New mix", systemImage: "plus.circle") { library.selection = nil }
            ForEach(library.projects) { project in
                row(project).swipeActions { Button("Delete", role: .destructive) { deletion = project } }
            }
        }.overlay {
            if library.projects.isEmpty {
                ContentUnavailableView("No mixes yet", systemImage: "music.note.list", description: Text("Your separated tracks will appear here."))
                    .allowsHitTesting(false)
            }
        }
    }

    private func row(_ project: Project) -> some View {
        Button { library.selection = project } label: {
            HStack(spacing: 14) {
                Image(systemName: "waveform").font(.title2).foregroundStyle(.mint)
                    .frame(width: 48, height: 48).background(.mint.opacity(0.12), in: RoundedRectangle(cornerRadius: 13))
                VStack(alignment: .leading, spacing: 4) {
                    Text(project.name).font(.headline).lineLimit(1)
                    Text("\(project.stems.count) stems · " + project.created.formatted(date: .abbreviated, time: .omitted))
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "chevron.right").foregroundStyle(.secondary)
            }.contentShape(Rectangle())
        }.buttonStyle(.plain)
        .contextMenu { Button("Delete mix", systemImage: "trash", role: .destructive) { deletion = project } }
    }

    private var landing: some View {
        ScrollView { intro.frame(maxWidth: 540).padding(28).frame(maxWidth: .infinity) }
            .background(Color.canvas).navigationTitle("Stem Studio")
    }

    private var intro: some View {
        VStack(spacing: 16) {
            VStack(spacing: 14) {
                Canvas { context, size in
                    for i in 0..<59 {
                        let x = Double(i) / 58
                        let wave = abs(sin(x * 13) * cos(x * 7)) * 0.55 + 0.37 * abs(sin(x * 89))
                        let h = size.height * (0.055 + wave * sin(Double.pi * x))
                        let rect = CGRect(x: x * (size.width - 3), y: (size.height - h) / 2, width: 3, height: h)
                        context.fill(Path(roundedRect: rect, cornerRadius: 2), with: .color(Color(hue: 0.45 + 0.32 * x, saturation: 0.55, brightness: 1)))
                    }
                }.frame(height: 124).accessibilityHidden(true)
                Text("Separate a song").font(.title.bold())
                Picker("Separation", selection: $mode) {
                    Text("2 stems").tag(SeparationMode.two)
                    Text("6 stems").tag(SeparationMode.six)
                }.pickerStyle(.segmented)
                Text(mode == .six
                     ? "Vocals, drums, bass, guitar, piano and other. Takes longer and uses more storage."
                     : "Vocals and instrumental. Separate on this device, mix and share a WAV.")
                    .multilineTextAlignment(.center).foregroundStyle(.secondary)
                Button { stems = false; importing = true } label: {
                    Label("Choose audio", systemImage: "folder.fill").font(.headline).frame(maxWidth: .infinity).padding(.vertical, 7)
                }.buttonStyle(.borderedProminent).foregroundStyle(Color.canvas).padding(.top, 8)
            }.padding(24).background(LinearGradient(colors: [.indigo.opacity(0.32), .panel], startPoint: .topTrailing, endPoint: .bottomLeading), in: RoundedRectangle(cornerRadius: 28))
            Button { youtube = true } label: {
                Label("Stream YouTube", systemImage: "play.rectangle.fill").font(.headline)
                    .frame(maxWidth: .infinity).padding(.vertical, 7)
            }.buttonStyle(.bordered)
            Button { stems = true; importing = true } label: {
                Label("Open existing stems", systemImage: "slider.horizontal.3").frame(maxWidth: .infinity).padding(.vertical, 7)
            }.buttonStyle(.bordered)
            Button("Try the demo", systemImage: "play.circle") { stems = false; library.create([], mode: mode) }.padding(6)
        }
    }
}

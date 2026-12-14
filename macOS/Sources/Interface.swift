import SwiftUI
import AVFoundation

@main
struct StemStudio: App {
    @StateObject private var studio = Studio()
    @AppStorage("expert") private var expert = false
    var body: some Scene {
        Window("Stem Studio", id: "studio") {
            Workspace(studio: studio, expert: $expert)
                .onOpenURL { studio.add([$0]) }
                .onAppear { studio.refresh() }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                    if studio.catalog?.models.isEmpty == true { studio.refresh() }
                }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    if studio.busy { studio.cancel() }
                }
        }
        .defaultSize(width: 780, height: 640)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Add Audio…") { studio.choose() }.keyboardShortcut("o").disabled(studio.busy)
                Button("Choose Output Folder…") { studio.choose(folder: true) }
                    .keyboardShortcut("o", modifiers: [.command, .shift]).disabled(studio.busy)
            }
            CommandMenu("Separation") {
                Toggle("Expert Mode", isOn: $expert).keyboardShortcut("e").disabled(studio.busy)
                Button("Refresh Models") { studio.refresh() }.keyboardShortcut("r").disabled(studio.busy)
                Button("Open Full UVR Workspace") { studio.fullWorkspace() }.disabled(studio.busy)
            }
        }
    }
}

struct Workspace: View {
    @ObservedObject var studio: Studio
    @Binding var expert: Bool
    @State private var hovering = false
    @State private var showLog = false
    @State private var showInstaller = false
    private var empty: Bool { studio.inputs.isEmpty }
    private var needsModel: Bool { studio.catalog != nil && studio.model == nil }
    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    HStack {
                        Text("Separate audio").font(.largeTitle.bold())
                        Spacer()
                        if !empty {
                            Button("Add files", systemImage: "plus") { studio.choose() }
                            Button("Clear") { studio.stopAudio(); studio.inputs = []; studio.outputs = []; studio.status = "" }
                        }
                    }
                    if empty { dropZone } else {
                        trackList(studio.inputs, sources: true)
                    }
                    settings
                    if !studio.outputs.isEmpty {
                        HStack {
                            Text("Your stems").font(.title2.bold())
                            Spacer()
                            Button("Show in Finder", systemImage: "folder") {
                                NSWorkspace.shared.activateFileViewerSelecting(studio.outputs)
                            }
                        }
                        trackList(studio.outputs, sources: false)
                    }
                }
                .frame(maxWidth: 840).padding(28)
                .frame(maxWidth: .infinity)
                .disabled(studio.busy)
            }
            .background(Color(nsColor: .windowBackgroundColor))
            .dropDestination(for: URL.self) { urls, _ in
                guard !studio.busy else { return false }
                studio.add(urls)
                return true
            } isTargeted: { hovering = $0 }
            .overlay { if hovering { RoundedRectangle(cornerRadius: 12).stroke(Color.accentColor, lineWidth: 3).padding(5) } }
            Divider()
            footer
        }
        .frame(minWidth: 560, minHeight: 470)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Picker("Mode", selection: $expert) {
                    Text("Basic").tag(false)
                    Text("Expert").tag(true)
                }.pickerStyle(.segmented).labelsHidden().frame(width: 170).disabled(studio.busy)
            }
        }
        .inspector(isPresented: $expert) {
            Inspector(studio: studio).inspectorColumnWidth(min: 310, ideal: 345, max: 470)
        }
        .alert("Stem Studio", isPresented: Binding(get: { studio.failure != nil }, set: { if !$0 { studio.failure = nil } })) {
            Button("OK") { studio.failure = nil }
        } message: { Text(studio.failure ?? "") }
        .confirmationDialog("Download Inst HQ 5?", isPresented: $showInstaller, titleVisibility: .visible) {
            Button("Download 59 MB") { studio.install() }
            Button("Cancel", role: .cancel) {}
        } message: { Text("Download the vocals and instrumental model from the UVR model repository on GitHub. It stays on this Mac for offline use.") }
        .sheet(isPresented: $showLog) {
            VStack(alignment: .leading) {
                Text("Processing log").font(.title2.bold())
                ScrollView { Text(studio.log).font(.system(.body, design: .monospaced)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
                HStack { Spacer(); Button("Done") { showLog = false }.keyboardShortcut(.defaultAction) }
            }.padding(24).frame(width: 560, height: 370)
        }
    }

    private var dropZone: some View {
        Button { studio.choose() } label: {
            VStack(spacing: 10) {
                Image(systemName: "waveform.badge.plus").font(.system(size: 42, weight: .medium))
                    .foregroundStyle(.teal, .indigo).padding(.bottom, 4)
                Text("Drop audio here").font(.title2.bold())
                Text("Add one song or a whole batch").foregroundStyle(.secondary)
                Text("Choose files…").fontWeight(.medium).foregroundStyle(Color.accentColor).padding(.top, 4)
            }.frame(maxWidth: .infinity, minHeight: 188)
                .background(LinearGradient(colors: [.teal.opacity(0.10), .indigo.opacity(0.065)], startPoint: .topLeading, endPoint: .bottomTrailing), in: RoundedRectangle(cornerRadius: 16))
                .overlay { RoundedRectangle(cornerRadius: 16).stroke(.secondary.opacity(0.4), style: StrokeStyle(lineWidth: 1, dash: [6, 5])) }
                .contentShape(Rectangle())
        }.buttonStyle(.plain)
    }

    private func trackList(_ urls: [URL], sources: Bool) -> some View {
        VStack(spacing: 0) {
            ForEach(urls, id: \.self) { url in
                HStack(spacing: 14) {
                    Button { studio.listen(url) } label: {
                        Image(systemName: studio.playing == url ? "stop.circle.fill" : "play.circle.fill")
                            .font(.title).foregroundStyle(Color.accentColor)
                    }.buttonStyle(.plain).help(studio.playing == url ? "Stop" : "Play " + url.lastPathComponent)
                    VStack(alignment: .leading, spacing: 5) {
                        Text(url.lastPathComponent).fontWeight(.medium).lineLimit(1).truncationMode(.middle).help(url.path)
                        Waveform(url: url).frame(height: 32)
                    }
                    if sources {
                        Button {
                            if studio.playing == url { studio.stopAudio() }
                            studio.inputs.removeAll { $0 == url }
                        } label: { Image(systemName: "xmark.circle") }.buttonStyle(.plain).help("Remove from queue")
                    } else {
                        Button { NSWorkspace.shared.activateFileViewerSelecting([url]) } label: {
                            Image(systemName: "magnifyingglass")
                        }.buttonStyle(.plain).help("Reveal in Finder")
                    }
                }.padding(14)
                if url != urls.last { Divider() }
            }
        }.background(.background, in: RoundedRectangle(cornerRadius: 12))
    }

    private var settings: some View {
        VStack(spacing: 13) {
            HStack {
                Label("Model", systemImage: "square.stack.3d.up").foregroundStyle(.secondary)
                Spacer()
                if needsModel {
                    Text("Vocals + instrumental").foregroundStyle(.secondary)
                    Button("Get Inst HQ 5…") { showInstaller = true }
                } else if let catalog = studio.catalog {
                    Picker("Model", selection: $studio.modelID) {
                        ForEach(catalog.models) { model in Text(model.name + " · " + model.family).tag(model.id) }
                    }.labelsHidden().frame(maxWidth: 320)
                }
                Menu {
                    Button("Refresh Models") { studio.refresh() }
                    Button("Open Full UVR Workspace…") { studio.fullWorkspace() }
                    if let folder = studio.catalog?.folder {
                        Button("Show Models in Finder") { NSWorkspace.shared.open(URL(fileURLWithPath: folder)) }
                    }
                } label: { Image(systemName: "ellipsis.circle") }.menuStyle(.borderlessButton).fixedSize().help("Manage models")
            }
            if studio.model?.file == Studio.starter {
                Divider()
                HStack {
                    Label("Keep", systemImage: "music.mic").foregroundStyle(.secondary)
                    Spacer()
                    Picker("Keep", selection: $studio.stems) {
                        ForEach(["Both", "Vocals", "Instrumental"], id: \.self) { Text($0) }
                    }.labelsHidden().pickerStyle(.segmented).frame(width: 275)
                }
            }
            Divider()
            HStack {
                Label("Format", systemImage: "waveform").foregroundStyle(.secondary)
                Spacer()
                Picker("Format", selection: $studio.format) {
                    ForEach(["WAV","FLAC","MP3"], id: \.self) { Text($0) }
                }.labelsHidden().pickerStyle(.segmented).frame(width: 205)
            }
            Divider()
            HStack {
                Label("Save to", systemImage: "folder").foregroundStyle(.secondary)
                Spacer()
                Text(studio.output.path(percentEncoded: false).replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                    .lineLimit(1).truncationMode(.middle).help(studio.output.path)
                Button("Choose…") { studio.choose(folder: true) }
            }
        }.padding(18).background(.background, in: RoundedRectangle(cornerRadius: 12))
    }

    private var footer: some View {
        HStack(spacing: 12) {
            if studio.busy {
                if studio.progress > 0 { ProgressView(value: studio.progress, total: 100).frame(width: 110) }
                else { ProgressView().controlSize(.small) }
            }
            if !studio.log.isEmpty {
                Button { showLog = true } label: { Image(systemName: "text.alignleft") }.help("Processing log")
            }
            Text(studio.status.isEmpty ? (needsModel ? "Download a model to get started" : "Processed locally on this Mac") : studio.status)
                .lineLimit(2).foregroundStyle(.secondary)
            Spacer()
            if studio.busy {
                Button("Stop") { studio.cancel() }.disabled(studio.cancelling)
            } else {
                Button("Separate", systemImage: "waveform.path") { studio.separate(expert: expert) }
                    .buttonStyle(.borderedProminent).controlSize(.large).keyboardShortcut(.return, modifiers: .command)
                    .disabled(empty || studio.model == nil || (expert && studio.invalid != nil))
            }
        }.padding(.horizontal, 26).frame(height: 72)
    }
}

struct Waveform: View {
    let url: URL
    @State private var peaks = [Float]()
    var body: some View {
        Canvas { context, size in
            var path = Path()
            let step = size.width / CGFloat(max(peaks.count, 1))
            for (i, peak) in peaks.enumerated() {
                let x = (CGFloat(i) + 0.5) * step
                let h = max(1, CGFloat(peak) * size.height / 2)
                path.move(to: CGPoint(x: x, y: size.height / 2 - h))
                path.addLine(to: CGPoint(x: x, y: size.height / 2 + h))
            }
            context.stroke(path, with: .linearGradient(Gradient(colors: [.teal, .indigo]), startPoint: .zero, endPoint: CGPoint(x: size.width, y: 0)), lineWidth: max(1, step * 0.6))
        }.task(id: url) {
            peaks = await Task.detached(priority: .utility) { Self.read(url) }.value
        }
    }

    nonisolated private static func read(_ url: URL) -> [Float] {
        guard let file = try? AVAudioFile(forReading: url), file.length > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 1024) else { return [] }
        var values = [Float]()
        for i in 0..<150 {
            file.framePosition = file.length * Int64(i) / 150
            guard (try? file.read(into: buffer, frameCount: 1024)) != nil, let channels = buffer.floatChannelData else { break }
            let samples = UnsafeBufferPointer(start: channels[0], count: Int(buffer.frameLength))
            values.append(samples.reduce(Float.zero) { max($0, abs($1)) })
        }
        let peak = max(values.max() ?? 0, 0.001)
        return values.map { sqrt($0 / peak) }
    }
}

import SwiftUI

struct Inspector: View {
    @ObservedObject var studio: Studio
    @State private var search = ""
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Expert settings").font(.headline)
                Spacer()
                Button("Reset") { studio.values = [:] }.disabled(studio.values.isEmpty)
            }.padding(.bottom, 10)
            TextField("Filter settings", text: $search)
                .textFieldStyle(.roundedBorder)
            if let invalid = studio.invalid {
                Text("Check " + invalid.title).foregroundStyle(.red).padding(.top, 8)
            }
            Form {
                ForEach(studio.groups, id: \.self) { group in
                    let options = (studio.catalog?.groups[group] ?? []).filter {
                        if studio.model?.file == Studio.starter && $0.key.contains("_stem_only") { return false }
                        if studio.model?.file == Studio.band && Studio.bandOverrides.contains($0.key) { return false }
                        return search.isEmpty || $0.title.localizedCaseInsensitiveContains(search) || $0.key.localizedCaseInsensitiveContains(search)
                    }
                    if !options.isEmpty {
                        Section(group == studio.model?.method ? (studio.model?.family ?? group) : group) {
                            ForEach(options) { option in
                                field(option).help(option.key + " · Default " + option.initial)
                            }
                        }
                    }
                }
            }.formStyle(.grouped).scrollContentBackground(.hidden).padding(.horizontal, -16)
            Divider()
            Button("Open full UVR workspace…") { studio.fullWorkspace() }.padding(.top, 12)
            Text("Ensembles, model downloads and audio tools").font(.caption).foregroundStyle(.secondary).padding(.top, 4)
        }.padding(16).disabled(studio.busy)
    }

    @ViewBuilder private func field(_ option: Option) -> some View {
        let value = Binding<String>(
            get: { studio.values[option.key] ?? option.initial },
            set: { v in
                studio.values[option.key] = v == option.initial ? nil : v
                if v == "True", option.key.contains("_stem_only") {
                    let primary = option.key.contains("primary")
                    let other = option.key.replacingOccurrences(of: primary ? "primary" : "secondary", with: primary ? "secondary" : "primary")
                    studio.values[other] = nil
                }
            })
        if option.toggle {
            Toggle(option.title, isOn: Binding(get: { value.wrappedValue == "True" }, set: { value.wrappedValue = $0 ? "True" : "False" }))
        } else if !option.choices.isEmpty {
            VStack(alignment: .leading) {
                Text(option.title)
                Picker(option.title, selection: value) {
                    ForEach(option.choices, id: \.self) { Text($0) }
                }.labelsHidden()
            }
        } else if option.key.hasSuffix("_secondary_model") || option.key == "demucs_pre_proc_model" || option.key == "set_vocal_splitter" {
            VStack(alignment: .leading) {
                Text(option.title)
                Picker(option.title, selection: value) {
                    Text("None").tag(option.initial)
                    ForEach(studio.catalog?.models ?? []) { model in
                        Text(model.name).tag((["mdx":"MDX-Net", "vr":"VR Arc", "demucs":"Demucs"][model.method] ?? model.family) + ": " + model.name)
                    }
                }.labelsHidden()
            }
        } else {
            VStack(alignment: .leading, spacing: 4) {
                Text(option.title)
                TextField(option.initial, text: value).textFieldStyle(.roundedBorder).labelsHidden()
                if !option.valid(value.wrappedValue) {
                    if let limits = option.limits {
                        Text("Use \(limits[0].formatted())–\(limits[1].formatted()) or \(option.initial)").foregroundStyle(.red).font(.caption)
                    } else { Text("Check this value").foregroundStyle(.red).font(.caption) }
                }
            }
        }
    }
}

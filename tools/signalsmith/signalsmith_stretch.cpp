// UVR's Signalsmith engine: a small command line program around Signalsmith Stretch 1.4.0
// (https://github.com/Signalsmith-Audio/signalsmith-stretch, MIT, Geraint Luff / Signalsmith Audio Ltd)
// and its Linear library 0.6.4 (MIT). UVR starts it the way it starts Rubber Band (uvr6/audio/signalsmith.py).
//
//   signalsmith_stretch in.f32 out.f32 channels samplerate time_ratio semitones [--cheaper] [--formant]
//   signalsmith_stretch --version
//
// The files are raw interleaved float32. time_ratio is how many times longer the result is. --cheaper
// is the library's quicker preset, --formant keeps the formants where they were when the pitch moves.
// The whole file goes through the library's exact(), so the result has exactly round(frames * ratio)
// frames. Exit codes: 0 done, 2 usage, 3 cannot read, 4 too short for the stretcher, 5 cannot write.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "signalsmith-stretch/signalsmith-stretch.h"

int main(int argc, char *argv[]) {
	if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
		std::printf("signalsmith_stretch for UVR 1.0 (Signalsmith Stretch 1.4.0, Linear 0.6.4)\n");
		return 0;
	}
	if (argc < 7) {
		std::fprintf(stderr, "usage: signalsmith_stretch in.f32 out.f32 channels samplerate time_ratio semitones [--cheaper] [--formant]\n");
		return 2;
	}
	int channels = std::atoi(argv[3]);
	double rate = std::atof(argv[4]), time = std::atof(argv[5]), semitones = std::atof(argv[6]);
	bool cheaper = false, formant = false;
	for (int i = 7; i < argc; ++i) {
		if (std::strcmp(argv[i], "--cheaper") == 0) cheaper = true;
		else if (std::strcmp(argv[i], "--formant") == 0) formant = true;
		else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
	}
	if (channels < 1 || channels > 64 || !(rate >= 1000.0) || !(time > 0.0) || !std::isfinite(time) || !std::isfinite(semitones)) {
		std::fprintf(stderr, "bad arguments\n");
		return 2;
	}
	FILE *f = std::fopen(argv[1], "rb");
	if (!f) { std::fprintf(stderr, "cannot read the input\n"); return 3; }
	std::fseek(f, 0, SEEK_END);
	long long bytes =
#ifdef _WIN32
		_ftelli64(f);
#else
		ftello(f);
#endif
	std::fseek(f, 0, SEEK_SET);
	if (bytes < 0) { std::fprintf(stderr, "cannot read the input\n"); return 3; }
	size_t frames = size_t(bytes)/sizeof(float)/size_t(channels);
	double wanted = std::llround(double(frames)*time);
	if (frames < 1 || wanted < 1 || frames > 2000000000u || wanted > 2000000000.0) {
		std::fprintf(stderr, "too short or too long for the stretcher\n");
		return 4;
	}
	size_t outFrames = size_t(wanted);
	size_t count = size_t(channels);
	std::vector<std::vector<float>> in, out;
	in.assign(count, std::vector<float>(frames, 0.0f));
	out.assign(count, std::vector<float>(outFrames, 0.0f));
	{
		std::vector<float> inter(frames*size_t(channels));
		if (std::fread(inter.data(), sizeof(float), inter.size(), f) != inter.size()) { std::fprintf(stderr, "short read\n"); return 3; }
		for (size_t i = 0; i < frames; ++i) for (int c = 0; c < channels; ++c) in[size_t(c)][i] = inter[i*size_t(channels) + size_t(c)];
	}
	std::fclose(f);
	std::fprintf(stderr, "10%%\n");
	std::fflush(stderr);
	signalsmith::stretch::SignalsmithStretch<float> stretch;
	if (cheaper) stretch.presetCheaper(channels, float(rate));
	else stretch.presetDefault(channels, float(rate));
	stretch.setTransposeSemitones(float(semitones), float(8000.0/rate));
	if (formant && semitones != 0.0) stretch.setFormantFactor(1.0f, true);
	if (!stretch.exact(in, int(frames), out, int(outFrames))) { std::fprintf(stderr, "too short for the stretcher\n"); return 4; }
	std::fprintf(stderr, "90%%\n");
	std::fflush(stderr);
	FILE *g = std::fopen(argv[2], "wb");
	if (!g) { std::fprintf(stderr, "cannot write the output\n"); return 5; }
	{
		std::vector<float> inter(outFrames*size_t(channels));
		for (size_t i = 0; i < outFrames; ++i) for (int c = 0; c < channels; ++c) inter[i*size_t(channels) + size_t(c)] = out[size_t(c)][i];
		if (std::fwrite(inter.data(), sizeof(float), inter.size(), g) != inter.size()) { std::fclose(g); std::fprintf(stderr, "cannot write the output\n"); return 5; }
	}
	if (std::fclose(g) != 0) { std::fprintf(stderr, "cannot write the output\n"); return 5; }
	return 0;
}

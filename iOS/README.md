# Stem Studio for iPhone and iPad

This SwiftUI target runs Inst HQ 5 and HTDemucs locally with Core ML and Accelerate on iOS and iPadOS 17 or later. Imported files stay on the device until you share them. The models are prepared once on the build Mac. The app needs neither a Python runtime nor a server.

## Build

From the repository root on an Apple Silicon Mac with Xcode, use a separate Python 3.12 environment for model conversion.

```sh
uv venv --python 3.12 build/mobile-env
uv pip install --python build/mobile-env/bin/python coremltools==9.0 onnx2pytorch==0.6.0 onnx torch torchvision numpy==2.3.5 einops julius
build/mobile-env/bin/python iOS/prepare_model.py
build/mobile-env/bin/python -m iOS.prepare_demucs
open iOS/StemStudio.xcodeproj
```

Each script downloads its desktop model, checks its SHA-256 digest and generates an ignored package in `iOS/Generated`. To reuse a local checkpoint, pass its ONNX (Inst HQ 5) or TH (HTDemucs) path as the first argument. The compiled app contains model weights. Review the models' redistribution terms before distributing a build. Select the StemStudio scheme and an iPhone or iPad simulator, then run. For physical hardware, choose a signing team and a unique bundle identifier. Regenerate the project with `(cd iOS && xcodegen generate)` after changes to the project specification.

## Use

- Select **2 stems** for vocals and instrumental or **6 stems** for vocals, drums, bass, guitar, piano and other. The app remembers your choice. Six-stem processing uses overlapping 3.7-second windows and may sound different from the desktop model. Other includes the residual so the default mix reconstructs the original.
- **Choose audio** imports a readable, unprotected song from Files. **Try the demo** synthesizes a short track and runs the same separator. Keep the app open during processing.
- **Open existing stems** imports 2–12 aligned audio files from one song. Select the six WAVs from a desktop Demucs export to mix separate instruments.
- Adjust mute, solo, levels and playback position. **Expert** adds pan, master level and individual stem sharing. Tap Pan to center a channel. **Export mix** renders a stereo float WAV, then **Share WAV** offers Files and other share destinations.
- Projects retain the stems locally. Fader settings last until you leave the mix. Long-press a saved mix to delete it. Imports leave the source files untouched. A minute of stereo 44.1 kHz float audio takes about 21 MB per stem. Allow additional space for the converted source and export.
- **Stream YouTube** searches by song or artist and accepts individual YouTube and YouTube Music links. Choose two or six stems and tap a result. Playback begins after buffering. Mute, solo and adjust levels while listening. Expert adds pan and master gain. Stop or go back to return to results. Backgrounding the app ends playback.
- Only use public videos you have permission to process. This supports on-demand stereo 44.1 kHz AAC streams. Live broadcasts, sign-in, protected media, seeking and stream export are unsupported. Searches and media requests go to YouTube and its delivery network. The app uses [YouTubeKit](https://github.com/alexeichhorn/YouTubeKit) with local extraction only. No desktop helper is required. Changes to YouTube can interrupt search or playback.
- Short compressed fragments are decoded through temporary files and removed after decoding. The app keeps a small playback queue and never creates a library project from a stream. Slow connections or devices may cause rebuffering.

## Reconstruct a sample on the Mac

Use a test file longer than six seconds to exercise overlap. Choose an empty output folder. The smoke test writes a converted source and the selected stems and checks their lengths and sample reconstruction.

```sh
mkdir -p build
xcrun coremlcompiler compile iOS/Generated/InstHQ5.mlpackage build/
xcrun coremlcompiler compile iOS/Generated/Demucs6.mlpackage build/
swiftc -O -parse-as-library iOS/Sources/Separator.swift iOS/Tests/Smoke.swift -o build/mobile-smoke
build/mobile-smoke song.wav build/InstHQ5.mlmodelc "$(mktemp -d)"
build/mobile-smoke song.wav build/Demucs6.mlmodelc "$(mktemp -d)" six
```

To check six-channel import and solo export, pass exactly six aligned WAVs from one desktop Demucs project. The test removes its own temporary project after rendering.

```sh
swiftc -parse-as-library iOS/Sources/Projects.swift iOS/Sources/Separator.swift iOS/Sources/Mixer.swift iOS/Tests/ImportSmoke.swift -o build/import-smoke
CFFIXED_USER_HOME="$(mktemp -d)" build/import-smoke /path/to/six-stems/*.wav
```

## Test streaming on the Mac

This offline check uses FFmpeg to synthesize a fragmented AAC file. It tests link validation and search parsing, splits the input across arbitrary network boundaries and compares both channels against continuous decoding.

```sh
mkdir -p build
ffmpeg -v error -f lavfi -i 'sine=frequency=445:sample_rate=44100:duration=14' -ac 2 -c:a aac -movflags +empty_moov+default_base_moof -frag_duration 4000000 -f mp4 build/yt-fixture.m4a
swiftc -O -parse-as-library iOS/Sources/{Separator,YouTube,YouTubeAudio}.swift iOS/Tests/YouTubeSmoke.swift -o build/yt-test
build/yt-test build/yt-fixture.m4a
```

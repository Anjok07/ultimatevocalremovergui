# Stem Studio for iPhone and iPad

This SwiftUI target runs Inst HQ 5 locally with Core ML and Accelerate on iOS and iPadOS 17 or later. Audio stays on the device until you share it. The model is prepared once on the build Mac. The app needs neither a Python runtime nor a server.

## Build

From the repository root on an Apple Silicon Mac with Xcode, use a separate Python 3.12 environment for model conversion.

```sh
uv venv --python 3.12 build/mobile-env
uv pip install --python build/mobile-env/bin/python coremltools==9.0 onnx2pytorch==0.6.0 onnx torch torchvision
build/mobile-env/bin/python iOS/prepare_model.py
open iOS/StemStudio.xcodeproj
```

The script downloads the desktop Inst HQ 5 model, checks its SHA-256 digest and generates the ignored package in `iOS/Generated`. To reuse a local checkpoint, pass its ONNX path as the first argument. The compiled app contains model weights. Review the model's redistribution terms before distributing a build. Select the StemStudio scheme and an iPhone or iPad simulator, then run. For physical hardware, choose a signing team and a unique bundle identifier. Regenerate the project with `(cd iOS && xcodegen generate)` after changes to the project specification.

## Use

- **Choose audio** imports a readable, unprotected song from Files. **Try the demo** synthesizes a short track and runs the same separator. Keep the app open during processing.
- **Open existing stems** imports 2–12 aligned audio files from one song. Select the six WAVs from a desktop Demucs export to mix separate instruments. The mobile model itself produces vocals and instrumental only.
- Adjust mute, solo, levels and playback position. **Expert** adds pan, master level and individual stem sharing. Tap Pan to center a channel. **Export mix** renders a stereo float WAV, then **Share WAV** offers Files and other share destinations.
- Projects retain the stems locally. Fader settings last until you leave the mix. Long-press a saved mix to delete it. Imports leave the source files untouched. A minute of stereo 44.1 kHz float audio takes about 21 MB per stem. Allow additional space for the converted source and export.
- Desktop streaming, song services, Python model selection and six-stem inference are outside this first mobile version.

## Reconstruct a sample on the Mac

Use a test file longer than six seconds to exercise overlap. Choose an empty output folder. The smoke test writes a converted source and two stems and checks their lengths and sample reconstruction.

```sh
mkdir -p build
xcrun coremlcompiler compile iOS/Generated/InstHQ5.mlpackage build/
swiftc -O -parse-as-library iOS/Sources/Separator.swift iOS/Tests/Smoke.swift -o build/mobile-smoke
build/mobile-smoke song.wav build/InstHQ5.mlmodelc "$(mktemp -d)"
```

To check six-channel import and solo export, pass exactly six aligned WAVs from one desktop Demucs project. The test removes its own temporary project after rendering.

```sh
swiftc -parse-as-library iOS/Sources/Projects.swift iOS/Sources/Separator.swift iOS/Sources/Mixer.swift iOS/Tests/ImportSmoke.swift -o build/import-smoke
CFFIXED_USER_HOME="$(mktemp -d)" build/import-smoke /path/to/six-stems/*.wav
```

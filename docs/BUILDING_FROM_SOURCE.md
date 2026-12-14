# Running UVR6 From Source

This page is for developers. You don't need any of this to use UVR6. The installers already include everything.

1. Install Python 3.11 or newer (64-bit).
2. Download this repository and extract it.
3. From the extracted folder, install the base requirements plus exactly one flavor for your graphics card:

```
pip install -r requirements/base.txt -r requirements/cuda.txt          # NVIDIA RTX 20 series and newer, GTX 16 series (CUDA 12.8, driver 570 or newer)
pip install -r requirements/base.txt -r requirements/cuda13.txt        # NVIDIA with a CUDA 13 driver (580 or newer)
pip install --no-cache-dir -r requirements/base.txt -r requirements/rocm-windows.txt  # AMD Radeon RX 7000 and RX 9000 on Windows (Python 3.12, AMD driver 26.2.2 or newer)
pip install -r requirements/base.txt -r requirements/directml.txt      # Older AMD Radeon and Intel Arc on Windows (Python 3.12 at most)
pip install -r requirements/base.txt -r requirements/cpu.txt           # No supported graphics card
```

4. Start UVR6:

```
python run_uvr6.py
```

Please Note:
- Each flavor pins a specific build of torch on purpose. Please don't upgrade torch on your own: an unlabelled torch from PyPI is a CPU only build on Windows, and UVR would quietly run on the processor.
- FFmpeg is optional. Without it, UVR6 still reads WAV, FLAC, OGG, AIFF and MP3. MP3 export and every other format need FFmpeg on the PATH or next to the application.
- Time Stretch and Change Pitch need the Rubber Band command line tool (`rubberband`) on the PATH or next to the application. You can get it from [breakfastquay.com](https://breakfastquay.com/rubberband/).
- The Signalsmith engine is a small program of UVR's own. Its source and build scripts are in `tools/signalsmith`. Without it, UVR uses Rubber Band and says so in the console.
- To use the models you already have from UVR5, point UVR6 at your UVR5 `models` folder: `python run_uvr6.py --models-dir "path\to\UVR5\models"`. Every model, alias, preset and model setting is picked up without changes.

## macOS on Apple Silicon

Use a native arm64 Python. The following commands use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run them at the repository root.

```sh
uv venv --python 3.12
uv pip install -r requirements/base.txt -r requirements/macos.txt
.venv/bin/python run_uvr6.py
```

To build a local app that opens from Finder, quit the source app and run these commands. Rebuilding replaces the previous output of this build in `dist`.

```sh
uv pip install 'pyinstaller>=6.16,<7'
.venv/bin/python -m PyInstaller --noconfirm tools/macos/UVR.spec
open "dist/Ultimate Vocal Remover.app"
```

The `.app` is self-contained for basic separation. It is ad-hoc signed for local testing. It has no Developer ID signature, notarization or bundled model weights. Intel Macs are untested. The current PyTorch requirements target Apple Silicon.

1. Choose **Models → Download Center** to get a model such as UVR-MDX-NET Inst HQ 5, or **Install Model** to import a local model. The download button is available after the connection check succeeds.
2. Drag audio onto the app icon or press **⌘O** to select input. Choose the output folder with **⇧⌘O**.
3. Choose the model and stems, then press **⌘Return** to start. GPU Conversion uses Metal (MPS) where supported. Turn it off in Run Options to use the CPU. Open Finished Results with **⌘R**.

Settings and logs live in `~/Library/Application Support/UVR`. The app stores models in the `models` subfolder. **Models → Open Models Folder** opens it in Finder. Source runs retain an existing checkout-level `models` folder. Both the GUI and CLI accept `--models-dir` or `UVR_MODELS_DIR` to override the default.

For extra formats, MP3 export and Rubber Band time and pitch tools, install the external programs with `brew install ffmpeg rubberband`. The Finder app checks Homebrew's standard binary directories.

To run the desktop integration tests with the virtual environment, use `.venv/bin/python -m unittest discover -s tests -v`.

### Stem Studio with SwiftUI

The native interface targets Apple Silicon and macOS 14 or newer. Use the Python environment above and a Swift 6 toolchain with the macOS SDK. From the repository root, build and launch the app with

```sh
uv pip install 'pyinstaller>=6.16,<7'
macOS/build.sh
open "dist/Stem Studio.app"
```

The build produces a locally signed app with the UVR engine and full desktop workspace inside it. The model library is shared with the desktop app. For Swift-only iterations, reuse the helper with `macOS/build.sh "build/native/Ultimate Vocal Remover.app"`. Rebuild without the argument after Python changes.

- **Basic** opens audio from Finder, drag and drop, or ⌘O. Choose **Get Inst HQ 5** on a fresh install to download the 59 MB model from GitHub. The app verifies the SHA-256 checksum before installing. This model offers **Both**, **Vocals** and **Instrumental**. Other models use their default stems.
- Choose WAV, FLAC or MP3, then press ⌘Return. Each run writes a new timestamped folder under the chosen destination. Play a stem or reveal the exported files in Finder. Playback and waveform previews depend on AVFoundation format support.
- **Expert** (⌘E) adds searchable processing, model, stem and export settings. Edits last for the session. Basic ignores Expert overrides. The app remembers the mode. **Reset** clears all Expert overrides.
- **Open full UVR workspace** opens the bundled PySide6 interface for ensembles, the full Download Center, Audio Tools and mixing. Use ⌘R in Stem Studio to refresh installed models. The two interfaces share models and have separate run settings.

To exercise both modes with the packaged helper, install Inst HQ 5 first. Use a WAV longer than one second. The smoke test writes full stems and a one-second vocal sample into separate output folders.

```sh
swiftc -swift-version 6 -parse-as-library macOS/Sources/Studio.swift macOS/Tests/Smoke.swift -o build/studio-smoke
build/studio-smoke "$PWD/dist/Stem Studio.app" "$PWD/song.wav" "$PWD/build/sample-output"
```

#### Choose songs from Apple Music and Spotify

Choose **Apple Music → Purchased** and allow Music library access if prompted. Search by album, artist or title, select a **Local** track, then click **Add song**. The filter uses the purchase information in your Mac’s Music library. Clear **Purchased only** to include imported audio. For missing purchases, open Music, choose **Account → Purchased** or **Family Purchases**, download the album, then click **Refresh** in Stem Studio.

You can also drop a public Apple Music or Spotify song link into the workspace or paste it into the corresponding picker. **Look up** sends the song identifier to the service for metadata and fills in the library search. **Use current Spotify track** reads the track details from the running Spotify Mac app and may request Automation access. Check the recording and select your copy from the library or Finder.

Separation requires an unprotected local file. Subscription downloads and streams cannot supply the audio. Choose **Instrumental** with Inst HQ 5 to remove vocals, or use the instrument mixer below.

Run the picker smoke test with a local WAV or AAC file and an internet connection. It queries both public metadata services without opening your library.

```sh
swiftc -swift-version 6 -target arm64-apple-macosx14.0 -parse-as-library macOS/Sources/Studio.swift macOS/Sources/SongSource.swift macOS/Tests/SongSourceSmoke.swift -o build/song-source-smoke
build/song-source-smoke "$PWD/song.wav"
```

#### Stream mixer

Choose **Stream…** on the setup screen and install **Demucs 6** if prompted. Choose **Search YouTube**, enter a song title or artist and press Return. The app sends your query through yt-dlp only when you submit it. Choose from up to 12 videos by title, channel and duration, then click **Start stream**. You can also paste a direct HTTPS MP3 stream or an individual YouTube or YouTube Music link. Only use sources you have permission to access and process. Direct MP3 input also supports loopback HTTP. Playlist pages, direct HLS links, Apple Music and Spotify subscription links are unsupported.

YouTube support is optional. Install current external tools with `brew install yt-dlp ffmpeg deno`. Stem Studio searches the standard Homebrew paths and `~/.local/bin`. **Choose tools folder…** adds a trusted directory ahead of those paths. **Use defaults** clears that choice. If Deno is unavailable, the app can use a supported Node.js installation in these paths. Update the tools independently if extraction stops working.

For playback, the app sends only the video ID in a canonical watch link to yt-dlp. It ignores playlist and tracking parameters, local yt-dlp configuration and plugins. No browser cookies or sign-in are requested. FFmpeg decodes the pipe to stereo PCM for Demucs. Private, protected or restricted videos may be unavailable.

The stream mixer uses six-second windows with a half-second crossfade. Allow time for model loading, decoding and two buffered blocks (about 12 seconds of source audio). **Mute**, **Solo**, level and pan take effect during playback. Mute Vocals to hear the backing track. Playback may rebuffer if the connection or inference falls behind. **Stop** or closing the sheet ends the stream. The app keeps audio in memory and does not save a recording. Use the file mixer for seeking and export.

After updating the macOS requirements, rebuild the Python helper with `macOS/build.sh`. To test playback silently, install Demucs 6 and supply a 30-second constant 128 kbps MP3. The fixture serves only that track on loopback at listening speed.

```sh
swiftc -swift-version 6 -target arm64-apple-macosx14.0 -parse-as-library macOS/Sources/Studio.swift macOS/Sources/LiveStream.swift macOS/Sources/YouTube.swift macOS/Tests/StreamSmoke.swift -o build/stream-smoke
python macOS/Tests/StreamFixture.py build/stream-smoke "dist/Stem Studio.app" song.mp3
# Exercise real yt-dlp and FFmpeg against a local WebM fixture (append `--hls` to test HLS). Both tools must be on PATH.
python macOS/Tests/YouTubeFixture.py build/stream-smoke "dist/Stem Studio.app" song.mp3
```

To test live search and muted playback, install Demucs 6 and supply the folder containing yt-dlp. This test requires internet access and the Blender sample to appear in YouTube results.

```sh
swiftc -swift-version 6 -target arm64-apple-macosx14.0 -parse-as-library macOS/Sources/Studio.swift macOS/Sources/LiveStream.swift macOS/Sources/YouTube.swift macOS/Tests/YouTubeSearchSmoke.swift -o build/search-smoke
build/search-smoke /opt/homebrew/bin "$PWD/dist/Stem Studio.app"
```

#### Instrument mixer

Choose **Get Demucs 6** (55 MB) or **Use Demucs 6**, add songs and click **Separate & mix**. Stem Studio verifies both downloaded files before registering the model. The six channels are vocals, drums, bass, guitar, piano and other sounds. The model estimates these groups, so instruments can bleed across channels. Choose WAV for lossless mixing.

- Press Space to play or pause. Drag the timeline to seek all channels together.
- **Mute** turns off a channel. **Solo** plays only soloed channels, with mute taking priority. Adjust each level and pan while listening. Click the pan value to center it.
- Switch between songs with the song picker. Each song keeps its own mix during the session. **Reset** restores the current song.
- **Export mix** saves a new stereo 32-bit float WAV alongside the stems and reveals it in Finder. Lower the master level if the mix is too loud. The mixdown applies no automatic limiter or normalization.
- **Setup** returns to the inputs. **Open stems** on the empty setup screen loads an existing folder of UVR files named like `1_song_(Vocals).wav`. Reopening a folder starts with the original stem levels.

The mixer smoke test downloads Demucs 6 into an isolated folder and checks transport, routing and export. Use a short stereo WAV with audible vocals, at least two seconds long.

```sh
swiftc -swift-version 6 -target arm64-apple-macosx14.0 -parse-as-library macOS/Sources/Studio.swift macOS/Sources/Mixer.swift macOS/Tests/MixerSmoke.swift -o build/mixer-smoke
UVR_USER_DATA_DIR="$PWD/build/mixer-test" build/mixer-smoke "$PWD/dist/Stem Studio.app" "$PWD/song.wav" "$PWD/build/mixer-test/out"
```

## The Command Line

From a copy of the source code, the command line tool runs through Python:

```
python -m uvr6.cli list-models
python -m uvr6.cli separate --method mdx --model "UVR-MDX-NET Inst HQ 5" --output ./stems song.wav
```

Everything in the [command line guide](COMMAND_LINE.md) works the same way there.

## Contributing

For anyone interested in the ongoing development of **Ultimate Vocal Remover**, please send us a pull request, and we will review it.

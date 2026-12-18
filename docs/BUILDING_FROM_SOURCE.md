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
pip install -r requirements/base.txt -r requirements/macos.txt         # Macs with an M1 chip or newer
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

## The Command Line

From a copy of the source code, the command line tool runs through Python:

```
python -m uvr6.cli list-models
python -m uvr6.cli separate --method mdx --model "UVR-MDX-NET Inst HQ 5" --output ./stems song.wav
```

Everything in the [command line guide](COMMAND_LINE.md) works the same way there.

## Contributing

For anyone interested in the ongoing development of **Ultimate Vocal Remover**, please send us a pull request, and we will review it.

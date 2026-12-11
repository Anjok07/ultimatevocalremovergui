# The Signalsmith engine

UVR can stretch and shift with two engines: Rubber Band, the default, and Signalsmith. The Signalsmith
engine is a small program of UVR's own, `signalsmith_stretch`, built from the official Signalsmith
Stretch source. This folder holds that source and the scripts that build it.

On Windows the program comes with the installer. Nothing to do.

On a Mac or on Linux it has to be built once. Until then UVR uses Rubber Band whenever Signalsmith is
chosen, and the console says so.

## Building it on a Mac

1. Open Terminal.

2. Make sure the Apple command line tools are installed. This asks once and takes a few minutes:

   ```
   xcode-select --install
   ```

   If it says they are already installed, go on.

3. Go to the UVR folder (the one that holds `run_uvr6.py`) and run the build script:

   ```
   cd /path/to/UVR6
   sh tools/signalsmith/build_unix.sh
   ```

4. It should end with a line like this:

   ```
   signalsmith_stretch for UVR 1.0 (Signalsmith Stretch 1.4.0, Linear 0.6.4)
   ```

   The program is now in the UVR folder, beside `run_uvr6.py`. Start UVR, open the Settings Guide,
   go to Time Stretch & Pitch and choose Signalsmith under Engine.

If the script stops with an error, copy what it printed and send it over. UVR keeps working with
Rubber Band in the meantime.

Note: the build script was written on Windows and has not been run on a Mac yet (3 December 2026).

## Building it on Windows

Run `build_windows.bat`. It needs Visual Studio 2022 with the C++ tools. The result is
`signalsmith_stretch.exe` in the UVR folder, with the C runtime linked in.

## What is in here

- `signalsmith_stretch.cpp`: UVR's program, about 80 lines around the library.
- `src/signalsmith-stretch`: Signalsmith Stretch 1.4.0 (commit a670068d), MIT, by Geraint Luff,
  Signalsmith Audio Ltd. https://github.com/Signalsmith-Audio/signalsmith-stretch
- `src/linear`: Signalsmith Linear 0.6.4 (commit de55e6a5), MIT, Signalsmith Audio.
  https://github.com/Signalsmith-Audio/linear

Both licence texts are in their folders, unchanged. Nothing in `src` was edited.

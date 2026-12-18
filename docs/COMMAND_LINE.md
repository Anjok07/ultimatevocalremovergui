# Ultimate Vocal Remover 6 on the command line

UVR6 comes with a command line version, `UVR_CLI.exe`. It sits next to `UVR.exe` in the folder UVR is installed in, and it does what the Separation and Ensemble workflows do, without opening the window. You can run it by hand in a command window, or call it from your own scripts, batch jobs and servers, the same way you would call FFmpeg or SoX.

It uses the same models, the same settings and the same processing as the window, so a song separated here sounds exactly like the same song separated in the window with the same settings.

Note: The Audio Tools (Time Stretch, Change Pitch, Align Inputs and the rest) are not on the command line yet. Only separation and ensembles are.


## Contents

1. [Getting started](#getting-started)
2. [The commands](#the-commands)
3. [Finding the right model name](#finding-the-right-model-name)
4. [Separating songs](#separating-songs)
5. [Ensembles](#ensembles)
6. [What gets saved, and how it's named](#what-gets-saved-and-how-its-named)
7. [Changing settings with --set](#changing-settings-with---set)
8. [GPU and CPU](#gpu-and-cpu)
9. [Making your model installable from Hugging Face](#making-your-model-installable-from-hugging-face)
10. [Exit codes](#exit-codes)
11. [Using it from scripts and servers](#using-it-from-scripts-and-servers)
12. [Where UVR keeps things](#where-uvr-keeps-things)
13. [Running from the source code](#running-from-the-source-code)
14. [Troubleshooting](#troubleshooting)


## Getting started

### Add UVR to the command line (PATH)

To type `UVR_CLI` in any command window, Windows needs to know where it is. Windows looks for programs in the folders listed in your PATH, so UVR can add its folder there for you. There are two ways to turn this on:

- **When you install:** tick **Add UVR to the command line (PATH)** on the installer's Additional Tasks page. It's off unless you tick it.
- **At any time:** open the Settings Guide (the wrench button), go to the **General** page, and tick **Add UVR to the command line (PATH)** under **Application**. Untick it to take UVR off your PATH again.

A few things to know:

- It only changes your own Windows account, and it doesn't need administrator rights.
- Command windows that are already open won't see the change. Close them and open a new one.
- Updates keep the entry pointing at the right folder. Uninstalling UVR takes it off.
- UVR's folder goes at the **end** of your PATH. UVR's folder also holds its own copies of `ffmpeg.exe`, `ffprobe.exe` and `rubberband.exe`, so if you already have your own FFmpeg installed, Windows still finds yours first.

If you'd rather not change your PATH, you can always run it with its full path instead:

```bat
"C:\Users\<you>\AppData\Local\Programs\Ultimate Vocal Remover 6\UVR_CLI.exe" --help
```

That is the default install folder. If you installed UVR somewhere else, use that folder.

### Check that it works

Open a new command window (Command Prompt or PowerShell) and type:

```bat
UVR_CLI --version
```

You should see something like:

```
Ultimate Vocal Remover 6 v6.0.3 (UVR6_Patch_12_17_26_06_40)
```

`UVR_CLI --help` lists the commands, and `UVR_CLI separate --help` lists every option of `separate`.


## The commands

| Command | What it does |
|---|---|
| `UVR_CLI list-models` | Lists the installed models, by architecture, with the exact names to use. |
| `UVR_CLI devices` | Shows the processing library and the graphics cards UVR can use. |
| `UVR_CLI separate ...` | Separates one or more songs, or a whole folder. |
| `UVR_CLI make-model-card ...` | For model developers: writes the `uvr.json` that lets people install your model by pasting its Hugging Face link. |
| `UVR_CLI --help` | A short summary of the commands and the exit codes. |
| `UVR_CLI --version` | The version of UVR. |

These options go **before** the command, and work with all of them:

| Option | What it does |
|---|---|
| `--models-dir FOLDER` | Use another models folder (a UVR5 models folder works as it is). |
| `--user-data-dir FOLDER` | Use another folder for the settings, the logs and the model cache. |
| `-v`, `--verbose` | Print technical details while it runs. |

For example: `UVR_CLI --models-dir "D:\UVR Models" list-models`


## Finding the right model name

Every command that uses a model needs its exact name, the same name UVR shows in the window. `list-models` prints them:

```bat
UVR_CLI list-models
```

```
VR Arc (2):
  2_HP-UVR  [known]
  vr6_soprano_drypaint  [known]
MDX-Net (14):
  4S-SCNet-Large  [known]
  BS-Rofo-SW-Fixed.ckpt  [known]
  Kim Vocal 2  [known]
  MB-Roformer-Inst-v1-E  [known]
  Reverb HQ  [known]
  UVR-MDX-NET Inst HQ 5  [known]
  bs_roformer_inst_hyperacev2.ckpt  [known]
Demucs (0):
Apollo (0):
```

- Copy the name exactly as it's printed, and put it in quotes when it has spaces: `--model "UVR-MDX-NET Inst HQ 5"`.
- Some models show their file extension (`BS-Rofo-SW-Fixed.ckpt`). That's part of the name. The file name without the extension works too.
- The heading tells you which `--method` the model belongs to. **VR Arc** is `--method vr`. **MDX-Net** is `--method mdx`, and that includes the MDX23C, Roformer and SCNet models. **Demucs** is `--method demucs`.
- **[needs setup]** means UVR doesn't know the model's settings yet. Choose it once in the window and answer the questions UVR asks. After that it works on the command line too.
- Demucs models show their version in front, like `v4 | htdemucs_ft`. The version and the bar are part of the name.

To get more models, use the Download Center in the Settings Guide. Downloads are not on the command line.


## Separating songs

The basic form is:

```bat
UVR_CLI separate --method <vr|mdx|demucs|ensemble> --model "<model name>" --output "<folder>" "<song or folder>" ...
```

`--method` and `--output` are always needed. The output folder is created if it isn't there yet.

**An MDX-Net model, one song:**

```bat
UVR_CLI separate --method mdx --model "UVR-MDX-NET Inst HQ 5" --output "D:\Stems" "D:\Songs\My Song.wav"
```

**A Roformer model, saved as FLAC:**

```bat
UVR_CLI separate --method mdx --model "MB-Roformer-Inst-v1-E" --format FLAC --output "D:\Stems" "D:\Songs\My Song.wav"
```

**A VR model on the processor instead of the graphics card:**

```bat
UVR_CLI separate --method vr --model "2_HP-UVR" --cpu --output "D:\Stems" "D:\Songs\My Song.wav"
```

**A Demucs model on a whole folder** (every audio file in it):

```bat
UVR_CLI separate --method demucs --model "v4 | htdemucs_ft" --output "D:\Stems" "D:\Songs"
```

**Several songs in one call.** List them one after another. The model is loaded once for the whole run, which is much faster than calling UVR_CLI once per song:

```bat
UVR_CLI separate --method mdx --model "Kim Vocal 2" --output "D:\Stems" "D:\Songs\One.wav" "D:\Songs\Two.flac" "D:\Songs\Three.mp3"
```

### All the options of separate

| Option | What it does |
|---|---|
| `--method` | `vr`, `mdx`, `demucs` or `ensemble`. Needed. |
| `--model NAME` | The model to use, from `list-models`. For an ensemble, give it once per model. Without it, the model saved in the window's settings is used. |
| `--output FOLDER` | Where the stems are saved. Needed. |
| `--format` | `WAV`, `FLAC` or `MP3`. Without it, the format saved in the window's settings is used. |
| `--cpu` | Process on the processor, not the graphics card. |
| `--defaults` | Start from UVR's default settings instead of your saved ones. Recommended for scripts (see below). |
| `--set KEY=VALUE` | Change any setting for this run only. See [Changing settings with --set](#changing-settings-with---set). |
| `--stem-pair` | For ensembles: which stems to combine. |
| `--algorithm` | For ensembles: how to combine them. |
| `--weight "MODEL=N"` | For ensembles: how many times a model counts in an average. See [Model Weights](#model-weights). |
| `--timings` | Print how long each stage took at the end. |

### Your saved settings, or the defaults

By default, a run uses the settings you saved in the window: the same output format, the same model options, the same GPU choice. That's handy when you set things up in the window first and then run them on many files.

For scripts and servers, add `--defaults`. The run then starts from UVR's own defaults and only what you put on the command line changes them, so it does the same thing every time, whatever someone changed in the window since.


## Ensembles

An ensemble runs several models on the same song and combines their results. Give each model with its architecture in front, and the separator `: ` (a colon and a space):

```bat
UVR_CLI separate --method ensemble --model "MDX-Net: UVR-MDX-NET Inst HQ 5" --model "MDX-Net: Kim Vocal 2" --model "VR Arc: 2_HP-UVR" --output "D:\Stems" "D:\Songs\My Song.wav"
```

The architecture names are the headings `list-models` prints: `VR Arc`, `MDX-Net` and `Demucs`. An ensemble needs at least two models.

### Stem pair

`--stem-pair` says which stems the ensemble combines. Without it, it's `Vocals/Instrumental`.

| Stem pair | What it combines |
|---|---|
| `Vocals/Instrumental` | The vocals and the instrumental (the default). |
| `Other/No Other` | The "other" stem and everything else. |
| `Drums/No Drums` | The drums and everything else. |
| `Bass/No Bass` | The bass and everything else. |
| `4 Stem Ensemble` | Vocals, drums, bass and other, each combined on its own. For Demucs and other four stem models. |
| `Multi-stem Ensemble` | Any models: every stem the chosen models have in common. |

### Algorithm

`--algorithm` says how the results are combined. The algorithms are: `Max Spec`, `Min Spec`, `Median Spec`, `Average Spec`, `Max Wave`, `Min Wave`, `Median Wave` and `Average`.

- **For a stem pair**, give two algorithms joined by a slash. The first is used for the stem on the left of the pair, the second for the stem on the right. The default is `Max Spec/Min Spec`: the vocals keep everything any model heard, and the instrumental keeps only what every model agreed on.
- **For 4 Stem Ensemble and Multi-stem Ensemble**, give one algorithm. The default is `Max Spec`.

```bat
UVR_CLI separate --method ensemble --algorithm "Average/Average" --model "MDX-Net: UVR-MDX-NET Inst HQ 5" --model "MDX-Net: Kim Vocal 2" --output "D:\Stems" "D:\Songs\My Song.wav"
```

```bat
UVR_CLI separate --method ensemble --stem-pair "4 Stem Ensemble" --algorithm "Average" --model "Demucs: v4 | htdemucs_ft" --model "MDX-Net: 4S-SCNet-Large" --output "D:\Stems" "D:\Songs\My Song.wav"
```

Upper and lower case don't matter in `--stem-pair` and `--algorithm`.

### Model Weights

`--weight` makes a model count more than the others, like Model Weights in the window. Give it once for each model you want to change:

```bat
UVR_CLI separate --method ensemble --algorithm "Average/Average" --model "MDX-Net: UVR-MDX-NET Inst HQ 5" --model "MDX-Net: Kim Vocal 2" --weight "MDX-Net: UVR-MDX-NET Inst HQ 5=3" --output "D:\Stems" "D:\Songs\My Song.wav"
```

Here UVR-MDX-NET Inst HQ 5 counts three times and Kim Vocal 2 counts once.

- Write the model exactly as in `--model`, then `=` and the weight.
- The weight is a whole number from 1 to 10. A model without `--weight` counts once.
- Weights only count in an average. Use `Average` or `Average Spec` in `--algorithm`. In a pair such as `Max Spec/Average`, only the Average side uses them.

A weight that doesn't fit stops the command before anything runs, with exit code 2:

```
A weight is a whole number from 1 to 10 (got '12' for MDX-Net: Kim Vocal 2).
```
```
--weight names a model that is not in this ensemble: MDX-Net: Kim Vocal 1
Write it exactly as in --model.
```
```
--weight does nothing with Max Spec/Min Spec. A weight counts in an average only: use Average or Average Spec in --algorithm.
```


## What gets saved, and how it's named

Each stem is saved in the output folder as:

```
<number>_<song name>_(<stem>).<format>
```

The number is the song's place in the run, so two songs with the same name never overwrite each other. For example, separating `My Song.wav` with a vocal model gives:

```
1_My Song_(Vocals).wav
1_My Song_(Instrumental).wav
```

A Demucs model on a folder of two songs gives four stems each:

```
1_My Song_(Bass).wav     1_My Song_(Drums).wav     1_My Song_(Other).wav     1_My Song_(Vocals).wav
2_Second_(Bass).wav      2_Second_(Drums).wav      2_Second_(Other).wav      2_Second_(Vocals).wav
```

An ensemble saves the combined stems in the output folder, and each model's own stems in a folder beside them named `Ensembled_Outputs_<number>`. To keep only the combined stems, add `--set is_save_all_outputs_ensemble=false`.

**A file that's already there is never replaced.** The new file gets `_2` at the end of its name (`1_My Song_(Vocals)_2.wav`), then `_3`, and so on.

**At the end of a run**, UVR prints the full path of every file it saved, under `Written:`:

```
Process complete
Time Elapsed: 00:00:04

Written:
  D:\Stems\1_My Song_(Vocals).wav
  D:\Stems\1_My Song_(Instrumental).wav
```

### Saving only one stem

| Setting | What it does |
|---|---|
| `--set is_primary_stem_only=true` | Saves only the model's main stem: Vocals for a vocal model, Instrumental for an instrumental model. |
| `--set is_secondary_stem_only=true` | Saves only the other stem. |

For Demucs and the multi-stem MDX-Net models, `--set demucs_stems=Vocals` or `--set mdx_stems=Vocals` saves one stem instead of all of them.

### Format options

| Setting | Values |
|---|---|
| `--format` | `WAV`, `FLAC`, `MP3` |
| `--set wav_type_set=...` | `PCM_U8`, `PCM_16` (the default), `PCM_24`, `PCM_32`, `32-bit Float`, `64-bit Float` |
| `--set mp3_bit_set=...` | `32k` up to `320k` (the default) |
| `--set flac_compression_level=...` | `0` (fastest) to `8` (smallest file). Every level is lossless. The default is `5`. |


## Changing settings with --set

`--set` changes any setting UVR has for this run only, without touching your saved settings. Give it once per setting:

```bat
UVR_CLI separate --method vr --model "2_HP-UVR" --set window_size=320 --set aggression_setting=10 --set is_tta=true --output "D:\Stems" "D:\Songs\My Song.wav"
```

How values are written:

- **Switches** take `true` or `false` (`on`/`off` and `yes`/`no` work too).
- **Numbers** are written as numbers: `aggression_setting=10`, `normalize_target_db=-1`.
- **Everything else** is written as the window shows it: `mp3_bit_set=192k`, `batch_size=4`, `mdx_segment_size=256`, `wav_type_set="32-bit Float"`. Put quotes around a value with spaces.

A setting UVR doesn't know, or a value that doesn't fit (`is_tta=maybe`), stops the command before anything runs, with exit code 2.

The setting names are the names UVR uses in its settings file (`settings.json` in the user data folder). The ones people change most:

| Setting | What it is in the window | Default |
|---|---|---|
| `window_size` | VR: Window Size (`320`, `512`, `1024`) | `512` |
| `aggression_setting` | VR: Aggression Setting (0 to 50) | `5` |
| `is_tta` | TTA | `false` |
| `batch_size` | VR: Batch Size | `Default` |
| `mdx_segment_size` | MDX-Net: Segment Size | `Default` |
| `is_mdx_c_seg_def` | MDX23C and Roformer: use the model's own segment size | `true` |
| `overlap_mdx` | MDX-Net (classic): Overlap | `Default` |
| `overlap_mdx23` | MDX23C and Roformer: Overlap (2 to 50) | `2` |
| `mdx_batch_size` | MDX23C and Roformer: Batch Size | `Default` |
| `segment` | Demucs: Segment | `Default` |
| `shifts` | Demucs: Shifts (0 to 20) | `2` |
| `overlap` | Demucs: Overlap | `0.25` |
| `is_normalization` | Normalize Output | `false` |
| `normalize_target_db` | Normalize Output: Target, in dBFS | `0` |
| `is_limiter` | Limiter | `false` |
| `denoise_option` | MDX-Net: Denoise Output (`None`, `Standard`, `Denoise Model`) | `None` |
| `is_split_channels` | Process Left and Right Separately | `false` |
| `is_save_all_outputs_ensemble` | Ensemble: save each model's stems too | `true` |
| `is_add_model_name` | Add the model name to the file names | `false` |
| `is_create_model_folder` | Save into a folder named after the model | `false` |
| `is_preserve_metadata` | Copy the song's tags to the stems | `true` |
| `device_set` | GPU Device (see [GPU and CPU](#gpu-and-cpu)) | `Default` |
| `performance_profile` | Performance Profile | `Auto (Recommended)` |
| `gpu_safe_mode` | GPU Safe Mode | `Auto (Recommended)` |

The Help Guide in the window explains what each of these does, under the same name as in the window.


## GPU and CPU

Like the window, the command line uses your graphics card when it can. `devices` shows what UVR found:

```bat
UVR_CLI devices
```

```
torch 2.11.0+cu128 | CUDA: NVIDIA RTX 4090, NVIDIA RTX 4090
  Default  (device_set='Default')
  NVIDIA RTX 4090 (0)  (device_set='NVIDIA RTX 4090:0')
  NVIDIA RTX 4090 (1)  (device_set='NVIDIA RTX 4090:1')
```

- `--cpu` runs on the processor. It's much slower, but it works on any computer.
- On a computer with more than one card, pick one with the value `devices` shows: `--set device_set="NVIDIA RTX 4090:1"`.
- GPU Safe Mode and the Performance Profile from the window apply here too.


## Making your model installable from Hugging Face

This one is for people who train models. Install Model in UVR6 has a From Hugging Face tab: users paste your model page's link and UVR downloads, checks and installs the model for them. For that to work, your page needs one small file next to the model, `uvr.json`. This command writes it.

Open a command window in the folder with your model and its yaml config, and run:

```
UVR_CLI make-model-card clear_vocals.ckpt clear_vocals.yaml --name "Clear Vocals" --author exampledev --license MIT --page https://huggingface.co/exampledev/clear-vocals
```

```
Your uvr.json is written and checked.

Upload these 3 files to your model's Hugging Face page, all in the same folder:

    clear_vocals.ckpt
    clear_vocals.yaml
    uvr.json      (written to C:\My Models\uvr.json)

Then paste your page's link into UVR: Install Model, From Hugging Face. Try it once yourself before you share it.
```

UVR reads your files the way Install Model does, works out the network, the stems and the sample rate from them and the config, and measures each file's size and SHA-256. Nothing in your model is run, and it doesn't load the model. Install it once yourself from your page before you share the link.

**Several models on one page:** run the command once for each model in the same folder. Each run adds its model to the `uvr.json` that is already there (or replaces it, when it has the same name):

```
UVR_CLI make-model-card bs_vocals.ckpt bs_vocals.yaml --name "BS Vocals" --author exampledev --license MIT
```
```
The model was added to the uvr.json that was already there.
```

**If you change a model**, run the command again and upload the new `uvr.json` together with the new file. An old `uvr.json` with a new model file won't install, on purpose.

The options:

| Option | What it does |
|---|---|
| `--name` | The model's name as users see it. Default: the file name. |
| `--author` | Your name or Hugging Face user name. Asked for when you leave it out. |
| `--license` | The model's license, for example `MIT` or `CC-BY-NC-SA-4.0`. Default: `Unknown`. |
| `--network` | The network, only when UVR can't tell it from the files. |
| `--karaoke` | The model keeps the backing vocals with the instrumental. |
| `--page`, `--source` | Links shown to users: your model's page, and its code or paper. Only https links to known sites are accepted. |
| `--out` | Where to write `uvr.json`. Default: the model's folder. |

Right now this works for models that come with a yaml config: MDX23C, BS-Roformer, Mel-Band Roformer, SCNet, Bandit and the other config driven networks UVR6 knows. VR and MDX-Net models come in a later update.

When something is wrong, it says what, writes nothing, and ends with exit code 1:

```
UVR_CLI make-model-card clear_vocals.ckpt --author exampledev
This model needs its yaml config. Add it after the model file.
```
```
UVR_CLI make-model-card my_vr.pth --author exampledev
Cards for this kind of model come in the next UVR update. It installs with Install Model, Manual, for now.
```
```
UVR_CLI make-model-card clear_vocals.ckpt bs_vocals.yaml --author exampledev
The config doesn't fit this model: The config is for a Roformer model, not MDX23C.
```

A file or a link that can't be used ends with exit code 2 before anything is read.


## Exit codes

A script can tell what happened from the exit code alone:

| Code | Meaning |
|---|---|
| `0` | Finished. Every file was separated and saved (`make-model-card`: `uvr.json` was written). |
| `1` | The run started and failed, or some files were not saved. The reason is printed at the end, after `Error:` (`make-model-card`: the model or its config failed a check). |
| `2` | Nothing ran. An option was wrong or missing, a setting or value wasn't known, a model wasn't found, or no input file was found. The reason is printed. |

Everything about the run goes to the standard output. Problems go to the standard error, so a script can keep them apart.

Some of the messages you can get with code 2:

```
Model not found: UVR-MDX-NET Inst HQ 9
Run list-models to see the names of the installed models, and copy the name exactly.
```
```
No valid input files were selected.
```
```
unknown setting: windowsize
```
```
Unknown algorithm for Vocals/Instrumental: Max Spec
Use two algorithms joined by a slash, ...
```


## Using it from scripts and servers

### A batch file

```bat
@echo off
UVR_CLI separate --method mdx --model "UVR-MDX-NET Inst HQ 5" --defaults --output "D:\Stems" "D:\Songs"
if %errorlevel%==0 (echo All done) else (echo UVR stopped with code %errorlevel%)
```

### PowerShell

```powershell
UVR_CLI separate --method mdx --model "UVR-MDX-NET Inst HQ 5" --defaults --output "D:\Stems" "D:\Songs\My Song.wav"
if ($LASTEXITCODE -ne 0) { Write-Host "UVR stopped with code $LASTEXITCODE" }
```

### Python

```python
import subprocess
from pathlib import Path

out = Path(r"D:\Stems\job_0042")
result = subprocess.run(
    ["UVR_CLI", "separate", "--method", "mdx", "--model", "UVR-MDX-NET Inst HQ 5",
     "--defaults", "--format", "FLAC", "--output", str(out), r"D:\Songs\My Song.wav"],
    capture_output=True, text=True, errors="replace",
    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),   # no command window on Windows
)
if result.returncode == 0:
    stems = sorted(out.glob("*.flac"))
elif result.returncode == 2:
    raise ValueError(result.stderr.strip())        # the request was wrong: nothing ran
else:
    raise RuntimeError(result.stderr.strip())      # the run failed
```

### Advice for servers

- **Use `--defaults`**, so a change someone makes in the window never changes what your server does.
- **Give every job its own output folder.** Then the files in that folder are exactly that job's stems, and you don't need to read them from the printed list.
- **Read the files from the folder, not from the printed list, when names can be in any language.** When the output goes to a pipe or a file, Windows writes it in the computer's code page, and a name outside it (Chinese or Japanese on an English Windows, for example) is printed with escapes like `\u6b4c`. The files themselves always have their real names.
- **Run one job at a time on each graphics card.** Two runs on the same card share its memory and can run out. Put jobs in a queue, or give each card its own job with `--set device_set=...`.
- **Give many songs to one call.** Each call loads the model again, which can take longer than a short song. A folder or a list of files in one call loads it once.
- **A service account has its own settings.** A server that runs as another Windows user has its own settings and model cache under that user's `AppData\Roaming\UVR`. Use `--user-data-dir` and `--models-dir` to point it at the folders you want.
- **The first run of a model is slower**, while UVR reads the model and, on a GPU, warms up.


## Where UVR keeps things

| What | Where (Windows) | How to change it |
|---|---|---|
| The program | `C:\Users\<you>\AppData\Local\Programs\Ultimate Vocal Remover 6` (the default) | The installer's folder page |
| Models | `models` inside the program's folder | `--models-dir` or the `UVR_MODELS_DIR` environment variable |
| Settings, logs, model cache | `%APPDATA%\UVR` | `--user-data-dir` or the `UVR_USER_DATA_DIR` environment variable |

The command line and the window share the same folders, so a model you download in the window is ready on the command line, and the other way around. An existing UVR5 models folder works as it is with `--models-dir`.


## Running from the source code

From a copy of the source code, the same commands run through Python:

```bash
python -m uvr6.cli list-models
python -m uvr6.cli separate --method mdx --model "UVR-MDX-NET Inst HQ 5" --output ./stems song.wav
```

Everything in this guide works the same way there. Only the PATH option is for the installed version.


## Troubleshooting

**"'UVR_CLI' is not recognized as an internal or external command"**
Windows doesn't know where UVR_CLI is. Please do the following:
1. Make sure **Add UVR to the command line (PATH)** is ticked on the General page of the Settings Guide.
2. Close the command window and open a new one. Windows that were open before the change don't see it.
3. Then try again. If it still isn't found, run it with its full path (see [Getting started](#getting-started)).

**"Model not found"**
Run `UVR_CLI list-models` and copy the name exactly, with the quotes. Check that `--method` matches the heading the model is listed under.

**"Model Missing: ... has no settings"**
The model is listed as **[needs setup]**. Choose it once in the window, answer the questions, and try again.

**The run is very slow**
It's probably running on the processor. Run `UVR_CLI devices` to see whether UVR found your graphics card, and check that you didn't add `--cpu`.

**The run stopped with "out of memory"**
Close other programs that use the graphics card, run one job at a time, or turn on GPU Safe Mode for the run with `--set gpu_safe_mode=On`.

If the error persists, the full details of the last run are in the Process Log and the Error Log in the Settings Guide, and in the logs folder inside the user data folder.

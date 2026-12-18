"""The help topics of UVR6: one registry, two levels, every setting.

Every control, setting and task of the application has a ``HelpTopic``
here, keyed by its setting key when it is a setting (``window_size``,
``is_tta``) or by a slug when it is a task or a part of the window
(``drag_and_drop``, ``finished_results``). A topic has two texts:

    simple     the Help Hint (the tooltip): what does this change, and when
               would I care, in one or two sentences a musician can read
               without a signal processing background
    detailed   the Help Guide entry: what it does, when to use it, what
               raising or lowering it changes, the trade offs and the
               warnings, as long as it needs to be

The widgets ask for the simple text through ``HoverHint.topic`` and the
Help Guide builds its task based sections from the detailed texts
(``uvr6.ui.help_content``), so a setting can never have a tooltip the
guide does not explain, or a guide entry the window does not hint at.
Every bound control on the window and the Settings Guide has a topic.

The texts are English sources: they go through ``tr`` where they are
shown, so a translation covers both levels. Model names, architecture
names, setting keys and algorithm names stay as they are inside them.

A future model family adds its own topics with ``register`` (its tuning
controls, its enhancements) under SECTION_ADVANCED or a section of its
own with ``add_section``. Nothing here lists families.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --- the task based sections of the Help Guide, in order ---------------------------------------
SECTION_GETTING_STARTED = "getting_started"
SECTION_SEPARATION = "separation"
SECTION_MODELS = "choosing_models"
SECTION_STEMS = "output_stems"
SECTION_ENSEMBLE = "ensemble"
SECTION_AUDIO_TOOLS = "audio_tools"
SECTION_ALIGN = "align_inputs"
SECTION_KEY_TEMPO = "key_tempo"
SECTION_INPUTS = "inputs_ranges"
SECTION_RESULTS = "finished_results"
SECTION_LEVELS = "output_levels"
SECTION_DOWNLOADS = "download_center"
SECTION_PERFORMANCE = "performance"
SECTION_TROUBLESHOOTING = "troubleshooting"
SECTION_ADVANCED = "advanced_model_settings"

# (key, title, intro) in guide order. A future family may add a section with add_section
SECTIONS: list[tuple[str, str, str]] = [
    (SECTION_GETTING_STARTED, "Getting Started",
     "Your first separation, and what each part of the main window does. Rest the mouse on any control to see its "
     "Help Hint, a short explanation of what it does. You can turn Help Hints off on the General page of the "
     "Settings Guide, which the wrench button opens."),
    (SECTION_SEPARATION, "Separation",
     "Running one model on your songs: choosing the model, choosing what is saved, and saving your settings."),
    (SECTION_MODELS, "Choosing Models",
     "What the model families are, what Best For means, how to find the right model for a job, and how to keep your "
     "favorites close."),
    (SECTION_STEMS, "Output Stems",
     "What a run saves: both stems, one of them, or every stem of a multi stem model."),
    (SECTION_ENSEMBLE, "Ensemble",
     "Running several models on one song and merging their results, so the mistakes of one model are covered by the "
     "others."),
    (SECTION_AUDIO_TOOLS, "Audio Tools",
     "The tools that work on audio without separating a song into stems: merging files, changing speed and pitch, "
     "mastering to a reference, repairing phase, splitting voices, restoring, upscaling and denoising recordings, "
     "building a mashup, and writing the notes of a song to a MIDI file."),
    (SECTION_ALIGN, "Align Inputs",
     "Lining up two versions of a song, such as a mix and its instrumental, so that one can be subtracted from the "
     "other."),
    (SECTION_KEY_TEMPO, "Key & Tempo Match",
     "Putting one song in the key and tempo of another."),
    (SECTION_INPUTS, "Input Manager and Ranges",
     "The files of a run, their order, and how to process only part of a track."),
    (SECTION_RESULTS, "Finished Results",
     "Listening to the stems a run made, mixing them, and exporting the mix."),
    (SECTION_LEVELS, "Output Levels and Files",
     "How loud the output files are, how they are named and tagged, which input files UVR reads, and what happens "
     "when a file already exists."),
    (SECTION_DOWNLOADS, "Download Center",
     "Getting models: the Download Center, and installing a model file by hand."),
    (SECTION_PERFORMANCE, "Performance",
     "Speed and memory: the graphics card, the performance profile, and what to do when memory runs out."),
    (SECTION_TROUBLESHOOTING, "Troubleshooting",
     "Common problems and how to fix them."),
    (SECTION_ADVANCED, "Advanced Model Settings",
     "The fine tuning of each model family, the Inference Enhancements, the secondary models and the vocal "
     "splitter. The Advanced Controls of the main window hold the most useful ones. The Settings Guide holds them "
     "all."),
]


@dataclass(frozen=True)
class HelpTopic:
    key: str                                # a setting key, or a slug. Never translated
    title: str                              # English, translated where shown
    simple: str                             # the tooltip: what it changes, when you would care
    detailed: str                           # the Help Guide entry
    section: str = SECTION_GETTING_STARTED
    settings_page: str | None = None        # the Settings Guide page that holds the control, when there is one
    keywords: tuple[str, ...] = ()
    settings_keys: tuple[str, ...] = ()     # the setting keys the topic covers (its own key when it is one)
    family: str = ""                        # the model family the topic belongs to ("" when shared)

    @property
    def guide_text(self) -> str:
        return self.detailed or self.simple


_TOPICS: dict[str, HelpTopic] = {}
_ORDER: list[str] = []


def register(topic: HelpTopic, replace: bool = False) -> HelpTopic:
    """Add a topic to the registry (a second registration of a key replaces the first only with
    ``replace``. A family that ships its own text asks for that)."""
    if topic.key in _TOPICS and not replace:
        raise ValueError(f"help topic {topic.key!r} is already registered")
    if topic.key not in _TOPICS:
        _ORDER.append(topic.key)
    _TOPICS[topic.key] = topic
    return topic


def unregister(key: str) -> bool:
    """Drop a topic (a family that unloads). Returns True when it was there."""
    if key not in _TOPICS:
        return False
    del _TOPICS[key]
    _ORDER.remove(key)
    return True


def add_section(key: str, title: str, intro: str, before: str | None = None) -> None:
    """A section of the guide a future family adds (``before`` places it in the order)."""
    entry = (key, title, intro)
    for i, (existing, _t, _i) in enumerate(SECTIONS):
        if existing == key:
            SECTIONS[i] = entry
            return
    if before is not None:
        for i, (existing, _t, _i) in enumerate(SECTIONS):
            if existing == before:
                SECTIONS.insert(i, entry)
                return
    SECTIONS.append(entry)


def topic(key: str) -> HelpTopic | None:
    return _TOPICS.get(key)


def has_topic(key: str) -> bool:
    return key in _TOPICS


def simple(key: str) -> str:
    t = _TOPICS.get(key)
    return t.simple if t is not None else ""


def detailed(key: str) -> str:
    t = _TOPICS.get(key)
    return t.guide_text if t is not None else ""


def all_topics() -> list[HelpTopic]:
    return [_TOPICS[k] for k in _ORDER]


def topics_of_family(family: str) -> list[HelpTopic]:
    """The topics a model family registered as its own (its tuning, in guide order)."""
    return [_TOPICS[k] for k in _ORDER if _TOPICS[k].family == family]


def topics_in(section: str) -> list[HelpTopic]:
    return [t for t in all_topics() if t.section == section]


def topic_for_setting(setting_key: str) -> HelpTopic | None:
    """The topic that explains a setting key: the topic keyed by it, or one that lists it."""
    direct = _TOPICS.get(setting_key)
    if direct is not None:
        return direct
    for t in all_topics():
        if setting_key in t.settings_keys:
            return t
    return None


def section_keys() -> list[str]:
    return [key for key, _t, _i in SECTIONS]


def _is_setting(key: str) -> bool:
    from uvr6.settings.schema import DEFAULT_DATA

    return key in DEFAULT_DATA


def _t(key: str, title: str, simple_text: str, detailed_text: str = "", section: str = SECTION_GETTING_STARTED,
       page: str | None = None, keywords: tuple[str, ...] = (), keys: tuple[str, ...] = (), family: str = "") -> HelpTopic:
    """Register a topic. A topic keyed by a setting covers that setting unless ``keys`` says otherwise."""
    return register(HelpTopic(key, title, simple_text, detailed_text or simple_text, section, page, keywords,
                              keys or ((key,) if _is_setting(key) else ()), family))


# the Settings Guide pages the topics point at (uvr6.ui.pages: importable without the dialog)
from uvr6.ui.pages import (  # noqa: E402
    PAGE_ALIGN, PAGE_DEMUCS, PAGE_DOWNLOADS, PAGE_ENSEMBLE, PAGE_ERROR, PAGE_GENERAL, PAGE_MDX, PAGE_MODELS, PAGE_PREPROC,
    PAGE_PROCESS_LOG, PAGE_ROFORMER, PAGE_SECONDARY, PAGE_TIME_PITCH, PAGE_VR,
)

# =====================================================================================================
# Getting Started
# =====================================================================================================
_t("first_separation", "Your First Separation",
   "Pick your songs with Select Input, the folder for the results with Select Output and a model in Choose "
   "Model. Then press Start Processing, and the separated parts of the song are saved to your output folder.",
   "A stem is one separated part of a song, such as the vocals or the instrumental. These five steps take you "
   "from a song to its first stems.\n"
   "1. Select Input: choose a song, several songs or a whole folder.\n"
   "2. Select Output: choose the folder the stems will be saved to.\n"
   "3. Choose Model: if you have no vocal or instrumental model yet, open the list and choose Download More "
   "Models at the bottom. It opens the Download Center, where you can get one. For a first try, pick a model "
   "made for vocals or instrumentals. Rest the mouse on a model in the list to see what it's best for. The "
   "small filter button beside the list can also show only the Vocals or Instrumental models.\n"
   "4. Output Stems: keep every stem the model makes, or only the one you need.\n"
   "5. Start Processing: the console under the button tells you what's happening, and the bar shows how far "
   "along the job is.\n"
   "When it's done, the Play button on the same row opens the Finished Results player, where you can listen to "
   "the stems and mix them. Everything else on the window is optional, and you can come back to it once you "
   "need it.",
   keywords=("start", "first", "beginner", "how to", "quick start", "tutorial"))

_t("workflows", "Separation, Ensemble and Audio Tools",
   "Separation splits a song with one model. Ensemble runs several models and combines what they find. Audio "
   "Tools holds everything else, such as merging files, changing speed or pitch, aligning tracks and "
   "restoring audio.",
   "The selector under the banner switches between three workflows:\n"
   "- Separation: runs one model on your songs. Every installed model is in the Choose Model list, with its "
   "architecture (the kind of network the model is built on) shown beside it.\n"
   "- Ensemble: runs several models on the same song and merges their results. It takes longer, but it "
   "usually sounds cleaner than any single model.\n"
   "- Audio Tools: everything that isn't a separation, from merging files to restoring and upscaling audio. "
   "Pick the tool you want in the Choose Audio Tool list.\n"
   "Note for UVR5 users: The process methods (VR Architecture, MDX-Net, Demucs) still run underneath. The "
   "model you pick decides which one is used, so your presets and saved settings mean what they always did.",
   keywords=("workflow", "separation", "ensemble", "audio tools", "process method"))

_t("select_input", "Select Input",
   "Chooses the songs to process: one or more files, or a whole folder. You can also drop files on the row, "
   "or click the path to see and manage the list.",
   "Select Input opens a file picker where you can choose one or more audio files. There are other ways to add "
   "songs too:\n"
   "- Drop files or a folder onto the row.\n"
   "- Right click the button for Select Files, Select Folder, Manage Inputs and Clear Inputs.\n"
   "- Click the path, or press Ctrl+I, to open the Input Manager. It lists the files in the order they'll run, "
   "and it lets you process only part of a track.\n"
   "Please Note: WAV, FLAC, OGG, AIFF and MP3 files open directly. Other formats, such as M4A, AAC, WMA, OPUS "
   "and video files, are opened with FFmpeg, a free audio and video converter. On Windows, FFmpeg comes with "
   "UVR. On other systems, you may need to install it yourself.",
   keywords=("input", "files", "open", "folder", "drop", "song"))

_t("audio_tool_inputs", "Select Audio",
   "Chooses the files for this Audio Tool. They are separate from Select Input, which is only for "
   "Separation and Ensemble.",
   "Every Audio Tool that works on single files (Time Stretch, Change Pitch, Manual Ensemble, AutoMashup, "
   "Apollo Restore and the other model tools) takes its files from its own Select Audio row, under the "
   "tool's choices.\n"
   "- Click Select Audio to choose one or more files, or drop files or a folder onto the row or onto the "
   "window while the tool is chosen.\n"
   "- The single-file tools (Time Stretch, Change Pitch, Apollo Restore and the others) share one list, "
   "so you can send the same song through several tools without picking it again.\n"
   "- Manual Ensemble keeps its own list, and AutoMashup keeps its own songs. Choosing files for one never "
   "changes the others.\n"
   "- For the single-file tools, click the path to see your files with each one's waveform. There you can "
   "set In and Out points to process only part of a song, just like with Select Input.\n"
   "- Your separations keep their own files in Select Input. Nothing you choose here changes them.\n"
   "- AutoMashup takes the first file here as its main song and the rest as remix tracks.",
   section=SECTION_AUDIO_TOOLS, keywords=("audio tools", "input", "files", "select audio", "drop"))

_t("select_output", "Select Output",
   "Chooses the folder your results are saved to. The dropdown at the right end of the row sets the file "
   "type: WAV, FLAC or MP3.",
   "Select Output opens a folder picker. You can also drop a folder on the row, or right click the row for "
   "more choices (the Output Path Menu entry explains them).\n"
   "The dropdown at the end of the row sets the file type of the results:\n"
   "- WAV: full quality and the largest files.\n"
   "- FLAC: exactly the same quality as WAV in smaller files.\n"
   "- MP3: the smallest files, with some loss of quality.\n"
   "The finer settings for each type (the WAV bit depth, the MP3 bitrate and the FLAC compression level) are "
   "on the General page of the Settings Guide, which the wrench button opens.\n"
   "Note: A file that already exists is never overwritten without asking you first.",
   keywords=("output", "export", "folder", "destination", "format", "wav", "flac", "mp3"))

_t("drag_and_drop", "Drag and Drop",
   "Drop audio files or a folder anywhere on the main window to process them. Drop a folder on the Select "
   "Output row to save your results there.",
   "Here's what happens when you drop files in each place:\n"
   "- Anywhere on the main window: the dropped files or folders replace your current list of songs. In Audio "
   "Tools they go to the chosen tool's own Select Audio list instead.\n"
   "- Input Manager: the dropped files are added to the list.\n"
   "- Select Output row: the dropped folder becomes the output folder.\n"
   "- The two file rows of the audio tools that work on two files: each row takes one dropped file.\n"
   "- Batch Dual Processing window: its lists take files or folders.",
   keywords=("drop", "drag", "files", "folder"))

_t("output_path_menu", "Output Path Menu",
   "Right click the Select Output row for more choices: save next to each song, save or restore a default "
   "folder, open the folder, or copy and paste its path.",
   "- Use Input Folder: saves each song's results in the same folder as that song. It's the same setting as "
   "Save to Input Path on the General page of the Settings Guide. Choosing an output folder yourself turns "
   "it off.\n"
   "- Save Current Output Path as Default: remembers the current folder so you can come back to it.\n"
   "- Restore Default Output Path: goes back to the folder you saved, or to UVR's own default folder if you "
   "never saved one.\n"
   "- Open Output Folder: opens the folder in your file manager.\n"
   "- Copy Path, Paste Path and Clear Path: copy the folder's path, paste a path you copied elsewhere, or "
   "empty the row.",
   keywords=("output", "default", "copy", "paste", "right click"))

_t("run_options", "Run Options",
   "Two switches that apply to every run. GPU Conversion uses your graphics card, which is much faster. "
   "Sample Mode processes only a short clip of each track so you can test quickly.",
   "Run Options is the small button just to the right of Start Processing. Its two switches apply to every "
   "workflow.\n"
   "- GPU Conversion: runs the models on your graphics card, which is many times faster than the processor. "
   "It's grayed out when no supported card was found (the Performance entry has more).\n"
   "- Sample Mode: processes a short clip of each track instead of the whole song, so you can judge a model or "
   "a setting in seconds.\n"
   "Rest the mouse on the button to see what's on: CPU or GPU, and the clip length.",
   keywords=("gpu", "sample mode", "cpu", "run", "quick", "clip"), keys=("is_gpu_conversion", "model_sample_mode"))

_t("is_gpu_conversion", "GPU Conversion",
   "Runs the models on your graphics card (GPU) instead of the processor, which is many times faster. Leave "
   "it on whenever it's available.",
   "With GPU Conversion on, the models run on your graphics card. Depending on the version of UVR you "
   "installed, that's NVIDIA (CUDA), AMD (ROCm, or DirectML on Windows) or Apple Silicon (MPS).\n"
   "- No supported card found: the switch is grayed out and the run uses the processor (CPU) instead, which "
   "is many times slower.\n"
   "- More than one card: GPU Device, in the Device and Performance section of the General page, chooses "
   "which one is used.\n"
   "Note: This only changes how long a run takes. The result is meant to sound the same either way.",
   page=PAGE_GENERAL, keywords=("gpu", "cuda", "rocm", "directml", "mps", "cpu", "graphics card"))

_t("model_sample_mode", "Sample Mode",
   "Processes only a short clip of each track instead of the whole song. Use it to try a model or a setting "
   "quickly before the real run.",
   "Sample Mode takes a clip from about a third of the way into each track, where the chorus often is, and "
   "processes only that. Use it to compare models or settings in seconds, then turn it off for the real run.\n"
   "- The switch is in Run Options beside Start Processing, and on the General page of the Settings Guide.\n"
   "- Clip Duration on the General page sets how long the clip is.\n"
   "- To choose the part yourself, set In and Out on the track's waveform in the Input Manager. That range is "
   "what gets processed, whether Sample Mode is on or not.",
   page=PAGE_GENERAL, keywords=("sample", "clip", "duration", "seconds", "quick", "preview"))

_t("model_sample_mode_duration", "Clip Duration",
   "How many seconds of each track Sample Mode processes.",
   "Sets the length of the Sample Mode clip, from 1 to 120 seconds. The default of 30 seconds is enough to "
   "judge a model on a chorus. A longer clip takes longer to process, in proportion to its length.",
   page=PAGE_GENERAL, keywords=("sample", "clip", "duration", "seconds"))

_t("start_processing", "Start Processing",
   "Runs the chosen workflow on every song in your input list and saves the results to the output folder.",
   "Start Processing runs the current workflow (Separation, Ensemble or the chosen Audio Tool) on every song "
   "in your input list. While it runs:\n"
   "- The button reads Please wait.\n"
   "- The console shows the file and model being worked on, the stems saved and any notes.\n"
   "- The bar under the console shows how far along the whole job is.\n"
   "- The button shows the percent too and, once the model has settled into its pace, about how much time is left.\n"
   "When it's done, the Play button on the same row opens the results. If Notification Chimes is on, a chime "
   "plays too.",
   keywords=("start", "run", "progress", "process"))

_t("stop", "Stop",
   "Stops the current run after asking you to confirm. Files that were already saved are kept.",
   "While a job runs, a square Stop button takes the place of Run Options. It asks you to confirm, then "
   "stops the run.\n"
   "- Everything saved so far is kept.\n"
   "- A file is never left half written. Each result is put in place only once it's complete.\n"
   "- Stop Button Icon on the General page of the Settings Guide changes how the button looks.",
   keywords=("stop", "cancel", "halt", "abort"))

_t("console", "Console",
   "Shows what the run is doing: the file, the model, what was saved and any notes. Right click it to copy "
   "the text or clear it.",
   "The console under the buttons reports on the run: the file and the model being worked on, the stems "
   "saved, the alignment report, the detected key and tempo, and notes such as a file that clipped (got too "
   "loud and was cut off at the top) or was renamed. Messages always appear here, so the window never shifts "
   "while a job runs.\n"
   "- When UVR opens, one line tells you which graphics card it found.\n"
   "- Right click to copy the selected text, copy everything or clear the console.\n"
   "- Verbose Mode on the General page of the Settings Guide adds technical details and timings.",
   keywords=("console", "log", "status", "messages"))

_t("settings_guide", "Settings Guide",
   "Holds every setting in UVR, organized on pages. It also has the logs of your runs, your installed models "
   "and the Download Center.",
   "The wrench button, or Ctrl+, (Control and the comma key), opens the Settings Guide. Its pages hold every "
   "setting:\n"
   "- General: the output format and levels, the device and the performance profile, and the look of the window "
   "(text size, theme, language).\n"
   "- VR Architecture, MDX-Net, Roformer & MDX23C and Demucs: the settings of each model family.\n"
   "- Ensemble, Secondary Models, and Pre-process & Vocal Split.\n"
   "- Align Inputs: the settings of Align Inputs, Key & Tempo Match and Matchering.\n"
   "- Time Stretch & Pitch: the settings of Time Stretch and Change Pitch, and how Key & Tempo Match and "
   "AutoMashup stretch audio.\n"
   "- Process Log and Error Log: what your runs did, and the last error.\n"
   "- Installed Models and Download Center: the models you have, and where to get more.\n"
   "The Advanced Controls on the main window hold the most useful settings of each workflow, and More Settings "
   "in the ... button on their bar opens the page with all of them. Every change applies right away.",
   page=PAGE_GENERAL, keywords=("settings", "wrench", "preferences", "options"))

_t("help_guide", "Help Guide",
   "This guide explains every control and task, and has a search box. Press F1 on any control to open the "
   "guide at its explanation.",
   "The question mark button, or F1, opens the Help Guide.\n"
   "- The sidebar lists the sections by task.\n"
   "- The search box finds every entry whose title, text or keywords contain the words you type.\n"
   "- Press F1 while a control is selected to open the guide at that control's entry.\n"
   "- When an entry's setting lives in the Settings Guide, an Open in Settings link takes you to its page.",
   keywords=("help", "guide", "f1", "search"))

_t("help_hints_var", "Help Hints",
   "Shows a short explanation of a control when you rest the mouse on it.",
   "With Enable Help Hints ticked on the General page, resting the mouse on a control shows what it does in "
   "a sentence or two. This guide has the longer explanation of the same control.\n"
   "Note: Turning Help Hints off only removes those pop up explanations. The Help Guide is always there.",
   page=PAGE_GENERAL, keywords=("hints", "tooltips", "help"))

_t("ui_theme", "Theme",
   "Sets the colors of the window. There are eleven dark themes, each with a light theme to match, and a change "
   "shows in every window right away.",
   "There are twenty-two themes to choose from on the General page: eleven dark ones, each with a light theme to match. "
   "The sun and moon switch on the banner flips between a theme and its match, for example from UVR Violet to "
   "UVR Lavender and back.\n"
   "- UVR Dark: the default.\n"
   "- UVR Ultra Dark: UVR Dark on a true black page, for OLED screens and dark rooms.\n- UVR Obsidian: a cool blue black with a clear cyan teal, the look of the UVR website.\n"
   "- UVR Classic: UVR5's grays, fonts and capital headings.\n"
   "- UVR Midnight: a deep cool navy.\n"
   "- UVR Graphite: neutral grays.\n"
   "- UVR Teal: the green teal of the logo's wave.\n"
   "- UVR Violet: lavender and violet over a deep plum.\n"
   "- UVR Amber: warm amber and gold over a deep brown black.\n- UVR Cobalt: bright cobalt blue over a deep blue black.\n- UVR Emerald: emerald green over a deep green black.\n"
   "- UVR Light: neutral off-white with a teal accent. It matches UVR Dark.\n"
   "- UVR Ultra Light: the brightest theme, near white with a teal accent. It matches UVR Ultra Dark.\n- UVR Obsidian Light: cool blue white with cyan teal accents. It matches UVR Obsidian.\n"
   "- UVR Classic Light: UVR5's plain grays in light, with UVR Classic's fonts and capital headings.\n"
   "- UVR Pearl: cool pearl gray with slate blue accents. It matches UVR Midnight.\n"
   "- UVR Silver: cool silver gray with steel teal accents. It matches UVR Graphite.\n"
   "- UVR Seafoam: pale sea green with green teal accents. It matches UVR Teal.\n"
   "- UVR Lavender: soft lavender off-white with muted violet accents. It matches UVR Violet.\n"
   "- UVR Amber Light: warm cream with deep honey accents. It matches UVR Amber.\n- UVR Cobalt Light: cool gray white with deep cobalt accents. It matches UVR Cobalt.\n- UVR Emerald Light: pale green white with deep emerald accents. It matches UVR Emerald.\n"
   "The light themes have a light banner of their own. A new theme shows at once in every open window, with no restart.",
   page=PAGE_GENERAL, keywords=("theme", "dark", "light", "pearl", "lavender", "classic", "midnight", "graphite",
                                "teal", "violet", "silver", "seafoam", "amber", "ultra", "black", "oled", "obsidian", "cobalt", "emerald", "match", "colors"))

_t("ui_font", "Font",
   "Sets the font of the window and the banner. The theme's colors stay as they are.",
   "Choose the font you like best. It changes the letters everywhere in UVR, including the UVR6 lettering on "
   "the banner, and leaves the theme's colors and the sizes alone.\n"
   "- Plus Jakarta Sans: the default.\n"
   "- Montserrat: the UVR5 look. Choosing UVR Classic picks it for you.\n"
   "- Quicksand: soft and rounded.\n"
   "- Rajdhani: narrow and technical.\n"
   "- Josefin Sans: elegant and geometric.\n"
   "- IBM Plex Sans: plain and sturdy.\n"
   "- Inter: the font UVR6 used before Plus Jakarta Sans.\n"
   "A new font shows at once in every open window, with no restart.",
   page=PAGE_GENERAL, keywords=("font", "typeface", "letters", "montserrat", "quicksand", "rajdhani", "josefin",
                                "plex", "jakarta", "inter"))

_t("ui_scale", "Text Size",
   "Makes all the text and controls larger or smaller. The change applies right away.",
   "Text Size scales the whole window: text, controls, spacing and icons.\n"
   "- Compact: nine tenths of the normal size, for a small screen.\n"
   "- Normal: the size UVR was designed for. The default.\n"
   "- Larger: about one sixth larger.\n"
   "- Extra Large: about one third larger.\n"
   "- Huge: one and a half times the normal size.\n"
   "Note: The window never grows past the edges of your screen. On a small screen, the banner and the "
   "console get shorter first, and the Advanced Controls scroll inside their space.",
   page=PAGE_GENERAL, keywords=("scale", "size", "zoom", "larger", "smaller", "font"))

_t("ui_language", "Language",
   "Sets the language of the interface. System default uses your computer's language. The change applies "
   "right away.",
   "Changes the language of every open window at once. System default uses your computer's language when a "
   "translation for it exists.\n"
   "- More Languages: Installs a language file that someone outside of UVR made. It has to be a .ts file, so UVR can "
   "check it for anything harmful. A text that doesn't pass stays in English. UVR can't check what the words say, so "
   "only install a file from someone you trust. An installed language can be removed there too.\n"
   "- Save Language Template: Saves a file with every text in UVR, for when you'd like to translate UVR yourself.\n"
   "Note: Model names, file names and the technical names of settings are never translated.",
   page=PAGE_GENERAL, keywords=("language", "translation", "locale"))

_t("open_application_directory", "Open Application Directory",
   "Opens the folder UVR runs from",
   "Opens the folder UVR is installed in and runs from. You'll rarely need it, but it's the place to look when "
   "someone helping you asks about a file that came with UVR.\n"
   "Please Note: Your settings and your logs aren't kept here. Open User Data Folder, next to this button, "
   "takes you to them. Open Models Folder takes you straight to your models.",
   page=PAGE_GENERAL, keywords=("folder", "install", "directory", "location"))

_t("open_models_folder", "Open Models Folder",
   "Opens the folder the models live in",
   "Opens the folder where UVR keeps your models. Each model type has a folder of its own inside it.\n"
   "- A model file you copy into the right folder shows up in the model list without a restart.\n"
   "- Install Model does the copying for you and checks the file first, so it's the safer way.",
   page=PAGE_GENERAL, keywords=("folder", "models", "location", "copy"))

_t("open_user_data_folder", "Open User Data Folder",
   "Opens the folder with your settings, presets, favorites and logs",
   "Opens the folder with everything UVR saves for you: your settings, your saved settings and ensembles, your "
   "favorites and your logs.\n"
   "- Copy this folder somewhere safe to back up your setup.\n"
   "- When you report a problem, the logs in this folder help find the cause.\n"
   "Please Note: Close UVR before you change anything in this folder.",
   page=PAGE_GENERAL, keywords=("folder", "backup", "logs", "settings file", "location"))

_t("uvr5_import", "Bring Over from UVR5",
   "Brings your models, settings and saved settings over from UVR5. UVR5 is not changed.",
   "UVR6 installs in its own folder, beside UVR5, so your UVR5 models and settings are not in it at first. "
   "Bring Over from UVR5 brings them in.\n"
   "- UVR asks once, the first time it opens on a computer with UVR5. You can open it again here at any time.\n"
   "- UVR finds UVR5 by itself. If it is somewhere else, click Change... and choose the folder UVR5 is "
   "installed in.\n"
   "- Models: every model UVR5 has that UVR6 does not, with the settings of models you set up yourself. Models "
   "on the same drive are shared with UVR5, so they take no extra space, and they stay in UVR6 even if you "
   "uninstall UVR5.\n"
   "- Settings: your chosen models, options, output format and output folder. Your theme, font, text size and "
   "language stay as they are in UVR6.\n"
   "- Saved Settings and Ensembles: the ones you saved in UVR5.\n"
   "Please Note: Nothing in UVR5 is changed, moved or deleted, and nothing already in UVR6 is replaced. You can "
   "press Stop at any time. It never leaves half a file behind.",
   page=PAGE_GENERAL, keywords=("uvr5", "import", "transfer", "migrate", "models", "move", "old version", "copy"))

_t("is_auto_update_app", "Update UVR Automatically",
   "Downloads new versions of UVR by itself and installs them when you close UVR.",
   "When a new version of UVR comes out, UVR downloads it in the background the next time it opens, then "
   "installs it when you close UVR. The next time you open UVR, it is up to date.\n"
   "- Nothing is installed while UVR is open, so a process is never interrupted.\n"
   "- Only the update for your build of UVR is downloaded (the regular, RTX 50, AMD or DirectML build), from "
   "UVR's own GitHub releases, and it is checked before it is installed.\n"
   "- Your settings, presets and models stay as they are.\n"
   "- When this is off, UVR tells you about a new version each time it opens and asks before it downloads anything.\n"
   "- It is on from the start, but UVR asks you first. A little while after UVR opens for the first time, a box "
   "asks whether UVR may keep itself up to date. Nothing downloads by itself before you say yes.\n"
   "Please Note: This needs an internet connection. When UVR is installed for every user of the computer, the "
   "update needs administrator rights, so UVR asks you first instead.",
   page=PAGE_GENERAL, keywords=("update", "automatic", "auto update", "new version", "upgrade", "patch"))

_t("is_daily_count", "Count This Copy",
   "Adds this copy of UVR, once a day, to an anonymous count of how many copies were opened. Nothing about you is sent.",
   "Once a day, when UVR opens, it adds one to an anonymous count of how many copies of UVR were opened that "
   "day. All that comes out of it is one number for each day.\n"
   "- It works like UVR's check for updates. UVR fetches a tiny file from UVR's page on GitHub, and GitHub "
   "counts how many times that file was fetched. UVR already fetches a small file from there each time it "
   "opens, to look for updates.\n"
   "- Nothing about you is sent. No name, no ID for your copy, no settings, and nothing about your computer "
   "or your files.\n"
   "- The count can't tell one copy from another, and it can't follow a copy from one day to the next.\n"
   "- Your copy counts once a day at most, and not at all while you're offline. The only thing UVR keeps is "
   "the date it last counted, on your own computer.\n"
   "- Untick it and UVR stops counting.\n"
   "Please Note: The daily numbers are public on UVR's GitHub page, so anyone can look at them.",
   page=PAGE_GENERAL, keywords=("daily", "users", "count", "anonymous", "usage", "statistics", "privacy",
                                "tracking", "analytics", "telemetry"))

_t("check_for_updates", "Check for Updates",
   "Checks online for a newer version of UVR.",
   "Looks online for a newer version of UVR and tells you what it finds.\n- UVR also looks by itself each time it opens. When there is a newer version, a line in the console says so.\n- When there is one, UVR offers to download and install it for you. A small window shows the download. Press Keep Working to hide it and go on with what you were doing.\n- When the download is done, Restart to Update closes UVR, installs the update and opens UVR again. Later installs it when you close UVR instead, and until then this button reads Restart to Update. Your settings and models stay as they are.\n- When UVR can't update itself, it offers to open the download page instead.\nPlease Note: This needs an internet connection.",
   page=PAGE_GENERAL, keywords=("update", "new version", "upgrade", "latest", "patch"))

_t("save_support_logs", "Save Logs for Support",
   "Saves UVR's logs and crash report as one zip file you can send when you report a problem. The logs name the files and folders you processed.",
   "Puts UVR's logs and its crash report in one zip file, so you can send it when you report a problem.\n- UVR asks where to save the file. It suggests your Desktop.\n- A short text file inside says which version of UVR made it and on what kind of computer.\n- Your settings are included, so the problem can be repeated. Your Windows user name is taken out of every path.\nPlease Note: The logs name the files and folders you processed. Look inside the zip first if that matters to you.",
   page=PAGE_GENERAL, keywords=("logs", "crash", "report", "support", "bug", "zip", "problem"))

_t("reset_all_settings", "Reset All Settings to Default",
   "Puts every setting back to its default, after a confirmation. The input list and the output folder stay.",
   "Puts every setting in UVR back to its default, the look of the window included (theme, language and text "
   "size).\n"
   "- UVR asks you to confirm first.\n"
   "- Your input files and your output folder stay as they are. Your saved settings, your saved ensembles and "
   "your models aren't touched.\n"
   "- It can't be used while UVR is processing.\n"
   "Please Note: To reset one part only, use the ... button on the Advanced Controls bar.",
   page=PAGE_GENERAL, keywords=("reset", "defaults", "factory", "start over"))

_t("restart_application", "Restart Application",
   "Closes UVR and starts it again with the current settings.",
   "Closes UVR and opens it again. Your settings are saved first, so UVR comes back the way you left it.\n"
   "Please Note: UVR won't restart while it's processing, downloading a model or installing one. Wait for "
   "that to finish, or stop it, then try again.",
   page=PAGE_GENERAL, keywords=("restart", "relaunch", "close", "reopen"))

_t("is_show_advanced_main", "Open Advanced Controls on the main window",
   "Keeps the Advanced Controls open under the main controls, so the most useful settings of the chosen "
   "model or tool are always in view.",
   "This is the same setting as the Advanced Controls bar on the main window. When it's open, the most "
   "useful settings of the chosen model or tool sit right under the main controls.\n"
   "Note: On a small screen, the Advanced Controls scroll inside their space instead of making the window "
   "bigger.",
   page=PAGE_GENERAL, keywords=("advanced", "drawer", "tuning"))

_t("is_animate_banner", "Animate the banner",
   "Makes the waves in the banner move gently while the UVR window is in front. Turn it off for a still "
   "banner.",
   "The waves in the banner move in a loop while the window is in front and nothing is running. The motion "
   "slows down while a job runs and stops when the computer is busy, so it never slows down the window or "
   "your run. Turned off, the banner shows one still picture.",
   page=PAGE_GENERAL, keywords=("banner", "animation", "waves", "motion"))

_t("stop_icon", "Stop Button Icon",
   "Chooses the icon on the Stop button of the main window: a small square in a circle, or a plain square.",
   "The Stop button takes the place of Run Options while a job runs.\n"
   "- Circle: a small square inside a circle. This is the default.\n"
   "- Square: a plain square, like the Stop button on a music player.\n"
   "Only the icon changes. The button works the same way with both.",
   page=PAGE_GENERAL, keywords=("stop", "icon", "button", "square", "circle", "look"))

_t("is_splash_progress", "Show progress on the startup screen",
   "Shows a bar and a short line of text on the startup screen while UVR opens. Turn it off to see only the "
   "logo and the waves.",
   "While UVR opens, the startup screen shows a bar and a few words about what is being loaded. Turned off, it "
   "shows only the logo and the waves. UVR takes the same time to open either way.\n"
   "Note: You'll see the change the next time UVR opens.",
   page=PAGE_GENERAL, keywords=("startup", "splash", "screen", "progress", "bar", "loading", "logo"))

_t("donate", "Donate",
   "Opens UVR's Buy Me a Coffee page in your browser.",
   "The Donate button opens UVR's Buy Me a Coffee page in your browser. UVR is free to use. A donation is "
   "optional and helps the work on UVR continue. Nothing in UVR unlocks or changes either way.",
   page=PAGE_GENERAL, keywords=("donate", "donation", "support", "coffee", "free", "money"))

_t("is_reduce_motion", "Reduce motion",
   "Turns off all movement in the window. The Advanced Controls open at once instead of sliding, and the "
   "banner stands still.",
   "Reduce motion turns off every animation, for anyone who finds motion distracting or uncomfortable.\n"
   "- The Advanced Controls open and close at once instead of sliding.\n"
   "- The banner shows a still picture.\n"
   "- The Play button doesn't animate.",
   page=PAGE_GENERAL, keywords=("motion", "animation", "accessibility"))

_t("is_screen_reader_announcements", "Announce progress to screen readers",
   "Your screen reader tells you when a run starts, reaches each quarter, finishes, stops or fails, and "
   "reads the Settings Guide's status messages. When off, it still reads the progress bar.",
   "With this on, UVR tells your screen reader about things that happen away from the control you're on:\n"
   "- A run started, and on how many files.\n"
   "- A quarter, half and three quarters of the job are done.\n"
   "- The run finished and how many files it saved, was stopped, or failed and why.\n"
   "- A status message in the Settings Guide, such as a saved setting or a finished download.\n"
   "These announcements never move your focus and never cut off what's being read.\n"
   "Note: With this off, the screen reader still reads the progress bar's value when you land on it, and the "
   "console keeps every message as text.",
   page=PAGE_GENERAL, keywords=("screen reader", "nvda", "narrator", "voiceover", "announce", "accessibility", "progress"))

_t("is_high_contrast_outlines", "High contrast outlines",
   "Draws the border of every box, button and field in a stronger color, so the edges of the controls are "
   "easy to see. The theme's other colors stay the same.",
   "Normally the themes draw a quiet outline around each control, close to the color of the page. This "
   "option draws that outline in a stronger color, so every box, button and field has a clearly visible "
   "edge. It helps with low vision.\n"
   "- The focus frame and every other color stay the same.\n"
   "- Nothing moves or changes size.\n"
   "- It works in every theme.",
   page=PAGE_GENERAL, keywords=("contrast", "outline", "border", "low vision", "accessibility", "edges"))

_t("keyboard_shortcuts", "Keyboard Shortcuts",
   "Every main action has a key. Ctrl+Return starts, Ctrl+O chooses your songs, Ctrl+1 to Ctrl+3 switch the "
   "workflow and F1 explains the selected control. Ctrl+/ opens the full list.",
   "You can work the whole window from the keyboard. On macOS, use the Command key in place of Ctrl.\n"
   "Moving around:\n"
   "- Tab and Shift+Tab: move to the next or the previous control.\n"
   "- Arrow keys: move inside a box, a list or the workflow selector.\n"
   "- Space: tick or untick a check box.\n"
   "- Enter: press the selected button.\n"
   "- Escape: close a UVR window.\n"
   "Main actions:\n"
   "- F1: open the Help Guide at the selected control.\n"
   "- Ctrl+Return: start processing.\n"
   "- Ctrl+. (Control and the period key): stop processing, after the usual confirmation.\n"
   "- Ctrl+O: choose the input files.\n"
   "- Ctrl+Shift+O: choose the output folder.\n"
   "- Ctrl+I: open the Input Manager.\n"
   "- Ctrl+R: open the Finished Results.\n"
   "- Ctrl+, (Control and the comma key): open the Settings Guide.\n"
   "- Ctrl+D: open the Download Center.\n"
   "- Ctrl+1, Ctrl+2 and Ctrl+3: switch to Separation, Ensemble and Audio Tools.\n"
   "- Ctrl+Shift+A: open or close the Advanced Controls.\n"
   "- Ctrl+/: open this list.\n"
   "Inside the other windows:\n"
   "- Input Manager: Delete removes the selected file. Ctrl+Up and Ctrl+Down move it up or down the list.\n"
   "- Finished Results: Space plays and pauses. Left and Right move by 5 seconds, or 30 with Shift. Home and End "
   "jump to the start or the end.\n"
   "- A track's waveform (where you set a processing range): Space plays and pauses, I and O set In and Out, and "
   "[ and ] move the In point by one second, or the Out point with Shift.\n"
   "The Help Hints of the main controls name their shortcuts too.",
   page=PAGE_GENERAL, keywords=("keyboard", "shortcut", "keys", "hotkey", "ctrl", "accessibility", "tab", "enter"))

_t("command_line_path", "Add UVR to the command line (PATH)",
   "Lets you type UVR_CLI in any command window or script to separate songs without opening UVR, the same way you "
   "would run FFmpeg. Only command windows opened after the change will see it.",
   "UVR comes with a command line version, UVR_CLI.exe. It sits next to UVR.exe in the folder UVR is installed in, "
   "and it separates songs without opening the window, so you can use it in your own scripts or on a server.\n"
   "With this option ticked, UVR adds its folder to your PATH. The PATH is the list of folders Windows looks in "
   "when you type the name of a program, so you can type UVR_CLI from anywhere instead of the full path to the "
   "file.\n"
   "- It only changes your own Windows account, and it doesn't need administrator rights.\n"
   "- Command windows that are already open won't see the change. Close them and open a new one.\n"
   "- The installer has the same check box. Updates keep the entry pointing at the right folder, and "
   "uninstalling UVR takes it off again.\n"
   "- Unticking it takes UVR's folder off your PATH. Nothing else on your PATH is changed.\n"
   "Note: UVR's folder also holds its own copies of FFmpeg, FFprobe and Rubber Band. UVR's folder goes at the end "
   "of your PATH, so if you already have your own FFmpeg installed, Windows still finds yours first.\n"
   "The command line guide (COMMAND_LINE.md) lists every command with examples. Type UVR_CLI --help for a "
   "short summary.",
   page=PAGE_GENERAL, keywords=("command line", "cli", "uvr_cli", "path", "terminal", "command prompt",
                                "powershell", "script", "server", "automation"))

_t("accessibility", "Accessibility",
   "UVR works with a screen reader and from the keyboard alone. Every control has a name and an explanation, "
   "runs are announced, and you can adjust the text size, contrast and motion.",
   "- Screen readers: NVDA, Narrator, JAWS and VoiceOver read each control's name, state and value. A "
   "control's Help Hint is read as its description, in your language.\n"
   "- Keyboard: Tab moves through the window in reading order, Enter presses the selected button and Escape "
   "closes a window. The Keyboard Shortcuts entry lists every key.\n"
   "- Options: the Accessibility section of the General page holds Reduce motion, Announce progress to "
   "screen readers, High contrast outlines and the Keyboard Shortcuts list.\n"
   "- Text Size: on the same page, makes the whole window up to one and a half times larger.\n"
   "- Contrast: in every theme, the text and the focus frame stay clearly readable against the page.",
   page=PAGE_GENERAL, keywords=("accessibility", "screen reader", "keyboard", "low vision", "motion", "contrast"))

_t("is_keep_windows_centered", "Keep UVR windows centered on the main window",
   "UVR's other windows open centered over the main window and move along with it. If you move or resize "
   "one, it stays that way until you close it.",
   "With this on, the Settings Guide, the Help Guide, the Finished Results, the Input Manager and the "
   "dialogs open centered over the main window. They follow it when you drag it, and they always stay on a "
   "screen.\n"
   "- If you move or resize one of them, it keeps its place next to the main window and its size for as long "
   "as it's open.\n"
   "- When you close it and open it again, it's back in the center at its usual size.\n"
   "- The file pickers of your operating system aren't affected.",
   page=PAGE_GENERAL, keywords=("windows", "centered", "monitor", "screen"))

_t("is_open_results_player", "Open the Finished Results player when processing completes",
   "Opens the Finished Results player automatically when a run finishes, so you can listen to the stems "
   "right away.",
   "When a run finishes and has saved files, the Finished Results window opens with the stems loaded and "
   "ready to play. With this off, the Play button on the Start Processing row opens it whenever you want it.",
   page=PAGE_GENERAL, keywords=("results", "player", "automatically"))

_t("is_audible_scrub", "Play the sound while dragging across a waveform",
   "Lets you hear the song while you drag across its waveform in a player. Off by default: the sound waits "
   "and plays from where you let go.",
   "This is for the Finished Results player, the AutoMashup window and the input player.\n"
   "- Off (the default): while you drag, the playhead follows your mouse and the sound pauses. It plays again "
   "from the spot where you let go.\n"
   "- On: the sound follows your mouse as you drag, in short steps.",
   page=PAGE_GENERAL, keywords=("scrub", "drag", "waveform", "seek", "player"))

_t("is_show_timings", "Verbose Mode",
   "Adds technical details to the console, such as how the work was split up and how long each step took. "
   "Leave it off unless you want to watch those details live.",
   "Normally the console shows the file, the model, loading, processing, any warning and how long the run "
   "took. Verbose Mode adds:\n"
   "- The batch sizes (how much audio is processed at once) that the performance profile chose, and for "
   "which device.\n"
   "- The order an ensemble ran its models in.\n"
   "- A short timing summary of the run and its slowest steps.\n"
   "- The detailed lines about the output levels and the limiter (the step that keeps the loudest peaks "
   "under a set ceiling).\n"
   "Note: The full detail of every run is always kept on the Process Log page of the Settings Guide, so you "
   "only need this if you want to follow it as it happens.",
   page=PAGE_GENERAL, keywords=("timings", "performance", "slow", "profile", "details", "console", "diagnostics",
                                "verbose"))

_t("console_grip", "Console Size",
   "The console fills whatever height the window has left. Make the window taller or shorter to change its "
   "size.",
   "The console under Start Processing fills the space the window has left under the controls.\n"
   "- To make the console smaller, drag the bottom edge of the window up.\n"
   "- To make it larger, make the window taller.\n"
   "- The short grip over the console is always there. Drag it up to give the console some of the controls' "
   "room, and the controls scroll in the space that's left. Drag it back down to give the room back.\n"
   "Note: When the controls have no room left to give, dragging the grip doesn't change anything.",
   keywords=("console", "resize", "grip", "log", "height"))

_t("is_confirm_stop", "Ask Before Stopping",
   "Asks you to confirm before a running process is stopped.",
   "When this is on, UVR asks you to confirm before it stops a run, so a slip of the mouse doesn't end a long "
   "batch. Turn it off if you stop runs on purpose and don't want the extra click.",
   page=PAGE_GENERAL, keywords=("stop", "confirm", "cancel", "ask", "dialog"))

_t("is_offer_crash_report", "Report After a Crash",
   "After a crash, UVR offers to save a report the next time it opens.",
   "If UVR closes unexpectedly, it tells you the next time it opens and offers to save a report. The report is one zip file with UVR's logs, the same one Save Logs for Support makes.\n- Nothing is sent anywhere. The file is yours to send when you report the problem.\n- UVR only asks after a real crash. A power cut or a restart of your computer does not count.\nPlease Note: The logs name the files and folders you processed.",
   page=PAGE_GENERAL, keywords=("crash", "report", "closed", "unexpectedly", "logs", "bug"))

_t("is_task_complete", "Notification Chimes",
   "Plays a sound when a run finishes, and a different one when it fails or is stopped.",
   "Plays a short chime when a run completes, and a different one when it fails or is stopped. That way you "
   "can step away during a long batch of songs and still know when it is done.",
   page=PAGE_GENERAL, keywords=("chime", "sound", "notification"))

# =====================================================================================================
# Separation
# =====================================================================================================
_t("choose_model", "Choose Model",
   "Chooses the model that does the separation. Rest the mouse on a model to see what it's best for. Download "
   "More Models, at the bottom of the list, gets you more.",
   "A model is the trained network that separates the song. Every installed separation model is in this "
   "list, with its architecture (the kind of network it is, such as Roformer or Demucs) at the right of each "
   "row.\n"
   "- Star: click the star at the left of a row to make the model a favorite. Favorites sit at the top of "
   "the list.\n"
   "- Filter: the small button beside the list narrows it down by architecture, by what a model is best for "
   "(such as Vocals or Instrumental), or to your favorites.\n"
   "- Hover: rest the mouse on a model to see what it's best for.\n"
   "At the bottom of the list:\n"
   "- Install Model: add a model file you downloaded yourself.\n"
   "- Edit Model Config: view or correct the settings saved for the chosen model.\n"
   "- Manage Models: open the Installed Models page of the Settings Guide on the chosen model.\n"
   "- Open Model Folder: open the models folder in your file manager.\n"
   "- Download More Models: open the Download Center.\n"
   "Note for UVR5 users: Picking a model sets the process method for you, so saved settings work as before.",
   section=SECTION_SEPARATION, keywords=("model", "picker", "list", "architecture", "star", "favorite"))

_t("model_filter", "Filtering the Model List",
   "Narrows the model list down by architecture, by what a model is best for, or to your favorites. The "
   "first choice in each part of the menu shows everything again.",
   "The filter button beside Choose Model opens a menu in three parts:\n"
   "- Architecture (the kind of network a model is): All Architectures, VR, MDX, Demucs, SCNet, Bandit or "
   "Roformer.\n"
   "- Best For (what a model was made to separate): All Purposes, Vocals, Instrumental, Karaoke, Multi-Stem "
   "or Specialty.\n"
   "- Favorites: Show Favorites Only, and a line that adds the chosen model to your favorites or removes it.\n"
   "The parts work together. Picking Roformer and Instrumental, for example, shows only the Roformer models "
   "made for instrumentals.\n"
   "Please Note:\n"
   "- The filter button lights up while a filter is on.\n"
   "- If the filter hides the model you already chose, that model stays chosen.\n"
   "- A model that hasn't been given a purpose yet only shows under All Purposes.",
   section=SECTION_SEPARATION, keywords=("filter", "architecture", "best for", "favorites", "narrow"))

_t("favorites", "Favorites",
   "Star the models you use most. They move to the top of the list, and you can show them on their own.",
   "Every row in the Choose Model list and the Ensemble list has a star at its left.\n"
   "- Click the star to add or remove a favorite. Clicking it doesn't choose the model.\n"
   "- A filled star marks a favorite.\n"
   "- In the Choose Model list, favorites sit at the top, above a line.\n"
   "- Show Favorites Only, in the filter menu beside Choose Model, hides everything else.\n"
   "- Right click a row for the same choices.\n"
   "Note: A favorite stays with the model file, so giving the model a different display name (an alias) "
   "doesn't lose it.",
   section=SECTION_SEPARATION, keywords=("favorite", "favorites", "star", "starred", "pin"))

_t("saved_settings", "Select Saved Settings",
   "Saves your current settings under a name, or loads a set you saved before. This makes it easy to switch "
   "between setups you use often.",
   "Select Saved Settings lists the sets you saved, with Save Current Settings and Reset to Default at the "
   "bottom.\n"
   "- Save Current Settings: stores your settings under a name you choose.\n"
   "- Loading a set: applies its settings for the kind of model you have chosen (VR, MDX-Net or Demucs), "
   "plus the settings they all share. In the Ensemble workflow it applies everything.\n"
   "- Reset to Default: puts those same settings back to their defaults, the chosen model included. It doesn't "
   "ask first. To reset one part only, use the ... button on the Advanced Controls bar.\n"
   "Please Note: Your list of songs, the output folder and any processing ranges are never part of a saved "
   "set. Saved settings from UVR5 load without changes.",
   section=SECTION_SEPARATION, keywords=("preset", "save", "load", "reset", "settings"))

_t("drawer_menu", "More Options for This Section",
   "More options for this section: open all of its settings in the Settings Guide, or reset just this part "
   "to its defaults.",
   "The small ... button on the Advanced Controls bar, next to the name of the model type or tool, opens a "
   "short menu:\n"
   "- More Settings: opens the Settings Guide on the page with every setting of the chosen model type or "
   "tool, for example More Matchering Settings.\n"
   "- Reset to Defaults: puts only this part back to its default settings, for example Reset Matchering to "
   "Defaults. UVR asks you to confirm first.\n"
   "You can reach it with the keyboard too. Press Tab until it's highlighted, then Enter or Space opens the "
   "menu, and the arrow keys move through it.",
   section=SECTION_SEPARATION, keywords=("more", "options", "menu", "more settings", "reset", "defaults", "dots"))

_t("reset_section", "Reset This Part to Defaults",
   "Puts only this part of UVR back to its default settings. Everything else stays the way you set it.",
   "The ... button on the Advanced Controls bar holds it, for example Reset Matchering to Defaults. It resets "
   "only the settings of the model type or tool you have chosen.\n"
   "- UVR asks you to confirm first and lists exactly what will be reset.\n"
   "- A few settings are shared, like TTA and Shift Averaging. The list tells you when one is shared, because "
   "it goes back to its default everywhere it's used.\n"
   "- The model you picked, your other tools, your input files, your output folder, your saved settings, and "
   "your theme, language and text size stay as they are.\n"
   "- It can't be used while UVR is processing.\n"
   "Please Note: To put every setting in UVR back to its default, use Reset All Settings to Default on the "
   "General page of the Settings Guide.",
   section=SECTION_SEPARATION, keywords=("reset", "default", "defaults", "restore", "undo", "start over"))

_t("reset_page", "Reset This Page",
   "Puts only the settings on this page back to their defaults. The other pages stay the way you set them.",
   "Reset This Page is at the bottom of each page of the Settings Guide that has settings.\n"
   "- UVR asks you to confirm first and lists exactly what will be reset.\n"
   "- A few settings appear on more than one page, like TTA and Shift Averaging. The list tells you when one "
   "is shared, because it goes back to its default on every page.\n"
   "- On the General page, the theme, language, text size, accessibility options and Use Input Folder stay as "
   "they are, and the output format goes back to WAV.\n"
   "- On the Secondary Models and Pre-process & Vocal Split pages, the models you chose are cleared.\n"
   "- Your input files, your output folder and your saved settings are never changed.\n"
   "- It can't be used while UVR is processing.\n"
   "Please Note: To put every setting in UVR back to its default, use Reset All Settings to Default on the "
   "General page.",
   section=SECTION_SEPARATION, keywords=("reset", "default", "defaults", "page", "restore", "start over"))

_t("delete_saved_setting", "Delete User Saved Setting",
   "Removes a set of settings you saved. Choose it in the list, then click the button.",
   "The list shows every set you saved with Save Current Settings.\n"
   "- Choose one and click Delete User Saved Setting. UVR asks you to confirm first.\n"
   "- Only the saved set is removed. Your current settings stay as they are.",
   section=SECTION_SEPARATION, page=PAGE_GENERAL, keywords=("preset", "delete", "remove", "saved settings"))

_t("remove_saved_ensemble", "Remove Saved Ensemble",
   "Removes an ensemble you saved. Choose it in the list, then click the button.",
   "The list shows every ensemble you saved with Save Ensemble.\n"
   "- Choose one and click Remove Saved Ensemble. UVR asks you to confirm first.\n"
   "- Only the saved ensemble is removed. Your models are not touched.",
   section=SECTION_ENSEMBLE, page=PAGE_ENSEMBLE, keywords=("ensemble", "delete", "remove", "saved ensemble"))

_t("advanced_controls", "Advanced Controls",
   "Opens the most useful settings of the chosen model or tool, right under the main controls. The ... button "
   "on the bar opens the page with all of them.",
   "Click the Advanced Controls bar, or press Ctrl+Shift+A, to open up to three settings for the chosen "
   "model or tool:\n"
   "- VR models: Window Size and Aggression Setting. Window Size sets how wide a slice of the song the model "
   "looks at in each step, and Aggression sets how strongly the vocals are pulled out.\n"
   "- MDX-Net models and the newer networks: Segment Size and Overlap. The song is processed in pieces, and "
   "these set how long each piece is and how much the pieces overlap.\n"
   "- Demucs models: Segment and Overlap, which work the same way.\n"
   "- Most models: the Inference Enhancements button, which holds TTA and Shift Averaging. Both run the "
   "model more than once and average the results, which is often a little cleaner but slower.\n"
   "- Models that make several stems, with one stem chosen in Output Stems: the two switches that save only "
   "the chosen stem, or only what is left of the song without it.\n"
   "- Audio Tools: each tool's own settings. Align Inputs shows its timing, level and drift choices. Apollo "
   "Restore shows chunk size, overlap and TTA.\n"
   "The ... button on the bar, next to the name of the model type or tool, has More Settings, which opens "
   "the Settings Guide page with every setting of that model type or tool, and the reset for just those "
   "settings. Each setting has its own entry in this guide.\n"
   "Note: The window keeps its size. The console gets shorter first, and on a small screen the Advanced "
   "Controls scroll. With Reduce motion on, they open and close at once.",
   section=SECTION_SEPARATION, page=PAGE_GENERAL, keywords=("advanced", "drawer", "tuning", "more settings"))

_t("save_format", "Output Format",
   "Sets the file type of your results. WAV is full quality, FLAC is the same quality in smaller files, and "
   "MP3 makes the smallest files.",
   "- WAV: uncompressed audio, saved at the WAV Type (bit depth) chosen on the General page.\n"
   "- FLAC: the same audio, made smaller without losing anything, at the FLAC Compression Level.\n"
   "- MP3: made much smaller by dropping some detail, at the MP3 Bitrate. It needs FFmpeg, a free audio "
   "converter that comes with UVR on Windows.\n"
   "Choose WAV or FLAC for anything you'll edit or process again, and MP3 for sharing or saving space.\n"
   "Please Note: Without FFmpeg, an MP3 result is saved as WAV instead, and the console tells you.",
   section=SECTION_SEPARATION, page=PAGE_GENERAL, keywords=("wav", "flac", "mp3", "format", "file type"))

_t("wav_type_set", "WAV Type",
   "Sets the precision (bit depth) of WAV files. PCM_16 is CD quality and the smallest, PCM_24 is the studio "
   "standard, and 32-bit Float keeps everything the model made, even peaks louder than the maximum.",
   "Bit depth is how finely each sample of the audio is stored. More bits means more precision and larger "
   "files.\n"
   "- PCM_16: 16 bit, CD quality, the smallest files. The default.\n"
   "- PCM_24: 24 bit, the usual precision in a studio.\n"
   "- PCM_32 and PCM_U8: 32 bit and 8 bit, rarely needed.\n"
   "- 32-bit Float and 64-bit Float: store exactly what the model produced, including peaks above full scale "
   "(louder than a normal file can hold).\n"
   "Choose PCM_16 or PCM_24 for files you'll share, and 32-bit Float for stems you'll mix or process "
   "further.\n"
   "Please Note: A PCM file can't hold a peak above full scale, so that peak is clipped (cut off flat at the "
   "top). The console tells you when that happens.",
   section=SECTION_SEPARATION, page=PAGE_GENERAL, keywords=("wav", "bit depth", "pcm", "float", "precision"))

_t("mp3_bit_set", "MP3 Bitrate",
   "Sets the quality of MP3 files. 320k sounds best. 128k makes small files that are still fine for most "
   "uses.",
   "The bitrate is how much data each second of the MP3 gets. It goes from 32k to 320k, and the default is "
   "320k. A higher bitrate sounds better and takes more space.\n"
   "Please Note:\n"
   "- It only applies when the output format is MP3.\n"
   "- MP3 output needs FFmpeg, a free audio converter. Without it, the file is saved as WAV.\n"
   "- An MP3 has no bit depth, so the WAV Type setting doesn't apply to it.",
   section=SECTION_SEPARATION, page=PAGE_GENERAL, keywords=("mp3", "bitrate", "ffmpeg", "kbps"))

_t("flac_compression_level", "FLAC Compression Level",
   "Sets how hard the FLAC encoder works to shrink the file. 0 is the fastest, 8 makes slightly smaller "
   "files, and the sound is identical at every level.",
   "FLAC is lossless at every level, which means the audio comes back exactly the same. Only the file size "
   "and the time it takes to save the file change.\n"
   "- 0: the fastest, with the largest files.\n"
   "- 5: the default, a good middle ground.\n"
   "- 8: the smallest files, and the slowest to save.\n"
   "Note: It only applies when the output format is FLAC.",
   section=SECTION_SEPARATION, page=PAGE_GENERAL, keywords=("flac", "compression", "lossless", "size"))

# =====================================================================================================
# Choosing Models
# =====================================================================================================
_t("architectures", "Architectures",
   "The architecture is the kind of neural network a model is built on: VR, MDX-Net, MDX23C, the Roformers, "
   "SCNet, Bandit, Demucs or Apollo. Each one separates audio in its own way and comes with its own "
   "settings.",
   "Every model is built on one architecture, and UVR shows it beside the model's name. The architecture "
   "also decides which settings appear in the Advanced Controls, the drawer of extra options under the main "
   "controls.\n"
   "- VR: the oldest family. It works on the spectrogram, which is a picture of the sound's frequencies over "
   "time, and it's light on memory.\n"
   "- MDX-Net: the classic family of vocal and instrumental models.\n"
   "- MDX23C, BS-Roformer, Mel-Band Roformer, SCNet and Bandit: newer networks that each come with a config "
   "file. The Roformers are among the cleanest models available today.\n"
   "- Demucs: separates a song into drums, bass, other and vocals in one run.\n"
   "- Apollo: restores audio damaged by lossy compression, the kind used by low bitrate MP3s. You'll find it "
   "in the Audio Tools, not in the model list.\n"
   "Note: UVR reads the architecture from the model itself, never from its file name, so renaming a file "
   "doesn't change it.",
   section=SECTION_MODELS, keywords=("vr", "mdx", "mdx23c", "roformer", "scnet", "bandit", "demucs", "apollo", "architecture", "family"))

_t("best_for", "Best For",
   "Best For tells you what a model was made to produce: Vocals, Instrumental, Karaoke, Multi-Stem or "
   "Specialty. A model can be good for more than one of these.",
   "Best For says what a model was trained to do. It has nothing to do with the architecture. A stem is one "
   "part of a song that a model pulls out, such as the vocals or the drums.\n"
   "- Vocals: the model aims for the cleanest possible vocal.\n"
   "- Instrumental: the model aims for the cleanest possible instrumental, with the vocals removed. Many "
   "models are good at both.\n"
   "- Karaoke: the model takes out the lead vocal and keeps the backing vocals with the music.\n"
   "- Multi-Stem: the model makes several stems at once, such as drums, bass, other and vocals.\n"
   "- Specialty: the model does one particular job, such as removing reverb, echo, noise or crowd sound.\n"
   "You can narrow the model list to one of these with the filter button beside it, under the Best For "
   "heading. The hint that appears over each model in the list and the Download Center use the same "
   "categories. In the Download Center the filter is called Use Case.\n"
   "Note: The categories come from a list that ships with UVR, never from a file name. A model nobody has "
   "classified yet only shows when the filter is set to All Purposes.",
   section=SECTION_MODELS, keywords=("best for", "use case", "vocals", "instrumental", "karaoke", "multi-stem",
                                     "specialty", "purpose", "which model"))

_t("which_model", "Which Model Should I Use?",
   "For a vocal or an instrumental, pick a model made for that job. For drums, bass and the rest, pick a "
   "Multi-Stem model. For the cleanest result, run an Ensemble, which combines two or three models.",
   "Start from what you want to end up with. The filter button beside the model list can show only the "
   "models made for one job, under its Best For heading.\n"
   "- The vocal of a song: a Vocals model. A Roformer or MDX-Net model is a good first choice.\n"
   "- A backing track without vocals: an Instrumental model.\n"
   "- Drums, bass and other parts on their own: a Multi-Stem model, such as Demucs.\n"
   "- The lead and backing vocals apart: a Karaoke model, or the Vocal Splitter on the Pre-process & Vocal "
   "Split page.\n"
   "- Reverb, echo, noise or crowd sound removed: a Specialty model. It's usually run on a stem you have "
   "already separated, such as a vocal.\n"
   "Tips:\n"
   "- Sample Mode in Run Options processes a short piece of the song, so you can compare models in seconds "
   "before the full run.\n"
   "- When one model leaves artifacts (unwanted leftover sounds), an Ensemble of two or three models of the "
   "same kind usually evens them out.\n"
   "- The Download Center has more models, sorted into the same categories.",
   section=SECTION_MODELS, keywords=("which model", "recommend", "best", "choose", "vocal", "instrumental", "drums"))

_t("where_models_live", "Where Models Live",
   "UVR keeps all its models in one models folder, with a subfolder for each model family. Open Model "
   "Folder, at the bottom of the model list, opens it for you.",
   "The easiest way to add a model is the Download Center or Install Model. Both put every file in the right "
   "place for you. If you prefer to place files by hand, each family has its own folder inside the models "
   "folder:\n"
   "- VR models: VR_Models.\n"
   "- MDX-Net models and the newer networks (MDX23C, Roformer, SCNet, Bandit): MDX_Net_Models. Their yaml "
   "config files go in its model_data/mdx_c_configs folder.\n"
   "- Demucs models: Demucs_Models, with v3 and v4 models in its v3_v4_repo folder.\n"
   "- Apollo models: Apollo_Models.\n"
   "- The other tool models (MedleyVox, UniverSR, Historical Denoiser, AudioSR, MuScriptor): a folder each.\n"
   "UVR watches these folders and lists new files automatically. Open Model Folder is at the bottom of the "
   "model list and on the Settings Guide pages.\n"
   "Note: To bring your models over from UVR5, use Bring Over from UVR5 on the General page of the Settings "
   "Guide. To keep the models folder somewhere else, set the UVR_MODELS_DIR environment variable or start UVR "
   "with the --models-dir option.",
   section=SECTION_MODELS, keywords=("folder", "directory", "models", "place", "uvr_models_dir"))

_t("install_model", "Install Model",
   "Installs a model file you downloaded yourself. UVR works out what kind of model it is, puts it in the "
   "right folder and loads it once to make sure it works.",
   "Install Model is at the bottom of the model list and on the Installed Models page of the Settings Guide. It "
   "installs one model file at a time:\n"
   "1. UVR reads the file to find out what type of model it is. If the file could be more than one type, it "
   "asks you.\n"
   "2. Choose Copy, which leaves your original file where it is, or Move.\n"
   "3. If the model needs a yaml config file, UVR takes it from the same folder as the model file, or asks you "
   "to choose it.\n"
   "4. If UVR doesn't recognize the model, it asks you for its settings (see Unrecognized Models).\n"
   "5. UVR loads the model once on the processor to check that it works. If it fails, it's removed again, your "
   "own file is left untouched and the reason is written to the Error Log.\n"
   "Accepted files:\n"
   "- VR: a .pth file.\n"
   "- MDX-Net: an .onnx or .ckpt file.\n"
   "- MDX23C, Roformer, SCNet and Bandit: a .ckpt, .pth or .safetensors file together with its yaml config.\n"
   "- Demucs: a v3 or v4 .yaml with its .th files in the same folder, or a v1 or v2 .th or .gz file.\n"
   "- Apollo and the other tool models: install these from the model list of their own tool in the Audio Tools.\n"
   "Note: If the model is already installed, even under another name, UVR tells you and doesn't copy it again.",
   section=SECTION_MODELS, keywords=("install", "import", "model", "copy", "move", "uid", "hash"))

_t("install_model_type", "Model Type",
   "The kind of model UVR thinks the file is. When the file makes it clear, UVR sets it for you. When it "
   "could be more than one kind, you choose.",
   "The type decides which folder the model goes to, how it's loaded and which settings UVR asks you for. "
   "Several kinds of model use the same file extensions, so UVR looks inside the file to tell them apart.\n"
   "- An .onnx file is always an MDX-Net model.\n"
   "- A .pth, .ckpt or .bin file is examined, and the type is set from what it contains.\n"
   "- BS-Roformer and Mel-Band Roformer files look the same inside, so UVR asks you which one it is. The "
   "yaml config file that came with the model tells you the answer.",
   section=SECTION_MODELS, keywords=("type", "architecture", "detect", "roformer"))

_t("install_config", "Model Config",
   "The yaml config file is a small text file that describes how an MDX23C, Roformer, SCNet, Bandit or "
   "Apollo model is built. UVR finds it next to the model when it can, or asks you to choose it, and copies "
   "it in with the model.",
   "The newer networks and Apollo can't load without their yaml config file. It normally comes in the same "
   "download as the model.\n"
   "- UVR looks in the model file's own folder first. It uses a yaml with the same name as the model, or the "
   "only yaml there that fits the chosen model type.\n"
   "- When more than one could fit, you choose.\n"
   "- A config that doesn't match the model type is refused, for example a Mel-Band Roformer config for a "
   "BS-Roformer model.\n"
   "Note: The config is copied into UVR's config folder along with the model. If the model doesn't load with "
   "it, the config is removed again.",
   section=SECTION_MODELS, keywords=("config", "yaml", "roformer", "mdx23c", "scnet", "bandit", "apollo"))

_t("install_copy_move", "Copy or Move",
   "Copy leaves your original file where it is. Move deletes the original, but only after the model is "
   "installed and has passed its check.",
   "- Copy: the default and the safer choice. Your file stays where it was, and UVR keeps its own copy.\n"
   "- Move: puts the model in UVR and deletes your original only after the installed copy has loaded "
   "successfully. If the model fails its check, you never lose the file.",
   section=SECTION_MODELS, keywords=("copy", "move", "original"))

_t("install_source", "From Hugging Face or Manual",
   "Two ways to install a model. From Hugging Face: paste the link of the model's page and UVR does the rest. "
   "Manual: install a model file you already downloaded.",
   "Install Model opens on From Hugging Face, because it's the easiest way.\n"
   "- From Hugging Face: paste the link of a model's Hugging Face page. If the model's developer put a "
   "uvr.json file on the page, UVR downloads the model, checks it and installs it. No downloads folder, no "
   "picking files.\n"
   "- Manual: the way it has always worked. Choose a model file you already have and UVR installs it.\n"
   "Note: If you choose or drop a file, UVR switches to Manual for you.",
   section=SECTION_MODELS, keywords=("hugging face", "huggingface", "link", "manual", "download", "uvr.json"))

_t("install_hf_link", "Model Page Link",
   "Paste the link of a model's page on huggingface.co. A link to the page, a folder or one of its files all "
   "work.",
   "Copy the address of the model's page from your browser and paste it here, or press Paste.\n"
   "- Links like huggingface.co/name/model, or a folder or file inside it, all work.\n"
   "- Datasets, Spaces and other websites aren't model pages, so UVR won't use them.\n"
   "- Press Check, or Enter, to read the page.",
   section=SECTION_MODELS, keywords=("hugging face", "link", "paste", "url", "page"))

_t("install_hf_check", "Check",
   "Reads the page's uvr.json and shows you what the model is before anything is downloaded.",
   "The uvr.json file is a small file the model's developer puts next to the model. It tells UVR which files to "
   "download and how the model is built. UVR reads only that file, checks every line of it, and shows you "
   "the model's name, type, author, license and download size.\n"
   "- If the page holds several models, choose the one you want.\n"
   "- If the page has no uvr.json yet, UVR tells you. Download the model in your browser and use the Manual "
   "tab.\n"
   "- If the model needs a network UVR doesn't have yet, UVR tells you that too.",
   section=SECTION_MODELS, keywords=("check", "uvr.json", "hugging face", "card"))

_t("install_hf_install", "Install and Stop",
   "Downloads the model's files, checks each one and installs the model. Stop pauses the download, and the "
   "next try goes on from where it stopped.",
   "Install downloads exactly the files the page's uvr.json lists, nothing else.\n"
   "- Every file is checked against uvr.json. If one doesn't match, nothing is installed.\n"
   "- UVR then reads the model itself, the same way as the Manual tab, and loads it once to make sure it "
   "works. If anything fails, nothing is changed.\n"
   "- Stop, or closing the window, stops the download. What was downloaded is kept for the next try.\n"
   "Note: If the model is already installed, even under another name, UVR tells you and doesn't copy it "
   "again.",
   section=SECTION_MODELS, keywords=("install", "download", "stop", "resume", "hugging face"))

_t("install_hf_notice", "Community Models",
   "Models from Hugging Face are made by the community. UVR checks that the files are safe to load and that "
   "they work, but not who made them or how good they are.",
   "UVR never runs code from a model page, and every file is checked before it's installed. What UVR can't "
   "check is who made a model, whether its license lets you use it the way you want, or how it sounds.\n"
   "- Install models from developers you know or that the community recommends.\n"
   "- The author and license shown come from the model's page, as its developer wrote them.",
   section=SECTION_MODELS, keywords=("community", "safe", "trust", "license", "hugging face"))

_t("model_alias", "Model Aliases",
   "An alias is your own display name for a model. It can use letters, digits, spaces and hyphens, up to 25 "
   "characters (20 for Apollo models). The file itself keeps its name.",
   "An alias is the name UVR shows for a model everywhere: the model lists, the Ensemble list, the secondary "
   "model lists, saved settings and saved ensembles. You can set it while installing a model, or later on "
   "the Installed Models page of the Settings Guide.\n"
   "- Allowed: letters, digits, spaces and hyphens, up to 25 characters (20 for Apollo models). Each word "
   "starts with a capital letter.\n"
   "- It must be different from the name of every other model of the same architecture.\n"
   "- The file is never renamed, so favorites, saved settings and saved ensembles keep pointing at the same "
   "model.\n"
   "- Remove Alias brings back the model's original name.\n"
   "- Demucs models can't have an alias.",
   section=SECTION_MODELS, keywords=("alias", "rename", "name", "display name"))

_t("model_pre_proc_choice", "Pre-process Model for a Model",
   "Decides whether this model works on the Pre-process Model's instrumental while Activate Pre-process Model "
   "is on. Automatic is the default and the right choice for most models. Choose Always for an instrument "
   "model UVR does not recognize.",
   "The Pre-process Model removes the vocals first, so an instrument model or a multi-stem model works on a "
   "cleaner instrumental. This choice belongs to one model and is kept like its alias. You can set it while "
   "installing a model, on the Installed Models page of the Settings Guide, or in the Model Settings window.\n"
   "- Automatic: the default. UVR decides from the model's stems. Instrument models, such as guitar, bass, "
   "drums or piano models, and multi-stem models use it. Vocal models never do.\n"
   "- Always: the model uses it even when UVR does not recognize its stem, for example an instrument with an "
   "unusual name. A vocal, karaoke or backing vocal model still never uses it, because it would get a song "
   "with the vocals already removed.\n"
   "- Never: this model never uses it.\n"
   "Nothing happens unless Activate Pre-process Model is on and a Pre-process Model is chosen, on the "
   "Pre-process & Vocal Split page. The Process Log says for each run whether the Pre-process Model was used "
   "and why not. Demucs models have no choice: those with three stems or more use it, two stem models never do.",
   section=SECTION_MODELS, keywords=("pre-process", "preprocess", "instrument", "always", "never", "automatic"))

_t("installed_models", "Installed Models",
   "Lists every model UVR has, with its file, type, UID and settings file. This is also where you set or "
   "remove a model's alias, its custom display name.",
   "The Installed Models page of the Settings Guide lists every model in the models folders. Choose a model "
   "to:\n"
   "- See its file name, its type, its UID and the settings file UVR keeps for it, and copy any of them.\n"
   "- Set, change or remove its alias, the display name you give it.\n"
   "- Open the folder it's in.\n"
   "- Edit its settings.\n"
   "Manage Models, at the bottom of the model list, opens this page with that model already chosen.\n"
   "Note: The UID is a fingerprint of the file's contents. It's how UVR recognizes a model no matter what "
   "the file is called.",
   section=SECTION_MODELS, page=PAGE_MODELS, keywords=("installed", "manage", "models", "alias", "uid"))

_t("installed_models_view", "Details or Delete Models",
   "Two tabs for your installed models. Details shows one model's file, alias and settings. Delete Models "
   "is where you delete the models you no longer need.",
   "- Details: choose a model to see its file name, type and UID, set its alias, or edit its settings.\n"
   "- Delete Models: tick one model or many, then delete them in one go.",
   section=SECTION_MODELS, page=PAGE_MODELS, keywords=("delete", "remove", "details", "tab"))

_t("delete_models", "Delete Models",
   "Tick the models you no longer need, then click Delete Selected Models. They go to the Recycle Bin (the "
   "Trash on a Mac), so you can still bring one back.",
   "Deleting models you no longer use gives space back on your drive once you empty the Recycle Bin.\n"
   "- Tick each model you want to delete. Search narrows the list, and Select All ticks every model the list "
   "shows. The line under the list says how many are ticked, and how many of them your search hides.\n"
   "- Click Delete Selected Models. UVR asks first, and says which models and how much space emptying the "
   "Recycle Bin gives back.\n"
   "The files go to the Recycle Bin (the Trash on a Mac), so you can bring a model back from there until you "
   "empty it. A model's alias goes with it. Its saved settings stay, so they're back if you install it again. A "
   "Demucs model is several files, so bring back every file that went with it.\n"
   "If a deleted model was picked anywhere, for example on a page, as a secondary model or in the Ensemble "
   "list, that choice is cleared.\n"
   "Ticks are for now. Leaving the page or closing the Settings Guide clears them.\n"
   "Note: A model brought over from UVR5 on the same drive is shared with UVR5. Deleting it here removes it "
   "from UVR6 only, UVR5 keeps it, and no space comes back.\n"
   "Note: A drive with no Recycle Bin, like a USB stick or a network drive, can't take deleted models. UVR asks "
   "again before deleting them there for good, and then they can't be brought back.\n"
   "Note: Models can't be deleted while UVR is processing, or while a model is downloading or being "
   "installed.",
   section=SECTION_MODELS, page=PAGE_MODELS,
   keywords=("delete", "remove", "uninstall", "free space", "recycle bin", "trash", "disk space"))

_t("copy_model_name", "Copy Name",
   "Copies the chosen model's file name, so you can paste it into a message or a search.",
   "Copy Name puts the chosen model's file name on the clipboard, exactly as it is in the models folder. "
   "Paste it wherever you need it, for example when you ask about a model or look it up online.\n"
   "Note: An alias doesn't change the file name, so this is always the name of the file itself.",
   section=SECTION_MODELS, page=PAGE_MODELS, keywords=("copy", "name", "file name", "clipboard"))

_t("copy_model_uid", "Copy UID",
   "Copies the chosen model's UID, the fingerprint UVR uses to recognize it. Include it when you report a "
   "problem with a model.",
   "Copy UID puts the chosen model's UID on the clipboard.\n"
   "- The UID is a fingerprint of the file's contents. Two files with the same UID are the same model, "
   "whatever they are called.\n"
   "- UVR uses it to find the model's settings.\n"
   "- Include it when you ask about a model or report a problem with one.\n"
   "Note: Demucs models have no UID, so Copy UID is not available for them.",
   section=SECTION_MODELS, page=PAGE_MODELS, keywords=("copy", "uid", "hash", "fingerprint", "clipboard"))

_t("copy_model_info", "Copy All",
   "Copies everything shown about the chosen model, its name, type, UID and settings file, in one go. Paste "
   "it into a report so others know exactly which model you used.",
   "Copy All puts every line shown about the chosen model on the clipboard:\n"
   "- Model: the file name.\n"
   "- Type: the kind of model it is.\n"
   "- Model UID: the fingerprint UVR recognizes it by.\n"
   "- Settings File: what the model runs with. That is the file with your own settings for it, the config "
   "(a .yaml file) it runs with, or Built in when UVR already knows the model's settings.\n"
   "Paste it into a bug report or a message so others know exactly which model you used.",
   section=SECTION_MODELS, page=PAGE_MODELS, keywords=("copy", "all", "details", "report", "clipboard"))

_t("open_model_settings_file", "Open Settings File",
   "Opens the folder that holds the file the chosen model runs with: your own settings for it, or its "
   "config. It is only available when the model has such a file.",
   "Open Settings File opens the folder that holds the file named on the Settings File line.\n"
   "- Your settings for this model: the settings you gave the model, with Edit Model Config or when UVR asked "
   "you for them.\n"
   "- The config this model runs with: the .yaml file that describes the model, for the models that need "
   "one, such as Roformer and MDX23C models.\n"
   "- Built in: UVR already knows this model's settings, so there is no file to open and the link is not "
   "available.\n"
   "Note: To change a model's settings, use Edit Model Config rather than editing the file by hand.",
   section=SECTION_MODELS, page=PAGE_MODELS, keywords=("settings file", "json", "open", "folder", "config"))

_t("edit_model_config", "Edit Model Config",
   "Opens the settings UVR keeps for the chosen model, such as which stem it produces or which config file "
   "it uses. Known models are set up for you, so only change these if a model gives silence, noise or an "
   "error.",
   "Edit Model Config, at the bottom of the model list, opens the Model Settings window for the chosen "
   "model. What you can change depends on the model's architecture:\n"
   "- VR model: the model param file and the primary stem, which is the main stem the model produces.\n"
   "- MDX-Net model: the N_FFT scale, the dimensions and the volume compensation.\n"
   "- MDX23C, Roformer, SCNet or Bandit model: the yaml config and the model type.\n"
   "- Demucs models have no settings to edit here.\n"
   "Note: A wrong value shows up as silence, noise or an error. The page you downloaded the model from "
   "usually says what the model needs.",
   section=SECTION_MODELS, keywords=("config", "parameters", "n_fft", "model param", "yaml"))

_t("unrecognized_models", "Unrecognized Models",
   "When UVR doesn't recognize a model, it asks you once for the model's settings and remembers your answer. "
   "Clear Auto-Set Cache forgets those answers.",
   "UVR recognizes a model by a fingerprint (hash) of its file. If a model isn't in UVR's built-in tables, "
   "it's unrecognized, and UVR needs you to tell it how the model is set up.\n"
   "- UVR asks for the model's settings once and remembers your answer.\n"
   "- A wrong answer shows up as silence, noise or an \"invalid dimensions\" error.\n"
   "- To correct the answer for one model, use Edit Model Config at the bottom of the model list.\n"
   "- To forget every answer and be asked again, use Clear Auto-Set Cache on the VR Architecture or MDX-Net "
   "page of the Settings Guide.",
   section=SECTION_MODELS, page=PAGE_VR, keywords=("unrecognized", "hash", "parameters", "cache"))

# =====================================================================================================
# Output Stems
# =====================================================================================================
_t("output_stems", "Output Stems",
   "Chooses which stems (separated parts of the song) are saved. A two stem model can save both stems or "
   "just one. A model with three or more stems offers All Stems or any single one.",
   "A stem is one part of the song the model separates out, such as the vocals or the drums.\n"
   "- Two stem model, such as one that makes vocals and instrumental: save both stems, only the first or "
   "only the second.\n"
   "- Multi stem model (three or more stems, such as Demucs): save All Stems or pick one stem. Open the list "
   "to see every stem the model makes. When you pick one, two switches named after it appear in the "
   "Advanced Controls. One saves that stem alone, the other saves the mix without it.\n"
   "Saving only the stem you need saves disk space and time.",
   section=SECTION_STEMS, keywords=("vocals only", "instrumental only", "stem", "all stems", "output"),
   keys=("is_primary_stem_only", "is_secondary_stem_only", "mdx_stems", "demucs_stems"))

_t("stem_only", "Stem Only",
   "Saves only this stem and skips the other file. Use it when you only need one of the two.",
   "A multi stem model makes three or more stems, such as vocals, drums, bass and other. While Output Stems "
   "says All Stems, every stem is saved, and the Advanced Controls only tell you how to save one.\n"
   "When you pick a single stem in Output Stems, two switches named after that stem appear in the Advanced "
   "Controls:\n"
   "- The first saves only the stem you picked, for example just the drums.\n"
   "- The second saves only the rest of the song, which is the mix without that stem.\n"
   "- With neither on, both files are saved.\n"
   "Note: Only one of the two can be on at a time. With a two stem model, you make the same choice in Output "
   "Stems instead.",
   section=SECTION_STEMS, keywords=("only", "stem", "primary", "secondary"),
   keys=("is_primary_stem_only_Demucs", "is_secondary_stem_only_Demucs"))

_t("choose_stems", "Choose Stems",
   "Chooses which stems a multi stem model saves: all of them, or just one. A stem is one separated part of "
   "the song, such as the drums.",
   "A multi stem model separates a song into three or more parts, called stems. It offers:\n"
   "- All Stems: saves every stem the model makes, usually drums, bass, other and vocals. Six stem Demucs "
   "models add guitar and piano.\n"
   "- One stem: the run focuses on that stem. Two switches in the Advanced Controls then let you save that "
   "stem alone, or the mix without it.",
   section=SECTION_STEMS, keywords=("stems", "all stems", "drums", "bass", "other", "vocals", "multi stem"))

# =====================================================================================================
# Ensemble
# =====================================================================================================
_t("ensemble_overview", "Ensemble Mode",
   "Ensemble Mode runs two or more models on the same song and merges their results, which usually sounds "
   "cleaner than any single model. Choose a stem pair, a way to merge and the models.",
   "An ensemble runs every model you tick on the song, then merges their versions of each stem (each "
   "separated part, such as the vocal). Different models make different mistakes, so the merged result is "
   "usually cleaner than any one of them. It takes one run per model, so it takes longer.\n"
   "1. Main Stem Pair: choose which stems the ensemble makes, for example Vocals/Instrumental.\n"
   "2. Ensemble Algorithm: choose how the versions are merged.\n"
   "3. Available Models: tick two or more models. The list only shows models that can make the pair you "
   "chose.\n"
   "4. Press Start Processing. If something is still missing, a line under the controls tells you what.\n"
   "Two or three good models are usually enough. Going past four or five rarely improves the result.\n"
   "Note: Saved Ensembles lets you save and load whole ensembles. The output options are on the Ensemble "
   "page of the Settings Guide.",
   section=SECTION_ENSEMBLE, keywords=("ensemble", "combine", "models", "merge"))

_t("ensemble_main_stem", "Main Stem Pair",
   "Chooses which stems the ensemble makes, such as Vocals and Instrumental, or Drums and No Drums. 4 Stem "
   "Ensemble and Multi-stem Ensemble merge every stem the models have in common.",
   "The pair you choose decides which models are offered in Available Models and which files are saved.\n"
   "- Vocals/Instrumental, Other/No Other, Drums/No Drums and Bass/No Bass: you get the named stem, and the "
   "rest of the song without it.\n"
   "- 4 Stem Ensemble: uses the four stem models and merges their drums, bass, other and vocals.\n"
   "- Multi-stem Ensemble: uses any model and merges whatever stems the chosen models have in common.\n"
   "The model list only shows models that can make the pair you chose.",
   section=SECTION_ENSEMBLE, keywords=("stem pair", "4 stem", "multi stem", "jungle"), keys=("ensemble_main_stem",))

_t("ensemble_algorithm", "Ensemble Algorithm",
   "How the models' versions of a stem are merged. Maximum sounds fuller but lets more of the other parts "
   "through. Minimum sounds cleaner but thinner. Median drops a mistake only one model makes, and Average "
   "blends them all evenly.",
   "Each model gives its own version of every stem, and the algorithm decides how those versions become one. "
   "Each algorithm comes in two forms. Spectrum compares the versions by their frequency content, and "
   "Waveform compares the raw audio samples directly.\n"
   "- Maximum: keeps the loudest version of each part of the sound. Fuller, but with more bleed, which is "
   "leftover sound from the other stem, such as traces of the music in the vocal.\n"
   "- Minimum: keeps the quietest version. Cleaner, but it can sound thin or muffled.\n"
   "- Median: keeps the middle value, so a mistake that only one model makes drops out. It needs three or "
   "more models. With two, it gives the same result as Average.\n"
   "- Average: blends all versions equally. A safe, balanced choice.\n"
   "For a stem pair, the first algorithm merges the first stem and the second merges the other. The default, "
   "Max Spectrum / Min Spectrum, aims for a full vocal and a clean instrumental.\n"
   "Note: 4 Stem Ensemble and Multi-stem Ensemble use one algorithm for every stem.\n"
   "Note for UVR5 users: Max Spec, Min Spec and Average are now called Maximum Spectrum, Minimum Spectrum "
   "and Average Waveform.",
   section=SECTION_ENSEMBLE, keywords=("max spec", "min spec", "average", "median", "maximum", "minimum", "spectrum",
                                       "waveform", "algorithm"), keys=("ensemble_type",))

_t("ensemble_fft_size", "FFT Size",
   "The size of the slices of sound the Spectrum algorithms compare when merging. Larger tells pitches apart "
   "better, smaller follows timing better. 2048 is the usual value, and it rarely makes an audible "
   "difference.",
   "The Spectrum algorithms compare the models' versions in short slices of sound called frames. FFT Size is "
   "the length of one frame in samples, from 256 to 16384.\n"
   "- Larger: tells close pitches apart better, but follows quick changes in timing less closely.\n"
   "- Smaller: the opposite, sharper timing and coarser pitch.\n"
   "- 2048: the default, and the value UVR5 used. Leave it here if unsure.\n"
   "It rarely changes the result audibly. You can also find it in the Advanced Controls of the Ensemble "
   "workflow.\n"
   "Note: The Waveform algorithms don't use it, and it's disabled while Ensemble Waveforms is on.",
   section=SECTION_ENSEMBLE, page=PAGE_ENSEMBLE, keywords=("fft", "frame", "spectrogram", "ensemble"))

_t("ensemble_hop_divisor", "Hop Size",
   "How far the Spectrum merge moves from one slice of sound to the next, as a share of the FFT Size. FFT / "
   "2 is the usual value. Smaller steps take longer and rarely sound different.",
   "The Spectrum algorithms compare sound in short overlapping slices called frames. Hop Size is the step "
   "from one frame to the next, as a fraction of the FFT Size.\n"
   "- FFT / 2: the default, and the value UVR5 used. Leave it here if unsure.\n"
   "- FFT / 4 and FFT / 8: the frames overlap more, which takes longer. Worth a try when a merge sounds "
   "smeared on fast material.\n"
   "Note: The Waveform algorithms don't use it, and it's disabled while Ensemble Waveforms is on.",
   section=SECTION_ENSEMBLE, page=PAGE_ENSEMBLE, keywords=("hop", "spectrogram", "ensemble"))

_t("ensemble_trim_shortest", "Length Handling",
   "Decides what happens when the files being merged aren't the same length. Pad to Longest fills the "
   "shorter ones out with silence. Trim to Shortest cuts every file down to the shortest one.",
   "When models separate the same song, their versions of a stem are always the same length. So this mainly "
   "matters for Manual Ensemble, where you pick the files yourself.\n"
   "- Pad to Longest: the default. Shorter files are extended with silence, and the result is as long as the "
   "longest file.\n"
   "- Trim to Shortest: every file is cut to the length of the shortest one, so nothing is ever merged with "
   "silence.\n"
   "Note: With Pad to Longest, what you hear after a shorter file has ended depends on the algorithm:\n"
   "- Maximum algorithms: the longer files carry on as normal.\n"
   "- Minimum algorithms: the result goes silent, because the silence is the quietest input.\n"
   "- Average: the result gets quieter.\n"
   "- Median: the result may go silent too.",
   section=SECTION_ENSEMBLE, page=PAGE_ENSEMBLE, keywords=("trim", "length", "pad", "ensemble", "shortest", "longest"))

_t("ensemble_options", "Saved Ensembles",
   "Load an ensemble you saved earlier, save the current one, or untick all the models.",
   "Saved Ensembles lists the ensembles you've saved. A saved ensemble remembers the stem pair, the "
   "algorithm and the ticked models.\n"
   "- Choose a name to load that ensemble.\n"
   "- Save Ensemble: saves the current setup under a name you give it.\n"
   "- Clear Selection(s): unticks every model.\n"
   "Note for UVR5 users: Saved ensembles from UVR5 load without any changes. UVR5 called this list Ensemble "
   "Options.",
   section=SECTION_ENSEMBLE, keywords=("save ensemble", "clear", "saved", "ensemble options"))

_t("available_models", "Available Models",
   "The models that can make the stem pair you chose. Tick two or more to combine them in the ensemble.",
   "The list shows every installed model that can make the chosen stem pair, with its architecture (the kind "
   "of network it is) beside it.\n"
   "- Click a row to tick or untick it.\n"
   "- Click the star to make the model a favorite. Clicking the star doesn't tick the row.\n"
   "- The label above the list shows how many models are ticked.\n"
   "- Right click the list and choose Model Weights to make a model count more than the others. Each ticked model "
   "has a slider from 1 to 10. A model with a weight of 2 counts twice, the same as adding its output two times. "
   "The weight shows before the model's name. Double click a slider to put it back to 1.\n"
   "Note: An ensemble needs at least two models.\n"
   "Note: Weights only count with the Average algorithms. The others ignore them.",
   section=SECTION_ENSEMBLE, keywords=("models", "list", "select", "tick"))

_t("ensemble_batches", "Ensembles of Several Songs",
   "With several songs, the ensemble works model by model: every song goes through the first model, then "
   "every song through the next. That way each model only has to load once.",
   "When you give an ensemble more than one song, it runs model by model, so each model is loaded only once "
   "for the whole set of songs. That's faster than loading every model again for every song.\n"
   "- Each model's stems are kept on disk until it's time to merge them.\n"
   "- Before starting, UVR estimates how much space those files will need and compares it with the free "
   "space on the drive. If they wouldn't fit with room to spare, it runs song by song instead.\n"
   "- You get exactly the same files either way.\n"
   "With Verbose Mode on, the console shows which order was used and why.",
   section=SECTION_ENSEMBLE, page=PAGE_GENERAL, keywords=("batch", "model by model", "disk space", "temp", "order"))

_t("is_save_all_outputs_ensemble", "Save All Outputs",
   "Keeps each model's own result as well as the merged one, so you can compare the models or merge them "
   "differently later.",
   "- On: the default. Each model's stems are saved too, in a subfolder of the output folder named after the "
   "ensemble.\n"
   "- Off: only the merged stems are kept.\n"
   "Use it to judge which models earn their place in the ensemble, or to merge the files again later with "
   "the Manual Ensemble tool.",
   section=SECTION_ENSEMBLE, page=PAGE_ENSEMBLE, keywords=("outputs", "individual", "keep"))

_t("is_append_ensemble_name", "Append Ensemble Name",
   "Adds the ensemble's name to the output file names, so the results of different ensembles are easy to "
   "tell apart.",
   "When this is on, the name of the saved ensemble you loaded is added to each output file name, with "
   "spaces written as underscores.\n"
   "- If no saved ensemble is loaded, the word Ensembled is added instead.\n"
   "- Off by default.",
   section=SECTION_ENSEMBLE, page=PAGE_ENSEMBLE, keywords=("name", "file name"))

_t("is_wav_ensemble", "Ensemble Waveforms",
   "Merges the models' versions by comparing the raw audio samples instead of their frequency content. It's "
   "faster, but it can add distortion, so leave it off unless the normal merge is too slow.",
   "With Ensemble Waveforms on, every Spectrum algorithm is swapped for its Waveform form, which works on "
   "the raw audio samples directly.\n"
   "- Faster, and it uses less memory.\n"
   "- Less precise: it can add distortion where the models disagree.\n"
   "- FFT Size and Hop Size are disabled while it's on, because they no longer apply.\n"
   "Off by default. The Manual Ensemble tool shows the same setting in its Ensemble Options menu.",
   section=SECTION_ENSEMBLE, page=PAGE_ENSEMBLE, keywords=("waveform", "spectrogram", "faster"))

_t("manual_ensemble_options", "Ensemble Options (Manual Ensemble)",
   "Holds the Manual Ensemble tool's one optional switch, Ensemble Waveforms. It merges your files by "
   "comparing their raw audio samples instead of their frequency content.",
   "The Ensemble Options menu of the Manual Ensemble tool holds one switch, Ensemble Waveforms.\n"
   "- On: the Spectrum algorithms work on the raw samples instead. Faster and lighter on memory, but less "
   "precise where the files disagree.\n"
   "- Off: the default. Leave it off unless the normal merge is too slow.\n"
   "Note: This is the same setting as Ensemble Waveforms on the Ensemble page, so changing it here also "
   "changes it for the Ensemble workflow.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ENSEMBLE, keywords=("manual ensemble", "options", "waveform", "menu"))

# =====================================================================================================
# Audio Tools
# =====================================================================================================
_t("choose_audio_tool", "Choose Audio Tool",
   "Picks which audio tool to use: merge files, change speed or pitch, line up two versions of a song, match "
   "key and tempo, remix songs, master to a reference, fix phase, restore or upscale audio, split two voices, "
   "clean up an old recording, or write a song's notes to a MIDI file.",
   "There are fourteen tools, and each one shows its own controls:\n"
   "- Manual Ensemble: merges files you already have, using an ensemble algorithm.\n"
   "- Time Stretch: changes the speed without changing the pitch.\n"
   "- Change Pitch: changes the pitch, with or without changing the speed.\n"
   "- Align Inputs: lines Track B up in time with Track A, and can save the difference between them.\n"
   "- Key & Tempo Match: puts Track A in the key and tempo of Track B.\n"
   "- AutoMashup: remixes one song with parts of other songs, matched to its key and tempo. Its songs go in its "
   "own window.\n"
   "- Matchering: masters a target file so it sounds like a reference file.\n"
   "- Apollo Restore: repairs audio damaged by lossy compression, such as a low bitrate MP3.\n"
   "- Phase Swapper: copies the phase (the timing of the sound waves) of a reference file onto a target file.\n"
   "- Separate Voices (MedleyVox): splits two singing voices out of one recording.\n"
   "- Upscale Audio (UniverSR): rebuilds the missing high frequencies of a recording that was cut off at the "
   "top.\n"
   "- Denoise Recording (Historical): removes hiss, crackle and rumble from an old recording.\n"
   "- Upscale Audio (AudioSR): also rebuilds missing high frequencies, with a larger, slower model.\n"
   "- Audio to MIDI: writes down the notes of a song or a stem as a MIDI file.\n"
   "Note: Align Inputs, Key & Tempo Match, Matchering and Phase Swapper work on two files. They show two file "
   "rows in place of the input list, and the Batch Pairs button lets you queue several pairs.",
   section=SECTION_AUDIO_TOOLS, keywords=("manual ensemble", "time stretch", "change pitch", "align", "key", "tempo",
                                          "matchering", "apollo", "phase swapper", "automashup", "remix", "tool"),
   keys=("chosen_audio_tool",))

_t("manual_ensemble", "Manual Ensemble",
   "Merges two or more audio files you already have into one, using an ensemble algorithm. It works like the "
   "Ensemble workflow, but no model runs.",
   "1. Select two or more files as the input.\n"
   "2. Choose the Algorithm, which decides how the files are merged.\n"
   "3. Press Start Processing.\n"
   "What to know:\n"
   "- The result is named after the first input file, with the algorithm's name added.\n"
   "- Combine Inputs adds the files together. Its result ends in _combined.\n"
   "- The Spectrum algorithms use the FFT Size, Hop Size and Length Handling from the Ensemble page of the "
   "Settings Guide.\n"
   "- No model runs, so it's quick and doesn't need a graphics card.\n"
   "- Batch Manual Ensemble does the same for whole folders of stems, song by song.",
   section=SECTION_AUDIO_TOOLS, keywords=("manual ensemble", "merge", "combine inputs", "files"))

_t("choose_algorithm", "Algorithm (Manual Ensemble)",
   "How your files are merged: keep the loudest parts (Maximum), the quietest (Minimum), the middle "
   "(Median), blend them evenly (Average) or add them together (Combine Inputs).",
   "These are the same algorithms as the Ensemble workflow, applied to files you choose. Each comes in a "
   "Spectrum form, which compares frequency content, and a Waveform form, which compares the raw samples.\n"
   "- Maximum: keeps the loudest version of each part. Fuller, but with more bleed, which is leftover sound "
   "from other parts of the song.\n"
   "- Minimum: keeps the quietest version. Cleaner, but it can sound thin. Minimum Spectrum is the default.\n"
   "- Median: keeps the middle value. With only two files it gives the same result as Average, so use it with "
   "three or more.\n"
   "- Average: an equal blend of all the files.\n"
   "- Combine Inputs: adds the files together. Use it to put separated stems back into one mix.",
   section=SECTION_AUDIO_TOOLS, keywords=("algorithm", "min spec", "max spec", "average", "combine inputs"))

_t("batch_manual_ensemble", "Batch Manual Ensemble",
   "Merges whole folders of stems, song by song, following a plan you build in one or more stages. It runs "
   "when you press Start Processing.",
   "Batch Manual Ensemble is for when you've run the same songs through several models and each model's results "
   "sit in a folder of their own.\n"
   "- The stack button at the end of the Select Audio row opens the window where you build the plan.\n"
   "- While a plan is set, the Select Audio box shows it, for example Batch: 6 ensembles from 18 files. The "
   "small x at the end of the box clears the plan and goes back to your input files.\n"
   "- Files are matched across the folders by name, so each song is only merged with its own versions.\n"
   "- Each stage merges one set of sources with one algorithm.\n"
   "- A later stage can merge the results of an earlier one.\n"
   "The plan takes the place of the input list and runs when you press Start Processing.",
   section=SECTION_AUDIO_TOOLS, keywords=("batch", "folders", "stems", "plan", "stages"))

_t("time_stretch", "Time Stretch",
   "Makes the input files faster or slower without changing their pitch. A Rate of 2.0 plays twice as fast, "
   "0.5 at half speed. It needs the Rubber Band program.",
   "Time Stretch speeds up or slows down every input file by the Rate you set, and keeps the pitch where it "
   "is.\n"
   "- 1.0: leaves the track unchanged.\n"
   "- 2.0: twice as fast, and half as long.\n"
   "- 0.5: half as fast, and twice as long.\n"
   "The output file name ends in _time_stretched, and it's saved at 44.1 kHz.\n"
   "Note: This tool needs the Rubber Band command line program. The window tells you if it can't find it.",
   section=SECTION_AUDIO_TOOLS, keywords=("time stretch", "speed", "slower", "faster", "rubber band"))

_t("time_stretch_rate", "Rate (Time Stretch)",
   "How fast the track plays. 1.0 leaves it as it is, 0.75 plays it at three quarters speed and 2.0 twice "
   "as fast. The pitch stays the same.",
   "Any value from 0.05 to 20, decimals included. The default is 0.75, three quarters speed, which suits "
   "learning or writing down a part.\n"
   "- 1.0: the original speed.\n"
   "- 0.75: three quarters speed, and a third longer.\n"
   "- 0.5: half as fast, and twice as long.\n"
   "- 2.0: twice as fast, and half as long.",
   section=SECTION_AUDIO_TOOLS, keywords=("time stretch", "speed", "tempo", "rate", "slower", "faster"))

_t("change_pitch", "Change Pitch",
   "Moves the pitch of the input files up or down by a number of semitones (half steps). The speed stays "
   "the same unless Quality is set to Resample.",
   "Change Pitch transposes every input file by the Semitones value. A semitone is one key on a piano. "
   "Positive values go up, negative values go down.\n"
   "- Quality Faster (the default) or Finer: only the pitch moves. The length and the tempo stay the same. "
   "This needs the Rubber Band program.\n"
   "- Quality Resample: the pitch and the speed move together, like a tape played faster or slower. This "
   "needs no extra program.\n"
   "The output file name ends in _pitch_shifted, and it's saved at 44.1 kHz.",
   section=SECTION_AUDIO_TOOLS, keywords=("change pitch", "pitch", "semitones", "transpose", "rubber band"))

_t("pitch_rate", "Semitones (Change Pitch)",
   "How far to move the pitch, in semitones (one piano key each). Positive raises it, negative lowers it, "
   "and 12 is one octave.",
   "Any value from -48 to 48 semitones, which is four octaves either way, in steps of half a semitone. The "
   "default is 2.\n"
   "- 12: one octave up. -12: one octave down.\n"
   "- 1: one key on a piano, for example from C to C sharp.\n"
   "The speed stays the same unless Quality is set to Resample.",
   section=SECTION_AUDIO_TOOLS, keywords=("pitch", "semitones", "key", "transpose"))

def _rb_keys(option: str) -> tuple[str, ...]:
    """Every tool's own key of one Rubber Band option (each tool keeps its own): one help
    topic explains the option for all of them."""
    from uvr6.settings.schema import RB_TOOL_OPTIONS, rb_key

    return tuple(rb_key(prefix, option) for prefix, options in RB_TOOL_OPTIONS.items() if option in options)


_t("time_stretch_quality", "Quality (Faster or Finer)",
   "How Rubber Band changes the sound. Faster is quick, and the default for Time Stretch. Finer sounds "
   "cleaner but takes longer, and is the default for AutoMashup.",
   "Chooses the Rubber Band engine. Time Stretch and AutoMashup each have their own.\n"
   "- Faster: the default for Time Stretch. The engine UVR has always used. It's quick and works well on most music.\n"
   "- Finer: the default for AutoMashup. The newer engine. It sounds smoother, most of all on big changes of speed or key, but it "
   "takes several times longer. It needs Rubber Band 3.0 or newer.\n"
   "- Stem-aware: UVR separates the song into stems first, stretches each one with the "
   "settings that suit it, and puts them back together. It sounds the cleanest on full songs, but it takes "
   "much longer and needs a model that makes 4 or more stems. In AutoMashup, each remix track that is a "
   "full song is separated this way once.\n"
   "Note: Some Rubber Band settings only work with Faster. They do nothing while Finer is chosen, and "
   "Stem-aware sets them for each stem itself.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=("time_stretch_quality", "automashup_quality"),
   keywords=("quality", "faster", "finer", "engine", "r2", "r3", "rubber band", "automashup", "stem-aware", "stems"))

_t("stem_aware_model", "Stem-aware Model",
   "The model that separates the song for Stem-aware in Time Stretch, Change Pitch, AutoMashup and Audio to "
   "MIDI. Automatic picks the best one you have installed.",
   "Stem-aware separates the song into vocals, bass, drums and the rest before it stretches or shifts it, so "
   "each part gets the Rubber Band settings that suit it. This is the model that does the separating. Audio to "
   "MIDI uses it too, when its Stem-aware is on.\n"
   "- Automatic: the default. UVR picks the best installed model that makes 4 or more stems.\n"
   "- A model you choose: any installed model that makes 4 or more stems.\n"
   "Please Note: The stems are only used inside the tool. No stem files are saved. A better model gives a "
   "cleaner result, and a larger one takes longer.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=("stem_aware_model",),
   keywords=("stem-aware", "stems", "model", "separate", "time stretch", "change pitch", "automashup", "quality"))

_t("stretch_engine", "Engine",
   "The engine that stretches and shifts the sound. Rubber Band is the default. Signalsmith is a newer one "
   "you can switch to.",
   "Chooses the engine for this tool. Time Stretch, Change Pitch and AutoMashup each have their own.\n"
   "- Rubber Band: the default. The engine UVR has always used.\n"
   "- Signalsmith: a newer engine. It often sounds cleaner on vocals, bass and full mixes, and it keeps "
   "the stereo picture. It's weaker on drum hits when the music gets faster.\n"
   "With Signalsmith, Faster in Quality is its quick setting and Finer is its best one. Stem-aware uses "
   "Signalsmith for every stem except the drums, which stay on Rubber Band.\n"
   "Note: The Rubber Band settings do nothing while Signalsmith is chosen, so they are grayed out. "
   "Preserve Formants still works.\n"
   "Please Note: If Signalsmith can't be started on your computer, UVR uses Rubber Band and says so in "
   "the console.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH,
   keys=("time_stretch_engine", "pitch_engine", "automashup_engine"),
   keywords=("engine", "signalsmith", "rubber band", "stretch", "pitch", "automashup", "toggle", "switch"))

_t("pitch_quality", "Quality (Change Pitch)",
   "Faster and Finer keep the song's length the same, which UVR5 called Time Correction. Resample changes "
   "the pitch by changing the speed, so the length changes too.",
   "Chooses how Change Pitch moves the pitch.\n"
   "- Faster: the default. Only the pitch moves, and the length and tempo stay the same. It's Rubber "
   "Band's quick engine, the one UVR has always used.\n"
   "- Finer: only the pitch moves, with Rubber Band's newer engine. It sounds smoother but takes several "
   "times longer. It needs Rubber Band 3.0 or newer.\n"
   "- Resample: changes the pitch by changing the speed, so the length changes too. It sounds like a tape "
   "played faster or slower. It needs no extra program.\n"
   "- Stem-aware: only the pitch moves. UVR separates the song into stems first, shifts each one with the "
   "settings that suit it, and puts them back together. It sounds the cleanest on full songs, but it takes "
   "much longer and needs a model that makes 4 or more stems.\n"
   "Faster, Finer and Stem-aware are what UVR5 called Time Correction on. Resample is Time Correction off.\n"
   "Note: With Resample, the Rubber Band settings do nothing, so they are grayed out.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=("pitch_quality", "is_time_correction"),
   keywords=("quality", "time correction", "resample", "faster", "finer", "tempo", "pitch", "tape"))

_t("pitch_formant", "Preserve Formants",
   "Keeps voices sounding natural when the pitch moves, so a voice shifted up doesn't sound like a cartoon.",
   "Formants are the resonances that give a voice or an instrument its character. A plain pitch shift moves "
   "them with the pitch. That's what makes a voice shifted up sound like a smaller person, and shifted down "
   "a larger one. Change Pitch and AutoMashup each have their own.\n"
   "- On: the formants stay where they are. Good for vocals.\n"
   "- Off: the default, the sound UVR has always made.\n"
   "Note: It only matters when the pitch or key changes. In Change Pitch it does nothing with Quality set to "
   "Resample.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=("pitch_formant", "automashup_formant"),
   keywords=("formant", "vocals", "timbre", "natural", "pitch", "automashup"))

_t("rubberband_crispness", "Crispness",
   "How sharp the attacks of notes stay. 5 is the default. Lower is smoother, 6 is the sharpest. Works with "
   "Faster only.",
   "Crispness is Rubber Band's own quick setting. Each level sets the window, the transients and the phase "
   "lamination together.\n"
   "- 0: the smoothest, for slow pads and strings.\n"
   "- 1: smooth, made for piano.\n"
   "- 2 and 3: softer attacks.\n"
   "- 4: sharp attacks with fewer artifacts in the highs.\n"
   "- 5: the default, good for most music.\n"
   "- 6: the sharpest, may be good for drums.\n"
   "Note: Any level but 5 decides Window, Transient Detector, Transients and Phase Lamination itself, so "
   "they are grayed out. Finer doesn't use Crispness.\n"
   "Each tool keeps its own, so a change here never touches another tool.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("crispness"),
   keywords=("crispness", "crisp", "attack", "rubber band"))

_t("rubberband_window", "Window",
   "The length of the piece of sound Rubber Band works on at a time. Standard is the default.",
   "- Standard: the default.\n"
   "- Long: smoother for slow, sustained sound, but attacks get softer. Faster only.\n"
   "- Short: sharper attacks, may be good for drums. With Finer, Short is a quick draft mode.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("window"),
   keywords=("window", "long", "short", "draft", "rubber band"))

_t("rubberband_detector", "Transient Detector",
   "How Rubber Band finds the start of each note. Compound is the default. Works with Faster only.",
   "- Compound: the default, good for most music.\n"
   "- Percussive: listens for hits, as older Rubber Band versions did. Can suit drums.\n"
   "- Soft: listens more gently, which can suit piano and soft music.\n"
   "Note: Finer doesn't use this setting, and a Crispness other than 5 sets it itself.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("detector"),
   keywords=("detector", "transient", "percussive", "soft"))

_t("rubberband_transients", "Transients",
   "Whether the attacks of notes are kept sharp. On is the default. Works with Faster only.",
   "- On: the default. The attacks stay sharp.\n"
   "- Off: smoother, with softer attacks. Can suit pads, strings and voice.\n"
   "- Band-limited: keeps the attacks sharp only in the very low and very high frequencies.\n"
   "Note: Finer doesn't use this setting, and a Crispness other than 5 sets it itself.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("transients"),
   keywords=("transients", "attack", "band-limited"))

_t("rubberband_lamination", "Phase Lamination",
   "Keeps the tone clear by holding nearby frequencies together. On is the default. Works with Faster only.",
   "- On: the default.\n"
   "- Off: can sound a bit more natural on some sounds, and more phasey on others.\n"
   "Note: Finer doesn't use this setting, and a Crispness other than 5 sets it itself.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("lamination"), keywords=("lamination", "phase"))

_t("rubberband_smoothing", "Smoothing",
   "Smooths the sound out a little more. Off is the default. Works with Faster only.",
   "With Smoothing on, Rubber Band blends each piece of sound into the next a bit more. It can take the "
   "edge off a harsh stretch, but it can also blur the attacks.\n"
   "- Off: the default.\n"
   "- On: smoother, a little softer.\n"
   "Note: Finer doesn't use this setting.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("smoothing"), keywords=("smoothing", "smooth", "blur"))

_t("rubberband_ignore_clipping", "Ignore Clipping",
   "Keeps the level of your file the same. On is the default. With it off, Rubber Band turns a loud file "
   "down if it would clip.",
   "- On: the default. The result comes out at the level of the input, the way UVR has always done it.\n"
   "- Off: when the result would clip, Rubber Band starts over at a lower level. A loud file comes out "
   "quieter, each channel can be turned down by a different amount, and the run can take twice as long.\n"
   "Note: Only Time Stretch and Change Pitch use it. Key & Tempo Match and AutoMashup never clip, so they "
   "don't need it.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("ignore_clipping"),
   keywords=("clipping", "level", "loud", "gain"))

_t("rubberband_centre_focus", "Centre Focus",
   "Keeps the sound in the middle of a stereo mix, like a lead vocal, clear and in focus. Off is the "
   "default.",
   "With Centre Focus on, Rubber Band treats the two channels of a stereo file as a pair. The middle of the "
   "mix stays sharper, at a small cost to each side on its own. It also keeps the result sounding right in "
   "mono.\n"
   "- Off: the default.\n"
   "- On: a clearer centre.\n"
   "Note: Only Key & Tempo Match and AutoMashup use it. Time Stretch and Change Pitch work on each channel "
   "on its own, where it has nothing to do.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_TIME_PITCH, keys=_rb_keys("centre_focus"),
   keywords=("centre focus", "center", "stereo", "mono", "vocal"))

_t("matchering", "Matchering",
   "Masters your target track so it sounds like a reference track you like, with the same loudness, tone, "
   "peak level and stereo width.",
   "Matchering makes one track sound like another. Use it to bring a rough mix closer to a finished track you "
   "like.\n"
   "1. Target Audio: choose the file you want to change.\n"
   "2. Reference Audio: choose the file whose sound you want.\n"
   "3. Press Start Processing.\n"
   "The target is matched to the reference in loudness, tonal balance, peak level and stereo width. The result "
   "is saved under the target's name with _(Matched) added.\n"
   "- How loud the result gets: Matchering matches the loud parts of the song, not the average of the whole "
   "song, so a target with quiet verses stays quieter in those verses.\n"
   "- A reference that's mastered very loud, an MP3 of a modern release for example, can give a result that's 2 "
   "to 3 dB quieter than the reference. Its peaks go past full scale, and Matchering turns the reference down "
   "to the Output Ceiling before it measures it. Set Output Ceiling to Standard to get close to 1 dB of that "
   "back.\n"
   "- The result is always stereo at 44.1 kHz, in the WAV Type set on the General page of the Settings Guide.\n"
   "- Each file can be up to 15 minutes long.\n"
   "- The target and the reference must be different audio.\n"
   "- What to Match and Output Ceiling are beside Choose Audio Tool. Tone Match Amount, Keep Stereo Width and "
   "Use Limiter are in the Advanced Controls drawer under the tool. Every Matchering setting, the limiter "
   "included, is under Matchering on the Align Inputs page of the Settings Guide.\n"
   "Note: This tool needs the matchering Python package. The window tells you if it's missing.",
   section=SECTION_AUDIO_TOOLS, keywords=("matchering", "master", "reference", "target", "loudness"))

_t("matchering_limiter", "Use Limiter",
   "Lets Matchering finish the result with its limiter, which makes it as loud as the reference without "
   "clipping (distortion from peaks that are too loud). On by default. Turn it off if you prefer to do the "
   "final limiting yourself.",
   "Full scale is the loudest level a digital file can hold. Matching the loudness of a finished track "
   "usually pushes some peaks past it, which would clip, meaning those peaks get cut off and distort. "
   "Matchering's limiter brings them back under full scale.\n"
   "- On: the default, and what earlier versions always did. The result is as loud as the reference and "
   "doesn't clip.\n"
   "- Off: the result keeps its full dynamics and isn't limited. Use this when you want to limit or master "
   "it yourself. Normalize Result then decides how loud it is.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "limiter", "loudness", "master", "clip"))

_t("matchering_normalize", "Normalize Result",
   "When Use Limiter is off, this turns the whole result down so its loudest peak sits just under full "
   "scale, the loudest level a file can hold. On by default. It does nothing while the limiter is on.",
   "This only applies while Use Limiter is off.\n"
   "- On: the default. The whole result is turned down until its loudest peak is just under full scale, so "
   "nothing clips (gets cut off and distorts). It will be quieter than the reference.\n"
   "- Off: the result is saved exactly as matched, as loud as the reference, with peaks that can go past "
   "full scale.\n"
   "Please Note: If you turn it off, choose a float WAV Type on the General page. Other WAV Types can't "
   "store those peaks, so they get clipped in the file.\n"
   "Note: With What to Match on Tone only and the limiter off, Normalize Result stays off, because "
   "normalizing would change the loudness you asked to keep.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "normalize", "peak", "level", "float"))

_t("matchering_what", "What to Match",
   "Picks what Matchering copies from the reference: its loudness and its tone, only its loudness, or only "
   "its tone. Loudness and Tone is the default.",
   "Matchering normally copies two things from the reference, how loud it is and how it sounds (its tonal "
   "balance, meaning how much bass, mids and treble it has).\n"
   "- Loudness and Tone: the default, and what earlier versions always did.\n"
   "- Loudness only: the target is made as loud as the reference, but its tone and stereo width stay "
   "exactly as they were. Use this when you like your mix and just want it louder.\n"
   "- Tone only: the target takes on the reference's tonal balance and keeps its own loudness. Use this "
   "when the level is already where you want it.\n"
   "Note: Tone Match Amount and Keep Stereo Width do nothing in Loudness only, so they're grayed out.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "loudness", "tone", "eq", "match"))

_t("matchering_tone_amount", "Tone Match Amount",
   "How much of the reference's tone the target takes on, from 0 to 100%. 100% is the full match, the "
   "default.",
   "Turn this down when the full tone match is too much, for example when the reference is much brighter "
   "or darker than your mix.\n"
   "- 100%: the full match, the default, and what earlier versions always did.\n"
   "- 50%: the target moves about halfway toward the reference's tone.\n"
   "- 0%: the tone isn't changed at all, the same as Loudness only.\n"
   "The loudness is still matched at every amount, unless What to Match is Tone only.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "tone", "amount", "blend", "eq"))

_t("matchering_ceiling", "Output Ceiling",
   "The highest level the result is allowed to reach. The result never peaks above this. -1.0 dB is the "
   "default, so the file still doesn't clip after it's turned into an MP3 or uploaded.",
   "This leaves a little headroom under full scale, the loudest level a digital file can hold.\n"
   "- -1.0 dB: the default. Most results end up as an MP3 or AAC, or on a streaming site, and that "
   "conversion can push the peaks up a little. One dB of room keeps them from clipping, and it costs "
   "about 1 dB of loudness.\n"
   "- -0.5, -0.3 and -0.1 dB: less headroom and a little louder. Fine for a WAV or FLAC that stays as it "
   "is.\n"
   "- Standard: just under full scale, what earlier versions of UVR did.\n"
   "- It only lowers the peak when the reference itself peaks higher than the ceiling. With a quieter "
   "reference, the result peaks where the reference does.\n"
   "Please Note: This is a sample peak ceiling, not a true peak ceiling. Peaks between the samples, and a "
   "later MP3 or AAC encode, can still go slightly above it.\n"
   "Note: It's grayed out when Use Limiter and Normalize Result are both off, because then nothing holds "
   "the peaks down.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "ceiling", "peak", "headroom", "true peak"))

_t("matchering_keep_width", "Keep Stereo Width",
   "Matches the tone but keeps the target's own stereo width. Off by default.",
   "Normally Matchering also copies how wide the reference sounds, by matching the sides of the mix to the "
   "reference's sides.\n"
   "- Off: the default. The stereo width moves toward the reference's.\n"
   "- On: the left and right channels get the same tone change, so the target stays exactly as wide as it "
   "was. Use this when the reference is much wider or narrower than your mix.\n"
   "It does nothing in Loudness only, where the width is kept anyway.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "stereo", "width", "side", "mid"))

_t("matchering_tone_detail", "Tone Match Detail",
   "How closely Matchering follows the small bumps and dips in the reference's tone. Standard is the "
   "default.",
   "Matchering smooths the reference's tonal balance before copying it, so it doesn't copy every tiny "
   "peak.\n"
   "- Smooth: a broader, gentler match. Safer when the reference is a very different song.\n"
   "- Standard: the default, and what earlier versions always did.\n"
   "- Detailed: follows the reference more closely. It can sound more like it, but it can also copy things "
   "that belong only to that song.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "tone", "detail", "smoothing", "eq"))

_t("matchering_release", "Limiter Release",
   "How fast Matchering's limiter lets the level come back up after a loud peak. Standard is the default. "
   "Only used while Use Limiter is on.",
   "A limiter turns the sound down for a moment when a peak is too loud, then lets it come back up.\n"
   "- Fast: the level comes back sooner. Louder, but busy music can pump (you hear the level breathing).\n"
   "- Standard: the default, and what earlier versions always did.\n"
   "- Slow: the level comes back gently. Smoother, but a big hit holds the level down a little longer.\n"
   "The peak never goes above the Output Ceiling at any setting.",
   section=SECTION_AUDIO_TOOLS, page=PAGE_ALIGN, keywords=("matchering", "limiter", "release", "pumping"))

_t("phase_swapper", "Phase Swapper",
   "Gives one file the phase of another, mostly in the higher frequencies, while keeping its own levels. Use "
   "it to repair a stem (one separated part, such as the vocals) that sounds hollow or no longer lines up "
   "with its original mix.",
   "Phase is the timing of the waves that make up a sound. When a stem's phase drifts away from the original "
   "mix, the stem can sound hollow, or leave leftover sound behind when you subtract it from the mix. The "
   "Phase Swapper keeps the volume of every frequency in your file and borrows the phase from a file you "
   "trust.\n"
   "1. Target Audio: choose the file you want to repair.\n"
   "2. Reference Audio: choose the file whose phase you trust, usually the original mix or a cleaner "
   "version.\n"
   "3. Set the Low Cutoff and the High Cutoff, then press Start Processing.\n"
   "How the blend works:\n"
   "- Below the Low Cutoff, the target keeps most of its own phase.\n"
   "- Above the High Cutoff, the target takes most of the reference's phase.\n"
   "- Between the two, it moves gradually from one to the other.\n"
   "- Scale Factor, under Advanced Controls, sets how strong the swap is.\n"
   "Please Note: If the two files have different sample rates, the reference is converted to the target's rate. "
   "The result is saved under the target's name with "
   "_(Corrected) added.",
   section=SECTION_AUDIO_TOOLS, keywords=("phase", "swap", "reference", "target"))

_t("phase_low_cutoff", "Low Cutoff (Hz)",
   "Below this frequency, the Phase Swapper leaves the target's phase almost as it was. Raise it if you want "
   "more of the low end left alone.",
   "This is where the phase swap starts to fade in, measured in Hz.\n"
   "- It can be set from 0 to 24000. The default is 500.\n"
   "- Below it, the target keeps most of its own phase.\n"
   "- Between this value and the High Cutoff, the reference's phase is blended in a little more with every "
   "step up in frequency.\n"
   "If you are unsure, leave it at 500.",
   section=SECTION_AUDIO_TOOLS, keywords=("phase", "cutoff", "low", "hz"))

_t("phase_high_cutoff", "High Cutoff (Hz)",
   "Above this frequency, the target takes most of its phase from the reference. Lower it if you want the "
   "swap to reach further down into the sound.",
   "This is where the phase swap is at full strength, measured in Hz.\n"
   "- It can be set from 0 to 24000. The default is 5000.\n"
   "- Above it, the target takes most of the reference's phase.\n"
   "- Between the Low Cutoff and this value, the two phases are blended gradually.\n"
   "Please Note: It must be higher than the Low Cutoff, or the Phase Swapper won't run. If you are unsure, "
   "leave it at 5000.",
   section=SECTION_AUDIO_TOOLS, keywords=("phase", "cutoff", "high", "hz"))

_t("phase_scale_factor", "Scale Factor",
   "How strong the phase swap is. Higher values take more of the reference's phase above the Low Cutoff.",
   "The Phase Swapper always takes a tenth of the reference's phase. This value is added on top of that as the "
   "frequencies go up, and all of it is added from the High Cutoff on.\n"
   "- 0.8: the default. The target ends up with nine tenths of the reference's phase.\n"
   "- 0.9: the highs take the reference's phase completely.\n"
   "- Above 0.9: it goes past the reference's phase. Many people do this on purpose to remove buzzing from an "
   "instrumental. A common setting is 1.4 with a Low Cutoff of 500 and a High Cutoff from 5000 to 9000. Too much "
   "can make the sound worse, so listen to the result.\n"
   "- Lower: a lighter swap.\n"
   "You can pick a value or type one from 0 to 3. If you are unsure, leave it at 0.8.",
   section=SECTION_AUDIO_TOOLS, keywords=("phase", "scale", "factor", "strength", "fixer", "swap"))

_t("wav_type_tool", "WAV Type (Audio Tools)",
   "Sets the bit depth, meaning how precisely each sample is stored, of the WAV files this tool writes. It "
   "is the same setting as WAV Type on the General page.",
   "Phase Swapper and Matchering write their WAV files with WAV Type on the General page of the Settings "
   "Guide. It's the same setting the separations use. It only matters when the output format is WAV, "
   "and has no effect on FLAC or MP3.\n"
   "- PCM_16: 16 bit, CD quality, the smallest files. The default, and fine for most listening.\n"
   "- PCM_24: 24 bit, the usual precision in a studio. A good pick if you will keep editing the file.\n"
   "- PCM_32 and PCM_U8: 32 bit and 8 bit. You will rarely need these.\n"
   "- 32-bit Float and 64-bit Float: keep the result exactly as calculated, including peaks louder than full "
   "scale (the loudest level a normal file can hold) that would otherwise be clipped.",
   section=SECTION_AUDIO_TOOLS, keywords=("wav", "bit depth"))

_t("apollo_restore", "Apollo Restore",
   "Uses an Apollo model to repair audio damaged by lossy compression, such as a low bitrate MP3. The result "
   "is saved under the input's name with _restored added.",
   "Lossy formats such as MP3 make files smaller by throwing part of the sound away, mostly the high "
   "frequencies. That can leave a dull or watery sound. An Apollo model rebuilds what was lost.\n"
   "1. Choose an Apollo model. You can get one from the Download Center, or add your own with Install Model.\n"
   "2. Select your input files and press Start Processing.\n"
   "What to know:\n"
   "- The restored file is named after the input with _restored added, and it is always written at 44.1 kHz.\n"
   "- Chunk Size, Overlap, TTA and Cutoff are in the Advanced Controls drawer under the main controls.\n"
   "- GPU Conversion in Run Options works here the same way it does for a separation.",
   section=SECTION_AUDIO_TOOLS, keywords=("apollo", "restore", "mp3", "lossy", "codec"), keys=("apollo_model",))

_t("medleyvox_separate", "Separate Voices (MedleyVox)",
   "Uses a MedleyVox model to split two singers out of one vocal recording, such as a duet or a lead with a "
   "harmony. The results are saved as <name>_(Voice 1) and <name>_(Voice 2).",
   "MedleyVox pulls apart two voices that sing at the same time: duets, unisons and backing harmonies. It "
   "expects a vocal track with no music, so separate the vocals from the music first and give it that file.\n"
   "- The track is mixed down to mono and processed at 24 kHz, so neither voice will have any sound above 12 "
   "kHz.\n"
   "- Each voice is saved as a stereo file with the same sound in both channels.\n"
   "- The model decides which singer becomes Voice 1, and that can change from song to song.\n"
   "Choose a MedleyVox model first. In the Download Center, use the Model Family filter to find it. The "
   "Processing choice is in the Advanced Controls drawer under the main controls.",
   section=SECTION_AUDIO_TOOLS, keywords=("medleyvox", "voices", "duet", "unison", "harmony", "choir", "two singers"),
   keys=("medleyvox_model",))

_t("medleyvox_mode", "Processing (MedleyVox)",
   "Chooses whether MedleyVox works on the track in short overlapping pieces or on the whole track at once. "
   "Chunked, the default, suits most tracks and works on any length.",
   "- Chunked: the default. The track is processed in 3 second pieces, each overlapping the one before by "
   "three quarters. UVR matches the two voices of each piece to the piece before, so a singer doesn't jump "
   "from Voice 1 to Voice 2 partway through. Memory use stays low, whatever the length of the track.\n"
   "- Whole file: the way the model's authors run it. The whole track is processed in one go, so a long "
   "track can run out of memory.\n"
   "Note: The two modes give slightly different results. If you are unsure, start with Chunked. On a short "
   "track you can try Whole file to compare.",
   section=SECTION_AUDIO_TOOLS, keywords=("medleyvox", "chunk", "overlap", "memory", "processing"), keys=("medleyvox_mode",))

_t("historical_denoise", "Denoise Recording (Historical)",
   "Removes the hiss, crackle and rumble from an old recording, such as a transfer of a 78 rpm record. The "
   "results are saved as <name>_(Denoised) and <name>_(Noise).",
   "The Historical Denoiser was trained on classical music from the gramophone era. It works best on "
   "transfers of old records, not on modern recordings.\n"
   "- The track is mixed down to mono and processed at the model's sample rate. The published model works at "
   "22.05 kHz, so its result has no sound above 11 kHz.\n"
   "- The Denoised file is your cleaned recording, saved at the input's sample rate, with the same sound in "
   "every channel.\n"
   "- The Noise file is everything that was taken out. Listen to it to make sure no music was removed along "
   "with the noise.\n"
   "Choose a denoiser model first. In the Download Center, use the Model Family filter to find it. The "
   "model's sample rate is set in its Model Settings.",
   section=SECTION_AUDIO_TOOLS, keywords=("denoise", "historical", "gramophone", "78 rpm", "hiss", "crackle", "old recording"),
   keys=("historical_denoiser_model",))

_t("historical_denoiser_sample_rate", "Sample Rate (Historical Denoiser)",
   "The sample rate the denoiser model was trained at, either 22050 or 44100. UVR suggests the right one for "
   "your model, and a wrong one ruins the result.",
   "A denoiser model file doesn't say which sample rate it was trained at. UVR works it out from the model's "
   "structure, suggests it, and saves your choice with the model.\n"
   "- 22050: the published model.\n"
   "- 44100: the larger version described in the authors' paper.\n"
   "Please Note: With the wrong rate, the model hears everything at the wrong pitch, and the result is "
   "unusable. Only change it if you know your model needs the other rate.",
   section=SECTION_AUDIO_TOOLS, keywords=("denoiser", "sample rate", "22050", "44100", "model settings"))

_t("universr_upscale", "Upscale Audio (UniverSR)",
   "Uses a UniverSR model to rebuild the high frequencies missing from a recording, such as an old or low "
   "quality file. The result is saved at 48 kHz as <name>_(Upscaled).",
   "Some recordings have no high end, because they were made that way or lost it later. UniverSR creates new "
   "high frequencies for them. It works on speech, music and sound effects whose real sound stops at 4, 6, 8 "
   "or 12 kHz.\n"
   "- Sound below the Input Bandwidth limit is kept. Everything above it is replaced with newly generated "
   "sound, so set the bandwidth to where the real sound in your file ends.\n"
   "- The track is mixed down to mono. The result is always a 48 kHz stereo file with the same sound in both "
   "channels.\n"
   "- The new high frequencies are made up by the model, not recovered from the file. They sound believable, "
   "but they are not the original.\n"
   "Choose a UniverSR model first. In the Download Center, use the Model Family filter to find them. The "
   "Input Bandwidth, the sampler settings and the Seed are in the Advanced Controls drawer under the main "
   "controls.",
   section=SECTION_AUDIO_TOOLS, keywords=("universr", "upscale", "super resolution", "bandwidth", "48 khz", "hf", "top end"),
   keys=("universr_model",))

_t("universr_bandwidth", "Input Bandwidth (UniverSR)",
   "Tells UniverSR where the real sound in your recording ends. The choices are sample rates, and the real "
   "sound ends at half of each, so 8, 12, 16 and 24 kHz mean 4, 6, 8 and 12 kHz. Auto works it out from the "
   "file, so you can usually leave it alone.",
   "UniverSR keeps the sound below half of this rate and generates everything above it.\n"
   "- Auto (file rate): the recommended choice. If your file's sample rate is 8, 12, 16 or 24 kHz, that rate "
   "is used. For any other file, such as a 44.1 kHz WAV, UVR measures where the sound in the file really "
   "ends and picks the matching value. The console tells you which one it picked. If the file already has "
   "sound above 12 kHz, it picks 24 kHz, keeps everything under 12 kHz and rebuilds the rest.\n"
   "- 8 kHz: for sound that ends at 4 kHz, such as a telephone recording.\n"
   "- 12 kHz: for sound that ends at 6 kHz.\n"
   "- 16 kHz: for sound that ends at 8 kHz.\n"
   "- 24 kHz: for sound that ends at 12 kHz. The widest the model offers.\n"
   "Note: Choose by where the sound really ends, not by the file's sample rate. An old telephone recording "
   "saved at 44.1 kHz is still an 8 kHz recording.",
   section=SECTION_AUDIO_TOOLS, keywords=("universr", "bandwidth", "input rate", "cutoff", "low pass"), keys=("universr_bandwidth",))

_t("universr_ode_steps", "ODE Steps (UniverSR)",
   "How many steps UniverSR takes to build the new high frequencies. The default is 4. More steps take "
   "longer and change the result only a little.",
   "The model starts from random noise and shapes it into sound over a number of equal steps. You can set "
   "from 1 to 64.\n"
   "- 4: the default, and the setting the authors use. Keep it if you are unsure.\n"
   "- Fewer: faster, but the result can sound rough.\n"
   "- More: slower, with little improvement in the result.\n"
   "Note: The time also depends on the ODE Method and the Guidance Scale. With guidance on, each step runs "
   "the model 2 times with Euler, 4 times with Midpoint and 8 times with RK4.",
   section=SECTION_AUDIO_TOOLS, keywords=("universr", "steps", "ode", "sampler", "flow"), keys=("universr_ode_steps",))

_t("universr_ode_method", "ODE Method (UniverSR)",
   "How UniverSR moves from one step to the next while it builds the high frequencies. The default is "
   "Midpoint, Euler is faster but rougher, and RK4 is slower but more accurate.",
   "The three methods trade speed for accuracy.\n"
   "- Euler: the simplest. It takes about half the time of Midpoint.\n"
   "- Midpoint: the default, and the setting the authors use. Keep it if you are unsure.\n"
   "- RK4: the most accurate. It takes about twice the time of Midpoint.",
   section=SECTION_AUDIO_TOOLS, keywords=("universr", "method", "euler", "midpoint", "rk4", "solver"), keys=("universr_ode_method",))

_t("universr_guidance", "Guidance Scale (UniverSR)",
   "How closely the new high frequencies follow your recording. The default is 1.5. Setting it to 0 turns "
   "guidance off and halves the time each step takes.",
   "Guidance steers the generated sound toward your recording. It runs the model twice for each pass, so it "
   "doubles the time. You can set from 0 to 10.\n"
   "- 0: guidance off. The fastest.\n"
   "- 1.5: the default, and the setting the authors use. Keep it if you are unsure.\n"
   "- Higher: follows your recording more closely.",
   section=SECTION_AUDIO_TOOLS, keywords=("universr", "guidance", "cfg", "classifier free"), keys=("universr_guidance",))

_t("universr_seed", "Seed (UniverSR)",
   "The starting number for the random noise UniverSR builds the high frequencies from. The same seed, file "
   "and settings give the same result every time, so change it when you want a different take.",
   "The model starts from random noise, so two different seeds give two slightly different results for the "
   "same recording. You can set from 0 to 999999. The default is 0.\n"
   "- Keep the same seed to get exactly the same result again.\n"
   "- Change it when you want another version to compare.\n"
   "Please Note: A result only repeats exactly on the same device. Your processor and your graphics card "
   "produce different noise from the same seed.",
   section=SECTION_AUDIO_TOOLS, keywords=("universr", "seed", "random", "noise", "repeatable"), keys=("universr_seed",))

_t("audio_to_midi", "Audio to MIDI",
   "Writes the notes of a song or a stem as a MIDI file, <name>_(MIDI).mid, that you can open in a DAW or a "
   "notation program. UVR can't download its model for you. Choose it in the model list to see how to get it.",
   "Audio to MIDI listens to the file and writes down what is played: which notes, when they start and stop, "
   "and on which instrument. Piano, guitar, bass, drums, voice and many more can come out, each on a track of "
   "its own.\n"
   "A MIDI file holds notes, not sound. Open it in a DAW (music production software) or a notation program to "
   "play the notes with any instrument, edit them or turn them into sheet music. It's saved in your output "
   "folder as <name>_(MIDI).mid. When it's done, the Finished Results player plays a listening copy, a simple "
   "piano and drums version of the notes, so you can hear what was written.\n"
   "- A clean stem gives a far better result than a full mix. Separate the song first, or turn on Stem-aware in "
   "the Advanced Controls drawer and UVR does it for you.\n"
   "- The model does not hear how hard a note is played, so every note has the same loudness. A drum hit is "
   "written as a very short note.\n"
   "- Expect mistakes on busy mixes, unusual sounds and heavy effects. The MIDI file is a strong starting "
   "point, not a finished score.\n"
   "- A whole song takes minutes on a graphics card, and much longer on the processor alone. With DirectML, or "
   "a card that can't run the model, UVR uses the processor and says so in the console.\n"
   "Choose a MIDI model first. MuScriptor comes in three sizes. Medium is the one to start with. Small is the "
   "practical choice on a computer with only a processor. Large is a 5.1 GB file that needs a graphics card "
   "with plenty of memory, and it's slow on the processor alone.\n"
   "UVR can't download these models for you, because their makers ask every user to sign in and accept their "
   "terms. Until you have one, it's grayed out with a Sign in tag in this tool's model list and in the "
   "Download Center. Choose it there to see these steps:\n"
   "1. Open the page of the size you want in your browser: huggingface.co/MuScriptor/muscriptor-small, "
   "huggingface.co/MuScriptor/muscriptor-medium or huggingface.co/MuScriptor/muscriptor-large. Sign in to "
   "Hugging Face. Make an account if you don't have one.\n"
   "2. Accept the conditions on that page.\n"
   "3. Open the Files tab and download model.safetensors.\n"
   "4. In UVR, open the model list of this tool and choose Install Model. Click Manual, press Choose Model "
   "File... and pick the file you downloaded. Then press Install.\n"
   "The model then shows in the list as MuScriptor_Small, MuScriptor_Medium or MuScriptor_Large.\n"
   "Please Note: The model is for non-commercial use only, and you may only transcribe music you have the "
   "rights to. Both are conditions of its makers.",
   section=SECTION_AUDIO_TOOLS, keywords=("midi", "transcribe", "transcription", "notes", "muscriptor", "sheet music", "daw", "score"),
   keys=("midi_model",))

_t("midi_instruments", "Instruments (Audio to MIDI)",
   "Which instruments the MIDI file may hold. All Instruments lets the model write whatever it hears, which "
   "is the right choice for most songs.",
   "Limits the transcription to one kind of instrument. Everything else in the file is left out.\n"
   "- All Instruments: the default. The model decides what is playing.\n"
   "- Piano, Guitar, Bass, Drums or Vocals: only that kind is written. Choose this when you already know "
   "what the file holds, such as a piano recording or a bass stem. It stops the model from guessing a wrong "
   "instrument.\n"
   "Note: With Stem-aware on, each stem is already limited to what it can hold, and this choice narrows it "
   "further. Choosing Bass then transcribes the bass stem only.",
   section=SECTION_AUDIO_TOOLS, keywords=("midi", "instruments", "piano", "guitar", "bass", "drums", "vocals"), keys=("midi_instruments",))

_t("midi_stem_aware", "Stem-aware (Audio to MIDI)",
   "On: UVR separates the song into stems first and transcribes each one by itself. The MIDI file is "
   "cleaner, and its tracks are named after the stems. It takes longer.",
   "A full mix is hard to transcribe, because the instruments cover each other. With Stem-aware on, the song is "
   "separated into vocals, drums, bass and the rest, and each stem is transcribed alone. The drum stem can only "
   "give drums and the bass stem only bass, so fewer notes land on the wrong instrument.\n"
   "- Off: the default. The file is transcribed as it is. Use this for a stem or a solo instrument.\n"
   "- On: best for full songs. The separation runs first, so the run takes longer.\n"
   "The stems are only used inside the tool. No stem files are saved. The model that separates is the "
   "Stem-aware Model on the Time Stretch & Pitch page of the Settings Guide. It needs an installed model that "
   "makes 4 or more stems, and you can get one in the Download Center. If there is none, the console says so "
   "and the whole song is transcribed instead.",
   section=SECTION_AUDIO_TOOLS, keywords=("midi", "stem-aware", "stems", "separate", "tracks"), keys=("midi_stem_aware",))

_t("midi_detect_tempo", "Detect Tempo (Audio to MIDI)",
   "On: UVR measures the tempo of the song and writes it into the MIDI file, so the bars in your DAW line up "
   "closer to the music. Off: the file says 120 BPM.",
   "A MIDI file carries a tempo. It does not change when the notes sound, only how a DAW or a notation "
   "program draws its bars and beats around them.\n"
   "- On: the default. The tempo comes from the same detector Key & Tempo Match uses, and the Process Log "
   "names it.\n"
   "- Off: the file is written at 120 BPM. Choose this when the detected tempo is wrong, such as half or "
   "double, or when you plan to set the tempo yourself.\n"
   "Note: The notes keep their real times either way. A song that speeds up or slows down still plays back "
   "correctly, but its bars will drift.",
   section=SECTION_AUDIO_TOOLS, keywords=("midi", "tempo", "bpm", "bars", "beats"), keys=("midi_detect_tempo",))

_t("audiosr_upscale", "Upscale Audio (AudioSR)",
   "Uses an AudioSR model to rebuild the high frequencies missing from any recording, however much of its "
   "high end is gone. It is slow. The result is saved at 48 kHz as <name>_(Upscaled).",
   "AudioSR creates the high frequencies a recording has lost, for speech, music and sound effects. It finds "
   "where the real sound in your file ends, keeps everything below that point and generates everything above "
   "it.\n"
   "- There are two models: Basic for any audio, and Speech for voice. Each one is a download of about 6 GB.\n"
   "- Processing is slow, even on a graphics card. Turn on Sample Mode in Run Options to try it on a short "
   "clip first.\n"
   "- The result is always written at 48 kHz.\n"
   "- The new high frequencies are made up by the model, not recovered from the file, and they change with "
   "the Seed.\n"
   "Choose an AudioSR model first. In the Download Center, use the Model Family filter to find them. The "
   "Processing mode, the Cutoff, the Stereo handling and the sampler settings are in the Advanced Controls "
   "drawer under the main controls.",
   section=SECTION_AUDIO_TOOLS, keywords=("audiosr", "upscale", "super resolution", "diffusion", "48 khz", "bandwidth"),
   keys=("audiosr_model",))

_t("audiosr_mode", "Processing (AudioSR)",
   "Chooses whether AudioSR works in short pieces or on the whole file at once. Chunked suits anything long. "
   "Whole file only suits clips of about 10 seconds or less.",
   "- Chunked: the default. The file is processed in 15 second pieces that overlap by 2 seconds, and the "
   "pieces fade into each other where they meet. Use it for anything longer than a short clip.\n"
   "- Whole file: the whole file in one pass. Memory use and time grow quickly with length, so a whole song "
   "won't fit on a graphics card.\n"
   "Note: The two modes sound slightly different where the pieces join and in overall level.",
   section=SECTION_AUDIO_TOOLS, keywords=("audiosr", "chunk", "overlap", "memory", "whole file"), keys=("audiosr_mode",))

_t("audiosr_cutoff", "Cutoff (AudioSR)",
   "Tells AudioSR where the real sound in your recording ends. Auto finds it for you. Set a frequency "
   "yourself if hiss or noise above the real sound misleads Auto.",
   "AudioSR keeps the sound below the cutoff and replaces everything above it with newly generated sound.\n"
   "- Auto: the default. UVR measures where almost all of the sound's energy is and cuts there.\n"
   "- A frequency: a fixed cutoff that you choose. Pick one from the list, or type your own from 1 kHz to 22 kHz, "
   "such as 12.5 kHz or 12500.\n"
   "Note: If there is hiss or noise above the real sound, Auto treats the noise as content and keeps it. In "
   "that case, set the cutoff to where the music or speech actually stops.",
   section=SECTION_AUDIO_TOOLS, keywords=("audiosr", "cutoff", "low pass", "bandwidth", "detector"), keys=("audiosr_cutoff",))

_t("audiosr_channels", "Stereo (AudioSR)",
   "How AudioSR handles a stereo file. Each channel processes left and right separately. Mid and side "
   "processes what the two channels share and what differs between them, which keeps the stereo picture "
   "intact.",
   "The AudioSR model can only work on one channel at a time, so a stereo file has to be split first.\n"
   "- Each channel: the default. Left and right are processed separately, with the same seed.\n"
   "- Mid and side: the sound both channels share (mid) and the difference between them (side) are "
   "processed, then turned back into left and right. This keeps the balance and the width of the recording "
   "when both channels carry mostly the same sound.\n"
   "Note: A mono file isn't affected by this setting.",
   section=SECTION_AUDIO_TOOLS, keywords=("audiosr", "stereo", "mid", "side", "channels"), keys=("audiosr_channels",))

_t("audiosr_steps", "DDIM Steps (AudioSR)",
   "How many steps AudioSR takes to build the result. The default is 50. Doubling the steps roughly doubles "
   "the time.",
   "The model starts from random noise and refines it into sound over this many steps. You can set from 1 to "
   "500.\n"
   "- 50: the default, and good for most material. Keep it if you are unsure.\n"
   "- Fewer: faster, but the result is rougher.\n"
   "- More: slower. Past about 100 steps, you gain very little.",
   section=SECTION_AUDIO_TOOLS, keywords=("audiosr", "steps", "ddim", "sampler", "diffusion"), keys=("audiosr_steps",))

_t("audiosr_guidance", "Guidance Scale (AudioSR)",
   "How closely AudioSR follows your recording while it generates. The default is 3.5, and 1 turns guidance "
   "off. Higher values follow it harder and can sound harsh.",
   "Guidance steers the generated sound toward your recording. It runs the model twice for each step and "
   "combines the two results using this value as the weight. You can set from 0 to 20.\n"
   "- 1: guidance off, so the model runs once per step. The fastest.\n"
   "- 3.5: the default, and the setting the authors use. Keep it if you are unsure.\n"
   "- Higher: a sharper result that can exaggerate the generated high frequencies.",
   section=SECTION_AUDIO_TOOLS, keywords=("audiosr", "guidance", "cfg", "classifier free"), keys=("audiosr_guidance",))

_t("audiosr_seed", "Seed (AudioSR)",
   "The starting number for the random noise AudioSR builds the result from. The same seed, file and "
   "settings give the same result every time, so change it when you want a different take.",
   "AudioSR starts from random noise, so every seed gives a slightly different result. The default is 42.\n"
   "- The authors suggest trying a few seeds and keeping the one that sounds best.\n"
   "- Keep the same seed to get exactly the same result again.\n"
   "Please Note: A result only repeats exactly on the same device. Your processor and your graphics card "
   "produce different noise from the same seed.",
   section=SECTION_AUDIO_TOOLS, keywords=("audiosr", "seed", "random", "noise", "repeatable"), keys=("audiosr_seed",))

_t("apollo_chunk_size", "Chunk Size (Apollo)",
   "How many seconds of audio Apollo restores at a time. Larger chunks can sound smoother but use more "
   "memory, so lower it if you run out of memory.",
   "Apollo works through the track in pieces, called chunks, of this many seconds. You can set from 1 to "
   "120.\n"
   "- 5: the default.\n"
   "- Larger: the model hears more of the track at once, which can make the joins between chunks smoother, "
   "but it needs more memory.\n"
   "- Smaller: needs less memory.\n"
   "Note: Your performance profile may set this value for you. To set it yourself, choose Custom on the "
   "General page of the Settings Guide.",
   section=SECTION_AUDIO_TOOLS, keywords=("apollo", "chunk", "memory", "seconds"))

_t("apollo_overlap", "Overlap (Apollo)",
   "How much the chunks Apollo works on overlap each other. Higher values hide the joins between chunks "
   "better but take longer.",
   "Apollo restores the track in pieces, called chunks, and overlaps them so you can't hear where one ends "
   "and the next begins. Each new chunk starts one chunk length divided by this value after the one before. "
   "You can set from 0 to 50.\n"
   "- 2: the default. Every part of the track is restored twice.\n"
   "- Higher: more passes over every part, smoother joins, longer processing.\n"
   "- 0 or 1: no overlap. The fastest.",
   section=SECTION_AUDIO_TOOLS, keywords=("apollo", "overlap", "seams"))

_t("apollo_cutoff", "Cutoff (Apollo)",
   "Removes everything above this frequency before Apollo hears the file, so Apollo rebuilds the top end from "
   "scratch. It helps when the top end of the file is damaged. Off is right for most files.",
   "Apollo normally works with all of the sound in your file, including a damaged top end. With a cutoff, UVR "
   "removes everything above it first, and Apollo fills it in again.\n"
   "- Off: the default, and right for most files. Apollo gets the file as it is.\n"
   "- A frequency: pick one from the list, or type your own from 1 kHz to 22 kHz, such as 15.5 kHz or 15500. Try "
   "16 kHz for a 128 kbps MP3.\n"
   "Note: Everything above the cutoff is made up by the model, so don't set it lower than you need to. The sound "
   "below the cutoff reaches Apollo unchanged.",
   section=SECTION_AUDIO_TOOLS, keywords=("apollo", "cutoff", "low pass", "mp3", "top end"), keys=("apollo_cutoff",))

_t("apollo_tta", "TTA (Apollo)",
   "Restores the track a second time with left and right swapped, then averages the two results. It can "
   "sound a little cleaner, but it doubles the time.",
   "TTA (test time augmentation) runs the model a second time on a slightly changed copy of your audio and "
   "averages the two results.\n"
   "- On: a second pass with left and right swapped. A little cleaner, and twice as long. Only stereo files "
   "get the second pass.\n"
   "- Off: the default. One normal pass.\n"
   "Note: This is the same TTA setting the separation models use, so changing it here changes it there too.",
   section=SECTION_AUDIO_TOOLS, keywords=("apollo", "tta"))

# =====================================================================================================
# Align Inputs
# =====================================================================================================
_t("align_inputs", "Align Inputs",
   "Lines Track B up with Track A and saves the difference between them. With a song as Track A and its "
   "instrumental as Track B, the difference is the vocal.",
   "Align Inputs is for two versions of the same recording, such as a song and its instrumental. Once the "
   "two are lined up exactly, subtracting one from the other cancels everything they share and leaves only "
   "what is different.\n"
   "1. Track A: choose the full version, usually the song.\n"
   "2. Track B: choose the other version, usually the instrumental.\n"
   "3. Press Start Processing.\n"
   "What the tool does for you:\n"
   "- Works out how far apart the two tracks are in time and moves Track B to match, even by less than a "
   "single sample (the smallest unit of digital audio).\n"
   "- Follows timing that drifts or wanders as the track plays.\n"
   "- Matches Track B's polarity (whether its waveform is upside down) and its volume to Track A. The "
   "Precise mode also matches its tone.\n"
   "- Saves the difference, which is Track A minus the lined up Track B. It can also save the lined up Track "
   "B.\n"
   "After each run, the console prints a report and warns you if the two tracks didn't match well. The most "
   "useful settings are in the Advanced Controls drawer under the main controls. All of them are on the "
   "Align Inputs page of the Settings Guide.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "track a", "track b", "difference", "inverted", "vocal"))

_t("track_rows", "Track A and Track B",
   "The two files the tool works on. Click a file's path to see its waveform and choose which part of it to "
   "process. Batch Pairs lets you queue several pairs for one run.",
   "Tools that work on two files show two file rows in place of the usual input list. Align Inputs and Key & "
   "Tempo Match call them Track A and Track B. Matchering and Phase Swapper call them Target Audio and "
   "Reference Audio.\n"
   "- The button on a row picks a file. You can also drop a file onto the row.\n"
   "- Drop two files between the rows and the first goes to the top row, the second to the bottom one. "
   "Both rows light up to show it. Drop several files onto one row and they all go into that row's batch "
   "list.\n"
   "- Right click a path and choose Clear to empty that row and its batch list.\n"
   "- Clicking the path opens that track's window. It shows the waveform and the length, and has the In and "
   "Out points for choosing a part of the track, Full Track to use all of it again, and Choose File to pick "
   "another file.\n"
   "- When you have chosen a part of the track, the row shows that range beside the path.\n"
   "- Batch Pairs queues several pairs, each with its own ranges. The rows then show how many pairs are "
   "queued, and clicking a path opens the batch window.",
   section=SECTION_ALIGN, keywords=("track a", "track b", "target", "reference", "range", "waveform"),
   keys=("fileOneEntry_Full", "fileTwoEntry_Full"))

_t("batch_pairs", "Batch Pairs",
   "Runs several pairs of files in one go. You fill two lists, the files pair up by their position in the "
   "lists, and each file can have its own range.",
   "The tall stack button at the right of the two file rows opens the Batch Dual Processing window. It has "
   "two lists, one for each file row of the tool.\n"
   "- Files pair up by position: the first file in each list runs together, then the second, and so on. A "
   "file without a partner in the other list is skipped.\n"
   "- Use Add Files, or drop files onto a list, to fill it. The arrow buttons move the selected file to the "
   "other list.\n"
   "- Drag a file up or down to change its place, or drag it across to the other list. A line shows where it "
   "will land, and its range goes with it. Delete, or Remove on a file's right click menu, takes the file "
   "out. Clear All empties both lists, and asks first when more than four files would go.\n"
   "- When one list is shorter, its missing places read Drop file here. Drop a file there to finish the pair. "
   "A pair that is still missing a file is skipped, and the line under the lists says which.\n"
   "- Range... or a double click opens the selected file's window, where you choose which part of it to "
   "process. Each pair keeps its own ranges.\n"
   "- Confirm Entries queues the pairs. The two file rows then show how many pairs are queued.",
   section=SECTION_ALIGN, keywords=("batch", "pairs", "several", "lists", "range"), keys=("DualBatch_inputPaths",))

_t("align_mode", "Alignment Mode",
   "How carefully Track B is lined up with Track A. Quick fixes the overall timing, polarity and volume, "
   "Standard also follows timing that drifts, and Precise adds tone matching for the cleanest cancellation.",
   "The cleaner the line up, the more of the shared sound cancels out, and the cleaner your difference track "
   "will be.\n"
   "- Standard: the default, and right for most pairs. Finds the overall time difference, corrects clock "
   "drift (one track running very slightly faster) and wandering timing, and matches polarity and volume.\n"
   "- Precise: everything in Standard, plus EQ Matching, the most exact Interpolation and shorter timing "
   "blocks. Use it when the two tracks were mastered differently.\n"
   "- Quick: only the overall time difference, polarity and volume. No drift or local timing correction.\n"
   "- Legacy (UVR5): the alignment from UVR5, with its own controls.\n"
   "- Custom: your own values. Changing any value of a preset switches the mode to Custom. Choosing the "
   "preset again brings its values back.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "mode", "standard", "precise", "quick", "legacy", "custom"))

_t("align_local_timing", "Local Timing Correction",
   "After the overall line up, also fixes timing that wanders during the track, one short piece at a time. "
   "Automatic suits almost everything. Off skips this step.",
   "Even after the overall shift, two tracks can drift apart and come back together during the song, for "
   "example after an edit or a tape transfer. Local Timing Correction measures the timing in short blocks "
   "and nudges each block of Track B into place.\n"
   "- Automatic: the default. Corrects a wander of up to 15 ms.\n"
   "- Manual Range: uses the Local Range you set, for timing that wanders more than that.\n"
   "- Off: no block by block correction. Clock Drift Correction still applies if it is on.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "local", "wander", "timing", "block"))

_t("align_drift", "Clock Drift Correction",
   "Checks whether one track runs very slightly faster than the other, as recordings made on different "
   "devices often do, and gently stretches Track B to keep up. It needs more than a minute of audio.",
   "Two recordings made on different devices run at very slightly different speeds. They can start together "
   "and still be audibly apart a few minutes later. Clock Drift Correction measures that difference and "
   "stretches Track B to follow Track A, so the end of the song cancels as cleanly as the start.\n"
   "- On: the default.\n"
   "- Off: Track B's speed is left alone.\n"
   "Please Note:\n"
   "- It needs more than a minute of audio. A drift too small to measure reliably isn't corrected.\n"
   "- The report in the console says what drift was found and whether it was corrected.\n"
   "- The switch is in the Advanced Controls drawer and on the Align Inputs page of the Settings Guide.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "drift", "clock", "speed", "ppm"))

_t("align_level", "Level Matching",
   "How Track B's volume is matched to Track A's. Automatic sets one volume for the whole track, Adaptive "
   "follows changes as the track plays, Manual uses a gain you set, and None leaves it alone.",
   "Track B has to be at the same volume as Track A, or the shared sound won't cancel fully.\n"
   "- Automatic: the default. One volume adjustment per channel for the whole track. Right for two versions "
   "of the same master.\n"
   "- Adaptive: follows the volume as the track plays. Use it for versions with different fades or different "
   "compression. The lined up Track B is saved with these volume changes, so it can dip where the two tracks "
   "differ, such as where the song has vocals. Choose Automatic if you want the lined up Track B at one steady "
   "volume.\n"
   "- Manual: applies the Manual Gain you set.\n"
   "- None: leaves Track B's volume unchanged.\n"
   "The report in the console says how much gain was applied.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "level", "gain", "adaptive", "volume"))

_t("align_interpolation", "Interpolation",
   "How precisely Track B is moved when it needs to shift by less than one sample. Standard is quick, High "
   "is the usual choice, and Best is the slowest and most exact.",
   "A sample is the smallest unit of digital audio, and the time difference between two tracks is rarely a "
   "whole number of them. To move Track B by a fraction of a sample, UVR has to calculate new samples "
   "between the old ones. The quality of that calculation limits how completely the shared sound can cancel.\n"
   "- Standard: quick.\n"
   "- High: the default, and the right choice when you are unsure.\n"
   "- Best: the slowest and the most exact. The Precise mode uses it.\n"
   "Note: A shift by a whole number of samples is exact at every setting.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "interpolation", "quality", "taps"))

_t("align_strict", "Strict Mode",
   "Saves nothing when the two tracks match poorly or an echo is detected, and tells you why, rather than "
   "saving a misleading file. When off, the files are saved with a warning.",
   "A poor match usually means the two files are not the same recording. An echo warning means the line up "
   "may have locked onto a repeat of the sound instead of the real starting point. Either way, the "
   "difference track looks like a result, but it isn't one.\n"
   "- Off: the default. The files are saved, with a warning in the console report.\n"
   "- On: the run stops and tells you why, and nothing is saved. In a batch, that pair is skipped and "
   "the next pair runs.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "strict", "refuse", "poor match", "echo"))

_t("align_global_method", "Offset Search",
   "How UVR finds the overall time difference between the two tracks. Automatic tries two methods and keeps "
   "the clearer answer. Off assumes the tracks already start together.",
   "- Automatic: the default. Runs both methods below and keeps the clearer answer. Right for almost "
   "everything.\n"
   "- Cross Correlation: compares the two tracks directly at every possible shift.\n"
   "- Phase Correlation: a sharper version of the same comparison.\n"
   "- Off: treats the tracks as already in time. No timing is corrected at all, including drift and local "
   "timing. Volume and EQ matching still apply, and Polarity only flips Track B when it is set to Inverted.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "offset", "correlation", "search"))

_t("align_max_offset", "Max Offset",
   "The largest time difference, in seconds, that UVR searches for between the two tracks. Keep it small "
   "when the tracks nearly line up already, and raise it when one has a long extra intro.",
   "This is how far, in seconds, the search looks in either direction. You can set from 0.1 to 600. The "
   "default is 30.\n"
   "- A larger value doesn't make the search take longer.\n"
   "- It does make false matches more likely on repetitive music, so if you know roughly how far apart the "
   "tracks are, keep it close to that.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "offset", "seconds", "window"))

_t("align_subsample", "Sub-sample Refinement",
   "Lines the tracks up more finely than a single sample, the smallest unit of digital audio, which lets "
   "more of the shared sound cancel. On by default.",
   "- On: the default. After the time difference is found in whole samples, the leftover fraction of a "
   "sample is measured and Track B is moved by that much too. How precisely that is done is set by "
   "Interpolation.\n"
   "- Off: Track B is moved by whole samples only, so this step doesn't recalculate any of its samples. The "
   "cancellation is usually less complete.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "sub-sample", "fraction", "exact"))

_t("align_local_range_ms", "Local Range",
   "How far, in milliseconds, each short piece of Track B may be nudged when Local Timing Correction is set "
   "to Manual Range. Raise it when the timing wanders a lot.",
   "This is how far Local Timing Correction searches for each block. You can set from 1 to 100 ms. The "
   "default is 15.\n"
   "- It only applies when Local Timing Correction is set to Manual Range. Automatic always uses 15 ms.\n"
   "- A range larger than the real wander makes false matches more likely on repetitive music, so keep it no "
   "bigger than you need.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "range", "ms", "local"))

_t("align_block_ms", "Block Length",
   "The length of the short pieces Local Timing Correction measures. Shorter blocks follow faster changes, "
   "and longer blocks are steadier and harder to fool. The default is 100 ms.",
   "Local Timing Correction measures the timing in blocks of this length. You can set from 20 to 1000 ms. "
   "The default is 100.\n"
   "- Shorter: follows faster timing changes, but is easier to mislead on quiet or repetitive passages.\n"
   "- Longer: steadier.\n"
   "Note: The Precise mode uses 80 ms.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "block", "ms"))

_t("align_polarity", "Polarity",
   "Whether Track B is flipped upside down before it is matched to Track A. Automatic flips it only when "
   "that cancels better.",
   "A track with inverted polarity has its waveform upside down. Subtracting it from Track A would then add "
   "the two tracks together instead of canceling them.\n"
   "- Automatic: the default. Flips Track B when it matches Track A better that way.\n"
   "- Normal: never flips it.\n"
   "- Inverted: always flips it.\n"
   "The report in the console says what was done.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "polarity", "phase", "inverted", "flip"))

_t("align_manual_gain_db", "Manual Gain",
   "Sets by hand how much louder or quieter Track B (the file being lined up) is made, in dB. It's only used "
   "when Level Matching is set to Manual.",
   "When Level Matching is set to Manual, UVR doesn't measure the volume difference between the two tracks. "
   "It applies this gain to Track B instead.\n"
   "- The range is -60 to +60 dB. Negative values make Track B quieter, positive values make it louder.\n"
   "- The default is 0, which leaves the volume as it is.\n"
   "Use it when you already know how much the two versions differ in level. If you don't, leave Level "
   "Matching on Automatic and let UVR measure it.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "gain", "db"))

_t("align_eq_match", "EQ Matching",
   "Matches the tone of Track B to Track A before they are compared. Use it when the two versions were "
   "mastered differently, because they won't cancel out fully until their tone matches.",
   "Align Inputs subtracts one track from the other, and whatever the two share cancels out. Two versions "
   "that were mastered or EQ'd differently won't cancel cleanly, however well they are lined up in time, "
   "because their tone is different. EQ Matching measures that difference at each frequency and corrects "
   "Track B to match Track A.\n"
   "- Off: the default. The tone of Track B is left alone.\n"
   "- Global: one correction for the whole track. Right when the difference stays the same from start to "
   "finish. The Precise alignment mode uses this.\n"
   "- Segmented: a separate correction for each stretch of the track, blended smoothly from one to the next. "
   "Use it when the tone difference changes over the course of the song. EQ Segment Length sets how long "
   "each stretch is.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "eq", "tone", "segmented", "global"))

_t("align_eq_segment_s", "EQ Segment Length",
   "How long each stretch of the track is when EQ Matching is Segmented. Shorter stretches follow tone "
   "changes more closely, longer ones give a steadier correction.",
   "With EQ Matching set to Segmented, the track is split into stretches of this length, and each one gets "
   "its own tone correction.\n"
   "- The range is 2 to 300 seconds. The default is 30.\n"
   "- Shorter: follows changes in tone more closely.\n"
   "- Longer: a steadier, more even correction.\n"
   "If you're unsure, leave it at 30.\n"
   "Note: It has no effect when EQ Matching is Off or Global.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "eq", "segment", "seconds"))

_t("align_eq_fit", "EQ Method",
   "How EQ Matching measures the tone difference between the two tracks. Try the other choice when the "
   "result doesn't cancel well or the tone sounds off.",
   "EQ Matching has to work out how the tone of Track B differs from Track A, and a vocal that only one of "
   "the tracks has gets in the way of that. There are two ways to measure it. Neither is the better one for "
   "every pair of tracks, so try the other when the first doesn't sound right.\n"
   "- Best Matches: the default, and how EQ Matching has always worked. It measures the tone on the parts "
   "of the track where the two versions already match best.\n"
   "- Whole Track: measures over every moment both tracks play. It also works out which of the two tracks "
   "holds the vocal, so the vocal doesn't throw the measurement off whichever track it is in.\n"
   "If you're unsure, leave it at Best Matches.\n"
   "Note: It has no effect when EQ Matching is Off.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "eq", "tone", "method", "vocal"))

_t("align_min_confidence", "Confidence Threshold",
   "The lowest match score, in percent, that Align Inputs will trust. A result below it is flagged as a poor "
   "match, which usually means the two files are not the same recording.",
   "After lining the tracks up, Align Inputs gives a confidence score: how much of Track A the aligned Track "
   "B accounts for. A high score means the two files really contain the same recording.\n"
   "- The range is 0 to 100 percent. The default is 25.\n"
   "- A result below this threshold is flagged as a poor match in the report.\n"
   "- With Strict Mode on, nothing is written for a poor match.\n"
   "A song and its own instrumental normally score far above 25 percent, so the default suits most uses.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "confidence", "poor match", "percent"))

_t("align_outputs", "Align Outputs",
   "Chooses which files Align Inputs writes: the aligned Track B, the difference track (Track A minus Track "
   "B), or both. Open the menu to tick the ones you want.",
   "The Align Outputs menu holds two switches:\n"
   "- Save Aligned Track: writes Track B after it has been lined up and matched to Track A, named <Track "
   "B>_(Aligned). Off by default.\n"
   "- Create Difference Track: writes what is left when the aligned Track B is subtracted from Track A, "
   "named <Track A>_(Inverted). With a song and its instrumental, this is the vocal. On by default.\n"
   "The same two switches are on the Align Inputs page of the Settings Guide.\n"
   "Please Note:\n"
   "- With both switches off there is nothing to write, and the tool tells you.\n"
   "- Legacy (UVR5) mode always writes the difference track.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("align", "outputs", "aligned", "difference", "inverted"))

_t("is_save_align", "Save Aligned Track",
   "Also saves Track B after it has been lined up with Track A. Use it when you want that matched version as "
   "a file of its own, not only the difference.",
   "Writes Track B after alignment, moved into time with Track A and matched to it, named <Track "
   "B>_(Aligned). Off by default.\n"
   "Note: If this and Create Difference Track are both off, there is nothing to write, and the tool tells "
   "you.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("aligned", "save", "track b"))

_t("align_save_difference", "Create Difference Track",
   "Writes what is left when the aligned Track B is subtracted from Track A, as <Track A>_(Inverted). With a "
   "full song as Track A and its instrumental as Track B, what's left is the vocal.",
   "The difference track is Track A minus the aligned and matched Track B. Everything the two tracks share "
   "cancels out, and what remains is what only Track A has. On by default.\n"
   "- With a full song as Track A and its instrumental as Track B, the difference is the vocal, plus "
   "anything else the instrumental doesn't have.\n"
   "- The file is named <Track A>_(Inverted), the name UVR has always used for it.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("difference", "inverted", "track a", "vocal"))

_t("align_report", "The Alignment Report",
   "After every alignment, the console prints a report of what was found and how well the two tracks cancel. "
   "It warns you about a poor match or a suspected echo.",
   "The console prints this report after each pair of tracks:\n"
   "- Offset: how far Track B was moved to line up with Track A, in milliseconds and in samples.\n"
   "- Confidence: how much of Track A the aligned Track B accounts for. Higher means a better match.\n"
   "- Clock drift: whether one track runs slightly faster than the other, and whether that was corrected.\n"
   "- Local timing: the largest small timing correction made along the track.\n"
   "- Polarity, the level change for each channel, and the EQ matching that was applied.\n"
   "- Cancellation depth in dB: how well the two tracks cancel each other out. Deeper is better.\n"
   "Warnings name a poor match or a suspected echo.\n"
   "Please Note:\n"
   "- When you process only part of a track (a processing range), the report also says where the offset "
   "lands in the full files.\n"
   "- In the Finished Results player, hover over the stem's name to see the report again.",
   section=SECTION_ALIGN, keywords=("align", "report", "confidence", "drift", "cancellation", "offset"))

_t("align_legacy", "Legacy (UVR5) Mode",
   "Runs the alignment from UVR5, with its own set of controls. Use it when you need to repeat a result you "
   "made in UVR5.",
   "Legacy (UVR5) runs the UVR5 alignment exactly as it was. It always writes the difference track.\n"
   "In the Advanced Controls:\n"
   "- Time Adjustment: how finely the timing is checked along the track. None turns it off. 1 uses the "
   "shortest window and 7 the longest. Shifts: Low, Medium and High try two, three or four window lengths in "
   "one run, which takes longer.\n"
   "- Intro Analysis: how much of the start of the track is used to find the offset. Default uses the most, "
   "and 1 to 4 use less with each step. Shifts: Low, Medium and High try two, three or five lengths in one "
   "run.\n"
   "- Volume Adjustment: how widely and how finely the volume is matched. None leaves the volume alone. Low, "
   "Medium, High and Very High search a wider range in finer steps, and take longer.\n"
   "In the Legacy (UVR5) Mode section of the Align Inputs page in the Settings Guide, where Time Adjustment "
   "is called Time Window:\n"
   "- Phase: whether Track B is flipped upside down (its polarity inverted) before it is compared.\n"
   "- Phase Shifts: how many phase angles are tried. This helps with a track that came from vinyl or tape.\n"
   "- Silence Matching: lines the tracks up by the silence at their start.\n"
   "- Spectral Matching: also compares their frequency content.\n"
   "Note for UVR5 users: Settings saved by UVR5 load into the new alignment, not into Legacy mode. To repeat "
   "a UVR5 result, choose Legacy (UVR5) yourself.",
   section=SECTION_ALIGN, page=PAGE_ALIGN, keywords=("legacy", "uvr5", "phase shifts", "time window", "intro", "volume"),
   keys=("phase_option", "phase_shifts", "time_window", "intro_analysis", "db_analysis", "is_match_silence", "is_spec_match"))

# =====================================================================================================
# Key & Tempo Match
# =====================================================================================================
_t("key_tempo_match", "Key & Tempo Match",
   "Changes Track A so it plays in the key and tempo of Track B, or just one of the two. Analyze Both "
   "detects the keys and tempos first, and you can correct them before the run.",
   "Use it to make two songs fit together, for a mashup or a mix. Track A is the one that gets changed. "
   "Track B stays as it is.\n"
   "1. Track A: choose the track to change.\n"
   "2. Track B: choose the track to match.\n"
   "3. Press Analyze Both. The key and the tempo (BPM, beats per minute) of each track appear on its row.\n"
   "4. Correct any value that is wrong: pick another key, type a BPM, or use the ½ and ×2 buttons.\n"
   "5. Press Start Processing.\n"
   "What the run does:\n"
   "- Match Key to Track B shifts the pitch of Track A so both songs share the same tonic (the key note, "
   "such as the C in C major).\n"
   "- Match Tempo to Track B speeds up or slows down Track A to Track B's tempo.\n"
   "- Both are on by default. Turn one off to match only the other.\n"
   "- The result is saved under Track A's name with _(Key Matched), _(Tempo Matched) or _(Key and Tempo "
   "Matched).\n"
   "- When Track A already matches, nothing is written.\n"
   "Note: This tool needs the Rubber Band program installed.",
   section=SECTION_KEY_TEMPO, page=PAGE_ALIGN, keywords=("key", "tempo", "bpm", "semitones", "track a", "track b", "analyze"))

_t("keytempo_analyze", "Analyze Both",
   "Detects the key and the tempo of both tracks and fills them in. You can still change any value: pick "
   "another key, type a BPM, or use the half and double buttons.",
   "Analyze Both listens to both tracks and fills in the key and the tempo on each track's row.\n"
   "- The values are suggestions. Change any of them before the run if they look wrong.\n"
   "- Hover over a detected value to see how confident the analysis is, in percent.\n"
   "- The console prints what was found and what the run will do.\n"
   "- The whole file is analyzed, even when you've set the run to process only part of it.\n"
   "Note: If you skip Analyze Both, or a value the run needs is still Unknown, the run analyzes that track "
   "itself.",
   section=SECTION_KEY_TEMPO, keywords=("analyze", "key", "bpm", "confidence", "detect"))

_t("keytempo_key", "Key",
   "The key of the track, either detected or chosen by you. Leave it on Unknown and the run will detect it.",
   "The key of the track, such as C major or A minor. It has two parts: the tonic (the key note, such as C) "
   "and the mode (major or minor). If the detected key is wrong, pick the right one from the list.\n"
   "- A pitch shift moves the tonic but keeps the mode. Major stays major, and minor stays minor.\n"
   "- Unknown: with Match Key on, the run detects the key itself, and stops with a message if it can't.\n"
   "- To leave the key out of the match entirely, turn Match Key off.",
   section=SECTION_KEY_TEMPO, keywords=("key", "tonic", "mode", "major", "minor"))

_t("keytempo_bpm", "BPM",
   "The tempo of the track in BPM (beats per minute), either detected or typed by you. Leave it on Unknown and "
   "the run will detect it.",
   "The tempo of the track in beats per minute.\n"
   "- The range is 0 to 400, and decimals are allowed.\n"
   "- The ½ and ×2 buttons beside it halve or double the value.\n"
   "- 0 is shown as Unknown. With Match Tempo on, the run detects the tempo itself, and stops with a message "
   "if it can't.\n"
   "- To leave the tempo out of the match entirely, turn Match Tempo off.",
   section=SECTION_KEY_TEMPO, keywords=("bpm", "tempo", "beats"))

_t("keytempo_half_double", "Half Time and Double Time",
   "The ½ and ×2 buttons halve or double the BPM. Use them when the analysis counted a track at half or "
   "double its real tempo, which happens often.",
   "Tempo detection is often off by a factor of two. A song at 80 BPM can be counted as 160, and the reverse "
   "also happens. Only a listener can tell which is right.\n"
   "- ½ halves the BPM.\n"
   "- ×2 doubles it.\n"
   "Note: When Track A would have to be sped up by about half or more, or slowed down by about a third or more, "
   "the console warns you "
   "first. That usually means one of the two tracks was counted at the wrong tempo.",
   section=SECTION_KEY_TEMPO, keywords=("half time", "double time", "bpm", "tempo"))

_t("keytempo_match_key", "Match Key",
   "Shifts the pitch of Track A so its key note matches Track B's, by the smallest number of semitones up or "
   "down. A major song stays major, and a minor song stays minor.",
   "With Match Key on, Track A is shifted by the fewest semitones (half steps, the distance between "
   "neighboring keys on a piano) that bring its tonic, the key note, to Track B's. That's at most five up or "
   "six down. On by default. The main window calls it Match Key to Track B.\n"
   "- A pitch shift can't turn major into minor. A major track shifted to the tonic of A minor becomes A "
   "major, and the console tells you.\n"
   "- When one track is major and the other minor, the console also names Track B's relative key (the major "
   "or minor key that shares its notes), in case that's the match you want.\n"
   "- Turn on Preserve Formants to keep voices sounding natural through larger shifts.",
   section=SECTION_KEY_TEMPO, page=PAGE_ALIGN, keywords=("match key", "pitch", "semitones", "tonic"))

_t("keytempo_match_tempo", "Match Tempo",
   "Speeds up or slows down Track A until its tempo matches Track B's, without changing its pitch. Check "
   "both BPM values first, because one near double or half the other usually means a track was counted "
   "wrong.",
   "With Match Tempo on, Track A is made faster or slower until its BPM equals Track B's. The pitch stays "
   "the same. On by default. The main window calls it Match Tempo to Track B.\n"
   "- A large change can alter the feel of a performance.\n"
   "- When one BPM is near double or half the other, check them before the run, and fix the wrong one with "
   "the ½ and ×2 buttons.",
   section=SECTION_KEY_TEMPO, page=PAGE_ALIGN, keywords=("match tempo", "bpm", "stretch", "speed"))

_t("keytempo_quality", "Render Quality",
   "The quality of the pitch and tempo change. Fine sounds cleaner and is the default. Standard is faster.",
   "Chooses which Rubber Band engine does the pitch and tempo change.\n"
   "- Fine: the default. The newer engine, which sounds cleaner. It needs Rubber Band 3.0 or newer.\n"
   "- Standard: the older engine. Faster, but not as clean.\n"
   "Note: If the installed Rubber Band is too old for Fine, the run uses Standard and says so in the "
   "console.",
   section=SECTION_KEY_TEMPO, page=PAGE_ALIGN, keywords=("rubber band", "fine", "quality", "engine"))

_t("keytempo_formant", "Preserve Formants",
   "Keeps voices and instruments sounding natural when the pitch changes, so a shifted voice doesn't sound "
   "like a smaller or larger person.",
   "Formants are the resonances that give a voice or an instrument its character. A plain pitch shift moves "
   "them along with the pitch, and that's what makes a voice shifted up sound like a smaller person, or "
   "shifted down a larger one.\n"
   "- On: the formants stay where they are, so a shift of a few semitones still sounds natural.\n"
   "- Off: the default.\n"
   "Note: It only matters when the pitch changes. It has no effect on a tempo change alone.",
   section=SECTION_KEY_TEMPO, page=PAGE_ALIGN, keywords=("formant", "timbre", "pitch", "natural"))

# =====================================================================================================
# Input Manager and Ranges
# =====================================================================================================
_t("automashup", "AutoMashup",
   "Remixes one song with parts of other songs. The main track plays from start to finish, and parts of the "
   "other songs are matched to its key and tempo and layered into its choruses and drops.",
   "AutoMashup works like a DJ who knows every song by heart. It finds the tempo, the beats, the key and the "
   "sections (intro, verse, chorus, break, outro) of every song you give it, then looks for the parts of the "
   "other songs that fit the main track best, and layers them in.\n"
   "1. Choose AutoMashup in Choose Audio Tool and click Mashup Console at the end of the Select Audio row. "
   "Songs you pick with Select Audio go into AutoMashup too, and the first one is the main track.\n"
   "2. Drop your songs into the AutoMashup window, or click Add Songs. The first song is the main track.\n"
   "3. Click Create Remix. The remix is made and you can listen to it right there. Nothing is saved yet.\n"
   "4. Click Try Another for a different version, as many times as you like, and go back and forth between the "
   "versions.\n"
   "5. Click Save Remix on the version you like. Start Processing in the main window makes and saves a remix in "
   "one step, without listening first.\n"
   "What AutoMashup does:\n"
   "- The main track keeps its whole structure. Nothing is moved or cut, and the remix is exactly as long as "
   "the main track.\n"
   "- Every other song is sped up or slowed down to the main track's tempo, and moved to its key (by at most 2 "
   "semitones by default) when Match Key is on.\n"
   "- Parts are placed on the main track's bars, mostly in its choruses and drops. Intros, outros and breaks "
   "are left alone, so the song still breathes. A part can start a few bars before a chorus, so it lands on the "
   "main track's bars.\n"
   "- A song far from the main track's tempo is still used, and AutoMashup tells you it may sound loose. If you "
   "set Max Tempo Change yourself in Fine Tuning, a song beyond it is left out, and the console says which.\n"
   "- Each part is filtered so it doesn't fight the main track's low end, matched in loudness, and faded in and "
   "out.\n"
   "- The remix is saved under the main track's name with _(AutoMashup).\n"
   "Please Note:\n"
   "- It works best with whole songs that have a clear beat. A short clip or a song without drums gives it "
   "little to work with.\n"
   "- Separated stems make cleaner remixes than full songs. Run your remix songs through Separation first, and "
   "drop in their Vocals, Drums or Bass. AutoMashup recognizes UVR's own file names.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "remix", "mashup", "dj", "layer", "mix songs"),
   keys=("automashup_tracks",))

_t("automashup_amount", "Remix Amount",
   "How much of the main track gets new parts. Light changes a few choruses, Full changes nearly all of them.",
   "Sets how many of the main track's choruses and drops (and verses, with Remix Verses on) get a part from "
   "the other songs. The parts are spread over the whole song, so the last chorus is not left empty.\n"
   "- Light: about a third of them. The main track stays in front.\n"
   "- Medium: about two thirds. A good place to start.\n"
   "- Full: almost all of them.\n"
   "A part is only placed where it fits well, so a remix can end up lighter than you asked for when the songs "
   "don't match well.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "amount", "intensity", "how much"))

_t("automashup_verses", "Remix Verses",
   "On: the verses of the main track can get new parts too, not just its choruses and drops.",
   "Off by default, so the verses stay as they are and the remix builds up in the choruses.\n"
   "Turn it on for a fuller remix, or when the main track has few clear choruses.\n"
   "Note: A vocal remix track always runs through the verses, in order, so its lyrics never jump around.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "verse", "verses"))

_t("automashup_section_bars", "Section Length",
   "How long each placed part is, in bars. 8 bars suits most songs.",
   "AutoMashup places parts on the main track's bars, in blocks of this length.\n"
   "- 4 bars: shorter parts that change more often.\n"
   "- 8 bars: the length of most musical phrases. Recommended.\n"
   "- 16 bars: long parts, for songs with long sections.\n"
   "A short main track automatically uses shorter blocks.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "bars", "section", "length", "phrase"))

_t("automashup_chorus_layers", "Layers in Choruses",
   "How many parts can play at once in a chorus or drop, each from a different song.",
   "A chorus or drop can take more than one part at a time, such as a vocal and a drum part from two "
   "different songs. Each layer comes from a different song, and two tracks of the same kind, such as two "
   "vocals, are never stacked. Each extra layer has to fit a little better than the minimum to be added.\n"
   "- 1: one part at a time, the cleanest.\n"
   "- 2: up to two parts. Recommended.\n"
   "- 3: up to three, for big choruses.\n"
   "Verses always take one part at a time.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "layers", "chorus", "stack"))

_t("automashup_match_key", "Match Key",
   "On: every remix track is moved to the key that sounds best with the main track, by at most 2 semitones "
   "by default.",
   "Recommended. AutoMashup finds the key of every song and moves each remix track by the smallest step that "
   "makes it fit the main track's key. When a plain change of speed already lands in a fitting key, it uses "
   "that instead, which sounds the most natural.\n"
   "Turn it off to keep every song in its own key. Only parts that already fit are placed then, so the remix "
   "may get fewer parts.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "key", "pitch", "semitones", "harmony"))

_t("automashup_songs", "AutoMashup Songs",
   "Drop songs into the AutoMashup window or click Add Songs. Remove takes a song out of the list, Clear "
   "takes them all out.",
   "The AutoMashup window holds the songs of your remix, one row each over its waveform.\n"
   "- Drop files anywhere on the window, or click Add Songs.\n"
   "- Each song is analyzed as it arrives. Its row then shows its key and tempo (BPM, beats per minute).\n"
   "- The button with the X on a row takes that song out of the list. Clear takes them all out. Your files are "
   "never changed or deleted.\n"
   "- UVR remembers the list the next time you open it.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "songs", "add", "drop", "remove", "clear"))

_t("automashup_from_results", "Remix in AutoMashup",
   "Sends stems of this run to AutoMashup, the Audio Tool that remixes one song with parts of others. You "
   "choose which stems first. Nothing is separated again, and your files are not changed.",
   "After a separation, the stems in the Finished Results player can go straight into AutoMashup, the Audio "
   "Tool that remixes one song with parts of others.\n"
   "- Click Remix in AutoMashup, beside Export Mix. The Choose Stems window opens with the songs of the run.\n"
   "- The song you are listening to is already selected. Click Open in AutoMashup and its stems are there.\n"
   "- A remix needs at least two songs. Select stems of a second song in Choose Stems, or add the second "
   "song later in the AutoMashup window with Add Songs.\n"
   "- Each stem arrives labeled as what it is, such as Vocals or Drums. AutoMashup knows what goes where, "
   "and nothing has to be separated again.\n"
   "- The volume you set for a stem in the player becomes its starting Level in AutoMashup. A stem you "
   "muted in the player starts unselected.\n"
   "- You can also drag a stem by its name from Finished Results into the AutoMashup window. The pointer "
   "turns into an open hand over a name you can drag.\n"
   "- Dragged anywhere else, such as a folder or a music program, a stem is the saved file itself, copied. "
   "The file in your output folder stays where it is.\n"
   "- When you play a remix in AutoMashup, the Finished Results player pauses, and the other way round, so "
   "two songs never play over each other.\n"
   "Please Note:\n"
   "- The stems of your last separation stay available until the next one, so you can send them later. Add "
   "from Results in the AutoMashup window opens the same list.\n"
   "- AutoMashup gets the saved files. While a De-mudder slider is below 100%, what you hear is a blend that "
   "is not saved yet, so Save De-mudder Blend takes this button's place. Set the slider back to 100% to "
   "send the saved stems. To remix the blend, save it first and add that file in AutoMashup with Add Songs.\n"
   "- During an export, the button makes room for the progress bar and comes back when the export is done.\n"
   "- After Save Remix, Finished Results shows the remix you saved. The button then lists the stems of your "
   "last separation again, so you can keep building on them.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "remix", "results", "stems", "send", "drag", "player"))

_t("automashup_choose_stems", "Choose Stems",
   "Select the stems you want to remix. The box beside a song selects its stems, and the arrow in front of "
   "it shows them one by one. The search box finds a song by its name.",
   "Choose Stems lists the songs of your last separation, one line each.\n"
   "- The box beside a song selects its stems. The text at the end of the line says which ones are selected.\n"
   "- The arrow in front of a song shows its stems, each with its own box. Use it to pick only the vocals "
   "or only the drums of that song.\n"
   "- Search songs: type part of a name, and only the songs that match are listed. What you selected in the "
   "other songs stays selected.\n"
   "- The line over the Cancel button counts what is selected and says what a remix still needs. A remix "
   "needs at least two songs, so the line tells you when all your stems are from one song. 2 to 8 stems "
   "work best. It is only a guide. More still works, but every song adds to the time a remix takes.\n"
   "- Open in AutoMashup, or Add to AutoMashup, sends the selected stems. Cancel sends nothing.\n"
   "- On the keyboard: Enter sends the selected stems, Escape cancels, and Ctrl+F goes to the search box.\n"
   "Please Note:\n"
   "- A stem that is muted in the Finished Results player starts unselected, and its line says so. You can "
   "still select it.\n"
   "- A stem you turned up or down in the player keeps that volume as its Level in AutoMashup, and its line "
   "says so.\n"
   "- A stem that is already in AutoMashup is marked and cannot be added twice.\n"
   "- With no songs in AutoMashup yet, the first instrumental you send becomes the main track, the one that "
   "is remixed. If you send no instrumental, it is the first stem. You can change it at any time with the "
   "Main button in the AutoMashup window.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "stems", "choose", "select", "search", "songs", "count"))

_t("automashup_all_stems", "All Vocals, All Drums and Select None",
   "Selects that stem in every song in the list. Click it again to take them out. Select None clears "
   "everything you selected.",
   "The buttons over the list select one kind of stem in every song at once. There is one for each kind of "
   "stem the run made, such as All Vocals or All Drums.\n"
   "- Click All Vocals to select the vocals of every song. The button lights up. Click it again to take them "
   "out.\n"
   "- With a search typed in, the buttons only select in the songs that are listed.\n"
   "- Select None clears everything you selected, in every song.\n"
   "Note: On a run of 20 songs, All Vocals selects 20 stems. That works, but 2 to 8 stems make the best "
   "remixes, so search for the songs you want first.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "all", "vocals", "drums", "select", "none", "stems"))

_t("automashup_analyze", "Analyze",
   "Analyzes your songs again: their tempo, key and sections. AutoMashup does this by itself when you add "
   "songs, so you only need it to see it happen or to run it once more.",
   "AutoMashup analyzes every song as soon as you add it. It finds the tempo, the key and the sections, "
   "picks the song that suits best as the main track, and tells you in one line what the remix will be.\n"
   "- Click Analyze to run the analysis again.\n"
   "- The line under the buttons says which song is the main track and which songs are added to it.\n"
   "- If a song is far from the main track in tempo, the line says it may sound loose. The remix is still "
   "made.\n"
   "- Click Main on a song to choose the main track yourself. AutoMashup then keeps your choice.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "analyze", "analysis", "tempo", "key", "main track"))

_t("automashup_suggest", "Suggest",
   "Shows which of your songs and stems go well together. Choose a suggestion and AutoMashup sets it up "
   "for you. It appears when there are three or more songs in the list.",
   "Add a pile of songs and stems, then click Suggest. AutoMashup compares their tempo, their key and the "
   "kind of track each one is, and lists the groups that fit best: a main track and up to three songs to "
   "add to it.\n"
   "- Choose a suggestion to use it. Its first song becomes the main track, and the songs that are not in "
   "it are muted. Nothing is removed, so you can unmute a song at any time.\n"
   "- Rest the pointer on a suggestion to see why it fits, such as \"close in tempo, the same key\".\n"
   "- It is fast, because every song is analyzed only once. UVR keeps the analysis, so a song you have "
   "added before is ready at once, even after you close UVR.\n"
   "- Suggest is optional. Create Remix works the same with or without it.\n"
   "Note: Parts of one and the same song are never suggested with each other.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "suggest", "candidates", "match", "go together", "fit", "pile"))

_t("automashup_add_results", "Add from Results",
   "Adds stems of your last separation to the list. You choose which ones, and they arrive labeled as "
   "Vocals, Drums and so on. You can also drag a stem by its name from the Finished Results window into "
   "this one.",
   "Add from Results opens Choose Stems, the list of the songs and stems of your last separation. Select "
   "what you want and click Add to AutoMashup.\n"
   "- You can start small and add more at any time. The stems stay available until your next separation.\n"
   "- Stems that are already in the list are marked and cannot be added twice.\n"
   "- The stems arrive labeled, so their kind of track is already set.\n"
   "- When the stems are in, the line at the bottom of the AutoMashup window says what to do next.\n"
   "Note: If you have not run a separation since UVR was opened, there is nothing to add yet. The line at "
   "the bottom of the AutoMashup window says so.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "add", "results", "stems", "separation"))

_t("automashup_main", "Main",
   "Makes this song the main track, the one that is remixed. The other songs are the remix tracks.",
   "Only one song is the main track. It plays from start to finish, and the other songs are layered into it. "
   "The first song you add is the main track. Once your songs are analyzed, AutoMashup may pick one that suits "
   "better, and it tells you. Click Main on a song and your choice stays.\n"
   "The main track has no Mute, Solo or Level, because it is always played whole.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "main", "base", "foundation"))

_t("automashup_kind", "Kind of Track",
   "Tells AutoMashup what this song is: a full mix, an instrumental, vocals, drums, bass or something else. "
   "Auto knows the stems UVR made. Any other file is treated as a whole song.",
   "Knowing what a track is helps AutoMashup decide what goes where.\n"
   "- Vocals are placed in choruses first, and are kept at a steady level over the music instead of pushing the "
   "music down.\n"
   "- Bass takes over the low end, and the main track's own low end is cleared under it.\n"
   "- Drums keep their kick, and the main track dips a little so they cut through.\n"
   "- Two full mixes or two drum tracks are only stacked when they fit very well.\n"
   "Auto recognizes the stems UVR made by the stem name UVR wrote at the end of the file name, such as "
   "(Vocals), (Instrumental), (Drums) or (Bass). Any other file is treated as a whole song, whatever words are "
   "in its title.\n"
   "A stem from somewhere else, such as an acapella you downloaded, is a whole song to Auto. Choose its kind in "
   "the box on its row so AutoMashup knows what it is. The box shows while Fine Tuning is open.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "kind", "stem", "vocals", "drums", "bass", "instrumental"))

_t("automashup_song_key", "Key of a Song",
   "The key AutoMashup uses for this song. Automatic is the key the analysis found. Choose another when you "
   "know the song's key better.",
   "AutoMashup finds each song's key when you add it, and the line under the song's name shows it. Match Key "
   "then moves the other songs to fit the main track's key.\n"
   "- Automatic: the key the analysis found.\n"
   "- Any other choice: the key you know is right. The line under the name shows your key, and the next "
   "remix uses it.\n"
   "Please Note:\n"
   "- A song gets one key. When a song changes key part way through, choose the key of the part you want "
   "to hear in the remix. For the main track, that is the key most of the song is in.\n"
   "- The box shows while Fine Tuning is open. Your choice is kept when you close it.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "key", "override", "correct", "key change", "modulation"))

_t("automashup_song_tempo", "Tempo of a Song",
   "The tempo AutoMashup uses for this song, in BPM (beats per minute). Automatic is the tempo the analysis "
   "found. Set your own when you know it better.",
   "AutoMashup finds each song's tempo when you add it, and the line under the song's name shows it.\n"
   "- Automatic: the tempo the analysis found.\n"
   "- To correct it, open the list and pick a tempo, or type one from 40 to 250 BPM. The tempo that was found "
   "is in the list, so a small correction is easy.\n"
   "- When you set a tempo, the song is analyzed again so its beats and sections follow your tempo. That takes "
   "a few seconds.\n"
   "- Your tempo guides the beat finder. The beats always sit where they are in the audio, so when the song "
   "does not run at the tempo you set, the line under the name says so and shows the tempo of the beats that "
   "were found.\n"
   "- To go back, choose Automatic at the top of the list.\n"
   "- The box shows while Fine Tuning is open. Your choice is kept when you close it.\n"
   "Note: Half and double time count as the same tempo. A song read at 70 BPM sits on a 140 BPM song without "
   "any change, so that reading does not need a correction.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "tempo", "bpm", "override", "correct", "half time", "double time"))

_t("automashup_mute_solo", "Mute and Solo",
   "M leaves this remix track out of the remix. S uses only the soloed remix tracks.",
   "- Mute (M): this song is left out of the next remix, without taking it out of the list.\n"
   "- Solo (S): only the soloed remix tracks are used. Solo more than one to use those together.\n"
   "A song that is left out is dimmed, and its row says so.\n"
   "Note: The M and S buttons show on a remix track's row while Fine Tuning is open.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "mute", "solo", "leave out"))

_t("automashup_level", "Level",
   "How loud this remix track's parts are, from -12 dB to +6 dB. 0 dB is the level AutoMashup chooses. "
   "Double click for 0 dB.",
   "AutoMashup sets every part to a level that sits with the main track. Turn a track down if its parts "
   "stand out too much, or up if they get lost. The main track itself is never changed.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "level", "volume", "gain", "db"))

_t("automashup_try_another", "Try Another",
   "Makes a different version of the remix with the same songs and settings.",
   "Each time you click it, AutoMashup picks among the other parts that fit almost as well, so you get a "
   "new version that follows the same rules. The earlier versions are kept, and the two arrows beside the "
   "version number take you back and forth between them.\n"
   "- A version that would come out the same as one you already have is skipped.\n"
   "- When AutoMashup says it found no other version, change Remix Amount or Remix Verses, or add other "
   "songs.\n"
   "- A saved version gets a number in its name, such as _(AutoMashup 2), and nothing is replaced.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "try again", "variation", "another", "version"),
   keys=("automashup_variation",))

_t("automashup_create", "Create Remix",
   "Makes the remix of your songs so you can listen to it here. Nothing is saved until you click Save Remix.",
   "Create Remix makes the best remix AutoMashup can find with the songs and settings as they are now. It "
   "takes a moment, and Stop ends it.\n"
   "- The remix appears under Remix and starts playing by itself, and the line at the bottom of the window "
   "says so. Nothing is written to your output folder yet.\n"
   "- Changed a song, a Level or a setting? Click Create Remix again and you get a new version. The earlier "
   "ones are kept.\n"
   "- If nothing changed, Create Remix takes you back to the version you already have. Use Try Another for "
   "a different one.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "create", "remix", "make", "stop"))

_t("automashup_versions", "Versions",
   "Goes to the previous or the next version of the remix. The last 12 versions are kept until UVR closes.",
   "Each Create Remix and each Try Another adds a version. The two arrows take you back and forth, so you can "
   "compare them and save the ones you like.\n"
   "- The line beside the arrows says which songs the version uses and whether it was saved.\n"
   "- The last few versions open right away. An older one is rendered again first, which takes a moment. It "
   "comes back exactly as it was.\n"
   "- The last 12 versions are kept until UVR closes. Only the ones you saved are on your disk.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "version", "versions", "previous", "next", "cycle"))

_t("automashup_play", "Play the Remix",
   "Plays the version on screen. Click the waveform to jump to any moment, or drag along it.",
   "The waveform under Remix is the whole remix. The shaded parts are where something from another song was "
   "added. The same parts are shaded on each song's own waveform, so you can see where they came from.\n"
   "- Play and Pause: the button, or the Space bar.\n"
   "- Stop goes back to the start.\n"
   "- Left and Right move 5 seconds, with Shift 30 seconds.\n"
   "- The line beside the buttons says which songs you are hearing at that moment.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "play", "pause", "listen", "preview", "waveform"))

_t("automashup_parts", "Previous Part and Next Part",
   "Jumps to the previous or the next place where a part was added, and plays it.",
   "Playback starts one bar before the part, so you hear it come in over the main track. Use these two "
   "buttons to check every part of a version quickly, without listening to the whole song.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "part", "parts", "jump", "preview", "placement"))

_t("automashup_compare", "Remix or Main Track",
   "Switches between the remix and the main track alone, at the same moment of the song.",
   "Use it while the song plays to hear exactly what AutoMashup added.\n"
   "- Remix: the main track with the parts layered in.\n"
   "- Main Track: your main track as it is, without anything added.\n"
   "Nothing stops or starts over when you switch.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "compare", "original", "a/b", "main track", "before"))

_t("automashup_save", "Save Remix",
   "Saves the version you are hearing to your output folder, under the main track's name with _(AutoMashup).",
   "Save Remix runs in the main window like every Audio Tool, so you get the console, the Process Log and "
   "Stop, and your output settings apply (the format, Normalize Output and the limiter).\n"
   "- The file is the version on screen, exactly as you heard it before those output settings.\n"
   "- The first version is named _(AutoMashup), the others get a number, such as _(AutoMashup 2).\n"
   "- If a file with that name is already there, UVR asks what to do. Nothing is replaced without asking.\n"
   "Start Processing in the main window saves the same remix.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "save", "export", "write", "output"))

_t("automashup_fine_tuning", "Fine Tuning",
   "Opens the deeper AutoMashup settings (Matching, Layering and Flow) and each song's own controls. Everything "
   "is set for you, so you can leave it closed.",
   "Fine Tuning is for when you want to turn the knobs yourself.\n"
   "- While it is open, each song's row also shows its kind of track, its key and its tempo. Each remix track "
   "also shows M, S and Level.\n"
   "- Every number starts on Automatic: AutoMashup picks the value from its analysis of your songs.\n"
   "- To set a number yourself, open its list and pick a value, or type the number. Automatic is the first "
   "choice in the list.\n"
   "- Once a remix is made, a box on Automatic also shows the value that remix was made with, such as Automatic "
   "(12%).\n"
   "- Matching: how far a song may be changed to fit, and how well a part has to fit.\n"
   "- Layering: how loud the parts are, how much the main track makes room, how much low end is cut, and "
   "whether the remix tracks' drums are used.\n"
   "- Flow: how parts fade in and out, and whether a song's phrases stay in order.\n"
   "A change applies to the next remix you create. The versions you already made stay as they are.\n"
   "- The bar says Changed when a setting is not on its default.\n"
   "- Reset Fine Tuning puts the Matching, Layering and Flow settings back to their defaults.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "fine tuning", "advanced", "knobs", "reset", "defaults"))

_t("automashup_max_stretch", "Max Tempo Change",
   "How much a remix track may be sped up or slowed down to match the main track, in percent. Automatic is "
   "the default.",
   "A remix track is brought to the main track's tempo. Half and double time count as a match, so a 140 BPM "
   "song can sit on a 70 BPM one without any change.\n"
   "- Automatic: every song you added is used. A song within 8% is changed that little. A song further away "
   "is changed as far as it needs, and AutoMashup tells you it may sound loose.\n"
   "- A number you set is a firm limit. Small values keep every song sounding natural, but a song whose "
   "tempo is further away is left out of the remix, and the console says so.\n"
   "- Larger values let more songs fit, at the cost of sound quality: stretched audio starts to sound smeared.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "tempo", "stretch", "bpm", "speed"))

_t("automashup_max_shift", "Max Key Shift",
   "How far a remix track may be moved to fit the main track's key, in semitones. Automatic is the default: "
   "up to 2. Used with Match Key on.",
   "AutoMashup moves a remix track by the smallest step that makes its key fit. A bigger limit lets more songs "
   "fit, but a voice moved by more than 2 or 3 semitones starts to sound unnatural.\n"
   "0 is the same as turning Match Key off.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "key", "pitch", "semitones", "shift"))

_t("automashup_min_score", "Minimum Fit",
   "How well a part has to fit before it is placed, from 0 to 1. Automatic is the default: 0.5, and lower "
   "only when your songs need it.",
   "Every part of every remix track gets a score for how well it sits on the main track: harmony, how busy it "
   "is, loudness, and sound. Only parts at or above this score are placed.\n"
   "- Higher: fewer parts, but only the ones that fit really well.\n"
   "- Lower: more parts, and more risk of clashing.\n"
   "On Automatic, AutoMashup starts at 0.5. When that would leave a song you added out of the remix, it "
   "places the parts that fit best and tells you the songs do not fit closely.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "score", "fit", "gate", "threshold"))

_t("automashup_part_level", "Part Level",
   "How loud the placed parts are against the main track, in dB. Automatic is the default: -2 dB.",
   "Each part is first matched in loudness to the main track at that moment, then set this much lower or "
   "higher. It applies to every remix track. To change one track only, use the Level on its row in the "
   "AutoMashup window.\n"
   "Note: Vocals are kept steady over the music on their own, so this matters most for the other kinds of "
   "track.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "level", "gain", "volume", "overlay"))

_t("automashup_main_dip", "Main Track Dip",
   "How far the main track dips under a placed part, in dB. Automatic is the default: -3.5 dB, and less "
   "under a vocal. 0 dB means no dip.",
   "A small dip makes room for the part so the two don't fight. The dip comes in and goes out smoothly with "
   "the part. Under a vocal the dip is never deeper than -1.5 dB, so the music stays strong.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "duck", "dip", "ducking"))

_t("automashup_low_cut", "Low Cut",
   "The low frequencies taken out of a placed part, so the main track keeps its bass and kick. Automatic is "
   "the default: 160 Hz, set by the kind of track.",
   "Two bass lines or two kicks at once sound muddy. Everything below this frequency is taken out of a placed "
   "part, and the main track's own low end stays clean.\n"
   "- A Bass track works the other way around: it keeps its low end and the main track's is taken out under it.\n"
   "- A Drums track keeps its kick, with a much lower cut.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "low cut", "high pass", "bass", "filter"))

_t("automashup_fade_bars", "Fade Length",
   "How long a placed part takes to fade in and out, in bars. Automatic is the default: 1 bar.",
   "A longer fade blends a part in gently, a shorter one brings it in on the beat. The main track's dip follows "
   "the same length.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "fade", "fades", "crossfade"))

_t("automashup_remix_drums", "Remix Drums",
   "On: the remix tracks' drums are mixed in. Main drums: they play only where the main song has no drums "
   "of its own. Off: they only keep their beat in time and stay out of the remix.",
   "Main drums by default. Two full songs played over each other means two drum kits at once, which can crowd a "
   "mashup. Main drums keeps one kit playing, and On and Off are there to play with.\n"
   "- Main drums: AutoMashup listens bar by bar for where the main song has its own drums. There the remix "
   "drums stay out, and where the main song has none (a quiet intro, a vocal break) the remix drums come in, "
   "with a short fade at each change. The songs are split first, the same way as under Off, so the first remix "
   "with a new song takes longer.\n"
   "- Off: each remix track that is a whole song is split once into vocals, drums, bass and other with the 4 "
   "stem model you have installed (htdemucs is the best choice). Its drums still set its beat and tempo, so it "
   "lands in the same places, but only its vocals, bass and other parts are added. The split is kept, so the "
   "same song is never split twice.\n"
   "- With no 4 stem model installed, the drums are thinned with a simple filter instead, and some may still "
   "come through. The console says so.\n"
   "- A remix track you marked as Vocals, Drums, Bass or Other is used as you chose it.\n"
   "- On: everything of every remix track is mixed in, drums included, as AutoMashup always did.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "drums", "percussion", "stems", "beat"))

_t("automashup_auto_fades", "Smart Fades",
   "Automatic: a part that starts or ends strongly comes in right away, and only quiet edges get the long fade.",
   "Automatic by default: AutoMashup decides for each part. A part that begins on a strong hit sounds best "
   "when it starts right on it, while a part "
   "that begins quietly sounds best when it fades in.\n"
   "Off: every part gets only a very short fade, enough to avoid a click.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "fade", "fades", "smart"))

_t("automashup_keep_phrases", "Keep Phrases Together",
   "Automatic: when a part continues, AutoMashup prefers the next phrase of the same song, so it sounds like "
   "one performance.",
   "Automatic by default. AutoMashup also gives a later chorus the same part as the earlier one, so the hook "
   "comes back as it does in a song.\n"
   "Off: the parts can jump around inside a song, which can sound like a collage.",
   section=SECTION_AUDIO_TOOLS, keywords=("automashup", "phrase", "continuity", "flow"))

_t("input_manager", "Input Manager",
   "The list of files UVR will process, in the order they will run, with the length of each. Add, remove and "
   "reorder files here, and choose which part of each track to process.",
   "Open the Input Manager by clicking the Select Input path, pressing Ctrl+I, or choosing Manage Inputs "
   "from the right click menu. This is the same list the main window processes.\n"
   "- Add Files and Add Folder add to the list. Files you drop on the window are added too.\n"
   "- Remove Selected (or the Delete key) and Clear take files off the list. The files themselves are not "
   "deleted from your computer.\n"
   "- The arrow buttons, Ctrl+Up, Ctrl+Down and dragging change the order.\n"
   "- Open Location, or a double click on a row, opens the file's folder.\n"
   "- Done or Esc closes the window.\n"
   "The waveform of the selected track is shown underneath. There you can set its In and Out points to "
   "process only part of it.",
   section=SECTION_INPUTS, keywords=("inputs", "manage", "batch", "order", "reorder", "duration", "add files",
                                     "add folder", "remove"), keys=("input_paths",))

_t("processing_ranges", "Processing Ranges",
   "Lets you process only part of a track. Set In and Set Out mark the start and end on the waveform, or "
   "you can type the times beside them. Full Track goes back to the whole song. Your original file is "
   "never changed.",
   "A processing range is the part of a track you want UVR to work on, such as one chorus. It is a quick way "
   "to try settings on one section before you run the whole song.\n"
   "1. Select a track in the Input Manager, click the Select Audio path of a single-file Audio Tool, or "
   "click the path of a Track A or Track B row. Its waveform appears.\n"
   "2. Click or drag on the waveform to move the playhead (the current play position).\n"
   "3. Press Set In and Set Out to mark the start and the end of the part to process.\n"
   "4. To be exact, type a time in the field beside Set In or Set Out, or pick one from its list.\n"
   "Times can be typed as minutes and seconds (1:23.5), as seconds (83.5) or with hours for a long file "
   "(1:02:03). The fields are exact to the millisecond.\n"
   "Zooming in:\n"
   "- The magnifier buttons above the waveform zoom in on the range and back out.\n"
   "- Hold Ctrl and turn the mouse wheel to zoom in or out where the pointer is.\n"
   "- When zoomed in, the mouse wheel moves along the song. You can also drag the strip at the bottom of "
   "the waveform.\n"
   "- Whole Song shows the whole song again. The range stays as it is.\n"
   "Keys:\n"
   "- Space: play or pause.\n"
   "- I and O: Set In and Set Out.\n"
   "- [ and ]: move the In point by one second.\n"
   "- Shift+[ and Shift+]: move the Out point by one second.\n"
   "- Left and Right: move the playhead by 5 seconds, or 30 with Shift. Zoomed in, the steps are smaller.\n"
   "- Home and End: jump to the start or the end.\n"
   "- + and -: zoom in and out.\n"
   "- Ctrl+0: show the whole song.\n"
   "Please Note:\n"
   "- You can also drag the In and Out handles. A range is at least 0.1 seconds long.\n"
   "- The In point always stays before the Out point. A time past the end of the track stops at the end.\n"
   "- Zooming only changes what you see. It never changes the sound.\n"
   "- Play plays the range, so you can choose it by ear. It stops at the Out point.\n"
   "- Full Track removes the range.\n"
   "- A track with a range is processed as exactly that part, even when Sample Mode is on.\n"
   "- Outputs are named after the range, so two ranges of the same track never overwrite each other.\n"
   "- The range is shown on the track's row. When there is only one input file, the main window shows it "
   "beside the path.\n"
   "- Ranges are remembered the next time UVR starts. They are not part of saved settings.",
   section=SECTION_INPUTS, keywords=("range", "in", "out", "set in", "set out", "full track", "waveform", "part",
                                     "play", "listen", "audition", "time", "zoom", "whole song"),
   keys=("input_ranges", "audio_tool_ranges", "dual_ranges"))

_t("track_windows", "Track Windows and Pair Ranges",
   "In a tool that uses two files, each track has its own window with its file, its waveform and its "
   "processing range. When you process several pairs at once, each pair keeps its own ranges.",
   "Click the path of a Track A or Track B row to open that track's window. For Matchering and Phase "
   "Swapper, the two rows are the target and the reference.\n"
   "- Choose File picks another file. Open Location opens the file's folder.\n"
   "- The waveform and its zoom, Set In, Set Out, the time fields and Full Track work as they do in the Input "
   "Manager, so you can process only part of the track.\n"
   "- The range is shown beside the path.\n"
   "When you process several pairs at once (a batch):\n"
   "- Range... in the Batch Pairs window opens the same window for the selected file.\n"
   "- Each pair keeps its own two ranges.\n"
   "Note: Align Inputs reports the offset between the two ranges, and also where it lands in the full files. "
   "Key & Tempo Match treats each range as if it were the whole track.",
   section=SECTION_INPUTS, keywords=("track a", "track b", "range", "pair", "batch", "waveform"))

# =====================================================================================================
# Finished Results
# =====================================================================================================
_t("finished_results", "Finished Results",
   "The Play button beside Start Processing opens the stems (the separated parts, such as vocals and "
   "instrumental) from your last run in a player. Each stem has its own waveform, with mute, solo, pan and "
   "volume.",
   "Press the Play button beside Start Processing, or Ctrl+R, to open the Finished Results player on the "
   "stems from your last run.\n"
   "- Each stem has its own waveform, with Mute, Solo, a pan and a volume.\n"
   "- All stems play together. Click or drag on any waveform to move them all to that spot.\n"
   "- Under the stems: Play or Pause, Stop and the master volume.\n"
   "- Above them: the Track picker and the Previous track and Next track buttons, for a run of several "
   "songs. An Output group picker appears when the run made more than one set of files.\n"
   "Keys:\n"
   "- Space: play or pause.\n"
   "- Left and Right: move by 5 seconds, or 30 with Shift.\n"
   "- Home and End: jump to the start or the end.\n"
   "- Esc: close the player.\n"
   "- Alt+click or Ctrl+click on S: hear that stem alone.\n"
   "To play or sing along, open the Practice bar under the stems. You can change the key of the song and "
   "repeat a part of it.\n"
   "Note: To have the player open by itself when a run finishes, turn on the switch for it on the General "
   "page of the Settings Guide.",
   section=SECTION_RESULTS, page=PAGE_GENERAL, keywords=("play", "player", "results", "stems", "mute", "solo",
                                                         "waveform", "seek", "volume"))

_t("mixing", "Mixing and Export Mix",
   "The player works as a small mixer. Balance, pan, mute and solo the stems, keep the mix from getting too "
   "loud with the Limiter, and save what you hear as a new file with Export Mix.",
   "The Finished Results player is a small mixer.\n"
   "- Volume, Mute and Solo: set how much of each stem you hear. Double click a volume slider to set it back "
   "to 100%.\n"
   "- Pan: moves a stem between left and right. Double click it to center it.\n"
   "- Reset Mix: puts every stem back to 100% volume and center pan, and turns Mute and Solo off.\n"
   "- Limiter: turns the mix down only at the moments it would go over its Ceiling, from -20 to 0 dB. Both "
   "start from the values on the General page. Changing them here only affects the player.\n"
   "- CLIP: turns red when what you hear is louder than an audio file can hold, and stays red until the mix "
   "changes or you click it.\n"
   "Export Mix saves the mix exactly as you hear it, with every volume, pan, mute and solo, the master "
   "volume and the Limiter.\n"
   "- Formats: WAV or FLAC, and MP3 when FFmpeg is installed.\n"
   "- The suggested name is the song's name with (UVR Mix). The mix is never written over a stem or the "
   "original file.\n"
   "- If you pick a file that already exists, UVR asks: Replace, Keep Both or Cancel.\n"
   "- If the mix would clip (go over the loudest level the file can hold) and the Limiter is off, UVR asks "
   "first. Enable Limiter and Export is the safe answer. Export with Headroom is offered for a float WAV or "
   "an MP3, which keep the peaks. Export Clipped is offered for a PCM WAV or a FLAC, which cut the peaks "
   "off.\n"
   "- During the export, the Export Mix button becomes Cancel.\n"
   "- With the Practice bar open and Transpose set, the mix is saved in the new key, and its name says so, "
   "such as (UVR Mix +2).\n"
   "Note: The volumes, pans, mutes and solos of each track are kept until UVR closes. They are not saved in "
   "your settings.",
   section=SECTION_RESULTS, page=PAGE_GENERAL, keywords=("pan", "balance", "limiter", "ceiling", "clip", "export",
                                                         "mix", "remix", "master"))

# Practice (GitHub issue 2445): the bar under the stems and its two rows
_t("practice", "Practice",
   "Opens the practice controls, for playing or singing along with your stems. You can change the key of the "
   "song and repeat a part of it. Close the bar and the stems play as they were saved.",
   "Practice turns the Finished Results player into a play along tool. Click the Practice bar under the "
   "stems to open it. Close the bar and Practice is off: the stems play exactly as they were saved. Your key "
   "and your loop come back when you open it again.\n"
   "- Key: the key UVR found for the song, marked (detected). The detection is good but not perfect. If it "
   "is not right, pick the right key from the list. This only changes the names you see.\n"
   "- Transpose: moves the whole song up or down, one semitone at a time, from -12 to +12. The speed stays "
   "the same. The key beside it is the key you are now playing in.\n"
   "- Loop: repeats the part between A and B. Play the song, click Set A where the part starts and Set B "
   "where it ends. The song goes back to A and the part repeats. The part is shaded on every waveform. "
   "With no A and B, the whole song repeats.\n"
   "- Clear: removes A and B and turns Loop off.\n"
   "Keys (while the Practice bar is open):\n"
   "- Up and Down: transpose up or down one semitone.\n"
   "- 0: back to the original key.\n"
   "- A and B: set the start and the end of the loop.\n"
   "- L: turn Loop on or off.\n"
   "- 1 to 9: mute or unmute stem 1 to 9, counted from the top.\n"
   "Alt+click or Ctrl+click on a stem's S plays that stem alone, with the Practice bar open or shut.\n"
   "Please Note:\n"
   "- A new key takes about 10 seconds to prepare for a 4 minute song on a fast computer, longer for a long "
   "song, a lot of stems or a slower computer. The number beside Transpose counts up while it is prepared. "
   "The song keeps playing in the old key and switches at the same spot when the new one is ready.\n"
   "- Drums are not transposed. They have no key, and they sound best left alone.\n"
   "- Vocals keep their natural tone when they are moved.\n"
   "- The further you move from the original key, the less natural it sounds. Up to 3 or 4 semitones either "
   "way is usually fine.\n"
   "- Export Mix saves what you hear. With Transpose set, the exported mix is in the new key and its name "
   "says so. Export Mix always saves the whole song, not just the loop.\n"
   "- Your stems on disk are never changed.\n"
   "- Transpose needs Rubber Band, which comes with UVR.",
   section=SECTION_RESULTS, keywords=("practice", "play along", "sing along", "key", "transpose", "pitch",
                                      "semitone", "loop", "repeat", "a b", "solo"))

_t("practice_key", "Practice Key",
   "The key UVR found for this song. If it is not right, pick the right one here. This only changes the key "
   "names you see, not the sound.",
   "The key UVR found for the song is marked (detected). UVR listens to the whole song, or to its stems "
   "without the drums when the song itself is no longer on your computer.\n"
   "- If it is not right, pick the right key from the list. Transpose then names the new key from yours.\n"
   "- Picking a key never changes the sound. Only Transpose does.\n"
   "Note: The detection can mix up a key with its relative key (A minor and C major share the same notes), "
   "and a song that changes key has more than one.",
   section=SECTION_RESULTS, keywords=("key", "detected", "major", "minor", "practice"))

_t("practice_transpose", "Transpose",
   "Moves the song up or down in semitones, from -12 to +12, without changing its speed. The song keeps "
   "playing in the old key while UVR prepares the new one, and the number beside the box counts up.",
   "Moves every stem except the drums up or down by the same number of semitones. The speed stays the same.\n"
   "- Click the arrows, or press Up and Down while the Practice bar is open. 0 goes back to the original "
   "key right away.\n"
   "- The new key is prepared in the background. The song keeps playing and switches at the same spot when "
   "it is ready. The number beside the box and the line under the player say how far it is.\n"
   "- The last three keys you used for a song are kept until you close the player, so going back to one of "
   "them is instant. In a run of several songs, this holds for the song on screen and the one before it.\n"
   "- The key beside the box is the key you are now playing in. It takes the number's place once the new "
   "key is playing.\n"
   "- If the new key cannot be made, the line under the player says why, and Transpose goes back to the "
   "key that is playing.\n"
   "Note: Vocals keep their natural tone. Up to 3 or 4 semitones either way usually sounds natural.",
   section=SECTION_RESULTS, keywords=("transpose", "pitch", "semitone", "key", "practice"))

_t("practice_loop", "Practice Loop",
   "Repeats the part between A and B until you turn it off. With no A and B set, the whole song repeats.",
   "Repeats a part of the song so you can practice it.\n"
   "- Set A and Set B mark the part. It is shaded on every waveform.\n"
   "- Loop on: the part repeats. Loop off: the song plays on, and the A and B lines stay so the part is not "
   "lost.\n"
   "- With no A and B set, the whole song repeats. With only A set, the song repeats from A to its end.\n"
   "- When you click Set B, the song goes back to A and the part starts repeating.\n"
   "- Click on a waveform after B and the song plays on from there. Click before A and it plays into the "
   "loop.\n"
   "- L turns Loop on or off while the Practice bar is open.",
   section=SECTION_RESULTS, keywords=("loop", "repeat", "a b", "practice"))

_t("practice_loop_a", "Set A",
   "Marks the start of the loop at the spot the song is at right now.",
   "Marks the start of the loop at the spot the song is at right now. You can also press A while the "
   "Practice bar is open. If B is already earlier, the two swap.",
   section=SECTION_RESULTS, keywords=("loop", "start", "practice"))

_t("practice_loop_b", "Set B",
   "Marks the end of the loop at the spot the song is at right now and turns Loop on. The song goes back to A "
   "and the part repeats.",
   "Marks the end of the loop at the spot the song is at right now and turns Loop on. The song goes back to A "
   "and the part repeats. You can also press B while the Practice bar is open.\n"
   "- If A is not set yet, the loop starts at the beginning of the song.\n"
   "- B needs a spot of its own. Clicked at the spot of A, nothing is set: play to where the part ends "
   "first.",
   section=SECTION_RESULTS, keywords=("loop", "end", "practice"))

_t("practice_loop_clear", "Clear Loop",
   "Removes A and B and turns Loop off.",
   section=SECTION_RESULTS, keywords=("loop", "clear", "practice"))

_t("demud_amount", "De-mudder Amount",
   "Sets how much of the De-mudder you hear in the instrumental. 100% is the saved file, with the full "
   "De-mudder. 0% is the instrumental without it. In between, the two are blended.",
   "When you run a separation with the De-mudder on, UVR also keeps the instrumental as the model made it "
   "before the De-mudder. In the Finished Results player, the Instrumental gets a De-mudder slider under its "
   "volume slider, so you can choose how much of the De-mudder you want.\n"
   "- 100%: the instrumental with the full De-mudder. This is the file UVR saved, and the slider starts here.\n"
   "- 0%: the instrumental without the De-mudder, exactly as the model made it.\n"
   "- In between: the two versions blended. At 60%, for example, you hear 60% of the De-mudder version and "
   "40% of the version without it.\n"
   "- The change is live. Playback doesn't stop, and your volumes, pans, mutes and solos stay as they are. "
   "Double click the slider to go back to 100%.\n"
   "- Save De-mudder Blend: appears to the left of Export Mix while the slider is below 100%. It saves the "
   "instrumental you are hearing as a new file next to the saved one, with the amount in its name, for "
   "example (De-mudder 60%). At 0% the name says (No De-mudder). Nothing is replaced.\n"
   "- Export Mix saves what you hear, so it follows the slider too.\n"
   "Please Note:\n"
   "- The De-mudder fills in parts of the music the model left out, but it can also let a little of the "
   "vocal back in. The higher the amount, the fuller the instrumental, and the more of the vocal you might "
   "hear. Listen for it, especially in quiet parts, and pick the amount that sounds best to you.\n"
   "- The version without the De-mudder is kept until the next separation or until UVR closes.\n"
   "- The slider only appears when one model was used in Separation. It doesn't appear for an ensemble "
   "(several models combined), with a secondary model, or with a pitch change.",
   section=SECTION_RESULTS, keywords=("demudder", "de-mudder", "muddy", "compare", "a/b", "original", "blend",
                                      "amount", "slider"))

_t("clip_indicator", "CLIP",
   "Turns red when what you hear gets louder than an audio file can hold, and stays red. Exported like that, "
   "the mix would distort. Turn the mix down or turn the Limiter on, then click CLIP to reset it.",
   "CLIP turns red when what you hear goes past full scale, the loudest level a normal audio file can hold.\n"
   "- It stays red, so you can check it before you export.\n"
   "- It resets when you change the mix (a volume, a pan, Mute, Solo, the master volume, the Limiter), when "
   "you switch tracks, or when you click it.\n"
   "- With the Limiter on it stays off, because the Limiter keeps what you hear under its Ceiling.\n"
   "- Hover over it to see by how many dB the mix went over.\n"
   "Note: Exporting a mix that clips will distort it, unless the Limiter is on or the format keeps the "
   "peaks, as a float WAV or an MP3 does.",
   section=SECTION_RESULTS, keywords=("clip", "overs", "loud", "distort"))

# =====================================================================================================
# Output Levels and Files
# =====================================================================================================
_t("is_normalization", "Normalize Output",
   "Sets the loudest point of every output file to the Target level, raising quiet results and lowering loud "
   "ones. Turn it on when your stems come out too quiet or too loud.",
   "Normalize Output moves the loudest peak (the single loudest moment) of every finished file to the Target "
   "level. Quiet results are raised and loud ones are lowered.\n"
   "- It works on the peak level only. It does not measure how loud the file sounds overall (LUFS).\n"
   "- Mode decides whether all the stems of a song share one volume change (Linked) or each gets its own "
   "(Per Stem).\n"
   "- It's the last step of a run, after the models and any ensemble merge.\n"
   "- A file is never raised by more than 60 dB, and silence stays silent.\n"
   "- Align Inputs, Matchering and Phase Swapper ignore it, because the level of their outputs is the result "
   "itself.\n"
   "Off by default.\n"
   "Note for UVR5 users: The old Normalize Output only lowered files that went over full scale. A UVR5 "
   "setting with it on loads as a Target of 0.0 dBFS in Linked mode.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("normalize", "peak", "target", "dbfs", "linked", "per stem",
                                                        "loudness", "quiet", "loud"))

_t("normalize_target_db", "Target",
   "The level Normalize Output sets the loudest point of each file to. 0.0 is as loud as a file can be, and "
   "-1.0 leaves a little safety room, which is wise for MP3s.",
   "The peak level Normalize Output brings every file to, in dBFS. That's decibels below full scale, the "
   "loudest level a file can hold, so 0.0 is the maximum and lower numbers are quieter.\n"
   "- The range is -60.0 to 0.0. The default is 0.0.\n"
   "- 0.0: as loud as the file can be.\n"
   "- -1.0: leaves one decibel of room, which helps keep an MP3 from clipping (distorting) when it's played.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("target", "dbfs", "level", "peak"))

_t("normalize_mode", "Mode",
   "Linked gives every stem of a song the same volume change, so their balance stays the same. Per Stem "
   "brings each stem to the Target on its own.",
   "Decides how Normalize Output treats the stems (the separated parts) of one song.\n"
   "- Linked: the default. Finds the loudest peak among all the stems of a song and gives every stem the "
   "same volume change. The stems keep their balance, and together they add up to the original song at the "
   "new volume. Pick this if "
   "you're unsure.\n"
   "- Per Stem: brings each stem to the Target separately. Quiet stems get louder, so the balance between "
   "the stems changes.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("linked", "per stem", "balance", "gain"))

_t("is_limiter", "Limiter",
   "Keeps every output file under the Ceiling by turning the volume down only at the moments that would go "
   "over, so nothing clips. Turn it on when your stems come out distorted.",
   "The Limiter keeps every saved file under the Ceiling level, so nothing clips (gets cut off and "
   "distorts).\n"
   "- It turns the volume down only where the sound would go past the Ceiling, and only by as much as "
   "needed, on both channels together.\n"
   "- It never raises the volume. A file that stays under the Ceiling isn't changed.\n"
   "- It runs after Normalize Output.\n"
   "- The console tells you when the Limiter changed a file.\n"
   "Off by default.\n"
   "Note: With Normalize Output and the Limiter both off, UVR doesn't change the level of what the model "
   "made.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("limiter", "ceiling", "clipping", "overs", "loud"))

_t("limiter_ceiling_db", "Ceiling",
   "The loudest the Limiter lets your files get, in dB. 0.0 is the most a file can hold, and -1.0 is the "
   "usual safe choice.",
   "The level the Limiter keeps every file under, in dB below full scale (the loudest level a file can "
   "hold).\n"
   "- The range is -20.0 to 0.0. The default is 0.0.\n"
   "- -1.0 is common for files you'll share or convert, because it leaves room for encoders and players.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("ceiling", "db", "limiter"))

_t("limiter_true_peak", "BS.1770 True Peak",
   "Makes the Limiter also catch the peaks that appear between samples when a file is played back, which "
   "plain limiting misses. Turn it on for files you'll stream or deliver. It takes longer.",
   "A digital file stores the sound as a series of samples. On playback, a player rebuilds the smooth wave "
   "between them, and that wave can rise higher than any stored sample. These hidden peaks are called true "
   "peaks.\n"
   "- Off: the default. The Ceiling is checked against the stored samples only.\n"
   "- On: the Limiter also measures the peaks between the samples, the way the ITU-R BS.1770 standard "
   "describes, and keeps them under the Ceiling too. This takes longer.\n"
   "Note: The measurement can read a very high peak slightly low. That's one reason a Ceiling of -1.0 dB is "
   "the usual choice for delivery.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("true peak", "dbtp", "bs.1770", "inter-sample", "limiter"))

_t("headroom", "Headroom and Clipping",
   "A separated stem can come out louder than a file normally holds. Float WAV and MP3 keep those peaks. PCM "
   "WAV and FLAC cut them off, which can distort, and the console tells you when that happens.",
   "Full scale is the loudest level a normal audio file can hold. A separated stem can come out louder than "
   "that.\n"
   "- Float WAV (32 or 64 bit) and MP3: keep the peaks above full scale as they are.\n"
   "- PCM WAV and FLAC: can't hold them. The peaks are cut off (clipped), which can sound distorted.\n"
   "When a file was clipped, the console names it and says by how much. To avoid clipping, choose a float "
   "WAV type, or turn on the Limiter or Normalize Output.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("headroom", "clip", "full scale", "0 dbfs", "float", "mp3"))

_t("is_preserve_metadata", "Preserve source metadata",
   "Copies the song's tags (title, artist, album, cover art and so on) into every output file, and adds what "
   "each file is to its title. Turn it off if you want outputs without tags.",
   "With Preserve source metadata on, every output carries the tags (the song information your music player "
   "shows) of the file it was made from.\n"
   "- Copied: title, artist, album, album artist, genre, date, track and disc numbers, composer and cover "
   "art.\n"
   "- The title says what the file is. \"Song Name\" becomes \"Song Name (Vocals)\" for a stem. Tool outputs and "
   "exported mixes are marked the same way.\n"
   "- With two input files, the tags come from the file the output was made from. That's Track A or the "
   "target in most cases, and Track B for the aligned track. An ensemble uses the first file.\n"
   "- MP3 and FLAC hold every tag and the cover art. WAV holds only title, artist, album, date, genre and "
   "track.\n"
   "- Not copied: values that describe the original file's own audio, such as loudness and gain values, "
   "encoder details, comments and lyrics.\n"
   "- Some input formats need FFmpeg installed for their tags and cover art to be read.\n"
   "On by default.\n"
   "Note: When a tag can't be written, the file is still complete, and the console tells you.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("metadata", "tags", "id3", "artist", "album", "cover", "art", "title"))

_t("existing_files", "Existing Files",
   "UVR never replaces a file without asking. When an output file already exists, you choose Replace, Keep "
   "Both, Skip or Cancel, and the answer can apply to the rest of the run.",
   "When an output would be saved over a file that already exists, UVR asks what to do.\n"
   "- Replace: the new file takes the old one's place, but only once it's complete. A failed or stopped run "
   "leaves the old file as it was.\n"
   "- Keep Both: the default. The new file gets a number, as in Song_(Vocals)_2.wav.\n"
   "- Skip: that file is not written.\n"
   "- Cancel: the run stops.\n"
   "Please Note:\n"
   "- Tick \"Use this answer for the other existing files in this run\" to give the same answer for the rest of the run.\n"
   "- If one run writes two files with the same name, both are kept, without asking.\n"
   "- The console lists every file that was saved under another name or skipped.\n"
   "- Export Mix in the player asks Replace, Keep Both or Cancel.\n"
   "- If Windows won't let UVR replace a file because it's open in another program, the new file is saved "
   "under its Keep Both name.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("replace", "keep both", "skip", "overwrite", "exists",
                                                        "conflict", "rename", "suffix", "batch"))

_t("is_save_to_input_path", "Save to Input Path",
   "Saves the outputs in the same folder as the input file, instead of in your output folder.",
   "Every output goes into the folder its input file came from.\n"
   "- The check box on the General page is labeled Save to Input Path. In the menu of the Select Output "
   "button it's called Use Input Folder.\n"
   "- If UVR can't write to that folder, it uses your output folder instead, and the console tells you.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("input path", "save", "folder", "next to"))

_t("is_testing_audio", "Settings Test Mode",
   "Adds a unique number to the front of every output file name, so test runs never replace each other. "
   "Useful when you try many settings on one song.",
   "A time stamp (a number taken from the clock) is put in front of every output file name. When you run the "
   "same song again with other settings, each result gets a different number, so every result is kept side "
   "by side for comparison.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("test mode", "unique", "time stamp"))

_t("is_add_model_name", "Model Test Mode",
   "Adds the name of the model to every output file name. Use it to compare several models on the same song.",
   "Each output file name includes the name of the model that made it, so the results of several models on "
   "one song sit side by side and you can tell them apart.\n"
   "Note: It doesn't apply to ensembles (several models combined into one result).",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("test mode", "model name", "compare"))

_t("is_create_model_folder", "Generate Model Folders",
   "Saves the outputs in a folder named after the model, with a folder for each song inside it. Useful when "
   "you try several models on the same songs.",
   "Two folders are made inside the output folder, so the results of different models stay apart:\n"
   "- The first is named after the model.\n"
   "- The second, inside it, is named after the song.\n"
   "The check box is labeled Generate Model Folder.\n"
   "Note: It doesn't apply to ensembles (several models combined into one result).",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("folder", "directory", "model name"))

_t("is_accept_any_input", "Accept Any Input",
   "Lets you add any type of file to the input list, such as a video, and has FFmpeg try to read the audio "
   "from it.",
   "Normally the input list only takes audio files and the formats FFmpeg (a free program that reads many "
   "audio and video formats) is known to read.\n"
   "- On: any file can be added, and FFmpeg is asked to read it. FFmpeg must be installed.\n"
   "- A file that can't be read fails the run. When you process several files at once, it's skipped with a "
   "note in the console and the run goes on.",
   section=SECTION_LEVELS, page=PAGE_GENERAL, keywords=("input", "any", "video", "ffmpeg"))

_t("supported_inputs", "Supported Input Formats",
   "WAV, FLAC, OGG, AIFF and MP3 are read directly. Every other format FFmpeg can read, such as M4A or a "
   "video file, needs FFmpeg installed.",
   "- Read directly: WAV, FLAC, OGG, AIFF (files ending in .aiff or .aif) and MP3.\n"
   "- With FFmpeg (a free program that reads many audio and video formats) installed: every other format it "
   "can decode, such as M4A, AAC, WMA, OPUS, MP4, MKV and WEBM.\n"
   "- More than two channels: UVR works in stereo. A file read directly keeps its first two channels. A file "
   "read through FFmpeg is mixed down to stereo.",
   section=SECTION_LEVELS, keywords=("formats", "ffmpeg", "m4a", "aac", "ogg", "video", "channels"))

# =====================================================================================================
# Download Center
# =====================================================================================================
_t("download_center", "Download Center",
   "Every model published for UVR, in one table you can filter by model family and by what the model is for. "
   "Tick the models you want and press Download, and each one is saved directly into the right folder.",
   "Open the Download Center from the Settings Guide, or with Download More Models at the bottom of a model "
   "list.\n"
   "1. Narrow the table with Model Family, Use Case or Search, the controls above the table.\n"
   "2. Click a row to tick it. You can tick as many models as you like.\n"
   "3. Press Download. Each model goes into the right models folder and is ready to use.\n"
   "The controls:\n"
   "- Model Family: shows All Models, or only one architecture (the type of network a model is built on), "
   "such as VR, MDX-Net, a Roformer or Demucs.\n"
   "- Use Case: shows only models made for one job, such as Vocals, Instrumental, Karaoke, Multi-Stem, "
   "Specialty or Restoration. The filter menu of the model list in the main window calls the same thing Best "
   "For.\n"
   "- Sort By: puts the table in catalog order, or sorts it by name, network, model type, use case, "
   "maintainer, license or status. Clicking a column header sorts by that column instead.\n"
   "- Search: finds text in the model name, the network, the model type, the author, the repository and the "
   "license. With several words, it lists the models that have every word somewhere, such as "
   "\"roformer vocals\".\n"
   "- Show installed models: also lists the models you already have, grayed out, with an Installed tag in "
   "the Status column.\n"
   "- View Details: opens everything the catalog records about the selected row.\n"
   "- Stop: halts a download. You can resume it later.\n"
   "- Right click a row for View Details, View Source, View Model Repository and View License.\n"
   "- When the maintainer of a model is shown as a link, clicking it opens that repository. UVR always asks "
   "before it opens a page outside the app.\n"
   "Keys you can use while the table has focus:\n"
   "- Up and Down: move from row to row.\n"
   "- Space: tick or untick the current row.\n"
   "- Enter: open View Details for the current row.\n"
   "- The Menu key: open the right click menu of the current row.\n"
   "Please Note:\n"
   "- A tick stays when you sort, filter or search, even on a row the filter is hiding. The Download button "
   "counts every ticked model.\n"
   "- The network, the license and the status are shown as small colored tags. Every tag also carries its "
   "text, so you never have to tell them apart by color alone.\n"
   "- Rest the mouse on a model name to read a short description, when the catalog has one.\n"
   "- The models used by the Audio Tools (MedleyVox, UniverSR, AudioSR, Historical Denoiser) have no use "
   "case, so Use Case will not find them. Choose them with Model Family instead.\n"
   "- Downloading needs an internet connection. Offline, you still see the model list that came with UVR.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("download", "models", "online", "vip", "family",
                                                             "all models", "best for", "sort", "table", "tick"))
_t("download_table_headers", "Download Center Columns",
   "The columns of the Download Center's model table. Click any column's header to sort by that column, and "
   "click it again to reverse the order.",
   "The model table has six columns. Click a column's header once to sort from A to Z, and again for Z to A. "
   "Status sorts the models you can download first, then the installed ones, then the ones that can't be "
   "downloaded. An arrow in the header shows which way it is sorted.\n"
   "- Model: the name of the model. Every model you don't have yet has a tick box in front of it.\n"
   "- Network: the architecture the model is built on, such as VR, MDX-Net, BS-Roformer or Demucs v4, shown "
   "as a gray tag.\n"
   "- Model Type: what the model produces, such as Vocals, Instrumental or Multi-Stem. It's empty when the "
   "catalog doesn't record it.\n"
   "- Maintainer / Repository: where the model's files are published. Original UVR means UVR's own model "
   "repository. An outside repository is shown as a link. Click it, answer Open, and the page opens in your "
   "browser. N/A means the catalog doesn't know.\n"
   "- License: the license the publisher declared, as a tag with its own color for each license. A red N/A "
   "means no license is on record. That never means the model is free to use for anything, and it says "
   "nothing about how good the model is. Rest the mouse on it to see whether the publisher declared no "
   "license or nothing is recorded at all.\n"
   "- Status: a green Available, Download for a model you ticked, Installed, a red Not available when the "
   "catalog has no file to download, or a violet Sign in when the model's makers ask you to sign in on "
   "its page before you download it. Click that model to see how to get it.\n"
   "Please Note:\n"
   "- Rows with no value in the sorted column always come last, whichever way you sort.\n"
   "- Choosing an order in Sort By replaces the order you set with a header.\n"
   "- A model marked Not available can't be ticked.\n"
   "- A column that's too narrow cuts off its text. Rest the mouse on the cell to read all of it.\n"
   "- Drag the edge of a column header to make that column wider or narrower. Double click the edge to fit "
   "the column to its text. When the columns no longer fit, the table scrolls sideways.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("columns", "header", "sort", "table", "network", "model type",
                                                             "maintainer", "repository", "license", "status",
                                                             "download center"))
_t("download_view_details", "View Details",
   "Opens a window with everything the catalog records about the selected model: what it's best for, who "
   "made it, its license and its files. Use it to decide whether a model suits your job before you download "
   "it.",
   "View Details opens a window about one model in the Download Center. You can open it three ways:\n"
   "- Click a row, then press the View Details button.\n"
   "- Move to a row with the arrow keys and press Enter.\n"
   "- Right click a row, or press the Menu key, and choose View Details.\n"
   "What the window shows:\n"
   "- The network the model is built on and the model type.\n"
   "- A description, when a community contributor wrote one: what the model is best for, its strengths, its "
   "known limitations and a suggested workflow. These are listening impressions, not a measured ranking.\n"
   "- The author, the repository, the license and the files.\n"
   "- View Source, View Model Repository and View License buttons. Each is grayed out when the catalog has "
   "no link for it, and each asks before it opens the page.\n"
   "Please Note:\n"
   "- A suggested workflow is advice. The model runs fine without it.\n"
   "- Most models don't have a description yet. The window tells you so instead of guessing.\n"
   "- You can select and copy the text. Escape closes the window.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("details", "description", "best for", "strengths",
                                                             "limitations", "workflow", "download center"))
_t("download_view_source", "View Source",
   "Opens the web page a model was published on, in your browser. Right click a row in the Download Center "
   "to find it.",
   "Right click a row in the Download Center, or press the Menu key, and choose View Source. The page the "
   "model was published on opens in your browser.\n"
   "- Use it to read the author's notes, look for newer versions and credit the author.\n"
   "- UVR shows you the address and asks before it opens the page. Cancel is the default answer, so nothing "
   "opens unless you choose Open.\n"
   "- The View Details window has the same button and also names the author.\n"
   "- View Source is grayed out for a model with no known page.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("source", "author", "publisher", "page", "download center"))
_t("download_view_repository", "View Model Repository",
   "Opens the repository where a model's files are stored, in your browser. Right click a row in the "
   "Download Center to find it.",
   "A repository is the online place where a maintainer keeps model files. Right click a row in the Download "
   "Center, or press the Menu key, and choose View Model Repository. The repository opens in your browser.\n"
   "- The Maintainer / Repository column names the repository. For an outside repository, the name is a link "
   "that opens the same page.\n"
   "- UVR shows you the address and asks before it opens the page. Cancel is the default answer, so nothing "
   "opens unless you choose Open.\n"
   "- Use it to see the maintainer's other models and any newer files.\n"
   "- View Model Repository is grayed out when the catalog doesn't know the repository.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("repository", "maintainer", "hugging face", "github",
                                                             "download center"))
_t("download_view_license", "View License",
   "Opens the license the publisher declared for a model, so you know what you may do with it. A red N/A in "
   "the License column means no license is on record.",
   "Models are published under different terms. Some are open source, some forbid commercial use, and many "
   "state no license at all.\n"
   "- The License column of the Download Center shows the declared license as a tag, or a red N/A when none "
   "is on record.\n"
   "- Rest the mouse on a red N/A, or open View Details, to see whether the publisher declared no license or "
   "nothing is on record at all.\n"
   "- View License, in the right click menu of a row, opens the license text in your browser. UVR asks "
   "before it opens the page.\n"
   "Please Note: UVR lists a model whatever its terms. Following those terms is between you and the author. "
   "A model without a declared license is not free of terms.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("license", "licence", "terms", "non commercial",
                                                             "download center"))
_t("download_sign_in", "Sign In First",
   "Some models can only be downloaded after you sign in on their page and accept their makers' terms. UVR "
   "can't do that for you, so it shows you how to get them.",
   "A few models are kept behind a sign-in by their makers, who ask every user to accept their terms first. "
   "The three MuScriptor models of the Audio to MIDI tool are among them. UVR never downloads these models for "
   "you, so until you have one, it's grayed out with a Sign in tag in the Download Center and in the model "
   "list of its tool.\n"
   "Click it in the Download Center, or choose it in the model list, and a window shows the steps:\n"
   "1. Open the model page and sign in to Hugging Face. Make an account if you don't have one.\n"
   "2. Accept the conditions on that page.\n"
   "3. Download the file the window names.\n"
   "4. Back in UVR, choose Install Model, click Manual, press Choose Model File... and pick the file you "
   "downloaded. Then press Install.\n"
   "The buttons of that window:\n"
   "- Open Model Page: opens the page in your browser. UVR asks before it opens it.\n"
   "- Install Model...: opens the Install Model window on its Manual tab.\n"
   "Once it's installed, the model shows in the model list like any other, and the Download Center marks it "
   "Installed.\n"
   "Please Note: Read the model's license and conditions on its page. Following them is between you and its "
   "makers.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("sign in", "sign-in", "login", "log in", "gated", "hugging face",
                                                             "account", "terms", "muscriptor", "midi", "download center"))
_t("download_sort", "Sort By",
   "Sets the order of the Download Center's model table. You can sort by any column, or by use case.",
   "- Recommended: the best and newest models come first, picked from the community's model guide. The older "
   "VR, MDX-Net and Demucs models come last. This is the order UVR starts with.\n"
   "- Catalog order: the order the model list is published in.\n"
   "- Name: the whole list in alphabetical order.\n"
   "- Network: groups the models by architecture (the type of network a model is built on), in the same "
   "order the model lists use. Inside each group the names are alphabetical.\n"
   "- Model Type: groups the models by what they produce, such as Vocals, Instrumental or Multi-Stem, in "
   "alphabetical order.\n"
   "- Use Case: groups the models by the job they were made for, in the same order as the Use Case filter.\n"
   "- Maintainer: groups the models by where their files are published, in alphabetical order.\n"
   "- License: groups the models by their license, in alphabetical order.\n"
   "- Status: puts the models you can download first, then the ones you already have, then the ones that "
   "can't be downloaded.\n"
   "Please Note:\n"
   "- Models with nothing recorded for the chosen order come last.\n"
   "- Models that sort the same keep the order they had.\n"
   "- Clicking a column header also sorts the table, and clicking it again reverses the order. Choosing an "
   "order here replaces the order you set with a header.\n"
   "- The order applies to whatever is left in the table after Model Family, Use Case and Search.",
   section=SECTION_DOWNLOADS, page=PAGE_DOWNLOADS, keywords=("sort", "order", "network", "architecture", "name",
                                                             "download center"))

_t("manual_downloads", "Manual Downloads",
   "Lists the download link of every model, so you can get a model with your web browser and install it by "
   "hand. Use it when the Download Center can't reach the server.",
   "The Manual Downloads button is under the table of the Download Center. It lists every model with its links. "
   "Use it when the Download Center can't reach the server.\n"
   "1. Select a model and press Open Link, or press Copy Link and paste the link into a browser.\n"
   "2. Save the file anywhere you like.\n"
   "3. On the Installed Models page of the Settings Guide, press Install Model... and choose the file. UVR "
   "copies it into the right models folder.\n"
   "If you would rather copy the file yourself, Open Model Folder opens the models folder.",
   section=SECTION_DOWNLOADS, keywords=("manual", "download", "links", "browser"))

# =====================================================================================================
# Performance
# =====================================================================================================
_t("performance_profile", "Performance Profile",
   "Decides how much of the graphics card's memory UVR uses to go faster. Auto picks values for your card "
   "and suits most people. None of the profiles changes the sound.",
   "A performance profile only decides how memory is spent. Mainly it sets the batch size, which is how many "
   "pieces of the song a model works on at the same time. More at once is faster and needs more memory.\n"
   "- Auto (Recommended): the default. On an NVIDIA card every model works on one piece at a time, as UVR5 "
   "did. On Apple Silicon and DirectML it keeps your own values.\n"
   "- Conservative Memory: the smallest batches, a Segment Size of 256 for MDX-Net, Roformer and MDX23C models, "
   "and Split Mode on for Demucs (the Demucs Segment stays as you set it). Choose it "
   "for a card that runs out of memory or is shared with other programs.\n"
   "- Maximum Throughput: the largest batches the card's memory allows. The fastest, and the hardest on the "
   "card.\n"
   "- Custom: your own values everywhere, as in UVR5.\n"
   "Please Note:\n"
   "- No profile changes the sound. More memory buys speed, not quality.\n"
   "- A setting the profile controls is locked, and its Help Hint shows the profile's value. Choose Custom "
   "to set it yourself.\n"
   "- Your own values are not lost. They come back when you choose Custom.\n"
   "- An AMD card is treated like an NVIDIA card only in a ROCm version of UVR.\n"
   "- If the card still runs out of memory, see GPU Out of Memory.\n"
   "- If your screen goes black or freezes during a run, see GPU Safe Mode.",
   section=SECTION_PERFORMANCE, page=PAGE_GENERAL, keywords=("performance", "profile", "batch size", "vram", "memory",
                                                             "out of memory", "throughput", "speed", "apple silicon"))

_t("gpu_safe_mode", "GPU Safe Mode",
   "Goes easy on the graphics card: it works on one piece of the song at a time, never uses more memory than "
   "the card has free, and rests briefly between pieces. It's slower and the sound is the same. On Auto, UVR "
   "turns it on by itself after a run that did not finish.",
   "GPU Safe Mode is for a computer whose screen goes black, freezes or restarts while UVR is working, and for "
   "a graphics card with little memory.\n"
   "What it does when it's on:\n"
   "- One piece at a time. The batch size, which is how many pieces of the song a model works on at once, is "
   "set to one, whatever the performance profile says.\n"
   "- A memory limit. The run uses no more of the card's memory than was free when it began. Without the limit, "
   "Windows lets a full card borrow the computer's own memory, which is very slow and can freeze the screen. "
   "With the limit, UVR knows the card is full and deals with it, as GPU Out of Memory describes.\n"
   "- A rest between pieces. After each piece the card rests for about a quarter of the time the piece took, so "
   "it isn't at full load for minutes on end.\n"
   "The choices:\n"
   "- Auto (Recommended): only the memory limit is on, and only for an NVIDIA card on Windows or an NVIDIA card "
   "with about 4 GB of memory or less. After a run on the graphics card that did not finish (the screen went "
   "black, the computer restarted, or UVR was closed by force), UVR turns all three on for the next runs and "
   "the console tells you.\n"
   "- On: always on.\n"
   "- Off: never on. Choosing Off also makes UVR forget a run that did not finish, so Auto starts fresh "
   "afterwards.\n"
   "Please Note:\n"
   "- It never changes the sound. It only costs time, roughly a quarter more.\n"
   "- It can't repair a failing power supply or a faulty driver. It lowers the load so those problems are less "
   "likely to show.\n"
   "- It covers Separation and Ensemble runs on the graphics card. The Audio Tools are not covered.\n"
   "- The Process Log says for every run whether Safe Mode was on and why.",
   section=SECTION_PERFORMANCE, page=PAGE_GENERAL, keywords=("safe mode", "black screen", "crash", "freeze", "driver",
                                                             "memory", "weak", "slow down", "protect", "gpu"))

_t("device_set", "GPU Device",
   "If your computer has more than one graphics card, choose which one runs the models. If you are unsure, "
   "leave it on Default.",
   "- Default: UVR chooses the card.\n"
   "- A named card: UVR uses that card. This works for NVIDIA (CUDA) cards and DirectML cards.\n"
   "The Detected GPUs line under GPU Safe Mode shows which cards were found. UVR uses the processor (CPU) "
   "instead when GPU Conversion is off or no supported card was found.",
   section=SECTION_PERFORMANCE, page=PAGE_GENERAL, keywords=("gpu", "device", "cuda", "card"))

_t("is_use_directml", "Use DirectML",
   "Lets an AMD or Intel graphics card do the processing on Windows. It's experimental, so turn it off if a "
   "model gives silent or wrong output.",
   "DirectML is a Windows feature that lets the models run on graphics cards that are not NVIDIA.\n"
   "- It can't do every operation the models need, so parts of some models run on the processor (CPU) instead. "
   "SCNet and Bandit models run entirely on the processor.\n"
   "- Inference Mode is always off under DirectML.\n"
   "- Turn it off when a model gives silence or an error.\n"
   "- In a version of UVR where DirectML is the only way to use the graphics card, this switch does nothing. "
   "Turn GPU Conversion off in Run Options instead.\n"
   "The check box only appears in a version of UVR for Windows that includes DirectML.",
   section=SECTION_PERFORMANCE, page=PAGE_GENERAL, keywords=("directml", "amd", "intel", "windows"))

_t("batch_size", "Batch Size (VR)",
   "How many pieces of the song a VR model works on at the same time. A higher number can be a little faster "
   "and uses more memory, and the sound never changes. The performance profile sets it unless you choose "
   "Custom.",
   "A VR model cuts the song into pieces, and the batch size is how many of those pieces go through the "
   "model together.\n"
   "- Larger: can be a little faster on an NVIDIA card, and needs more of the card's memory.\n"
   "- Default: one piece at a time.\n"
   "- You can choose from Default up to 64. The result sounds the same at every value.\n"
   "Please Note: When the performance profile sets this value, the box is locked and its Help Hint shows the "
   "value. Choose the Custom profile to set it yourself. On Apple Silicon and DirectML, the Auto profile "
   "keeps your own value.\n"
   "The box is on the VR Architecture page of the Settings Guide.",
   section=SECTION_PERFORMANCE, page=PAGE_VR, keywords=("batch", "memory", "vram", "speed", "apple silicon"), family="VR")

_t("mdx_batch_size", "Batch Size (MDX23C and Roformer)",
   "How many chunks of the song the model works on at the same time. A higher number can be a little faster "
   "and uses more memory, and the sound never changes. The performance profile sets it unless you choose "
   "Custom.",
   "MDX23C, Roformer, SCNet and Bandit models cut the song into chunks, and the batch size is how many of "
   "those chunks go through the model together.\n"
   "- Larger: can be a little faster on an NVIDIA card, and needs more of the card's memory.\n"
   "- Default: one chunk at a time.\n"
   "- You can choose from Default up to 64. The result sounds the same at every value.\n"
   "Please Note: When the performance profile sets this value, the box is locked and its Help Hint shows the "
   "value. Choose the Custom profile to set it yourself. On Apple Silicon and DirectML, the Auto profile "
   "keeps your own value.\n"
   "The box is on the Roformer & MDX23C page of the Settings Guide.",
   section=SECTION_PERFORMANCE, page=PAGE_ROFORMER, keywords=("batch", "memory", "vram", "speed", "mdx23c", "roformer", "apple silicon"))

_t("is_split_mode", "Split Mode (Demucs)",
   "Lets Demucs work through the song in pieces instead of all at once, which keeps memory use down. Leave "
   "it on unless your machine has plenty of memory.",
   "- On: the default. Demucs cuts the song into segments and works on one at a time. See Segment for how "
   "long each piece is.\n"
   "- Off: Demucs v1, v2 and v3 models take the whole song at once, which needs much more memory.\n"
   "Please Note: Demucs v4 models always work in segments, whatever this switch says. The Conservative "
   "Memory profile turns Split Mode on.",
   section=SECTION_PERFORMANCE, page=PAGE_DEMUCS, keywords=("split", "segments", "memory"))

_t("is_use_torch_inference_mode", "Inference Mode",
   "Can make the newer models run faster on many graphics cards. If your results come out completely silent, "
   "turn it off.",
   "Inference Mode is a PyTorch feature that skips work the models don't need, which can make them faster.\n"
   "- It applies to MDX23C, Roformer, SCNet and Bandit models.\n"
   "- Some graphics cards, mostly older ones, produce silent output with it on. If that happens, turn it "
   "off. Nothing else changes.\n"
   "- It's always off under DirectML.\n"
   "Off by default. The switch is on the Roformer & MDX23C page of the Settings Guide.",
   section=SECTION_PERFORMANCE, page=PAGE_ROFORMER, keywords=("inference mode", "silence", "speed"))

_t("is_use_onnx_runtime", "Run ONNX models with ONNX Runtime",
   "Runs the original MDX-Net models in a different engine, ONNX Runtime, instead of PyTorch. Off is the "
   "default and is how UVR5 ran them. If a model fails to load or sounds wrong with it on, turn it off "
   "again.",
   "The original MDX-Net models come as ONNX files, and UVR can run them in one of two engines.\n"
   "- Off: the default. The model is converted to PyTorch and runs there, as in UVR5.\n"
   "- On: the model runs in ONNX Runtime. Whether that is faster depends on your computer.\n"
   "Please Note: ONNX Runtime is only used when the Segment Size is the model's own, and never on Apple "
   "Silicon or DirectML. In every other case the model runs in PyTorch as usual.",
   section=SECTION_PERFORMANCE, page=PAGE_MDX, keywords=("onnx", "runtime", "engine"))

_t("gpu_out_of_memory", "GPU Out of Memory",
   "If the graphics card runs out of memory during a separation, UVR finishes the job on the processor (CPU) by "
   "itself, which is slower. To stay on the card, close other programs that use it or choose the Conservative "
   "Memory profile.",
   "When the graphics card runs out of memory in the middle of a model, a separation or an ensemble doesn't end "
   "in an error. UVR works through these steps on its own:\n"
   "- It lowers the batch size (how many pieces of the song the model works on at once) and runs the model "
   "again. The result is the same.\n"
   "- If that isn't enough, it asks before it lowers the segment size (the length of each piece) or changes how "
   "Demucs splits the song, because that changes the result a little. Answering No stops the run.\n"
   "- If nothing smaller is left, it runs the model again on the processor (CPU). That's slower, but the run "
   "finishes.\n"
   "- The console reports each step.\n"
   "To keep your runs on the graphics card, where they are faster:\n"
   "1. Close other programs that use the graphics card.\n"
   "2. Choose the Conservative Memory profile on the General page.\n"
   "3. If that isn't enough, choose the Custom profile and lower the Segment Size (MDX-Net, Roformer and "
   "MDX23C), the Segment (Demucs) or the Window Size (VR).\n"
   "Please Note:\n"
   "- If you answered No, the message that follows has a Retry on CPU button.\n"
   "- The Audio Tools don't have all of these steps. If a tool stops because the card is full, follow the steps "
   "above, or turn GPU Conversion off in Run Options. The processor (CPU) is slower, but it doesn't have this "
   "limit.",
   section=SECTION_PERFORMANCE, page=PAGE_GENERAL, keywords=("memory", "vram", "cuda", "out of memory", "segment"))

# =====================================================================================================
# Troubleshooting
# =====================================================================================================
_t("runs_locally", "UVR Runs Entirely on Your Computer",
   "Your audio never leaves this computer. UVR only goes online to fetch models, model information, the "
   "bulletin and updates, and for an anonymous daily count.",
   "Every model runs on this computer's processor or graphics card. Nothing about your files is sent "
   "anywhere.\n"
   "UVR only uses the internet for these:\n"
   "- A short connection check when it starts.\n"
   "- The list of models, and the models you download.\n"
   "- Updates to the model information UVR keeps.\n"
   "- The bulletin on the Additional Information page of the Help Guide.\n"
   "- A check for a new version of UVR, and the update when you ask for it or have automatic updates on.\n"
   "- The anonymous daily count, once a day. Count this copy turns it off.\n"
   "Everything else works offline.",
   section=SECTION_TROUBLESHOOTING, keywords=("privacy", "upload", "cloud", "internet", "offline"))

_t("ffmpeg_missing", "FFmpeg Is Missing",
   "FFmpeg is a free tool UVR uses to open the less common file types and to save MP3s. If a file won't "
   "open, or an MP3 comes out as a WAV, FFmpeg is missing or UVR can't find it on the PATH, the list of "
   "folders your system searches for programs.",
   "- Without FFmpeg: WAV, FLAC, OGG, AIFF and MP3 files still open, and WAV and FLAC files can still be "
   "saved.\n"
   "- With FFmpeg: every other input format opens too, and MP3 output works.\n"
   "- If you choose MP3 and FFmpeg is missing, the file is saved as a WAV instead, and the console tells "
   "you.\n"
   "See FFmpeg under Resources for an installation guide, then restart UVR.",
   section=SECTION_TROUBLESHOOTING, keywords=("ffmpeg", "format", "mp3", "m4a", "path"))

_t("gpu_greyed_out", "GPU Conversion Is Grayed Out",
   "UVR found no graphics card it can use, so it runs on the processor (CPU), which is slower. Each kind of "
   "card needs the version of UVR made for it: NVIDIA, AMD Radeon, or DirectML for older AMD cards and Intel "
   "cards.",
   "GPU Conversion is grayed out when this copy of UVR found no graphics card it can use. UVR still works. It "
   "runs on the processor (CPU), which is slower.\n"
   "Each kind of graphics card needs the version of UVR made for it:\n"
   "- NVIDIA: the regular version of UVR. The RTX 50 series has its own installer. If you have the right "
   "version and it's still grayed out, update the card's driver and restart UVR.\n"
   "- AMD Radeon: the AMD version for the RX 7000 and RX 9000 series, and the DirectML version for older cards. "
   "The AMD version can also use RX 5000 and RX 6000 cards, but that's experimental.\n"
   "- Intel: the DirectML version.\n"
   "The DirectML version needs Windows 10 version 2004 or newer, or Windows 11. On an older Windows, UVR tells "
   "you when it opens and uses the processor.\n"
   "If your version doesn't match your card, get the installer that does from the UVR GitHub page and run it. "
   "The link is on the Resources page of the Help Guide.\n"
   "If you run UVR from its source code, install the PyTorch build for your card from the requirements folder "
   "instead: CUDA for NVIDIA, ROCm for AMD, or DirectML on Windows.\n"
   "The Device and Performance section of the General page shows what was detected.",
   section=SECTION_TROUBLESHOOTING, page=PAGE_GENERAL, keywords=("gpu", "cuda", "rocm", "directml", "torch", "disabled"))

_t("silent_output", "Output Is Silent or Noisy",
   "Silence from a newer model usually means your graphics card doesn't support Inference Mode, so turn it "
   "off. Hiss from an original MDX-Net model can be reduced with Denoise Output.",
   "- Silence from an MDX23C, Roformer, SCNet or Bandit model: turn Inference Mode off on the Roformer & MDX23C page. "
   "Some graphics cards don't support it.\n"
   "- Silence or wrong output with DirectML: turn Use DirectML off, or turn GPU Conversion off in Run "
   "Options.\n"
   "- Hiss from an original MDX-Net model: use Denoise Output on the MDX-Net page.\n"
   "- Silence or noise from a model you installed yourself: the settings you gave UVR for it were probably "
   "wrong. See Unrecognized Models.",
   section=SECTION_TROUBLESHOOTING, page=PAGE_MDX, keywords=("silence", "noise", "inference mode", "denoise"))

_t("process_log", "The Process Log",
   "A detailed record of your recent runs: the model, the device, how long each step took and how the run "
   "ended. Use it to track down a problem or to compare speeds.",
   "The Process Log page of the Settings Guide records your recent runs.\n"
   "- For each run it shows when it started, the input, the model, the device, the values of the performance "
   "profile, how long every step took, anything UVR changed by itself to keep the run going, and how the run "
   "ended.\n"
   "- Copy Log puts the log on the clipboard. Save Log... writes it to a text file. Clear Log empties it.\n"
   "- The log is kept while UVR is open and emptied when UVR closes. Only the most recent runs are kept.\n"
   "- The log is always in English, whatever language UVR shows, so the developer can read it when you send "
   "it. The details Verbose Mode shows in the console are in English too.\n"
   "When a run was slow or failed, attach the Process Log to your bug report together with the Error Log. To "
   "see the same details in the main console during a run, turn on Verbose Mode on the General page.",
   section=SECTION_TROUBLESHOOTING, page=PAGE_PROCESS_LOG, keywords=("process log", "diagnostics", "timing", "device",
                                                                     "fallback", "performance", "slow"))

_t("error_log", "Where the Error Log Is",
   "After an error, the Error Log page of the Settings Guide shows the message, the technical details and "
   "the settings you were using. The same text is saved as last_error.txt in the logs folder.",
   "After an error, the Error Log page of the Settings Guide holds the message, the traceback (the technical "
   "trail that shows where the error happened) and the settings you were using.\n"
   "- Copy Log and Save Log... let you take the text with you.\n"
   "- Open Log Folder opens the logs folder. It holds last_error.txt, which has the most recent error only, "
   "and uvr6.log, the running log of the application.\n"
   "- The Error Log is always in English, whatever language UVR shows, so the developer can read it when you "
   "send it. The error message on your screen is in your language.\n"
   "Attach the error log whenever you report an issue.",
   section=SECTION_TROUBLESHOOTING, page=PAGE_ERROR, keywords=("error", "log", "traceback", "last_error.txt"))

_t("reporting", "Reporting an Issue",
   "Report issues on the UVR GitHub page, which is linked under Resources. Include the error log, the model, "
   "the workflow and your operating system.",
   "Report issues on the UVR GitHub page. The link is under Resources. Please include:\n"
   "- The Error Log, and the Process Log when a run was slow.\n"
   "- The model and the workflow you used.\n"
   "- Your operating system and your graphics card.",
   section=SECTION_TROUBLESHOOTING, keywords=("issue", "github", "bug", "report"))

# =====================================================================================================
# Advanced Model Settings
# =====================================================================================================
# --- VR ---
_t("window_size", "Window Size (VR)",
   "How wide a slice of the song a VR model looks at in each step. 512 is the default and suits most songs. "
   "A smaller value takes longer, and some listeners prefer 320.",
   "A VR model works on a spectrogram, which is a picture of the sound's frequencies over time, one slice at "
   "a time. The window size is the width of that slice, counted in frames (the small time steps of the "
   "picture).\n"
   "- 512: the default, and a good balance of quality and speed.\n"
   "- 320: slower. Some listeners find the result cleaner.\n"
   "- 1024: faster.\n"
   "You can also type any whole number from 32 to 8192. A larger window needs more memory.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("window", "quality", "speed", "vr"), family="VR")

_t("aggression_setting", "Aggression Setting (VR)",
   "How strongly a VR model pulls the vocals out of the song, from -100 to 100. Raise it when bits of vocals "
   "are left in the instrumental, and lower it when the instrumental loses parts of the music. The default "
   "is 5.",
   "Aggression sets how much of the sound a VR model hands to the vocals.\n"
   "- Higher: fewer vocal remains in the instrumental, but the instrumental may lose some of the music.\n"
   "- Lower: more of the music is kept, and more of the vocals may stay in the instrumental.\n"
   "- 0: no aggression is applied.\n"
   "The default is 5. For stubborn vocals, try 10 or more.\n"
   "Note: It has no effect on VR6 models.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("aggression", "intensity", "vr"), family="VR")

_t("is_post_process", "Post-Process (VR)",
   "Cleans up the stretches of a song with no singing. Where a VR model hears almost nothing but music for a "
   "while, it sends that whole stretch to the instrumental. It can also cut quiet vocals, so use it only "
   "when instruments leak into the vocal track.",
   "Post-Process doesn't run another model. It edits the result in long passages that are almost entirely "
   "one stem (one separated part, such as the vocals or the instrumental).\n"
   "- Most VR models make the instrumental first. Where such a model finds no clear vocals for a while, the "
   "whole passage goes to the instrumental, and the vocal track is silent there.\n"
   "- This removes bleed, which is instrument sound leaking into the vocal track, between vocal phrases.\n"
   "Please Note: It can also remove quiet vocals, breaths and reverb tails. Off by default. It has no effect "
   "on VR6 models.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("post process", "artifacts", "bleed", "vr"), family="VR")

_t("post_process_threshold", "Post-Process Threshold (VR)",
   "How easily Post-Process decides a passage has no vocals. A lower value cleans more passages but risks "
   "cutting quiet vocals. A higher value is gentler. The default is 0.2.",
   "This is the threshold Post-Process uses, from 0.0 to 0.99. The default is 0.2.\n"
   "- Lower, such as 0.1: more passages count as free of vocals, so more is cleaned.\n"
   "- Higher, such as 0.3: fewer passages count, so the result stays closer to what the model made.\n"
   "It only matters when Post-Process is on.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("threshold", "post process", "vr"), family="VR")

_t("is_high_end_process", "High-End Process (VR)",
   "Fills in the highest frequencies that some VR models leave out, using a copy of the band just below "
   "them. Try it when a result sounds dull or muffled.",
   "Many VR models stop short of the top of the hearing range, so their output has no highest frequencies "
   "and can sound dull.\n"
   "- High-End Process copies the band just under the point where the model stops, and mirrors it into the "
   "missing range.\n"
   "- The copy is never louder than the real highs of the song.\n"
   "- The added highs are a copy, not something the model separated.\n"
   "Off by default. It has no effect on VR6 models.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("high end", "frequency", "mirror", "dull", "vr"), family="VR")

_t("vr_model_param", "Model Parameters (VR)",
   "The settings file a VR model needs in order to run. It describes the frequency bands the model was "
   "trained on. Pick the one the model's download page names, because a wrong one gives noise, silence or an "
   "error.",
   "Every VR model was trained with a parameter file, which describes how the sound is split into frequency "
   "bands.\n"
   "- UVR picks the file by itself for the models it recognizes, and asks you for the others.\n"
   "- To change it later, select the model on the Installed Models page of the Settings Guide and press Edit "
   "Model Config...\n"
   "Note: VR6 models don't use a parameter file.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("parameters", "model param", "vr"), family="VR")

_t("vr6_hop_length", "Hop Length (VR6)",
   "The step between the frames a vocal-remover v6 model looks at, a value the model file does not store. "
   "Half the window is the default and is right for most models. Only change it if the model's download page "
   "tells you to.",
   "A vocal-remover v6 model, VR6 for short, keeps most of its settings inside the model file. The hop "
   "length, the step between the frames the model looks at, is not stored there, so you set it here.\n"
   "- Default: half the window. That's 1024 for a model with a 2048 window.\n"
   "- The other choices are a quarter and an eighth of the window.\n"
   "Note: A wrong value changes the result.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("hop", "vr6", "vocal-remover", "v6", "window"), family="VR")

_t("vr6_sample_rate", "Sample Rate (VR6)",
   "The sample rate a vocal-remover v6 model was trained at, which is how many times per second the audio is "
   "measured. 44100 is the default. Only change it if the model's download page names another rate.",
   "A VR6 model expects the song at the sample rate it was trained at. UVR converts the song to this rate "
   "for the model, and converts the result back.\n"
   "- 44100: the default.\n"
   "- 48000: only for a model whose download page names it.\n"
   "- 32000: only for a model whose download page names it.\n"
   "Note: A wrong rate gives a worse result.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("sample rate", "vr6", "vocal-remover", "v6", "44100"), family="VR")

_t("clear_autoset_cache", "Clear Auto-Set Cache",
   "Forgets the settings you gave for models UVR did not recognize, so UVR asks you again. Use it when a "
   "wrong answer left a model giving silence, noise or an error.",
   "When UVR doesn't recognize a model, it asks you once for the model's settings and remembers your answer.\n"
   "- Clear Auto-Set Cache forgets those answers. Each of those models asks again the next time you use it.\n"
   "- The button is on the VR Architecture, MDX-Net and Roformer & MDX23C pages. The VR Architecture button "
   "clears the VR answers. The buttons on the MDX-Net and Roformer & MDX23C pages do the same thing and clear "
   "the answers for both of those model families.",
   section=SECTION_ADVANCED, page=PAGE_VR, keywords=("cache", "unrecognized", "parameters"))

# --- MDX-Net ---
_t("mdx_segment_size", "Segment Size (MDX-Net, MDX23C and Roformer)",
   "How big a piece of the song the model works on at a time, also known as the chunk size. Bigger can sound "
   "slightly better and needs more memory. Leave it on Default unless the graphics card runs out of memory.",
   "A model cuts the song into segments and works on one at a time. The size is counted in frames (the small "
   "time steps the model works in), in steps of 32.\n"
   "- Default: the model's own size. For most original MDX-Net models that's 256.\n"
   "- Larger, such as 512: can sound slightly better, and needs more memory.\n"
   "- Smaller: needs less memory.\n"
   "For MDX23C and Roformer models, this is the model's chunk size, the value its config file calls "
   "chunk_size.\n"
   "- Default uses the chunk size written in the model's config.\n"
   "- A number sets the chunk to that many frames, so a larger number is a longer chunk.\n"
   "- With Segment Default on (on the Roformer & MDX23C page), the config's chunk size is always used and this box is "
   "ignored.\n"
   "The Conservative Memory profile sets 256.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("segment", "memory", "vram", "mdx"), family="MDX-Net")

_t("overlap_mdx", "Overlap (MDX-Net)",
   "How much the pieces of the song overlap when an original MDX-Net model joins them back together. A "
   "higher value hides the joins better and takes longer. Default suits most songs.",
   "The model works on the song in segments, and the segments overlap so you can't hear where one ends and the "
   "next begins. The value is the share of a segment that overlaps the next one.\n"
   "- Default: a small fixed overlap, and the fastest.\n"
   "- 0.25 to 0.75: smoother joins. Each step up takes longer.\n"
   "- 0.99: very slow, with little to gain.\n"
   "You can also type any value from 0.001 to 0.999.\n"
   "Note: The newer models (MDX23C, Roformer, SCNet and Bandit) have an Overlap setting of their own.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("overlap", "seams", "mdx"), family="MDX-Net")

_t("overlap_mdx23", "Overlap (MDX23C, Roformer, SCNet, Bandit)",
   "How many overlapping chunks cover each part of the song. A higher number hides the joins between chunks "
   "better and takes longer. The default is 2.",
   "MDX23C, Roformer, SCNet and Bandit models work on the song in chunks that overlap, so you can't hear "
   "where one ends and the next begins. Here the overlap is a count: how many chunks cover each part of the "
   "song.\n"
   "- 2: the default, and the fastest.\n"
   "- 4: a common balance of quality and time.\n"
   "- 8: slower. Each step up gains less than the one before.\n"
   "You can choose from 2 to 100. The time grows with the number.",
   section=SECTION_ADVANCED, page=PAGE_ROFORMER, keywords=("overlap", "mdx23c", "roformer", "scnet", "bandit"))

_t("compensate", "Volume Compensation (MDX-Net)",
   "A small volume correction for original MDX-Net models that makes the second stem come out cleaner. Leave "
   "it on Auto unless the model's download page names a value.",
   "A stem is one separated part of the song, such as the vocals or the instrumental. An original MDX-Net "
   "model makes one stem, and UVR makes the other by subtracting that stem from the song. Before the "
   "subtraction, the model's stem is turned up by a tiny amount, a number just above 1 such as 1.035, so the "
   "subtraction comes out clean.\n"
   "- Auto: the default. Uses the value stored for the model.\n"
   "- Calculate: UVR measures the value from the song. This works for a model whose own stem is the "
   "instrumental. For any other model it does the same as Auto.\n"
   "- A typed number: used exactly as you type it.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("compensation", "volume", "mdx"), family="MDX-Net")

_t("semitone_shift", "Shift Conversion Pitch",
   "Shifts the pitch of the song the model hears by this many semitones, then shifts the results back to the "
   "original pitch. A few semitones up can help very deep vocals, and a few down can help very high ones.",
   "A semitone is one step on a piano keyboard. The song is shifted in pitch before the model runs, and the "
   "stems (the separated parts) are shifted back afterwards, so your results keep the original pitch.\n"
   "- A model handles a voice best near the usual singing range. Raising a very deep voice, or lowering a "
   "very high one, can help it.\n"
   "- A positive number raises the pitch the model hears. A negative number lowers it.\n"
   "- You can choose from -20 to 20. The default is 0, which is off.\n"
   "- Larger shifts take longer and can lose some of the highest frequencies.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("pitch", "semitones", "deep vocals", "shift"))

_t("denoise_option", "Denoise Output (MDX-Net)",
   "Reduces the faint noise some MDX-Net models leave in their output. Standard is the usual choice. Denoise "
   "Model adds a cleanup model and needs UVR-DeNoise-Lite installed. Both take longer.",
   "- None: the default. The output is left as the model made it.\n"
   "- Standard: the model runs a second time on a copy of the song with its polarity flipped (the waveform "
   "turned upside down), and the two results are averaged. This cancels the model's own noise and takes "
   "twice as long.\n"
   "- Denoise Model: Standard, followed by the UVR-DeNoise-Lite cleanup model. If that model isn't "
   "installed, it works like Standard.\n"
   "Please Note: These choices are for the original MDX-Net models. For an MDX23C or Roformer model that "
   "makes Vocals and Instrumental, only Denoise Model has an effect.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("denoise", "noise", "hiss", "mdx"), family="MDX-Net")

_t("is_match_frequency_pitch", "Match Frequency Cut-off (MDX-Net)",
   "Trims the very top frequencies of the song to the model's range before the second stem is made, so both "
   "stems end at the same frequency. On by default. Turn it off only if you want the second stem to keep the "
   "song's full top end.",
   "A stem is one separated part of the song, such as the vocals or the instrumental. An original MDX-Net "
   "model makes one stem itself, and the second stem is the song with that stem taken out. Many of these "
   "models stop short of the highest frequencies, so everything above the model's range would end up in the "
   "second stem.\n"
   "- On: the default. The song is trimmed to the model's range first, so both stems end at the same "
   "frequency.\n"
   "- Off: the second stem keeps the song's full top end, including everything above the model's range.\n"
   "It applies when the model's main stem is Vocals or Instrumental. On the MDX-Net page of the Settings "
   "Guide, the check box is labeled Match Freq Cut-off.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("frequency", "cutoff", "mdx"), family="MDX-Net")

_t("is_invert_spec", "Spectral Inversion",
   "Changes the way the second stem, usually the instrumental, is worked out. Try it when that stem has "
   "artifacts, the faint watery or ghostly sounds left where the vocals were. Off by default.",
   "A stem is one separated part of the song, such as the vocals. Most models make one stem, and the second "
   "stem is the song with that stem taken out. This option changes how that subtraction is done.\n"
   "- Off: the default. The subtraction is done on the waveform, the sound wave itself.\n"
   "- On: the subtraction is done on the spectrogram, a picture of the sound's frequencies over time. It is "
   "a little slower and can leave fewer traces of the first stem in the second.\n"
   "It works with MDX-Net, MDX23C, Roformer and Demucs models. The check box is on the MDX-Net, Roformer & "
   "MDX23C and Demucs pages of the Settings Guide.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("inversion", "spectrogram", "secondary stem"))

_t("is_demud", "De-mudder",
   "Runs the model a second time to win back parts of the music it mistakenly placed in the vocals. Try it "
   "when an instrumental sounds muddy or hollow. It takes two to three times as long.",
   "Sometimes a model puts parts of the music into the vocals, and the instrumental comes out muddy or hollow. "
   "The De-mudder runs the model again on an altered copy of the song (the De-mudder Method decides how that "
   "copy is made), then takes the vocals of that second run out of the song to make a new instrumental. The "
   "Vocals file stays the one from the first run.\n"
   "- It works with original MDX-Net models, and with MDX23C and Roformer models that make both Vocals and "
   "Instrumental.\n"
   "- It does nothing for VR Architecture and Demucs models, for vocal splitter models (the models that split "
   "vocals into lead and backing), or for MDX23C and Roformer models that make other stems.\n"
   "- It adds one model run, or two with the Combine Methods method, so the separation takes two to three times "
   "as long.\n"
   "- After a run in Separation, the Instrumental in the Finished Results player gets a De-mudder slider, so "
   "you can choose how much of the De-mudder you hear. See De-mudder Amount.\n"
   "Please Note: The De-mudder can also let a little of the vocal back into the instrumental. Listen for it, "
   "especially in quiet parts.\n"
   "Off by default. On the MDX-Net and Roformer & MDX23C pages of the Settings Guide, the check box is labeled "
   "Enable De-mudder.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("demudder", "mud", "instrumental"))

_t("demudder_method", "De-mudder Method",
   "Chooses how the De-mudder makes the altered copy of the song that it runs the model on a second time. If "
   "you are unsure, keep the default, Combine Methods.",
   "The De-mudder runs the model a second time on an altered copy of the song. This setting decides how that "
   "copy is made.\n"
   "- Phase Rotate: the instrumental from the first run is added back to the song with its left and right "
   "channels swapped and its phase turned, meaning its sound wave is shifted.\n"
   "- Phase Remix: the copy is the first run's vocals minus the first run's instrumental.\n"
   "- Combine Methods: the default. It runs both methods and averages their vocals with the vocals of the "
   "first run. This takes one more model run than either method alone.\n"
   "No method is best for every song, so try them and listen.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("demudder", "method", "phase"))

_t("is_mdx_c_seg_def", "Segment Default (MDX23C and Roformer)",
   "Makes MDX23C and Roformer models work on the song in pieces of the size they were built for, instead of "
   "the size in the Segment Size box. Keep it on unless you are lowering memory use by hand.",
   "A model works through a song in pieces, called segments, rather than all at once. MDX23C and Roformer "
   "models come with a settings file that names the segment size they were trained with.\n"
   "- On: the default. The model uses the size from its settings file.\n"
   "- Off: the Segment Size box, just below this check box, decides the size. When that box "
   "says Default, the model's own size is still used.\n"
   "Smaller segments use less graphics card memory.\n"
   "Note: The Conservative Memory performance profile, on the General page, turns this off and sets a "
   "Segment Size of 256.",
   section=SECTION_ADVANCED, page=PAGE_ROFORMER, keywords=("segment", "yaml", "config", "default"))

_t("is_mdx23_combine_stems", "Combine Stems (MDX23C and Roformer)",
   "For MDX23C and Roformer models that make several stems. When you pick one stem, this makes the second "
   "file by adding the model's other stems together, instead of taking the chosen stem out of the song. On "
   "by default.",
   "Some models split a song into several stems, the separate parts such as vocals, drums, bass and other. "
   "When you pick just one of them, UVR also writes a second file with everything except that stem. There "
   "are two ways to make it:\n"
   "- On: the default. The model's other stems are added together. Anything the model did not place in any "
   "stem is left out.\n"
   "- Off: the chosen stem is taken out of the song. Any mistake in the chosen stem shows up in the second "
   "file as well.",
   section=SECTION_ADVANCED, page=PAGE_ROFORMER, keywords=("combine", "stems", "secondary stem"))

# --- Demucs ---
_t("segment", "Segment (Demucs)",
   "How many seconds of the song Demucs works on at a time. Smaller pieces use less graphics card memory. "
   "Leave it on Default unless the graphics card runs out of memory.",
   "Demucs works through a song in pieces, called segments, rather than all at once.\n"
   "- Default: the length the model was made for.\n"
   "- A number: the length in seconds, from 1 to 200. A smaller number needs less memory.\n"
   "- Demucs v4 models always work in segments of this length. Demucs v3 models use it only when Split "
   "Mode, on the same page, is on. Demucs v1 and v2 models ignore it and use pieces of a fixed length when "
   "Split Mode is on.\n"
   "If the graphics card runs out of memory, UVR offers to continue with a smaller segment.",
   section=SECTION_ADVANCED, page=PAGE_DEMUCS, keywords=("segment", "memory", "vram", "demucs"), family="Demucs")

_t("shifts", "Shifts (Demucs)",
   "Runs Demucs several times, each time with the song moved slightly in time, and averages the results to "
   "even out small mistakes. Each shift is another full run, so keep the number low if you do not have a "
   "graphics card. The default is 2.",
   "Shifts is the averaging built into Demucs.\n"
   "- For each shift, the song is moved by a random amount of up to half a second, separated, and moved "
   "back. The results are averaged, which evens out small mistakes.\n"
   "- Each shift costs one full run of the model.\n"
   "- From 0 to 20. The default is 2.\n"
   "- It applies only when Shift Averaging, under Inference Enhancements, is set to Standard. BigShifts "
   "replaces it, and Off turns it off.",
   section=SECTION_ADVANCED, page=PAGE_DEMUCS, keywords=("shifts", "predictions", "average", "demucs"), family="Demucs")

_t("overlap", "Overlap (Demucs)",
   "Demucs works on the song in pieces, and this sets how much each piece overlaps the next. More overlap "
   "hides the joins better but takes longer. The default of 0.25 suits most music.",
   "Demucs works through a song in pieces, called segments. The pieces overlap so the joins between them "
   "cannot be heard. The value is the share of each segment that overlaps the next one, so 0.25 means a "
   "quarter.\n"
   "- 0.25: the default, and right for most music.\n"
   "- 0.5 to 0.99: smoother joins, but slower, and the improvement is small.\n"
   "You can type any value from 0.001 to 0.999.",
   section=SECTION_ADVANCED, page=PAGE_DEMUCS, keywords=("overlap", "seams", "demucs"), family="Demucs")

_t("is_demucs_combine_stems", "Combine Stems (Demucs)",
   "When you pick one Demucs stem, this makes the second file by adding the other stems together, instead of "
   "taking the chosen stem out of the song. On by default.",
   "Demucs splits a song into several stems, the separate parts such as vocals, drums, bass and other. When "
   "you pick just one of them, UVR also writes a second file with everything except that stem. There are two "
   "ways to make it:\n"
   "- On: the default. The other stems Demucs made are added together.\n"
   "- Off: the chosen stem is taken out of the song.",
   section=SECTION_ADVANCED, page=PAGE_DEMUCS, keywords=("combine", "stems", "demucs"), family="Demucs")

# --- Inference Enhancements (every architecture, as its capability allows) ---
_t("inference_enhancements", "Inference Enhancements",
   "Opens a small panel of options that run the model more than once: TTA, Shift Averaging, BigShifts and Left "
   "and Right Separately. The result is often a little cleaner, but every extra run adds time. The button "
   "shows which options are on.",
   "Inference Enhancements is the third control in a model's Advanced Controls on the main window. Clicking "
   "it opens a small panel with the options the chosen model supports. Each one runs the model more than "
   "once and averages the results, which evens out small mistakes.\n"
   "- TTA: runs the model on slightly altered copies of the song.\n"
   "- Shift Averaging, with BigShifts Passes or Shifts: runs the model on copies of the song moved in time.\n"
   "- Left and Right Separately: runs the model on the left and the right channel one at a time, each as a "
   "mono song, and puts the two back together instead of averaging. See Process Left and Right Separately.\n"
   "- Passes per file, at the top right of the panel: how many times the model will run on each file with "
   "what you have set.\n"
   "Please Note:\n"
   "- Every extra run adds to the time, so 3 passes per file take roughly three times as long as 1.\n"
   "- The button names what is on, such as TTA, BigShifts x4. It reads None when everything is off.\n"
   "- Press Esc or click outside the panel to close it.\n"
   "- The same settings are on the model family's page of the Settings Guide.",
   section=SECTION_ADVANCED, keywords=("enhancements", "tta", "bigshifts", "shift averaging", "passes", "popup",
                                       "left and right"))

_t("is_tta", "TTA",
   "Runs the model on slightly altered copies of the song and averages the results, which often sounds a "
   "little cleaner. It takes two to three times as long, so it is best saved for a final pass.",
   "TTA stands for test time augmentation. The model separates the song more than once, each time from a "
   "slightly different copy, and the results are averaged so that small mistakes even out.\n"
   "- The model runs on the song itself, on a copy with the left and right channels swapped, and on a copy "
   "with the polarity flipped, meaning the sound wave is turned upside down. Each result is turned back "
   "before the averaging.\n"
   "- VR models do this their own way, with one extra run offset by half a window. Apollo models use the "
   "channel swap only.\n"
   "- When Denoise Output is set to Standard, an original MDX-Net model already runs on the flipped copy, so "
   "that run is not repeated.\n"
   "Off by default. Passes per file, in the Inference Enhancements panel, shows how many runs this adds up "
   "to.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("tta", "test time augmentation", "passes", "cleaner"))

_t("is_split_channels", "Process Left and Right Separately",
   "Runs the model on the left channel and then on the right channel, each as its own mono song, and puts the "
   "two results back together into a stereo file. Try it when a model has trouble with a song's stereo mix, "
   "such as a lead vocal panned to one side. It takes about twice as long.",
   "Most models are trained on stereo songs where the lead vocal sits in the middle. When a song is mixed "
   "differently, such as an older recording with the vocal on one side, the model can miss parts of it or "
   "take the wrong sound for the lead. This option does what you would otherwise do by hand: it splits the "
   "song into its left and right channels, separates each one on its own as a mono song, and puts the "
   "results back together into one stereo file.\n"
   "- The model hears each channel with nothing beside it, so it judges every sound by how it sounds and not "
   "by where it sits in the stereo mix. Some models, such as de-effect models, can do a noticeably better job "
   "this way.\n"
   "- It takes about twice as long, because the model runs once for each channel. Passes per file, in the "
   "Inference Enhancements panel, counts it.\n"
   "- It works with MDX-Net, MDX23C, Roformer, SCNet, Bandit, Demucs and VR Architecture models, and in an "
   "Ensemble with each of those models. The Pre-process Model, secondary models, the vocal splitter and the "
   "De-mudder's extra runs are done the same way.\n"
   "- A mono song runs once, as usual, since its two channels are the same. Mono models and models that turn "
   "mono into stereo also run as usual. A channel with no sound at all is not run and stays silent.\n"
   "- With TTA on, the copy with the left and right channels swapped is skipped, since it would be the same "
   "as the song itself here.\n"
   "Please Note: Each channel is separated without the model knowing about the other one, so a sound in the "
   "middle of the mix can come out slightly differently on each side. Listen to both ways on your song before "
   "choosing.\n"
   "Off by default. In the Inference Enhancements panel it is called Left and Right Separately.",
   section=SECTION_ADVANCED, page=PAGE_ROFORMER,
   keywords=("left", "right", "channels", "mono", "dual mono", "stereo", "panned", "separately", "de-effect"))

_t("shift_averaging", "Shift Averaging",
   "Runs the model several times with the song moved in time and averages the results, which evens out small "
   "mistakes. Standard does this for Demucs models only, with their Shifts setting, and BigShifts works with "
   "most model types. If you are unsure, keep Standard.",
   "Separating the song again from a slightly later starting point gives the model another look at the "
   "music, and averaging those runs evens out small mistakes.\n"
   "- Off: no shift averaging. The Demucs Shifts setting is ignored as well.\n"
   "- Standard: the default. Demucs models use their own Shifts setting. All other models run once.\n"
   "- BigShifts: jarredou's method. The whole song is moved one step further for each pass, and the part that runs "
   "past the end wraps around to the start. Every result is moved back into place, and the passes are averaged. With "
   "Demucs, it replaces the Shifts setting.\n"
   "Note: BigShifts is available for MDX-Net, MDX23C, Roformer, SCNet, Bandit and Demucs models, not for VR "
   "or Apollo models.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("shift", "bigshifts", "averaging", "demucs"))

_t("bigshifts_passes", "BigShifts Passes",
   "How many shifted runs BigShifts averages. Each pass is a full run of the model, so 3 passes take about "
   "three times as long as 1. The default is 3, and 1 is a plain run with no shift.",
   "Sets how many passes BigShifts, jarredou's method, makes and averages, from 1 to 20. The default is 3.\n"
   "- 1: a plain run, with no shift.\n"
   "- Each pass takes as long as a full run. With TTA also on, each pass runs once for every TTA copy.\n"
   "- Each added pass improves the result less than the one before, so a high number costs a lot of time for "
   "a small gain.\n"
   "- On a very short file, a pass that would repeat an earlier one is skipped.\n"
   "This applies only when Shift Averaging is set to BigShifts.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("bigshifts", "passes", "inference"))

_t("inference_passes", "Passes per file",
   "How many times the model will run on each file with your current TTA, Shift Averaging, BigShifts and Left "
   "and Right Separately settings. A plain run is 1, so this is roughly how many times longer the separation "
   "will take.",
   "The number comes from multiplying four things:\n"
   "- The TTA copies: 1 with TTA off, up to 3 with it on.\n"
   "- The BigShifts passes.\n"
   "- Left and Right Separately: 2 when it is on, one run for each channel. TTA then skips its copy with the "
   "channels swapped.\n"
   "- What the model type adds on top: the extra TTA run of a VR model, the Demucs Shifts when Shift "
   "Averaging is on Standard, and the second run that Denoise Output makes when set to Standard.\n"
   "For example, TTA with 3 copies and 7 BigShifts passes comes to 21 runs.\n"
   "Note: The number is an estimate. The console reports how many runs each file actually took.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("passes", "runs", "multiplier", "tta", "bigshifts", "time"))

_t("bigshifts_step", "Shift Step",
   "How many seconds the song is moved for each BigShifts pass. The default of one second works well, and "
   "there is rarely a reason to change it.",
   "Sets how far BigShifts moves the song for each pass, from 0.05 to 30 seconds. The default is 1.0.\n"
   "- The second pass moves the song by one step, the third by two steps, and so on.\n"
   "- A pass that would land on the same position as an earlier one is skipped.\n"
   "This matters only when Shift Averaging is set to BigShifts and BigShifts Passes is 2 or more.",
   section=SECTION_ADVANCED, page=PAGE_MDX, keywords=("bigshifts", "step", "seconds"))

# --- Secondary models and chains ---
_t("secondary_model", "Secondary Model",
   "A second model that runs on the same song, with its result blended into the main model's. Use it when "
   "two models each get part of a song right and you want the strengths of both.",
   "A secondary model runs on the same song as your main model, and the stems the two make are blended "
   "together. A stem is one separated part of the song, such as the vocals or the drums.\n"
   "- The Secondary Models page of the Settings Guide has a group for each model type: VR Architecture, MDX-Net "
   "and Demucs. The group that matches your main model's type is the one used. MDX23C, Roformer, SCNet and "
   "Bandit models use the MDX-Net group.\n"
   "- Each group has a model and a Scale for each stem pair: Vocals/Instrumental, Other/No Other, Bass/No Bass "
   "and Drums/No Drums.\n"
   "- Activate Secondary Model, at the bottom of each group, turns the group on.\n"
   "Note: Each secondary model adds its own run, so the separation takes longer.",
   section=SECTION_ADVANCED, page=PAGE_SECONDARY, keywords=("secondary", "model", "blend"),
   keys=("vr_voc_inst_secondary_model", "vr_other_secondary_model", "vr_bass_secondary_model", "vr_drums_secondary_model",
         "mdx_voc_inst_secondary_model", "mdx_other_secondary_model", "mdx_bass_secondary_model", "mdx_drums_secondary_model",
         "demucs_voc_inst_secondary_model", "demucs_other_secondary_model", "demucs_bass_secondary_model",
         "demucs_drums_secondary_model"))

_t("secondary_model_scale", "Secondary Model Scale",
   "Sets how much of the main model stays in the blend. At 0.9 the result is 90 percent main model and 10 "
   "percent secondary model, and at 0.5 the two are mixed evenly. Lower it the more you trust the secondary "
   "model.",
   "The Scale, beside each secondary model, is the main model's share of the blend, from 0 to 1. The "
   "secondary model makes up the rest.\n"
   "- 0.9: mostly the main model, with a tenth of the secondary.\n"
   "- 0.5: an even mix of the two.\n"
   "- 0.1: mostly the secondary model.\n"
   "The defaults are 0.9 for Vocals/Instrumental, 0.7 for Other, and 0.5 for Bass and for Drums.",
   section=SECTION_ADVANCED, page=PAGE_SECONDARY, keywords=("scale", "blend", "average", "percent"),
   keys=("vr_voc_inst_secondary_model_scale", "vr_other_secondary_model_scale", "vr_bass_secondary_model_scale",
         "vr_drums_secondary_model_scale", "mdx_voc_inst_secondary_model_scale", "mdx_other_secondary_model_scale",
         "mdx_bass_secondary_model_scale", "mdx_drums_secondary_model_scale", "demucs_voc_inst_secondary_model_scale",
         "demucs_other_secondary_model_scale", "demucs_bass_secondary_model_scale", "demucs_drums_secondary_model_scale"))

_t("activate_secondary_model", "Activate Secondary Model",
   "Turns on the secondary models chosen in this group, so they run along with the main model and are "
   "blended into its result. Off by default.",
   "- On: every secondary model chosen in this group runs along with the main model, and its result is "
   "blended in according to its Scale.\n"
   "- Off: the default. Your choices are kept, but nothing extra runs.\n"
   "Only the group that matches the main model's type is used: VR Architecture, MDX-Net or Demucs.",
   section=SECTION_ADVANCED, page=PAGE_SECONDARY, keywords=("activate", "secondary"),
   keys=("vr_is_secondary_model_activate", "mdx_is_secondary_model_activate", "demucs_is_secondary_model_activate"))

_t("demucs_pre_proc_model", "Pre-process Model",
   "A vocal model that removes the vocals first, so the main model can pull the drums, guitar, bass or "
   "other instruments out of a cleaner instrumental. Choose one when those stems have vocal bleed, meaning "
   "traces of the vocals leaking into them. It makes the separation take longer.",
   "The Pre-process Model is a VR or MDX-Net vocal model that runs before the main model. It helps when "
   "traces of the vocals leak into the instrument stems, which is called vocal bleed.\n"
   "1. The Pre-process Model separates the song into vocals and instrumental.\n"
   "2. The main model runs on that instrumental, so less of the vocals gets into its instrument stems.\n"
   "It works with these models:\n"
   "- Multi-stem models with a Vocals stem, meaning models that make three or more stems, one of them "
   "Vocals: Demucs, MDX23C, BS-Roformer, Mel-Band Roformer, SCNet and Bandit. The Vocals stem still comes "
   "from the original song.\n"
   "- Multi-stem models without a Vocals stem, such as a drum splitter. Every stem comes from the "
   "instrumental.\n"
   "- Instrument models, meaning models made for one instrument, such as a guitar, bass, drums or piano "
   "model, in MDX-Net, Roformer, MDX23C or VR Architecture. The instrument comes from the instrumental. The "
   "other file, for example No Guitar, is the original song with the instrument taken out, so it still has "
   "the vocals.\n"
   "It is skipped for vocal models, karaoke and backing vocal models, and models that remove reverb, echo, "
   "noise or crowd. For a multi-stem model it is also skipped when the stem you chose is Vocals or "
   "Instrumental. Activate Pre-process Model, on the same page, turns it on.\n"
   "Each VR and MDX-Net model also has its own choice, Automatic, Always or Never, on the Installed Models "
   "page. Automatic follows the rules above. Always and Never change them for that one model.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC,
   keywords=("pre-process", "preprocess", "demucs", "roformer", "mdx23c", "scnet", "multi-stem", "vocal bleed",
             "instrumental", "guitar", "instrument", "drums", "bass"))

_t("is_demucs_pre_proc_model_activate", "Activate Pre-process Model",
   "Runs the chosen Pre-process Model before the main model, so the main model works on an instrumental "
   "with the vocals already removed. Off by default.",
   "- On: the Pre-process Model runs first, and the main model takes its instrument stems from that "
   "instrumental, with less vocal bleed, meaning fewer traces of the vocals in those stems.\n"
   "- Off: the default. The main model runs on the song itself.\n"
   "A model must be chosen in Pre-process Model, on the same page, for this to have an effect. The guide of "
   "Pre-process Model lists the models it works with.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC, keywords=("activate", "pre-process", "multi-stem", "instrument"))

_t("is_demucs_pre_proc_model_inst_mix", "Save Instrumental Mixture",
   "Also saves a third file: the music with both the vocals and one instrument taken out. For example, "
   "choosing Drums, or using a drums model, gives you a drumless instrumental in the same run.",
   "This works when the Pre-process Model is on and you chose a single stem of a multi-stem model, or the "
   "main model is an instrument model. Besides the usual files, UVR writes the instrumental mixture: the "
   "music without the vocals and without that stem.\n"
   "- For a multi-stem model with Combine Stems on, it is the model's other stems added together, leaving "
   "out Vocals.\n"
   "- For a multi-stem model with Combine Stems off, and for every instrument model, it is the Pre-process "
   "Model's instrumental with the stem taken out.\n"
   "For a Demucs model, Combine Stems is on the Demucs page of the Settings Guide, where it is on by default. "
   "For the other multi-stem models, it is on the Roformer & MDX23C page.\n"
   "It is not saved in a 4 Stem Ensemble or when you chose All Stems.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC, keywords=("instrumental", "mixture", "third output"))

_t("set_vocal_splitter", "Vocal Splitter Model",
   "Choose a karaoke or backing vocal model here to split the separated vocals into lead vocals and backing "
   "vocals. Use it when you need the lead singer and the harmonies as separate files.",
   "After the main model makes the vocal stem, the Vocal Splitter Model runs on it and writes two more "
   "files: the lead vocals and the backing vocals.\n"
   "- The list holds the VR and MDX-Net karaoke and backing vocal models you have installed.\n"
   "- Enable Vocal Split Mode, on the same page, turns it on.\n"
   "- The split is skipped when the main model is already a karaoke or backing vocal model, and in Ensemble "
   "Mode, where several models are run and combined.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC, keywords=("vocal splitter", "karaoke", "lead", "backing"))

_t("is_set_vocal_splitter", "Enable Vocal Splitter",
   "Splits the separated vocals into lead vocals and backing vocals with the chosen Vocal Splitter Model, "
   "which gives you two more vocal files. It does not run in Ensemble Mode.",
   "- On: after the main model, the Vocal Splitter Model runs on the vocal stem and writes the lead vocals "
   "and the backing vocals. This adds one model run.\n"
   "- Off: the default. Only the main model's stems are written.\n"
   "A model must be chosen in Vocal Splitter Model for this to work, and it does not run in Ensemble Mode, "
   "where several models are run and combined. The check box is labeled Enable Vocal Split Mode.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC, keywords=("vocal split", "lead vocals", "backing vocals", "karaoke"))

_t("is_save_inst_set_vocal_splitter", "Save Split Vocal Instrumentals",
   "Also saves two instrumentals from the vocal split: one that keeps only the lead vocals, and one that "
   "keeps only the backing vocals, which is the usual karaoke track.",
   "With the vocal splitter on, this writes two more files:\n"
   "- Instrumental (With Lead Vocals): the song without the backing vocals.\n"
   "- Instrumental (With Backing Vocals): the song without the lead vocals. This is the usual karaoke track.\n"
   "It needs a Vocal Splitter Model chosen and Enable Vocal Split Mode turned on.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC, keywords=("instrumental", "lead", "backing"))

_t("is_deverb_vocals", "De-reverb Vocals",
   "Takes the reverb and echo out of the separated vocals with the UVR-DeEcho-DeReverb model, which must be "
   "installed. Use it when you want a drier vocal. It does not run in Ensemble Mode.",
   "After the vocal stem is made, the UVR-DeEcho-DeReverb model takes the reverb and echo out of it.\n"
   "- Your original vocal file is kept. Two more are written, one marked (Deverbed) and one marked (Reverb "
   "Only).\n"
   "- De-reverb, beside the check box, chooses which vocals are treated.\n"
   "- It does not run in Ensemble Mode, where several models are run and combined.\n"
   "Please Note: The model must be installed. You can get it from the Download Center, where it is a VR "
   "Architecture model with Specialty as its Use Case. Without it, nothing extra is written, and the console "
   "tells you so when the run starts.\n"
   "The check box is labeled De-reverb Vocals.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC, keywords=("reverb", "deverb", "de-reverb", "echo", "dry"))

_t("deverb_vocal_opt", "De-reverb",
   "Chooses which vocals the reverb is taken out of: the main vocals, the lead vocals, the backing vocals, "
   "or all of them.",
   "- Main Vocals Only: the default. The vocal stem from the main model.\n"
   "- Lead Vocals Only: the lead vocals from the vocal splitter.\n"
   "- Backing Vocals Only: the backing vocals from the vocal splitter.\n"
   "- All Vocal Types: all three.\n"
   "Note: The lead and backing choices need Enable Vocal Split Mode turned on, since the vocal splitter is "
   "what makes those files. This setting matters only when De-reverb Vocals is on.",
   section=SECTION_ADVANCED, page=PAGE_PREPROC, keywords=("reverb", "deverb", "lead vocals", "which"))


def _settings_keys_of_registry() -> set[str]:
    """Every setting key the registry covers (its own keys and the ones topics list)."""
    out: set[str] = set()
    for t in all_topics():
        out.add(t.key)
        out.update(t.settings_keys)
    return out


def covered_settings() -> set[str]:
    return _settings_keys_of_registry()


__all__ = ["HelpTopic", "SECTIONS", "register", "add_section", "topic", "has_topic", "simple", "detailed", "all_topics",
           "topics_in", "topics_of_family", "unregister", "topic_for_setting", "section_keys", "covered_settings",
           "SECTION_GETTING_STARTED", "SECTION_SEPARATION", "SECTION_MODELS", "SECTION_STEMS", "SECTION_ENSEMBLE",
           "SECTION_AUDIO_TOOLS", "SECTION_ALIGN", "SECTION_KEY_TEMPO", "SECTION_INPUTS", "SECTION_RESULTS",
           "SECTION_LEVELS", "SECTION_DOWNLOADS", "SECTION_PERFORMANCE", "SECTION_TROUBLESHOOTING", "SECTION_ADVANCED"]

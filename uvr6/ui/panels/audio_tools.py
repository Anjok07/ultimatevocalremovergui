"""Audio Tools panel.

The tool picker sits top left, and each tool brings its own controls into
the same three column grid the Separation workflow uses. Every tool reads
the same way: a decision row of one to three equal peers,
then the input area, then the optional area (the Advanced Controls
drawer), then the window's processing bar and console.

    Manual Ensemble   Choose Audio Tool | Choose Algorithm | Ensemble Options, then the Batch
                      Manual Ensemble link row
    Time Stretch      Choose Audio Tool | Rate | Quality (Faster or Finer), with Crispness, Window
                      and Transients in the drawer and the rest of Rubber Band's options on the Align
                      Inputs page
    Change Pitch      Choose Audio Tool | Semitones | Quality (Resample, Faster or Finer: Resample
                      is Time Correction off), with Preserve Formants, Crispness and Window in the drawer
    Align Inputs      Choose Audio Tool | Alignment Mode | Align Outputs (the Save Aligned Track
                      and Create Difference Track menu), then Track A and Track B with the Batch
                      Pairs link row under them, with Local Timing Correction, Level Matching and
                      Clock Drift Correction in the drawer (Time Window, Intro Analysis and Volume
                      Adjustment in the Legacy mode) and the rest on the Align Inputs page
    Key & Tempo Match Choose Audio Tool | Match Key to Track B | Match Tempo to Track B (Off or
                      On), then Track A and Track B, each with its key and BPM line (editable,
                      with the half and double time buttons), then Analyze Both, Batch Pairs and
                      the plan in one line, with Render Quality and Preserve Formants in the drawer
    Matchering        Choose Audio Tool | Wave Type, then the target and reference rows
    Phase Swapper     Choose Audio Tool | Low Cutoff | High Cutoff, then the target and reference
                      rows (its WAV Type is the General page's), with Scale Factor in the drawer
    Apollo Restore    Choose Audio Tool | Apollo model | saved settings, with chunk size, overlap
                      and TTA (Off or On) in the drawer, and the input's Cutoff in a section below

The three control rule: a drawer shows at most three
direct editing controls, the Settings Guide page holds everything. The
switches of a tool that decide what it does (Time Correction, Match Key,
Match Tempo) are Off or On choices of the decision row, the same height
and shape as the pickers beside them, bound to boolean keys.
Optional behaviour (which files Align Inputs writes, the waveform
merge of Manual Ensemble) is a compact menu of the same row whose face
says what is on.

A tool's explanation is in the Help Hints and the Help Guide, not on the
surface. The one line under the controls is a condition the
user needs at that moment: Rubber Band missing (Time Stretch, Change Pitch, Key &
Tempo Match), the Matchering library missing, or, for Key & Tempo Match,
the live plan of the render. Every tool is available on every platform.
"""
from __future__ import annotations

import importlib.util
import os

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from uvr6 import constants as c
from uvr6.audio import alignment as al
from uvr6.tools import ALL_AUDIO_TOOLS, DUAL_TOOLS, SINGLE_FILE_TOOLS, TRACK_TOOLS
from uvr6.tools.align import MODE_KEYS, mode_of, mode_values
from uvr6.tools.key_tempo_tool import QUALITIES, KeyTempoRequest, TrackValues, plan_for
from uvr6.ui import i18n, icons, theme
from uvr6.ui import strings as S
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.pages import PAGE_ALIGN, PAGE_ENSEMBLE, PAGE_TIME_PITCH
from uvr6.ui.panels.base import BAND_BOTH, DrawerSection, ModePanel
from uvr6.ui.profile_locks import apply_profile_locks
from uvr6.ui.widgets.common import OptionCombo, PathRow, SwitchCombo, audio_file_filter, set_role, still_label
from uvr6.ui.widgets.menu_button import OptionsMenuButton
from uvr6.ui.widgets.numeric import FrequencyCombo, number_box
from uvr6.ui.widgets.track_analysis import TrackAnalysisRow


# the ranges the tools honor (uvr6.tools.runner validates the same)
RATE_MIN, RATE_MAX = 0.05, 20.0
SEMITONE_MIN, SEMITONE_MAX = -48.0, 48.0
# the tools that need the Rubber Band binary at run time
RUBBERBAND_TOOLS = (c.TIME_STRETCH, c.CHANGE_PITCH, c.KEY_TEMPO_MATCH)
# the conditions a tool shows while they hold (the sentence is the status line, role "condition")
RUBBERBAND_MISSING = tr_noop("Rubber Band was not found. This tool cannot run until it is installed.")
MATCHERING_MISSING = tr_noop("The Matchering library is not installed.")
# AutoMashup's Section Length choices as their box shows them. The box is filled from the tool's own
# list, so the strings are marked here for the translation catalogs.
SECTION_LENGTH_CHOICES = (tr_noop("4 bars"), tr_noop("8 bars"), tr_noop("16 bars"))
# The choices of the tools' boxes that come from lists of saved values (the alignment modes, the
# rendering quality, Remix Amount, What to Match, the 24 keys in both spellings). A box shows
# tr(value), and the template only reads marked strings, so they are marked here.
TOOL_CHOICES = (
    tr_noop("Quick"), tr_noop("Precise"), tr_noop("Standard"), tr_noop("Adaptive"), tr_noop("Fine"),
    tr_noop("Light"), tr_noop("Full"), tr_noop("Loudness and Tone"), tr_noop("Loudness only"), tr_noop("Tone only"),
    tr_noop("C major"), tr_noop("C minor"), tr_noop("C# major"), tr_noop("C# minor"), tr_noop("Db major"), tr_noop("Db minor"),
    tr_noop("D major"), tr_noop("D minor"), tr_noop("D# major"), tr_noop("D# minor"), tr_noop("Eb major"), tr_noop("Eb minor"),
    tr_noop("E major"), tr_noop("E minor"), tr_noop("F major"), tr_noop("F minor"), tr_noop("F# major"), tr_noop("F# minor"),
    tr_noop("G major"), tr_noop("G minor"), tr_noop("G# major"), tr_noop("G# minor"), tr_noop("Ab major"), tr_noop("Ab minor"),
    tr_noop("A major"), tr_noop("A minor"), tr_noop("A# major"), tr_noop("A# minor"), tr_noop("Bb major"), tr_noop("Bb minor"),
    tr_noop("B major"), tr_noop("B minor"),
    # the Rubber Band choices: both Quality boxes, Window, Transient Detector, Transients
    tr_noop("Faster"), tr_noop("Finer"), tr_noop("Resample"), tr_noop("Long"), tr_noop("Short"),
    tr_noop("Compound"), tr_noop("Percussive"), tr_noop("Soft"), tr_noop("On"), tr_noop("Off"), tr_noop("Band-limited"),
)
# the help topic that explains each tool (its simple text rides on the tool picker's Help Hint)
TOOL_TOPICS = {
    c.MANUAL_ENSEMBLE: "manual_ensemble", c.TIME_STRETCH: "time_stretch", c.CHANGE_PITCH: "change_pitch",
    c.ALIGN_INPUTS: "align_inputs", c.KEY_TEMPO_MATCH: "key_tempo_match", c.MATCH_INPUTS: "matchering",
    c.APOLLO_RESTORE: "apollo_restore", c.PHASE_REPAIR: "phase_swapper", c.MEDLEYVOX_SEPARATE: "medleyvox_separate",
    c.UNIVERSR_UPSCALE: "universr_upscale", c.HISTORICAL_DENOISE: "historical_denoise",
    c.AUDIOSR_UPSCALE: "audiosr_upscale", c.AUTOMASHUP: "automashup", c.AUDIO_TO_MIDI: "audio_to_midi",
}
# the drawer id of each tool's "Reset ... to Defaults" link (uvr6.settings.sections.DRAWER_SECTIONS).
# The Historical denoiser has no drawer, so no link. Time Stretch and Change Pitch have their
# Rubber Band drawer.
TOOL_RESET = {
    c.MANUAL_ENSEMBLE: "ensemble",       # its drawer holds the Ensemble settings it runs with
    c.TIME_STRETCH: "time_stretch", c.CHANGE_PITCH: "change_pitch", c.ALIGN_INPUTS: "align", c.MATCH_INPUTS: "matchering", c.KEY_TEMPO_MATCH: "keytempo", c.AUTOMASHUP: "automashup",
    c.APOLLO_RESTORE: "apollo", c.MEDLEYVOX_SEPARATE: "medleyvox", c.AUDIOSR_UPSCALE: "audiosr",
    c.UNIVERSR_UPSCALE: "universr", c.AUDIO_TO_MIDI: "midi", c.PHASE_REPAIR: "phase_swapper",
}
# the tools with a model picker, and the architecture folder each lists
MODEL_TOOLS = {c.APOLLO_RESTORE: c.APOLLO_TYPE, c.MEDLEYVOX_SEPARATE: c.MEDLEYVOX_TYPE, c.UNIVERSR_UPSCALE: c.UNIVERSR_TYPE,
               c.HISTORICAL_DENOISE: c.HISTORICAL_DENOISER_TYPE, c.AUDIOSR_UPSCALE: c.AUDIOSR_TYPE,
               c.AUDIO_TO_MIDI: c.MIDI_TYPE}
MODEL_SETTING = {c.APOLLO_RESTORE: "apollo_model", c.MEDLEYVOX_SEPARATE: "medleyvox_model", c.UNIVERSR_UPSCALE: "universr_model",
                 c.HISTORICAL_DENOISE: "historical_denoiser_model", c.AUDIOSR_UPSCALE: "audiosr_model",
                 c.AUDIO_TO_MIDI: "midi_model"}

BOTH_ROWS = "both"      # a drop of two files between the two file rows: one to each row


class PairDropBox(QWidget):
    """The two file rows and the space between them as one place to drop files: two files
    dropped between Target Audio and Reference Audio light both rows up, the first for the target
    and the other for the reference. The rows themselves take no drop, so a drop anywhere on
    them lands here, and the panel decides where the files go: ``pair_drop_target`` and
    ``drop_on_pair_rows``."""

    def __init__(self, panel, parent: QWidget | None = None):
        super().__init__(parent)
        self.panel = panel
        self.setAcceptDrops(True)

    @staticmethod
    def _files(event) -> list[str]:
        # the system's own separators (Qt gives forward slashes on Windows), as the file dialogs give them
        return [os.path.normpath(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]

    def _over(self, event) -> None:
        files = self._files(event)
        if not files:
            # files only: a web link from a browser is refused at the door, as on every path row
            self.panel.light_pair_rows(None)
            event.ignore()
            return
        event.acceptProposedAction()
        self.panel.light_pair_rows(self.panel.pair_drop_target(event.position().toPoint(), len(files)))

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        self._over(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        self._over(event)

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.panel.light_pair_rows(None)

    def dropEvent(self, event) -> None:  # noqa: N802
        files = self._files(event)
        self.panel.light_pair_rows(None)
        if not files:
            event.ignore()
            return
        event.acceptProposedAction()
        self.panel.drop_on_pair_rows(files, self.panel.pair_drop_target(event.position().toPoint(), len(files)))


class AudioToolsPanel(ModePanel):
    # Three equal columns, the drawer's own and the Separation and Ensemble grids':
    # every tool's controls stand on one column grid, a two control row takes the first
    # two columns, and the drawer's controls sit exactly under the decision row's
    WEIGHTS = None
    batch_pairs_requested = Signal()      # open the Batch Dual Processing dialog
    batch_ensemble_requested = Signal()   # open the Batch Manual Ensemble dialog
    automashup_requested = Signal()       # open the AutoMashup window

    def __init__(self, ctx: UIContext, parent=None):
        super().__init__(ctx, c.AUDIO_TOOLS, parent)
        binder = ctx.binder
        settings = ctx.settings
        self.pairs: list[tuple[str, str]] = [tuple(p) for p in (settings.DualBatch_inputPaths or []) if len(p) == 2]
        self._rubberband_found: bool | None = None     # decided once per session, at the first tool that needs it
        self._matchering_found: bool | None = None

        self.tool = OptionCombo(ALL_AUDIO_TOOLS)
        binder.bind_combo(self.tool, "chosen_audio_tool")
        self.tool_box = self.labeled(S.CHOOSE_AUDIO_TOOLS_MAIN_LABEL, self.tool, topic="choose_audio_tool")
        # the chosen tool's one sentence rides on the picker's Help Hint (the surface shows no prose)
        self.ctx.hints.set_detail(self.tool, self._tool_line)

        # Manual Ensemble
        from uvr6.audio import ensemble_algorithms as EA

        # the English names: the box translates its own rows and says them again after a language
        # switch. Handed translated names it would keep the language UVR started in
        self.algorithm = OptionCombo([EA.LABELS.get(k, k) for k in c.MANUAL_ENSEMBLE_OPTIONS_ALL])
        binder.bind_combo(self.algorithm, "choose_algorithm", coerce=EA.key_of, display=lambda k: EA.LABELS.get(k, k))
        self.algorithm_box = self.labeled(S.CHOOSE_MANUAL_ALGORITHM_MAIN_LABEL, self.algorithm, topic="choose_algorithm")
        # Ensemble Options: the waveform merge is optional behaviour, so it is a line
        # of a compact menu instead of a check box on the surface.
        # The menu is the third peer of the decision row, its face what is on.
        self.ensemble_options = OptionsMenuButton(ctx, "Ensemble Options", face_only=True)
        self.ensemble_options.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.wav_ensemble = self.ensemble_options.add_option("is_wav_ensemble", S.ENSEMBLE_WAVFORMS_TEXT)
        self.ensemble_options.set_face(self._ensemble_options_face)
        self.ensemble_options_box = self.labeled("Ensemble Options", self.ensemble_options, topic="manual_ensemble_options")
        # the Ensemble settings Manual Ensemble runs with, for its drawer: the same keys as the Ensemble tab
        from uvr6.audio import ensemble_algorithms as EA
        from uvr6.ui.panels.ensemble import LENGTH_HANDLING, length_handling_label, length_handling_value

        self.me_fft = OptionCombo([str(n) for n in EA.FFT_SIZES])
        binder.bind_combo(self.me_fft, "ensemble_fft_size", coerce=int,
                          display=lambda v: str(int(float(v or EA.DEFAULT_FFT_SIZE))))
        self.me_fft_box = self.labeled("FFT Size", self.me_fft, topic="ensemble_fft_size")
        self.me_hop = OptionCombo([EA.hop_label(d) for d in EA.HOP_DIVISORS])
        binder.bind_combo(self.me_hop, "ensemble_hop_divisor", coerce=EA.hop_divisor_of,
                          display=lambda v: EA.hop_label(EA.hop_divisor_of(v)))
        self.me_hop_box = self.labeled("Hop Size", self.me_hop, topic="ensemble_hop_divisor")
        self.me_length = OptionCombo(list(LENGTH_HANDLING))
        binder.bind_combo(self.me_length, "ensemble_trim_shortest", coerce=length_handling_value,
                          display=length_handling_label)
        self.me_length_box = self.labeled("Length Handling", self.me_length, topic="ensemble_trim_shortest")
        # Batch Manual Ensemble: a plan built in its dialog, run by the Start button instead of the inputs.
        # Its Stack button sits at the end of the window's Select Input row and the plan reads in that
        # row's box, with a small clear button. The window
        # hands the row over with attach_input_row
        self.batch_plan = None
        self._input_row = None
        self._refresh_input_row = None
        from uvr6.ui.widgets.common import IconButton

        # Manual Ensemble's own row below its choices (Select Input is
        # Separation's and Ensemble's and never changes for an Audio Tool): the plan in one line, its
        # clear button, the Stack button, ending where the folder column starts
        self.batch_row = QWidget(self)
        self.batch_row.setVisible(False)
        self.batch_label = still_label("", lines=1)
        set_role(self.batch_label, "status")
        self.batch_clear = IconButton("clear.svg")
        i18n.bind_text(self.batch_clear, "Clear the batch plan", "setAccessibleName")
        i18n.bind_text(self.batch_clear, "Clear the batch plan", "setToolTip")
        self.batch_clear.clicked.connect(lambda: self.set_batch_plan(None))
        self.batch_clear.setVisible(False)
        self.batch_ensemble_button = IconButton("stack.svg")
        self.batch_ensemble_button.setProperty("active", "false")
        i18n.bind_text(self.batch_ensemble_button, "Batch Manual Ensemble...", "setAccessibleName")
        self.ctx.hints.topic(self.batch_ensemble_button, "batch_manual_ensemble")
        self.batch_ensemble_button.clicked.connect(self.batch_ensemble_requested.emit)
        bl = QHBoxLayout(self.batch_row)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(self.batch_label, 1)
        bl.addWidget(self.batch_clear)
        bl.addWidget(self.batch_ensemble_button)
        self.batch_layout = bl

        # Time Stretch and Change Pitch
        # Rubber Band takes any positive tempo ratio and any pitch in semitones (UVR5's entry stops
        # at 10 and at 10 semitones): the boxes reach what the tool can do, in decimals
        self.rate = number_box(RATE_MIN, RATE_MAX, "time_stretch_rate", step=0.1, decimals=3)
        binder.bind_spin(self.rate, "time_stretch_rate")
        self.rate_box = self.labeled(S.CHOOSE_RATE_MAIN_LABEL, self.rate, topic="time_stretch_rate")
        self.semitones = number_box(SEMITONE_MIN, SEMITONE_MAX, "pitch_rate", step=0.5, decimals=2)
        binder.bind_spin(self.semitones, "pitch_rate")
        self.semitones_box = self.labeled(S.CHOOSE_SEMITONES_MAIN_LABEL, self.semitones, topic="pitch_rate")
        # Quality: the third peer of both rows. Time Stretch's is the
        # Rubber Band engine. Change Pitch's replaces Time Correction: Resample is Time Correction off,
        # Faster and Finer are Time Correction on with that engine (uvr6.tools.time_pitch.pitch_mode)
        from uvr6.audio import pyrb
        from uvr6.tools import time_pitch as tp

        self.ts_quality = OptionCombo(list(tp.TIME_MODES))
        binder.bind_combo(self.ts_quality, "time_stretch_quality")
        self.ts_quality_box = self.labeled("Quality", self.ts_quality, topic="time_stretch_quality")
        self.pitch_quality = OptionCombo(list(tp.PITCH_MODES))
        self.pitch_quality_box = self.labeled("Quality", self.pitch_quality, topic="pitch_quality")
        binder.bind_custom(self.pitch_quality, ("is_time_correction", "pitch_quality"), self._sync_pitch_quality)
        self.pitch_quality.currentIndexChanged.connect(self._on_pitch_quality)
        # the Rubber Band options of the two drawers (at most three each), the rest on the Settings Guide
        self.rb_formant = SwitchCombo(binder, "pitch_formant")
        self.rb_formant_box = self.labeled("Preserve Formants", self.rb_formant, topic="pitch_formant")
        # each tool its own keys (a setting of one tool never changes another):
        # Time Stretch's time_stretch_..., Change Pitch's pitch_...
        def crispness(prefix):
            box = number_box(pyrb.CRISPNESS_MIN, pyrb.CRISPNESS_MAX, "crispness")
            binder.bind_spin(box, prefix + "crispness", store=int)
            return box, self.labeled("Crispness", box, topic="rubberband_crispness")

        def choice(prefix, option, label, choices):
            box = OptionCombo(list(choices))
            binder.bind_combo(box, prefix + option)
            return box, self.labeled(label, box, topic="rubberband_" + option)

        self.ts_crispness, self.ts_crispness_box = crispness("time_stretch_")
        self.ts_window, self.ts_window_box = choice("time_stretch_", "window", "Window", pyrb.WINDOWS)
        self.ts_transients, self.ts_transients_box = choice("time_stretch_", "transients", "Transients", pyrb.TRANSIENT_MODES)
        self.cp_crispness, self.cp_crispness_box = crispness("pitch_")
        self.cp_window, self.cp_window_box = choice("pitch_", "window", "Window", pyrb.WINDOWS)
        binder.changed.connect(self._on_rubberband_key)
        # a condition of a single file tool (Rubber Band missing): one line under the decision row
        self.condition_line = still_label("", lines=1, parent=self)
        set_role(self.condition_line, "condition")
        self.condition_line.setVisible(False)

        # Two file tools: the input area, two columns (the buttons, the content at the path column)
        # the box takes every drop on the two rows and between them (PairDropBox)
        self.files_box = PairDropBox(self, self)
        self.files_box.setVisible(False)
        self.file_one = PathRow(theme.mixed_case(tr(S.FILE_ONE_MAIN_LABEL)), self.files_box)
        self.file_two = PathRow(theme.mixed_case(tr(S.FILE_TWO_MAIN_LABEL)), self.files_box)
        for row, is_primary in ((self.file_one, True), (self.file_two, False)):
            row.setAcceptDrops(False)          # its drops go to the box, which knows both rows
            row.button_clicked.connect(lambda p=is_primary: self.select_file(p))
            row.browse_clicked.connect(lambda p=is_primary: self._open_file_folder(p))
            row.path_dropped.connect(lambda paths, p=is_primary: self._on_file_dropped(p, paths))
            # a right click on the path: Clear empties this side, its batch list too
            row.enable_clear_menu()
            row.clear_requested.connect(lambda p=is_primary: self.clear_side(p))
            # a click on the path opens the track: its waveform, its length and the part of it to process
            row.entry_clicked.connect(lambda p=is_primary: self.open_track_dialog(p))
            self.ctx.hints.topic(row.entry, "track_rows")
            self.ctx.hints.topic(row.button, "track_rows")
            self.ctx.hints.add(row.browse, S.INPUT_FOLDER_BUTTON_HELP)
        # the processing ranges of the pairs: per pair, (range of the first, range of the
        # second), each (start, end) or None, with the session like the Input Manager's ranges
        self.pair_ranges: list[list] = self._load_pair_ranges(settings.dual_ranges)
        self._track_dialogs: dict[bool, object] = {}
        # Batch Pairs: one tall Stack button at the far right of the two file
        # rows, spanning both (a batch is for both files), with the faint bracket before it
        from uvr6.ui.widgets.batch_button import BatchButton

        self.batch_pairs = BatchButton(self.ctx.hints, "Batch Pairs...", "batch_pairs", self.files_box)
        self.batch_pairs.clicked.connect(self.batch_pairs_requested.emit)
        self.batch_button = self.batch_pairs.button
        self.pairs_label = still_label("", lines=1)
        set_role(self.pairs_label, "status")
        self.pairs_label.setVisible(False)                # shown while a batch is queued
        self.pairs_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        # the one line beside the links: Key & Tempo Match's plan, or a condition (role "condition")
        self.note = still_label("", lines=1)
        set_role(self.note, "status")
        self.pair_row = QWidget(self.files_box)
        pl = QHBoxLayout(self.pair_row)
        pl.setContentsMargins(0, 0, 0, 0)
        self.pair_layout = pl
        # Key & Tempo Match: a key and tempo line under each track, Analyze Both beside Batch Pairs
        self.analysis_a = TrackAnalysisRow(self.ctx.hints, self.files_box)
        self.analysis_b = TrackAnalysisRow(self.ctx.hints, self.files_box)
        self.analysis_a.edited.connect(self._refresh_keytempo_note)
        self.analysis_b.edited.connect(self._refresh_keytempo_note)
        self.analyze_button = QPushButton()
        i18n.bind_text(self.analyze_button, "Analyze Both")
        self.analyze_button.setProperty("role", "outline")
        self.analyze_button.setCursor(Qt.PointingHandCursor)
        self.ctx.hints.topic(self.analyze_button, "keytempo_analyze")
        self.analyze_button.clicked.connect(self.analyze_tracks)
        self._analysis_worker = None
        pl.addWidget(self.analyze_button)
        pl.addWidget(self.pairs_label, 0, Qt.AlignVCenter)
        pl.addWidget(self.note, 1, Qt.AlignVCenter)
        # the line beside Analyze Both centred on the button: the line keeps its own one line height
        # (the panel never grows as the plan changes) and the row centres it on the button
        for label in (self.pairs_label, self.note):
            label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        theme.notifier.changed.connect(self._center_pair_row)
        self._center_pair_row()
        # each track is one row: Track A | Key | BPM, Track B | Key | BPM.
        # The key and tempo values sit on their track's own row, between the path and the folder
        # button, so the two tracks' keys and tempos stand in two aligned columns; the analysis
        # confidence rides on the values' hints
        self.track_blocks: list[QWidget] = [self.file_one, self.file_two]
        self.files_layout = QVBoxLayout(self.files_box)
        self.files_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout = QVBoxLayout()
        rows_layout.setContentsMargins(0, 0, 0, 0)
        for row, line in ((self.file_one, self.analysis_a), (self.file_two, self.analysis_b)):
            line.set_compact(True)
            row.add_control(line)
            rows_layout.addWidget(row)
        # the folder buttons in one column at the window's right edge, the batch button left of them:
        # path boxes,
        # the bracket and the tall button, then the two rows' folder buttons
        folders = QVBoxLayout()
        folders.setContentsMargins(0, 0, 0, 0)
        for row in (self.file_one, self.file_two):
            row.layout_.removeWidget(row.browse)
            row.browse.setParent(self.files_box)
            folders.addWidget(row.browse)
        files_and_batch = QHBoxLayout()
        files_and_batch.setContentsMargins(0, 0, 0, 0)
        files_and_batch.setSpacing(0)
        files_and_batch.addLayout(rows_layout, 1)
        files_and_batch.addWidget(self.batch_pairs)
        files_and_batch.addLayout(folders)
        self.rows_layout = rows_layout
        self.folders_layout = folders
        self.files_and_batch = files_and_batch
        self.batch_pairs.set_rows([self.file_one, self.file_two])
        self.files_layout.addLayout(files_and_batch)
        self.files_layout.addWidget(self.pair_row)
        # Match Key and Match Tempo as Off or On: the peers of the tool picker, each
        # naming its direction (Track A is the one that changes)
        self.match_key = SwitchCombo(binder, "keytempo_match_key")
        self.match_key_box = self.labeled("Match Key to Track B", self.match_key, topic="keytempo_match_key")
        self.match_tempo = SwitchCombo(binder, "keytempo_match_tempo")
        self.match_tempo_box = self.labeled("Match Tempo to Track B", self.match_tempo, topic="keytempo_match_tempo")
        self.keytempo_quality = OptionCombo(list(QUALITIES))
        binder.bind_combo(self.keytempo_quality, "keytempo_quality")
        self.keytempo_quality_box = self.labeled("Render Quality", self.keytempo_quality, topic="keytempo_quality")
        self.keytempo_formant = SwitchCombo(binder, "keytempo_formant")
        self.keytempo_formant_box = self.labeled("Preserve Formants", self.keytempo_formant, topic="keytempo_formant")

        # Align Inputs: the mode on the main surface, the engine's controls in the drawer
        self.align_mode = OptionCombo(list(al.ALIGN_MODES))
        binder.bind_combo(self.align_mode, "align_mode")
        self.align_mode_box = self.labeled("Alignment Mode", self.align_mode, topic="align_mode")
        # Align Outputs: which files the tool writes, two lines of a compact menu
        # instead of two check boxes. The third peer of the decision row:
        # the field label names the menu, the face says what will be written
        self.align_outputs = OptionsMenuButton(ctx, "Align Outputs", face_only=True)
        self.align_outputs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.save_aligned = self.align_outputs.add_option("is_save_align", S.SAVE_ALIGNED_TRACK_TEXT)
        self.save_difference = self.align_outputs.add_option("align_save_difference", "Create Difference Track")
        self.align_outputs.set_face(self._align_outputs_face)
        self.align_outputs_box = self.labeled("Align Outputs", self.align_outputs, topic="align_outputs")
        self.ctx.hints.set_detail(self.align_outputs, self._align_outputs_line)
        # TIMING
        self.align_global = OptionCombo(list(al.GLOBAL_METHODS))
        binder.bind_combo(self.align_global, "align_global_method")
        self.align_global_box = self.labeled("Offset Search", self.align_global, topic="align_global_method")
        self.align_max_offset = number_box(0.1, 600.0, "align_max_offset", step=1.0, decimals=1, suffix=" s")
        binder.bind_spin(self.align_max_offset, "align_max_offset", store=float)
        self.align_max_offset_box = self.labeled("Max Offset", self.align_max_offset, topic="align_max_offset")
        self.align_local = OptionCombo(list(al.LOCAL_MODES))
        binder.bind_combo(self.align_local, "align_local_timing")
        self.align_local_box = self.labeled("Local Timing Correction", self.align_local, topic="align_local_timing")
        self.align_local_range = number_box(1.0, 100.0, "align_local_range_ms", step=1.0, decimals=1, suffix=" ms")
        binder.bind_spin(self.align_local_range, "align_local_range_ms", store=float)
        self.align_local_range_box = self.labeled("Local Range", self.align_local_range, topic="align_local_range_ms")
        self.align_block = number_box(20.0, 1000.0, "align_block_ms", step=10.0, decimals=0, suffix=" ms")
        binder.bind_spin(self.align_block, "align_block_ms", store=float)
        self.align_block_box = self.labeled("Block Length", self.align_block, topic="align_block_ms")
        self.align_interp = OptionCombo(list(al.INTERPOLATIONS))
        binder.bind_combo(self.align_interp, "align_interpolation")
        self.align_interp_box = self.labeled("Interpolation", self.align_interp, topic="align_interpolation")
        self.align_subsample = QCheckBox(self)
        self.align_subsample.setVisible(False)      # owned by the panel, shown by no layout (its page is the Settings Guide's)
        i18n.bind_text(self.align_subsample, "Sub-sample Refinement")
        binder.bind_check(self.align_subsample, "align_subsample")
        self.ctx.hints.topic(self.align_subsample, "align_subsample")
        # Clock Drift Correction as Off or On: the drawer's third control, the same
        # height and shape as the two choices beside it, bound to the same boolean
        self.align_drift = SwitchCombo(binder, "align_drift")
        self.align_drift_box = self.labeled("Clock Drift Correction", self.align_drift, topic="align_drift")
        # MATCHING
        self.align_polarity = OptionCombo(list(al.POLARITIES))
        binder.bind_combo(self.align_polarity, "align_polarity")
        self.align_polarity_box = self.labeled("Polarity", self.align_polarity, topic="align_polarity")
        self.align_level = OptionCombo(list(al.LEVEL_MODES))
        binder.bind_combo(self.align_level, "align_level")
        self.align_level_box = self.labeled("Level Matching", self.align_level, topic="align_level")
        self.align_gain = number_box(-60.0, 60.0, "align_manual_gain_db", step=0.5, decimals=2, suffix=" dB")
        binder.bind_spin(self.align_gain, "align_manual_gain_db", store=float)
        self.align_gain_box = self.labeled("Manual Gain", self.align_gain, topic="align_manual_gain_db")
        self.align_eq = OptionCombo(list(al.EQ_MODES))
        binder.bind_combo(self.align_eq, "align_eq_match")
        self.align_eq_box = self.labeled("EQ Matching", self.align_eq, topic="align_eq_match")
        self.align_eq_segment = number_box(2.0, 300.0, "align_eq_segment_s", step=1.0, decimals=1, suffix=" s")
        binder.bind_spin(self.align_eq_segment, "align_eq_segment_s", store=float)
        self.align_eq_segment_box = self.labeled("EQ Segment Length", self.align_eq_segment, topic="align_eq_segment_s")
        # QUALITY
        self.align_confidence = number_box(0.0, 100.0, "align_min_confidence", step=5.0, decimals=0, suffix=" %")
        binder.bind_spin(self.align_confidence, "align_min_confidence", store=float)
        self.align_confidence_box = self.labeled("Confidence Threshold", self.align_confidence, topic="align_min_confidence")
        self.align_strict = QCheckBox(self)
        self.align_strict.setVisible(False)      # owned by the panel, shown by no layout (its page is the Settings Guide's)
        i18n.bind_text(self.align_strict, "Strict Mode")
        binder.bind_check(self.align_strict, "align_strict")
        self.ctx.hints.topic(self.align_strict, "align_strict")
        # LEGACY (UVR5): the controls of the old engine, shown in the Legacy mode only
        self.time_window = OptionCombo(list(c.TIME_WINDOW_MAPPER.keys()))
        binder.bind_combo(self.time_window, "time_window")
        self.time_window_box = self.labeled(S.TIME_WINDOW_MAIN_LABEL, self.time_window, topic="align_legacy")
        self.intro = OptionCombo(list(c.INTRO_MAPPER.keys()))
        binder.bind_combo(self.intro, "intro_analysis")
        self.intro_box = self.labeled(S.INTRO_ANALYSIS_MAIN_LABEL, self.intro, topic="align_legacy")
        self.volume = OptionCombo(list(c.VOLUME_MAPPER.keys()))
        binder.bind_combo(self.volume, "db_analysis")
        self.volume_box = self.labeled(S.VOLUME_ADJUSTMENT_MAIN_LABEL, self.volume, topic="align_legacy")
        self.phase_option = OptionCombo(c.ALIGN_PHASE_OPTIONS)
        binder.bind_combo(self.phase_option, "phase_option")
        self.phase_option_box = self.labeled("Phase", self.phase_option, topic="align_legacy")
        self.phase_shifts = OptionCombo(list(c.PHASE_SHIFTS_OPT.keys()))
        binder.bind_combo(self.phase_shifts, "phase_shifts")
        self.phase_shifts_box = self.labeled("Phase Shifts", self.phase_shifts, topic="align_legacy")
        self.match_silence = QCheckBox(self)
        self.match_silence.setVisible(False)      # owned by the panel, shown by no layout (its page is the Settings Guide's)
        i18n.bind_text(self.match_silence, S.SILENCE_MATCHING_TEXT)
        binder.bind_check(self.match_silence, "is_match_silence")
        self.ctx.hints.topic(self.match_silence, "align_legacy")
        self.spec_match = QCheckBox(self)
        self.spec_match.setVisible(False)      # owned by the panel, shown by no layout (its page is the Settings Guide's)
        i18n.bind_text(self.spec_match, S.SPECTRAL_MATCHING_TEXT)
        binder.bind_check(self.spec_match, "is_spec_match")
        self.ctx.hints.topic(self.spec_match, "align_legacy")
        self._align_drawer_shown = ""
        self.align_mode.currentTextChanged.connect(lambda _t: self._on_align_mode(self.align_mode.currentText()))
        binder.changed.connect(self._on_align_key)

        # no tool lays this box out (Matchering and Phase Swapper both use the
        # General page's WAV Type, the same setting): it stays owned by the panel, hidden, for its key
        self.wav_type = OptionCombo(c.WAV_TYPE)
        binder.bind_combo(self.wav_type, "wav_type_set")
        self.wav_type_box = self.labeled(S.WAVE_TYPE_TEXT, self.wav_type, topic="wav_type_tool")
        self.phase_low = number_box(0, 24000, "phase_low_cutoff", step=50)
        binder.bind_spin(self.phase_low, "phase_low_cutoff")
        self.phase_low_box = self.labeled(S.PHASE_LOW_MAIN_LABEL, self.phase_low, topic="phase_low_cutoff")
        self.phase_high = number_box(0, 24000, "phase_high_cutoff", step=50)
        binder.bind_spin(self.phase_high, "phase_high_cutoff")
        self.phase_high_box = self.labeled(S.PHASE_HIGH_MAIN_LABEL, self.phase_high, topic="phase_high_cutoff")
        # how much of the reference's phase the top of the blend takes, the drawer's one control
        self.phase_scale = number_box(0.0, 3.0, "phase_scale_factor", step=0.05, decimals=2)
        binder.bind_spin(self.phase_scale, "phase_scale_factor", store=float)
        self.phase_scale_box = self.labeled(S.PHASE_SCALE_MAIN_LABEL, self.phase_scale, topic="phase_scale_factor")

        # Apollo Restore
        self.model_control(S.CHOOSE_APOLLO_MODEL_MAIN_LABEL)
        self.ctx.hints.topic(self.model_box.label, "apollo_restore")
        self.ctx.hints.topic(self.model_combo, "apollo_restore")
        self.chunk = number_box(1, 120, "apollo_chunk_size")
        binder.bind_spin(self.chunk, "apollo_chunk_size")
        self.chunk_box = self.labeled(S.APOLLO_CHUNK_MAIN_LABEL, self.chunk, topic="apollo_chunk_size")
        self.overlap = number_box(0, 50, "apollo_overlap")
        binder.bind_spin(self.overlap, "apollo_overlap")
        self.overlap_box = self.labeled(S.APOLLO_OVERLAP_MAIN_LABEL, self.overlap, topic="apollo_overlap")
        # Apollo's TTA as Off or On, the drawer's third control
        self.apollo_tta = SwitchCombo(binder, "is_tta")
        self.apollo_tta_box = self.labeled("TTA", self.apollo_tta, topic="apollo_tta")
        # where the input is cut before Apollo hears it, in a section of its own under the three
        self.apollo_cutoff = FrequencyCombo(c.APOLLO_CUTOFFS)
        binder.bind_frequency(self.apollo_cutoff, "apollo_cutoff")
        self.apollo_cutoff_box = self.labeled(S.AUDIOSR_CUTOFF_MAIN_LABEL, self.apollo_cutoff, topic="apollo_cutoff")
        # Separate Voices (MedleyVox): the same model picker, its one choice in the drawer
        self.medleyvox_mode = OptionCombo(list(c.MEDLEYVOX_MODES))
        binder.bind_combo(self.medleyvox_mode, "medleyvox_mode")
        self.medleyvox_mode_box = self.labeled(S.MEDLEYVOX_MODE_MAIN_LABEL, self.medleyvox_mode, topic="medleyvox_mode")
        # Upscale Audio (UniverSR): the same model picker, the reference's enhance arguments in the drawer
        self.universr_bandwidth = OptionCombo(list(c.UNIVERSR_BANDWIDTHS))
        binder.bind_combo(self.universr_bandwidth, "universr_bandwidth")
        self.universr_bandwidth_box = self.labeled(S.UNIVERSR_BANDWIDTH_MAIN_LABEL, self.universr_bandwidth, topic="universr_bandwidth")
        self.universr_steps = number_box(1, 64, "universr_ode_steps")
        binder.bind_spin(self.universr_steps, "universr_ode_steps", store=int)
        self.universr_steps_box = self.labeled(S.UNIVERSR_STEPS_MAIN_LABEL, self.universr_steps, topic="universr_ode_steps")
        labels = c.UNIVERSR_ODE_METHOD_LABELS
        self.universr_method = OptionCombo([labels[m] for m in c.UNIVERSR_ODE_METHODS])
        binder.bind_combo(self.universr_method, "universr_ode_method",
                          display=lambda v: labels.get(str(v).lower(), str(v)),
                          coerce=lambda t: next((m for m, shown in labels.items() if shown == t), str(t).lower()))
        self.universr_method_box = self.labeled(S.UNIVERSR_METHOD_MAIN_LABEL, self.universr_method, topic="universr_ode_method")
        self.universr_guidance = number_box(0.0, 10.0, "universr_guidance", step=0.1, decimals=2)
        binder.bind_spin(self.universr_guidance, "universr_guidance", store=float)
        self.universr_guidance_box = self.labeled(S.UNIVERSR_GUIDANCE_MAIN_LABEL, self.universr_guidance, topic="universr_guidance")
        self.universr_seed = number_box(0, 999999, "universr_seed")
        binder.bind_spin(self.universr_seed, "universr_seed", store=int)
        self.universr_seed_box = self.labeled(S.UNIVERSR_SEED_MAIN_LABEL, self.universr_seed, topic="universr_seed")
        # Upscale Audio (AudioSR): the same model picker, the entry point's choices in the drawer
        self.audiosr_mode = OptionCombo(list(c.AUDIOSR_MODES))
        binder.bind_combo(self.audiosr_mode, "audiosr_mode")
        self.audiosr_mode_box = self.labeled(S.AUDIOSR_MODE_MAIN_LABEL, self.audiosr_mode, topic="audiosr_mode")
        self.audiosr_cutoff = FrequencyCombo(c.AUDIOSR_CUTOFFS)
        binder.bind_frequency(self.audiosr_cutoff, "audiosr_cutoff")
        self.audiosr_cutoff_box = self.labeled(S.AUDIOSR_CUTOFF_MAIN_LABEL, self.audiosr_cutoff, topic="audiosr_cutoff")
        self.audiosr_channels = OptionCombo(list(c.AUDIOSR_CHANNEL_MODES))
        binder.bind_combo(self.audiosr_channels, "audiosr_channels")
        self.audiosr_channels_box = self.labeled(S.AUDIOSR_CHANNELS_MAIN_LABEL, self.audiosr_channels, topic="audiosr_channels")
        self.audiosr_steps = number_box(1, 500, "audiosr_steps")
        binder.bind_spin(self.audiosr_steps, "audiosr_steps", store=int)
        self.audiosr_steps_box = self.labeled(S.AUDIOSR_STEPS_MAIN_LABEL, self.audiosr_steps, topic="audiosr_steps")
        self.audiosr_guidance = number_box(0.0, 20.0, "audiosr_guidance", step=0.5, decimals=1)
        binder.bind_spin(self.audiosr_guidance, "audiosr_guidance", store=float)
        self.audiosr_guidance_box = self.labeled(S.AUDIOSR_GUIDANCE_MAIN_LABEL, self.audiosr_guidance, topic="audiosr_guidance")
        self.audiosr_seed = number_box(0, 999999, "audiosr_seed")
        binder.bind_spin(self.audiosr_seed, "audiosr_seed", store=int)
        self.audiosr_seed_box = self.labeled(S.AUDIOSR_SEED_MAIN_LABEL, self.audiosr_seed, topic="audiosr_seed")
        # Audio to MIDI: the same model picker, three choices in the drawer
        self.midi_instruments = OptionCombo(list(c.MIDI_INSTRUMENTS))
        # the instrument names stay English in every language, like stem names:
        # only the first row (All Instruments) is translated
        for row in range(1, self.midi_instruments.count()):
            QComboBox.setItemText(self.midi_instruments, row, c.MIDI_INSTRUMENTS[row])
            self.midi_instruments.setItemData(row, True, OptionCombo.MODEL_ROW_ROLE)
        binder.bind_combo(self.midi_instruments, "midi_instruments")
        self.midi_instruments_box = self.labeled(S.MIDI_INSTRUMENTS_MAIN_LABEL, self.midi_instruments, topic="midi_instruments")
        self.midi_stem_aware = SwitchCombo(binder, "midi_stem_aware")
        self.midi_stem_aware_box = self.labeled("Stem-aware", self.midi_stem_aware, topic="midi_stem_aware")
        self.midi_tempo = SwitchCombo(binder, "midi_detect_tempo")
        self.midi_tempo_box = self.labeled("Detect Tempo", self.midi_tempo, topic="midi_detect_tempo")
        # AutoMashup: Remix Amount and Remix Verses beside the picker, the
        # songs in the AutoMashup window (Open AutoMashup), three choices in the drawer
        from uvr6.tools import automashup_tool as am

        self.automashup_amount = OptionCombo(list(am.AMOUNTS))
        binder.bind_combo(self.automashup_amount, "automashup_amount")
        self.automashup_amount_box = self.labeled("Remix Amount", self.automashup_amount, topic="automashup_amount")
        self.automashup_verses = SwitchCombo(binder, "automashup_verses")
        self.automashup_verses_box = self.labeled("Remix Verses", self.automashup_verses, topic="automashup_verses")
        self.automashup_bars = OptionCombo([f"{b} bars" for b in am.SECTION_BARS])
        binder.bind_combo(self.automashup_bars, "automashup_section_bars", coerce=lambda text: str(text).split()[0],
                          display=lambda value: f"{value} bars")
        self.automashup_bars_box = self.labeled("Section Length", self.automashup_bars, topic="automashup_section_bars")
        self.automashup_layers = OptionCombo(list(am.CHORUS_LAYERS))
        binder.bind_combo(self.automashup_layers, "automashup_chorus_layers")
        self.automashup_layers_box = self.labeled("Layers in Choruses", self.automashup_layers, topic="automashup_chorus_layers")
        self.automashup_key = SwitchCombo(binder, "automashup_match_key")
        self.automashup_key_box = self.labeled("Match Key", self.automashup_key, topic="automashup_match_key")
        # the Mashup Console button: at the end of the tool's input row
        # while AutoMashup is chosen, and the songs
        # in that row's box. The one line summary is kept, never placed
        self.automashup_row = QWidget(self)
        self.automashup_row.setVisible(False)
        self.automashup_button = QPushButton()
        i18n.bind_text(self.automashup_button, "Mashup Console")
        # a standard bordered button like the others in its row
        self.automashup_button.setCursor(Qt.PointingHandCursor)
        self.automashup_button.setFocusPolicy(Qt.TabFocus)      # a click leaves no lit focus frame
        self.ctx.hints.topic(self.automashup_button, "automashup")
        self.automashup_button.clicked.connect(self.automashup_requested.emit)
        self.automashup_line = still_label("", lines=1)
        set_role(self.automashup_line, "status")
        al_layout = QHBoxLayout(self.automashup_row)
        al_layout.setContentsMargins(0, 0, 0, 0)
        al_layout.addWidget(self.automashup_line, 1)
        self.automashup_layout = al_layout
        # the input row of every single-file tool, Manual Ensemble and AutoMashup:
        # Select Audio, the files, the tool's own
        # button left of the folder column, the folder button in it. One list for all of them
        # (settings.audio_tool_inputs), never Select Input, which belongs to Separation and Ensemble
        self.tool_input = PathRow(tr("Select Audio"), self)
        self.tool_input.setVisible(False)
        i18n.bind_text(self.tool_input.button, "Select Audio")
        self.ctx.hints.topic(self.tool_input.button, "audio_tool_inputs")
        self.ctx.hints.topic(self.tool_input.entry, "audio_tool_inputs")
        self.ctx.hints.add(self.tool_input.browse, S.INPUT_FOLDER_BUTTON_HELP)
        self.ctx.hints.help_topic(self.tool_input.browse, "audio_tool_inputs")   # the topic F1 opens
        self.tool_input.button_clicked.connect(self.select_tool_inputs)
        self.tool_input.browse_clicked.connect(self._open_tool_input_folder)
        self.tool_input.path_dropped.connect(self.set_tool_inputs)
        self.batch_layout.removeWidget(self.batch_clear)
        self.batch_layout.removeWidget(self.batch_ensemble_button)
        for extra in (self.batch_clear, self.batch_ensemble_button, self.automashup_button):
            self.tool_input.add_control(extra)
        # Matchering. What to Match and Output Ceiling are on the main row beside the
        # tool, Tone Match Amount, Keep Stereo Width and Use Limiter in the drawer, the rest on the Align
        # Inputs page of the Settings Guide
        from uvr6.tools import matchering_options as mo

        self.matchering_what = OptionCombo(list(mo.WHAT_CHOICES))
        binder.bind_combo(self.matchering_what, mo.WHAT_KEY)
        self.matchering_what_box = self.labeled("What to Match", self.matchering_what, topic="matchering_what")
        self.matchering_amount = number_box(0, 100, "matchering_tone_amount", step=5, suffix=" %")
        binder.bind_spin(self.matchering_amount, mo.AMOUNT_KEY, store=int)
        self.matchering_amount_box = self.labeled("Tone Match Amount", self.matchering_amount,
                                                  topic="matchering_tone_amount")
        self.matchering_ceiling = OptionCombo(list(mo.CEILING_CHOICES))
        binder.bind_combo(self.matchering_ceiling, mo.CEILING_KEY)
        self.matchering_ceiling_box = self.labeled("Output Ceiling", self.matchering_ceiling, topic="matchering_ceiling")
        self.matchering_width = SwitchCombo(binder, mo.WIDTH_KEY)
        self.matchering_width_box = self.labeled("Keep Stereo Width", self.matchering_width, topic="matchering_keep_width")
        self.matchering_limiter = SwitchCombo(binder, "matchering_limiter")
        self.matchering_limiter_box = self.labeled("Use Limiter", self.matchering_limiter, topic="matchering_limiter")
        binder.changed.connect(self._on_matchering_key)
        self._refresh_matchering_controls()
        self.advanced_control()
        # the performance profile may decide the Apollo chunk size (Conservative Memory): the box
        # says so, like the separation drawer's boxes
        self.ctx.signals.profile_changed.connect(self._refresh_profile_locks)
        self._refresh_profile_locks()

        # the quick options cluster exists (the shared anatomy of every workflow) but no tool lays
        # it out: a tool's own switches are peers of its decision row
        self.quick_options()
        self.saved_settings_control()

        self._note_source = ""
        i18n.bind(self, self._retranslate_note)

        self.tool.currentTextChanged.connect(lambda _t: self._on_tool_key("chosen_audio_tool"))
        # the tool changed by code (Save Remix from the AutoMashup window, a reset, a loaded preset): the
        # binder sets the picker with its signals blocked, so the rows are laid out from here
        self._placed_tool = None
        binder.changed.connect(self._on_tool_key)
        self.model_combo.model_selected.connect(self._on_model_selected)
        self.refresh_models()
        self._refresh_file_rows()
        self._on_tool(self.tool.currentText())
        self.rescale()

    def rescale(self) -> None:
        super().rescale()
        t = theme.current()
        layout = getattr(self, "files_layout", None)
        if layout is None:
            return
        # the input area's rhythm: the two track blocks and the link row a block gap apart, a track's
        # key and tempo line a label gap under its row, the links an inline gap apart
        layout.setSpacing(t.block_gap)
        self.pair_layout.setSpacing(t.inline_gap)
        self.rows_layout.setSpacing(t.block_gap)
        # the two tools' own rows end where the folder column starts, like the file rows' buttons
        folder = self.file_one.browse.sizeHint().width() + t.inline_gap
        for row_layout in (self.batch_layout, self.automashup_layout):
            row_layout.setSpacing(t.inline_gap)
            row_layout.setContentsMargins(0, 0, folder, 0)
        self.tool_input.rescale()
        self.refresh_tool_input()        # the glyphs follow a theme or text size change
        self.folders_layout.setSpacing(t.block_gap)
        self.folders_layout.setContentsMargins(t.inline_gap, 0, 0, 0)    # the rows' own gap before a folder button
        self.analyze_button.setMinimumWidth(self.file_one.button_width())
        self._refresh_pair_row()
        # and once more when the rows have their new widths: read here, the path column is still the old
        # text size's
        QTimer.singleShot(0, self._refresh_pair_row)

    # --- layout per tool ----------------------------------------------------------------------
    @property
    def current_tool(self) -> str:
        return self.tool.currentText()

    def _tool_line(self) -> str:
        """The chosen tool's own sentence, for the picker's Help Hint."""
        from uvr6.ui import help_topics

        return tr(help_topics.simple(TOOL_TOPICS.get(self.current_tool, "")))

    def _retranslate_note(self) -> None:
        is_track = self.current_tool in TRACK_TOOLS
        self.file_one.button.setText(tr(S.TRACK_A_MAIN_LABEL) if is_track else theme.mixed_case(tr(S.FILE_ONE_MATCH_MAIN_LABEL)))
        self.file_two.button.setText(tr(S.TRACK_B_MAIN_LABEL) if is_track else theme.mixed_case(tr(S.FILE_TWO_MATCH_MAIN_LABEL)))
        self.ctx.hints.refresh_detail(self.tool)
        self._refresh_status()
        # the lines that are worded when their data changes follow the language too, without waiting
        # for the songs, the plan or the pairs to change
        if getattr(self, "automashup_line", None) is not None:
            self.refresh_automashup_line()
        if self.batch_plan is not None:
            self.decorate_input_row()
        if getattr(self, "pairs_label", None) is not None:
            self._refresh_file_rows()

    def _on_tool_key(self, key: str, _value=None) -> None:
        """The chosen tool was changed by code: lay its rows out, unless they are the ones showing."""
        if key != "chosen_audio_tool":
            return
        tool = self.tool.currentText()
        if tool and tool != self._placed_tool:
            self._on_tool(tool)

    def _on_tool(self, tool: str) -> None:
        # the grid is cleared and rebuilt: the picker is hidden for a moment, and Qt moves the focus
        # off a hidden widget, so it is given back at the end
        had_focus = self.tool.hasFocus()
        self._placed_tool = tool    # asked for: the picker's signal and the binder's both arrive for one pick
        self._switching = True      # the drawer settles at once, inside the cross-fade (base._can_animate)
        try:
            # a soft cross-fade of the window's content from the tool shown now,
            # skipped when the window changes size with it (page_fade.crossfade)
            from uvr6.ui import page_fade

            window = self.window()
            area = window.centralWidget() if hasattr(window, "centralWidget") else None
            if area is not None and self.isVisible():
                page_fade.crossfade(area, lambda: self._place_tool(tool), inner=getattr(window, "panels_view", None))
            else:
                self._place_tool(tool)
        finally:
            self._switching = False
            if had_focus and not self.tool.hasFocus() and self.tool.isVisible():
                self.tool.setFocus(Qt.OtherFocusReason)

    def _place_tool(self, tool: str) -> None:
        self._placed_tool = tool
        self.clear_grid()
        self.condition_line.setVisible(False)
        self.ctx.hints.refresh_detail(self.tool)       # the picker's hint says what the chosen tool does
        is_keytempo = tool == c.KEY_TEMPO_MATCH
        for w in (self.analysis_a, self.analysis_b, self.analyze_button):
            w.setVisible(is_keytempo)
        self._refresh_pair_visible()
        self._input_row_changed()     # Manual Ensemble's Stack button follows the tool
        if is_keytempo:
            self._warm_key_tempo()
        self.set_drawer_link("", None)
        # the drawer's "Reset ... to Defaults" link: the tool's drawer id in uvr6.settings.sections
        # (a tool with no drawer has none)
        self.set_drawer_reset(TOOL_RESET.get(tool))
        if tool not in DUAL_TOOLS:
            # the tool's own input row under its choices
            self.place(self.tool_input, 1, 0, colspan=3, band=BAND_BOTH)
            self.refresh_tool_input()
        if tool == c.MANUAL_ENSEMBLE:
            self.row(0, self.tool_box, self.algorithm_box, self.ensemble_options_box)
            # the Ensemble settings Manual Ensemble runs with (its Ensembler reads them), in its drawer as on
            # the Ensemble tab. The same keys: nothing changes at their defaults
            self._align_drawer_shown = ""
            self.set_drawer_link("More Ensemble Settings...", PAGE_ENSEMBLE)
            self.set_drawer_sections([DrawerSection(tr_noop("Ensemble"), [self.me_fft_box, self.me_hop_box,
                                                                          self.me_length_box])])
            return
        elif tool in (c.TIME_STRETCH, c.CHANGE_PITCH):
            if tool == c.TIME_STRETCH:
                self.row(0, self.tool_box, self.rate_box, self.ts_quality_box)
            else:
                self.row(0, self.tool_box, self.semitones_box, self.pitch_quality_box)
            if self.condition_text():
                # Rubber Band missing: the one line the user needs now, a full width row under the controls
                self.place(self.condition_line, 2, 0, colspan=3, band=BAND_BOTH)
            self._refresh_status()
            self._align_drawer_shown = ""
            self.set_drawer_link("More Time Stretch & Pitch Settings...", PAGE_TIME_PITCH)
            if tool == c.TIME_STRETCH:
                boxes = [self.ts_crispness_box, self.ts_window_box, self.ts_transients_box]
            else:
                boxes = [self.rb_formant_box, self.cp_crispness_box, self.cp_window_box]
            title, translate = self.engine_drawer_title(tool)
            self.set_drawer_sections([DrawerSection(title, boxes, translate=translate)])
            self._refresh_rubberband_controls()
            self._warm_rubberband_support()
            return
        elif tool in DUAL_TOOLS:
            if tool == c.ALIGN_INPUTS:
                self.row(0, self.tool_box, self.align_mode_box, self.align_outputs_box)
            elif is_keytempo:
                self.row(0, self.tool_box, self.match_key_box, self.match_tempo_box)
            elif tool == c.MATCH_INPUTS:
                # What to Match and Output Ceiling beside the tool. Matchering's Wave
                # Type is the WAV Type of the Settings Guide's General page: set there, not repeated here
                self.row(0, self.tool_box, self.matchering_what_box, self.matchering_ceiling_box)
            else:
                # Phase Swapper: the two cutoffs are the row's peers. Its WAV Type is the General page's
                # (the same setting, as Matchering's), so the row does not repeat it.
                self.row(0, self.tool_box, self.phase_low_box, self.phase_high_box)
            self.place(self.files_box, 1, 0, colspan=3, band=BAND_BOTH)
            self._retranslate_note()
            self._refresh_pair_row()
            if tool == c.ALIGN_INPUTS:
                self._refresh_align_controls()
                self.set_drawer_link("More Align Settings...", PAGE_ALIGN)
                self.set_drawer_sections(self._align_sections())
                return
            if tool == c.MATCH_INPUTS:
                self._align_drawer_shown = ""
                self.set_drawer_link("More Matchering Settings...", PAGE_ALIGN)
                self._refresh_matchering_controls()
                self.set_drawer_sections([DrawerSection("Matchering", [self.matchering_amount_box, self.matchering_width_box,
                                                                       self.matchering_limiter_box])])
                return
            if is_keytempo:
                self._align_drawer_shown = ""
                self.set_drawer_link("More Key & Tempo Settings...", PAGE_ALIGN)
                self.set_drawer_sections([DrawerSection(tr_noop("Rendering"), [self.keytempo_quality_box, self.keytempo_formant_box])])
                return
            if tool == c.PHASE_REPAIR:
                self._align_drawer_shown = ""
                self.set_drawer_sections([DrawerSection(tr_noop("Phase Swapper"), [self.phase_scale_box])])
                return
        elif tool == c.AUTOMASHUP:
            # the songs live in the AutoMashup window: the input area is its button and one line
            # that says what it holds; Section Length, Layers in Choruses and Match Key in the drawer
            self.row(0, self.tool_box, self.automashup_amount_box, self.automashup_verses_box)
            self.refresh_automashup_line()
            self._align_drawer_shown = ""
            self.set_drawer_sections([DrawerSection("AutoMashup", [self.automashup_bars_box, self.automashup_layers_box,
                                                                   self.automashup_key_box])])
            return
        elif tool == c.APOLLO_RESTORE:
            # Apollo mirrors the Separation grid: model picker, saved settings, with chunk size, overlap
            # and TTA in the Advanced Controls drawer under the bar, and the input's cutoff below them
            self.model_box.label.set_source(S.CHOOSE_APOLLO_MODEL_MAIN_LABEL)
            self.ctx.hints.topic(self.model_box.label, "apollo_restore")
            self.ctx.hints.topic(self.model_combo, "apollo_restore")
            self.refresh_models()
            self.row(0, self.tool_box, self.model_box, self.saved_box)
            self._align_drawer_shown = ""
            self.set_drawer_sections([DrawerSection("Apollo", [self.chunk_box, self.overlap_box, self.apollo_tta_box]),
                                      DrawerSection(tr_noop("Input"), [self.apollo_cutoff_box])])
            return
        elif tool == c.MEDLEYVOX_SEPARATE:
            # the same grid as Apollo's: the picker lists the MedleyVox models, the drawer its one choice
            self.model_box.label.set_source(S.CHOOSE_MEDLEYVOX_MODEL_MAIN_LABEL)
            self.ctx.hints.topic(self.model_box.label, "medleyvox_separate")
            self.ctx.hints.topic(self.model_combo, "medleyvox_separate")
            self.refresh_models()
            self.row(0, self.tool_box, self.model_box, self.saved_box)
            self._align_drawer_shown = ""
            self.set_drawer_sections([DrawerSection("MedleyVox", [self.medleyvox_mode_box])])
            return
        elif tool == c.HISTORICAL_DENOISE:
            # the same grid as Apollo's: the picker lists the denoiser models, nothing in the drawer (the
            # author's pipeline has no choices: the segments, the overlap and the STFT are the model's)
            self.model_box.label.set_source(S.CHOOSE_DENOISER_MODEL_MAIN_LABEL)
            self.ctx.hints.topic(self.model_box.label, "historical_denoise")
            self.ctx.hints.topic(self.model_combo, "historical_denoise")
            self.refresh_models()
            self.row(0, self.tool_box, self.model_box, self.saved_box)
            self._align_drawer_shown = ""
            self.set_drawer_sections([])
            return
        elif tool == c.AUDIOSR_UPSCALE:
            # the same grid: the picker lists the AudioSR models, the drawer the entry point's choices in two
            # sections of three (the processing, the cutoff and the stereo handling, then the sampler)
            self.model_box.label.set_source(S.CHOOSE_AUDIOSR_MODEL_MAIN_LABEL)
            self.ctx.hints.topic(self.model_box.label, "audiosr_upscale")
            self.ctx.hints.topic(self.model_combo, "audiosr_upscale")
            self.refresh_models()
            self.row(0, self.tool_box, self.model_box, self.saved_box)
            self._align_drawer_shown = ""
            self.set_drawer_sections([
                DrawerSection("AudioSR", [self.audiosr_mode_box, self.audiosr_cutoff_box, self.audiosr_channels_box]),
                DrawerSection(tr_noop("Sampling"), [self.audiosr_steps_box, self.audiosr_guidance_box, self.audiosr_seed_box]),
            ])
            return
        elif tool == c.AUDIO_TO_MIDI:
            # the same grid: the picker lists the MIDI models, the drawer the three choices of the transcription
            self.model_box.label.set_source(S.CHOOSE_MIDI_MODEL_MAIN_LABEL)
            self.ctx.hints.topic(self.model_box.label, "audio_to_midi")
            self.ctx.hints.topic(self.model_combo, "audio_to_midi")
            self.refresh_models()
            self.row(0, self.tool_box, self.model_box, self.saved_box)
            self._align_drawer_shown = ""
            self.set_drawer_sections([
                DrawerSection(tr_noop("Audio to MIDI"), [self.midi_instruments_box, self.midi_stem_aware_box, self.midi_tempo_box]),
            ])
            return
        elif tool == c.UNIVERSR_UPSCALE:
            # the same grid: the picker lists the UniverSR models, the drawer the sampler's choices in two
            # sections of at most three (the content bandwidth and the solver, then the guidance and the seed)
            self.model_box.label.set_source(S.CHOOSE_UNIVERSR_MODEL_MAIN_LABEL)
            self.ctx.hints.topic(self.model_box.label, "universr_upscale")
            self.ctx.hints.topic(self.model_combo, "universr_upscale")
            self.refresh_models()
            self.row(0, self.tool_box, self.model_box, self.saved_box)
            self._align_drawer_shown = ""
            self.set_drawer_sections([
                DrawerSection("UniverSR", [self.universr_bandwidth_box, self.universr_steps_box, self.universr_method_box]),
                DrawerSection(tr_noop("Sampling"), [self.universr_guidance_box, self.universr_seed_box]),
            ])
            return
        self._refresh_status()
        self._align_drawer_shown = ""
        self.set_drawer([])

    # --- the conditions and the status line -----------------------------------------------------
    def rubberband_found(self) -> bool:
        """Whether the Rubber Band binary is there, looked up once per session (a cheap path lookup,
        never an import on the GUI thread)."""
        if self._rubberband_found is None:
            from uvr6.platform import find_rubberband

            self._rubberband_found = find_rubberband() is not None
        return self._rubberband_found

    def matchering_found(self) -> bool:
        """Whether the Matchering library is installed, looked up once per session (its spec, not an import)."""
        if self._matchering_found is None:
            self._matchering_found = importlib.util.find_spec("matchering") is not None
        return self._matchering_found

    def condition_text(self) -> str:
        """The condition the chosen tool is under right now, or "" when it can run."""
        tool = self.current_tool
        if tool in RUBBERBAND_TOOLS and not self.rubberband_found():
            return tr(RUBBERBAND_MISSING)
        if tool == c.MATCH_INPUTS and not self.matchering_found():
            return tr(MATCHERING_MISSING)
        return ""

    def _refresh_status(self) -> None:
        """The one line under the controls: a condition (Rubber Band or Matchering missing), the
        Key & Tempo plan, or nothing. A single file tool shows a condition as a grid row of its own
        (placed at the tool switch: the answer holds for the session), a two file tool in the line
        beside its links."""
        tool = self.current_tool
        condition = self.condition_text()
        if tool in DUAL_TOOLS:
            if condition:
                text, role = condition, "condition"
            elif tool == c.KEY_TEMPO_MATCH:
                # the plan is a live reading, both switches off is a condition the user needs now
                s = self.ctx.settings
                if not s.keytempo_match_key and not s.keytempo_match_tempo:
                    text, role = tr("Turn on Match Key, Match Tempo or both."), "condition"
                else:
                    text, role = self.keytempo_plan_text(prefix=False), "status"
            else:
                text, role = "", "status"
            self.note.setText(text)
            if self.note.property("role") != role:
                set_role(self.note, role)
            self._refresh_pair_visible()
            return
        self.condition_line.setText(condition)

    def _refresh_pair_row(self) -> None:
        """The link row of the input area starts at the path column (the buttons' column is empty),
        unless Analyze Both stands in it (Key & Tempo Match)."""
        if not hasattr(self, "pair_layout"):
            return
        inset = 0 if self.current_tool == c.KEY_TEMPO_MATCH else self.file_one.path_column()
        self.pair_layout.setContentsMargins(inset, 0, 0, 0)

    # --- AutoMashup ----------------------------------------------------------------------------------
    def refresh_automashup_line(self) -> None:
        """What the AutoMashup window holds, in one line beside its button."""
        from uvr6.tools import automashup_tool as am

        console = getattr(self.window(), "automashup_window", None)
        if console is not None:
            self._watch_mashup_analysis(console)    # songs added in the console show as analysed on the row too
        tracks = am.tracks_from_settings(self.ctx.settings)
        main = am.main_track(tracks)
        others = len(tracks) - 1
        if main is None:
            text = tr("No songs yet. Open AutoMashup to add them.")
        elif others <= 0:
            text = tr("{name}, with no remix tracks yet").format(name=os.path.basename(main.path))
        elif others == 1:
            text = tr("{name}, with 1 remix track").format(name=os.path.basename(main.path))
        else:
            text = tr("{name}, with {count} remix tracks").format(name=os.path.basename(main.path), count=others)
        self.automashup_line.setText(text)
        # AutoMashup's row reads its songs straight from automashup_tracks (the split by kind):
        # the console's Clear empties the row and nothing else
        self.refresh_tool_input()

    # --- Batch Manual Ensemble --------------------------------------------------------------------
    def set_batch_plan(self, plan) -> None:
        """The plan the Start button runs for Manual Ensemble (None: the input files, as always)."""
        self.batch_plan = plan
        self._input_row_changed()

    @staticmethod
    def plan_line(plan) -> str:
        """The plan in the Select Input box, in one line: "Batch: 6 ensembles from 18 files"."""
        ready = [row for row in plan.rows if plan.row_ready(row)]
        songs = len(ready)
        files = sum(1 for row in ready for path in row.files if path)
        if songs == 1:
            return tr("Batch: 1 ensemble from {files} files").format(files=files)
        return tr("Batch: {songs} ensembles from {files} files").format(songs=songs, files=files)

    def attach_input_row(self, row, refresh) -> None:
        """The window's Select Input row and its refresh. Nothing of an Audio Tool goes on that row
        (it belongs to Separation and Ensemble), so only the refresh is kept."""
        self._input_row = row
        self._refresh_input_row = refresh

    def _input_row_changed(self) -> None:
        self._refresh_batch_row()
        self.refresh_tool_input()

    # --- the Audio Tools' own input list ----------------------------------------------------------
    # The lists by kind: the single-file tools share audio_tool_inputs, so one song can go through several
    # tools without picking it again. Manual Ensemble keeps manual_ensemble_inputs. AutoMashup's songs live
    # only in automashup_tracks. None of the three ever changes another, nor Select Input's input_paths.
    @staticmethod
    def input_key(tool: str) -> str:
        """The setting that holds a tool's own files ("" for AutoMashup, whose songs are its tracks)."""
        if tool == c.AUTOMASHUP:
            return ""
        return "manual_ensemble_inputs" if tool == c.MANUAL_ENSEMBLE else "audio_tool_inputs"

    def tool_inputs(self, tool: str | None = None) -> list[str]:
        """The files of a tool (the chosen one by default): its kind's own list, never Select Input's.
        AutoMashup's are its songs, the main song first."""
        tool = tool or self.current_tool
        if tool == c.AUTOMASHUP:
            from uvr6.tools import automashup_tool as am

            tracks = am.tracks_from_settings(self.ctx.settings)
            main = am.main_track(tracks)
            ordered = ([main] if main is not None else []) + [t for t in tracks if t is not main]
            return [str(t.path) for t in ordered if t.path]
        values = getattr(self.ctx.settings, self.input_key(tool), None) or []
        return [str(p) for p in values if isinstance(p, str) and p]

    # any one of the single-file tools: they share one list, so naming one names the list (the Select
    # Audio Inputs window edits it whatever tool is chosen at that moment)
    SINGLE_FILE_TOOL = c.TIME_STRETCH

    def set_tool_inputs(self, paths: list[str], tool: str | None = None) -> None:
        """Replace the chosen tool's list (or ``tool``'s: folders are walked). Nothing usable leaves it as
        it was and says why."""
        from uvr6.inference.pipeline import expand_input_paths

        expanded = expand_input_paths([str(p) for p in paths], bool(getattr(self.ctx.settings, "is_accept_any_input", False)))
        if paths and not expanded:
            self.message.emit(tr("None of the chosen files can be processed by UVR, so the input list was not changed."))
            return
        if expanded:
            self.ctx.settings.lastDir = os.path.dirname(expanded[0])
        tool = tool or self.current_tool
        if tool == c.AUTOMASHUP:
            if expanded:
                self._set_mashup_songs(expanded)
            else:
                self.ctx.binder.set_value("automashup_tracks", [])
        else:
            self.ctx.binder.set_value(self.input_key(tool), list(expanded))
        if tool == c.MANUAL_ENSEMBLE and self.batch_plan is not None and expanded:
            self.set_batch_plan(None)          # the files chosen now are what runs, and what the box shows
        self.refresh_tool_input()
        self.refresh_automashup_line()

    def _set_mashup_songs(self, paths: list[str]) -> None:
        """AutoMashup's songs are exactly the files chosen on its row
        and no others: the first is the main song, the rest the remix
        tracks, replacing the ones before. The Mashup Console takes them at once, made hidden when it was
        never opened, so their analysis starts right away."""
        from uvr6.tools import automashup_tool as am

        self.ctx.binder.set_value("automashup_tracks", [am.MashupTrack(path=p, main=(i == 0)).to_dict()
                                                         for i, p in enumerate(paths)])
        window = self.window()
        maker = getattr(window, "automashup_console", None)
        console = maker() if callable(maker) else getattr(window, "automashup_window", None)
        if console is not None:
            self._watch_mashup_analysis(console)
            self._mashup_told = set()           # a new drop: each song that can't be analyzed is said once
            self._replacing_mashup = True       # the console empties for a moment: not a Clear
            try:
                console.clear()
                console.add_paths(list(paths))
                console.use_as_main(paths[0])
            finally:
                self._replacing_mashup = False
        self.refresh_tool_input()

    def _watch_mashup_analysis(self, console) -> None:
        """The row follows the console's song analysis (connected once per console)."""
        if getattr(console, "_row_watches", False) or not hasattr(console, "analysis_changed"):
            return
        console._row_watches = True
        console.analysis_changed.connect(self._on_mashup_analysis)

    def mashup_analysing(self) -> bool:
        """The Mashup Console is analysing AutoMashup's songs right now."""
        console = getattr(self.window(), "automashup_window", None)
        try:
            return console is not None and bool(console.is_analysing())
        except RuntimeError:            # the console is being deleted
            return False

    def _on_mashup_analysis(self) -> None:
        self.refresh_tool_input()
        if self.mashup_analysing():
            return
        # all done: a short line for each song that could not be analyzed
        console = getattr(self.window(), "automashup_window", None)
        told = getattr(self, "_mashup_told", set())
        for path, why in (console.analysis_failures() if console is not None else []):
            key = os.path.normcase(os.path.abspath(path))
            if key in told:
                continue
            told.add(key)
            self.message.emit(tr("AutoMashup could not analyze {name}: {why}").format(
                name=os.path.basename(path), why=tr(why)))
        self._mashup_told = told

    def select_tool_inputs(self) -> None:
        from pathlib import Path

        from uvr6.ui import folder_wake

        start = folder_wake.ready(str(getattr(self.ctx.settings, "lastDir", "") or Path.home()), str(Path.home()))
        files, _ = QFileDialog.getOpenFileNames(self, tr("Select Audio Files"), start, audio_file_filter())
        if files:
            self.set_tool_inputs(files)

    def _open_tool_input_folder(self) -> None:
        from uvr6.platform import open_path

        inputs = self.tool_inputs()
        folder = os.path.dirname(inputs[0]) if inputs else ""
        if folder and os.path.isdir(folder):
            open_path(folder)
        else:
            self.message.emit(tr("No valid input files were selected."))

    def tool_range(self, path: str):
        """The processing range of one of Select Audio's files (kept by the main window), or None."""
        ranges = getattr(self.window(), "tool_ranges", None)
        return ranges.get(path) if isinstance(ranges, dict) else None

    def refresh_tool_input(self) -> None:
        """The row's box: the plan of Manual Ensemble, AutoMashup's songs, or the files, and the tool's
        own buttons beside it."""
        if not hasattr(self, "tool_input"):
            return
        tool = self.current_tool
        inputs = self.tool_inputs()
        plan = self.batch_plan if tool == c.MANUAL_ENSEMBLE else None
        self.batch_ensemble_button.setVisible(tool == c.MANUAL_ENSEMBLE)
        self.batch_clear.setVisible(plan is not None)
        self.automashup_button.setVisible(tool == c.AUTOMASHUP)
        # the mixer glyph beside "Mashup Console", in the theme's tint (set again whenever the row refreshes)
        self.automashup_button.setIcon(icons.themed_icon("sliders.svg"))
        self.automashup_button.setIconSize(icons.icon_size())
        # as wide as its words and glyph with a normal button's padding, no wider,
        # in every language and text size, the path box keeping the rest
        button = self.automashup_button
        button.setMinimumWidth(0)
        button.setMaximumWidth(16777215)
        button.setFixedWidth(button.sizeHint().width())   # Qt's own measure with the theme's padding: never cut
        if plan is not None:
            text = self.plan_line(plan)
        elif tool == c.AUTOMASHUP and inputs and self.mashup_analysing():
            # the names at once, with a quiet cue while the songs are analysed,
            # then the summary below
            text = "{busy}  {names}".format(busy=tr("Analyzing new tracks..."),
                                            names=", ".join(os.path.basename(p) for p in inputs))
        elif tool == c.AUTOMASHUP:
            text = "  ".join(self.mashup_songs()) if self.mashup_songs()[0] else ""
        elif not inputs:
            text = ""
        elif len(inputs) == 1:
            text = inputs[0]
            track_range = self.tool_range(inputs[0]) if tool in SINGLE_FILE_TOOLS else None
            if track_range:
                from uvr6.ui.waveform.view import format_range

                text = f"{text}   ({format_range(*track_range)})"     # as Select Input shows its range
        else:
            text = tr("{0} files selected  ({1}, ...)").format(len(inputs), os.path.basename(inputs[0]))
            ranged = sum(1 for p in inputs if self.tool_range(p)) if tool in SINGLE_FILE_TOOLS else 0
            if ranged:
                text += "   " + tr("{0} with a range").format(ranged)
        self.tool_input.set_text(text)
        # the quiet busy cue: the box's words in italics while AutoMashup analyses its songs
        busy = tool == c.AUTOMASHUP and bool(inputs) and self.mashup_analysing()
        if self.tool_input.entry.font().italic() != busy:
            from PySide6.QtGui import QFont

            font = QFont()              # only the italics are set: size and family still follow the theme
            font.setItalic(busy)
            self.tool_input.entry.setFont(font)

    def decorate_input_row(self) -> None:
        """Kept for the window's call: the Select Input row is never changed for an Audio Tool."""
        return

    def _refresh_batch_row(self) -> None:
        """Manual Ensemble's plan: in one line (kept for the console's words), the Stack button lit while a
        plan is set. The line shows in the tool's input row (refresh_tool_input)."""
        plan = self.batch_plan
        self.batch_label.setText(self.plan_line(plan) if plan is not None else "")
        self.batch_clear.setVisible(plan is not None and self.current_tool == c.MANUAL_ENSEMBLE)
        lit = "true" if plan is not None else "false"
        stack = self.batch_ensemble_button
        if stack.property("active") != lit:
            stack.setProperty("active", lit)
            stack.style().unpolish(stack)
            stack.style().polish(stack)

    def mashup_songs(self) -> tuple[str, str]:
        """AutoMashup's songs: the main song's name and the remix count ("+ 4 remix tracks", "+ no remix
        tracks yet"), or ("", "") with no song at all."""
        from uvr6.tools import automashup_tool as am

        tracks = am.tracks_from_settings(self.ctx.settings)
        main = am.main_track(tracks)
        if main is None:
            return "", ""
        others = len(tracks) - 1
        if others <= 0:
            return os.path.basename(main.path), tr("+ no remix tracks yet")
        if others == 1:
            return os.path.basename(main.path), tr("+ 1 remix track")
        return os.path.basename(main.path), tr("+ {count} remix tracks").format(count=others)

    # --- the faces of the menus ----------------------------------------------------------------------
    def _ensemble_options_face(self) -> str:
        """What the Ensemble Options menu has on: the waveform merge, or the default merge."""
        return tr("Waveforms") if bool(self.ctx.settings.is_wav_ensemble) else tr("Default")

    def _align_outputs_face(self) -> str:
        """What the Align Outputs menu will write ("" when nothing: the button says None)."""
        s = self.ctx.settings
        parts = []
        if bool(s.is_save_align):
            parts.append(tr("Aligned"))
        if bool(s.align_save_difference):
            parts.append(tr("Difference"))
        return ", ".join(parts)

    # --- Align Inputs ---------------------------------------------------------------------------
    def _align_sections(self) -> list[DrawerSection]:
        """The main drawer holds the three alignment settings worth reaching for:
        Local Timing Correction, Level Matching and Clock Drift Correction. Everything (the
        interpolation quality, Strict Mode, offset search, sub-sample refinement, block length,
        polarity, manual gain, EQ matching, the confidence threshold) is on the Align Inputs page of
        the Settings Guide, which "More Align Settings..." at the foot of the drawer opens. The
        Legacy (UVR5) mode shows the three controls UVR5 kept on its own main window (Time Window,
        Intro Analysis, Volume Adjustment), with Phase, Phase Shifts, Silence Matching and Spectral
        Matching on the page's Legacy section, where UVR5's advanced menu had them."""
        self._align_drawer_shown = self._align_drawer_kind()
        if self._align_drawer_shown == "legacy":
            return [DrawerSection(tr_noop("Legacy (UVR5)"), [self.time_window_box, self.intro_box, self.volume_box])]
        return [DrawerSection(tr_noop("Alignment"), [self.align_local_box, self.align_level_box, self.align_drift_box])]

    def _align_outputs_line(self) -> str:
        """What the Align Outputs menu will write, for its Help Hint."""
        s = self.ctx.settings
        written = []
        if bool(s.is_save_align):
            written.append(tr("the aligned Track B"))
        if bool(s.align_save_difference):
            written.append(tr("the difference track"))
        if not written:
            return tr("Both outputs are off, so there is nothing to write.")
        return tr("Writes {0}.").format(tr(" and ").join(written))

    # --- the performance profile (the Apollo chunk size) ---------------------------------------------
    def _refresh_profile_locks(self) -> None:
        """The Conservative Memory profile decides the Apollo chunk size: the box says so."""
        apply_profile_locks(self.ctx, {"apollo_chunk_size": (self.chunk, self.chunk_box.label)})

    def _on_align_mode(self, mode: str) -> None:
        """Choosing a preset in the window writes its values into the keys (the binder has already
        stored the mode itself, and its change notice rebuilt the drawer)."""
        values = mode_values(mode)
        if values:
            self.ctx.binder.set_values(values, source=self.align_mode)

    def _on_align_key(self, key: str, _value) -> None:
        """The drawer follows the mode (Legacy shows UVR5's controls), and editing a preset's value
        turns the mode into Custom (a preset whose values still match stays)."""
        if key == "align_mode":
            if self.current_tool == c.ALIGN_INPUTS and self._align_drawer_kind() != self._align_drawer_shown:
                self.set_drawer_sections(self._align_sections())
            self._refresh_align_controls()
        elif key in MODE_KEYS:
            settings = self.ctx.settings
            mode = str(settings.align_mode)
            if mode in al.MODE_VALUES and mode_of(settings) != mode:
                self.ctx.binder.set_value("align_mode", al.MODE_CUSTOM)
            self._refresh_align_controls()
        elif key in ("align_local_timing", "align_level", "align_eq_match"):
            self._refresh_align_controls()
        elif key in ("is_save_align", "align_save_difference"):
            self.ctx.hints.refresh_detail(self.align_outputs)
        elif key in ("keytempo_match_key", "keytempo_match_tempo"):
            self._refresh_keytempo_note()

    def _align_drawer_kind(self) -> str:
        return "legacy" if str(self.ctx.settings.align_mode) == al.MODE_LEGACY else "engine"

    def _refresh_align_controls(self) -> None:
        """A number box is live only when the choice beside it uses it."""
        s = self.ctx.settings
        self.align_local_range.setEnabled(str(s.align_local_timing) == al.LOCAL_MANUAL)
        self.align_gain.setEnabled(str(s.align_level) == al.LEVEL_MANUAL)
        self.align_eq_segment.setEnabled(str(s.align_eq_match) == al.EQ_SEGMENTED)

    # --- Matchering -------------------------------------------------------------------------------
    def _on_matchering_key(self, key: str, _value) -> None:
        if key in ("matchering_what", "matchering_limiter", "matchering_normalize"):
            self._refresh_matchering_controls()

    def _refresh_matchering_controls(self) -> None:
        """A control is live only when it can change the result: Tone Match Amount is off in
        Loudness only (the tone is not matched), Output Ceiling with Use Limiter and Normalize Result
        both off (it would only change the loudness there), the same rules as the Settings Guide."""
        from uvr6.tools import matchering_options as mo

        s = self.ctx.settings
        switches = mo.effective_switches(s, {"use_limiter": bool(s.matchering_limiter),
                                             "normalize": bool(s.matchering_normalize)})
        tone = mo.what_to_match(s) != mo.WHAT_LOUDNESS
        for box, live in ((self.matchering_amount_box, tone), (self.matchering_width_box, tone),
                          (self.matchering_ceiling_box, switches["use_limiter"] or switches["normalize"])):
            box.label.setEnabled(live)      # a LabeledControl is two widgets, not one
            box.control.setEnabled(live)

    # --- Key & Tempo Match ------------------------------------------------------------------------
    def key_tempo_request(self) -> KeyTempoRequest | None:
        """The keys and tempos of the chosen pair as the window shows them, for the job."""
        pairs = self.input_pairs()
        if not pairs:
            return None
        return KeyTempoRequest(pair=tuple(pairs[0]), a=self.analysis_a.values(), b=self.analysis_b.values())

    def _center_pair_row(self) -> None:
        """The track rows' path boxes may give way to their key and tempo values in a long language at
        the window's least width (Spanish at 780 px): the values never overlap, the path takes the rest.
        (The line beside Analyze Both is centred on it by the row's alignment.)"""
        t = theme.current()
        for row in (self.file_one, self.file_two):
            # a quarter control height at the least, so in Spanish at the window's least width and the
            # smallest text the key and tempo values never overlap (Plus Jakarta Sans);
            # at any usual width the path still takes the room
            row.entry.setMinimumWidth(round(t.control_height * 0.25))

    def _refresh_keytempo_note(self, *_args) -> None:
        """The line beside the links says what the render will do with the values shown (one line,
        elided, the full text in its tooltip), and follows every edit, switch and analysis."""
        if self.current_tool != c.KEY_TEMPO_MATCH:
            return
        self._refresh_status()

    def keytempo_plan_text(self, prefix: bool = True) -> str:
        """What the render would do with the values shown ("Track A: ..."), or why nothing would
        happen. With ``prefix`` (the console's lines) the two advice sentences lead with the tool's
        name, without it (the status line under the tracks) they stand alone."""
        a, b = self.analysis_a.values(), self.analysis_b.values()
        s = self.ctx.settings
        if (a.key is None and a.bpm <= 0) or (b.key is None and b.bpm <= 0):
            if prefix:
                return tr("Key & Tempo Match: choose both tracks and press Analyze Both, or type the keys and tempos.")
            return tr("Choose both tracks and press Analyze Both, or type the keys and tempos.")
        if not s.keytempo_match_key and not s.keytempo_match_tempo:
            if prefix:
                return tr("Key & Tempo Match: turn on Match Key, Match Tempo or both.")
            return tr("Turn on Match Key, Match Tempo or both.")
        plan = plan_for(s, a, b)
        text = tr("Track A: {0}.").format(plan.describe())
        if plan.notes:
            text += " " + " ".join(plan.notes)
        return text

    def analyze_tracks(self) -> None:
        """Analyze Both: the keys and tempos of the two tracks, off the GUI thread, into the lines."""
        from uvr6.audio import key_tempo as kt
        from uvr6.ui.workers import FunctionWorker, still_running

        pairs = self.input_pairs()
        if not pairs:
            # a warning window, as UVR5 asks for what is missing, never a line that stands alone in the
            # console. It fades in as every window does (window_fade)
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self.window(), tr("Key & Tempo Match"),
                                tr("Key & Tempo Match: choose Track A and Track B first."))
            return
        if self._analysis_worker is not None and still_running(self._analysis_worker):
            return
        self.message.emit(tr("Analyzing the key and tempo of both tracks..."))
        track_a, track_b = pairs[0]
        for row in (self.analysis_a, self.analysis_b):
            row.set_busy(True)
        self.analyze_button.setEnabled(False)

        def work():
            return (track_a, track_b, TrackValues.from_analysis(kt.analyze_file(track_a)),
                    TrackValues.from_analysis(kt.analyze_file(track_b)))

        def done(result) -> None:
            self._analysis_worker = None
            self.analyze_button.setEnabled(True)
            for row in (self.analysis_a, self.analysis_b):
                row.set_busy(False)
            path_a, path_b, values_a, values_b = result
            current = self.input_pairs()
            if not current or tuple(current[0]) != (path_a, path_b):
                return      # the files changed while the analysis ran: its result is not theirs
            self.analysis_a.set_values(values_a)
            self.analysis_b.set_values(values_b)
            self.message.emit(tr("Track A: {0}").format(values_a.describe()))
            self.message.emit(tr("Track B: {0}").format(values_b.describe()))
            self.message.emit(self.keytempo_plan_text())
            self._refresh_keytempo_note()

        def fail(message: str) -> None:
            self._analysis_worker = None
            self.analyze_button.setEnabled(True)
            for row in (self.analysis_a, self.analysis_b):
                row.set_busy(False)
            self.message.emit(tr("The analysis failed: {0}").format(message))

        self._analysis_worker = FunctionWorker(work, self, on_done=done, on_fail=fail)
        self._analysis_worker.start()

    def analysis_running(self) -> bool:
        from uvr6.ui.workers import still_running

        return self._analysis_worker is not None and still_running(self._analysis_worker)

    # --- the Rubber Band options ---------------------------------------------
    def _sync_pitch_quality(self) -> None:
        """Change Pitch's Quality box shows what its two keys say (a preset, a reset, the CLI's keys)."""
        from uvr6.tools import time_pitch as tp

        mode = tp.pitch_mode(self.ctx.settings)
        if self.pitch_quality.currentText() != mode:
            self.pitch_quality.blockSignals(True)
            self.pitch_quality.setCurrentText(mode)
            self.pitch_quality.blockSignals(False)

    def _on_pitch_quality(self, _index: int) -> None:
        from uvr6.tools import time_pitch as tp

        if getattr(self.pitch_quality, "retranslating", False):
            return
        self.ctx.binder.set_values(tp.pitch_mode_values(self.pitch_quality.currentText()), source=self.pitch_quality)
        self._refresh_rubberband_controls()

    def _on_rubberband_key(self, key: str, _value) -> None:
        if key in ("is_time_correction", "pitch_quality", "time_stretch_quality", "pitch_formant") or \
                key.startswith(("time_stretch_", "pitch_")):
            self._refresh_rubberband_controls()
            if self.current_tool in (c.TIME_STRETCH, c.CHANGE_PITCH):
                self._set_drawer_info(*self.engine_drawer_title(self.current_tool))

    def engine_drawer_title(self, tool: str) -> tuple[str, bool]:
        """The name on the drawer bar of Time Stretch or Change Pitch, and whether it is translated:
        the engine whose options the drawer holds. Signalsmith when it is the tool's Engine (the Rubber
        Band options are grayed then), Rubber Band otherwise. Stem-aware sends the drums through Rubber
        Band with these options whatever the Engine, so it stays Rubber Band there."""
        from uvr6.audio import signalsmith
        from uvr6.tools import time_pitch as tp

        settings = self.ctx.settings
        if signalsmith.chosen(settings, tp.engine_key(tool)) and not tp.is_stem_aware(settings, tool):
            return signalsmith.SIGNALSMITH, False        # a name, the same in every language
        return tr_noop("Rubber Band"), True

    def rubberband_options(self):
        """The options the chosen tool would run with now (uvr6.tools.time_pitch.rubberband_options)."""
        from uvr6.tools import time_pitch as tp

        tool = self.current_tool if self.current_tool in (c.TIME_STRETCH, c.CHANGE_PITCH) else c.TIME_STRETCH
        return tp.rubberband_options(self.ctx.settings, tool)

    def _refresh_rubberband_controls(self) -> dict:
        """Gray out the drawer's Rubber Band options that do nothing now, each with its reason on its
        Help Hint (uvr6.ui.rubberband_locks), and the Finer choice when the binary has no R3. Returns the
        grayed keys and their reasons."""
        from uvr6.ui import rubberband_locks

        from uvr6.tools import time_pitch as tp

        can_stems = None
        for box in (self.ts_quality, self.pitch_quality):
            rubberband_locks.gray_finer(box)
            can_stems = rubberband_locks.gray_stem_aware(box, can_stems)      # asked once for both boxes
        resample = not self.ctx.settings.is_time_correction
        grayed = rubberband_locks.apply(self.ctx, {
            "time_stretch_crispness": (self.ts_crispness, self.ts_crispness_box.label),
            "time_stretch_window": (self.ts_window, self.ts_window_box.label),
            "time_stretch_transients": (self.ts_transients, self.ts_transients_box.label),
        }, tp.rubberband_options(self.ctx.settings, c.TIME_STRETCH), stem_aware=tp.is_stem_aware(self.ctx.settings, c.TIME_STRETCH))
        grayed.update(rubberband_locks.apply(self.ctx, {
            "pitch_formant": (self.rb_formant, self.rb_formant_box.label),
            "pitch_crispness": (self.cp_crispness, self.cp_crispness_box.label),
            "pitch_window": (self.cp_window, self.cp_window_box.label),
        }, tp.rubberband_options(self.ctx.settings, c.CHANGE_PITCH), resample=resample,
            stem_aware=tp.is_stem_aware(self.ctx.settings, c.CHANGE_PITCH)))
        return grayed

    def _warm_rubberband_support(self) -> None:
        """Read which options the installed Rubber Band has off the GUI thread (it starts the binary
        once per session), then gray out what it lacks."""
        from uvr6.audio import pyrb
        from uvr6.ui.workers import FunctionWorker

        if pyrb.support_known() or getattr(self, "_rb_support_worker", None) is not None:
            return

        def done(_result) -> None:
            self._rb_support_worker = None
            self._refresh_rubberband_controls()

        worker = FunctionWorker(lambda: pyrb.supports_option("--fast"), self, on_done=done,
                                on_fail=lambda _m: done(None))
        self._rb_support_worker = worker
        QTimer.singleShot(400, worker.start)

    def _warm_key_tempo(self) -> None:
        """The beat tracker's code is loaded off the GUI thread while the user looks at the tool,
        so the first Key & Tempo run of the session does not start with seconds of
        numba loading. Once per process, and never while a window is animating its drawer."""
        from uvr6.audio import key_tempo as kt
        from uvr6.ui.workers import FunctionWorker

        if getattr(kt, "_warmed", False) or getattr(self, "_warm_worker", None) is not None:
            return

        def done(_result) -> None:
            self._warm_worker = None

        worker = FunctionWorker(kt.warm_up, self, on_done=done, on_fail=lambda _m: done(None))
        self._warm_worker = worker
        QTimer.singleShot(400, worker.start)     # after the tool's own rows have settled on screen

    def shutdown(self) -> None:
        """The window is closing: an analysis in flight finishes on its own, its result dropped."""
        if self._analysis_worker is not None:
            self._analysis_worker.detach()
            self._analysis_worker = None
        worker = getattr(self, "_warm_worker", None)
        if worker is not None:
            worker.detach()
            self._warm_worker = None
        worker = getattr(self, "_rb_support_worker", None)
        if worker is not None:
            worker.detach()
            self._rb_support_worker = None

    # --- two file inputs -----------------------------------------------------------------------
    @staticmethod
    def _load_pair_ranges(stored) -> list[list]:
        """The stored ranges as [[range or None, range or None], ...] (a range is (start, end))."""
        out: list[list] = []
        if not isinstance(stored, (list, tuple)):
            return out
        for pair in stored:
            sides: list = [None, None]
            if isinstance(pair, (list, tuple)):
                for side in range(min(2, len(pair))):
                    value = pair[side]
                    try:
                        start, end = float(value[0]), float(value[1])
                    except (TypeError, ValueError, IndexError, KeyError):
                        continue
                    if end > start >= 0.0:
                        sides[side] = (start, end)
            out.append(sides)
        return out

    def _store_pair_ranges(self) -> None:
        stored = [[list(r) if r else None for r in pair] for pair in self.pair_ranges]
        self.ctx.binder.set_value("dual_ranges", stored)
        self._refresh_file_rows()

    def pair_range(self, index: int, side: int):
        """The range of one side (0: the first file, 1: the second) of pair ``index``, or None."""
        if 0 <= index < len(self.pair_ranges):
            return self.pair_ranges[index][side]
        return None

    def set_pair_range(self, index: int, side: int, track_range) -> None:
        """Process only ``track_range`` ((start, end) seconds, None: the whole track) of that side of pair ``index``."""
        while len(self.pair_ranges) <= index:
            self.pair_ranges.append([None, None])
        value = None
        if track_range is not None:
            start, end = float(track_range[0]), float(track_range[1])
            if end > start:
                value = (max(0.0, start), end)
        self.pair_ranges[index][side] = value
        self._store_pair_ranges()

    def input_pair_ranges(self) -> list[tuple]:
        """(range of the first, range of the second) for every pair of ``input_pairs``, in order."""
        pairs = self.input_pairs()
        out = []
        for index in range(len(pairs)):
            sides = self.pair_ranges[index] if index < len(self.pair_ranges) else [None, None]
            out.append((sides[0], sides[1]))
        return out

    def open_track_dialog(self, is_primary: bool) -> None:
        """The track's window: its file, its waveform and its processing range. With a batch of pairs the
        ranges are per pair, so the batch window opens instead."""
        if len(self.pairs) > 1:
            self.batch_pairs_requested.emit()
            return
        from uvr6.ui.widgets.track_range import TrackDialog

        side = 0 if is_primary else 1
        path = self.ctx.settings.fileOneEntry_Full if is_primary else self.ctx.settings.fileTwoEntry_Full
        dialog = self._track_dialogs.get(is_primary)
        if dialog is None or not dialog.isVisible():
            if dialog is not None:
                # a closed track window is not kept for the session: each one would stay a child of the
                # main window with its waveform and its place on the theme's list
                try:
                    dialog.deleteLater()
                except RuntimeError:
                    pass
            dialog = TrackDialog(self.ctx, self.track_label(is_primary), path, self.pair_range(0, side), parent=self.window(),
                                 audio_filter=audio_file_filter())
            dialog.file_chosen.connect(lambda p, primary=is_primary: self.set_file(primary, p))
            dialog.range_changed.connect(lambda p, r, primary=is_primary: self._on_track_range(primary, p, r))
            self._track_dialogs[is_primary] = dialog
        else:
            dialog.set_path(path, self.pair_range(0, side), emit=False)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_track_range(self, is_primary: bool, path: str, track_range) -> None:
        current = self.ctx.settings.fileOneEntry_Full if is_primary else self.ctx.settings.fileTwoEntry_Full
        if path and path == current:
            self.set_pair_range(0, 0 if is_primary else 1, track_range)

    def track_label(self, is_primary: bool) -> str:
        """Track A / Track B for the track tools, Target / Reference for the others (untranslated)."""
        is_track = self.current_tool in TRACK_TOOLS
        if is_primary:
            return S.TRACK_A_MAIN_LABEL if is_track else S.FILE_ONE_MATCH_MAIN_LABEL
        return S.TRACK_B_MAIN_LABEL if is_track else S.FILE_TWO_MATCH_MAIN_LABEL

    def _on_file_dropped(self, is_primary: bool, paths: list) -> None:
        """A drop on a file row takes the first file the main window's input list would take. A folder,
        a picture or a text file is not a track: the row keeps its file and its range, and a queued
        batch stays."""
        from uvr6.inference.job import expand_input_paths

        accept_any = bool(getattr(self.ctx.settings, "is_accept_any_input", False))
        for path in paths:
            if os.path.isfile(path) and expand_input_paths([path], accept_any):
                self.set_file(is_primary, path)
                return
        if paths:
            self.message.emit(tr("That isn't an audio or video file, so the row was not changed. "
                                 "To add a folder of files, use Batch Pairs."))

    # --- the two rows as one drop place, and their batch lists -------------------------
    def pair_drop_target(self, pos, count: int):
        """Where ``count`` files dragged to ``pos`` (the files box's coordinates) would land: 0 (the first
        row), 1 (the second) or BOTH_ROWS. Two files between the rows (the gap and the inner quarter of
        each row next to it) go one to each row. Anywhere else the row under the pointer, or the
        nearer one, takes them all."""
        one, two = self.file_one.geometry(), self.file_two.geometry()
        y = pos.y()
        if count == 2 and one.top() + one.height() * 3 // 4 <= y <= two.top() + two.height() // 4:
            return BOTH_ROWS
        return 0 if y < (one.bottom() + two.top()) / 2 else 1

    def light_pair_rows(self, target) -> None:
        """The rows the dragged files would land in, lit (None: neither)."""
        for side, row in ((0, self.file_one), (1, self.file_two)):
            row.set_drop_lit(target == BOTH_ROWS or target == side)

    def drop_on_pair_rows(self, paths: list, target) -> None:
        """Two files between the rows: the first to the first row, the second to the second. Several on
        one row: all of them into that side's batch list. One: that row's file."""
        if target == BOTH_ROWS and len(paths) == 2:
            for is_primary, path in ((True, paths[0]), (False, paths[1])):
                self._on_file_dropped(is_primary, [path])
            return
        from uvr6.inference.job import expand_input_paths

        is_primary = target != 1
        accept_any = bool(getattr(self.ctx.settings, "is_accept_any_input", False))
        files = [p for p in paths if os.path.isfile(p) and expand_input_paths([p], accept_any)]
        if len(files) < 2:
            self._on_file_dropped(is_primary, paths)
            return
        self.set_side_batch(is_primary, files)
        if len(files) < len(paths):
            self.message.emit(tr("{0} dropped file(s) were left out. They aren't audio or video files.")
                              .format(len(paths) - len(files)))

    def batch_sides(self) -> tuple[list, list, list, list]:
        """The two sides as Batch Dual Processing shows them: (first files, second files, their ranges,
        their ranges). The batch of pairs is the one record. A pair may lack one file (a list longer than
        the other), and such pairs always come last, so the complete pairs are the batch's start."""
        if self.pairs:
            sides = []
            for side in (0, 1):
                paths = [p[side] for p in self.pairs if p[side]]
                sides.append(paths)
            ranges = [[self.pair_range(i, side) for i in range(len(sides[side]))] for side in (0, 1)]
            return sides[0], sides[1], ranges[0], ranges[1]
        s = self.ctx.settings
        one, two = s.fileOneEntry_Full or "", s.fileTwoEntry_Full or ""
        return ([one] if one else [], [two] if two else [],
                [self.pair_range(0, 0)] if one else [], [self.pair_range(0, 1)] if two else [])

    def set_batch_sides(self, left: list, right: list, left_ranges: list | None = None,
                        right_ranges: list | None = None) -> None:
        """Both sides at once (the batch window's Confirm, a drop of several files, a Clear): one file a
        side becomes the rows' files, more become the batch of pairs, unmatched files waiting at its end."""
        from itertools import zip_longest

        def kept(paths, ranges):
            ranges = list(ranges or [])
            out = [(p, ranges[i] if i < len(ranges) else None) for i, p in enumerate(paths or []) if p]
            return [p for p, _r in out], [r for _p, r in out]

        left, left_ranges = kept(left, left_ranges)
        right, right_ranges = kept(right, right_ranges)
        if max(len(left), len(right)) > 1:
            pairs = list(zip_longest(left, right, fillvalue=""))
            ranges = [[left_ranges[i] if i < len(left) else None, right_ranges[i] if i < len(right) else None]
                      for i in range(len(pairs))]
            self.set_pairs(pairs, ranges)
            return
        self.set_file(True, left[0] if left else "")
        self.set_file(False, right[0] if right else "")
        self.pair_ranges = [[left_ranges[0] if left else None, right_ranges[0] if right else None]]
        self._store_pair_ranges()
        self._refresh_keytempo_note()

    def set_side_batch(self, is_primary: bool, paths: list) -> None:
        """Several files for one side: that side's batch list becomes them, the other side stays."""
        left, right, left_ranges, right_ranges = self.batch_sides()
        if is_primary:
            left, left_ranges = list(paths), []
        else:
            right, right_ranges = list(paths), []
        self.set_batch_sides(left, right, left_ranges, right_ranges)

    def clear_side(self, is_primary: bool) -> None:
        """The path box's Clear: this side's file and its whole batch list are gone, the other side stays."""
        self.set_side_batch(is_primary, [])

    def dialog_pairs(self) -> list[tuple[str, str]]:
        """What Batch Dual Processing opens with: every pair, a missing file as "" (its Drop file here row)."""
        from itertools import zip_longest

        left, right, _lr, _rr = self.batch_sides()
        return list(zip_longest(left, right, fillvalue=""))

    def dialog_pair_ranges(self) -> list[list]:
        from itertools import zip_longest

        _l, _r, left_ranges, right_ranges = self.batch_sides()
        return [list(pair) for pair in zip_longest(left_ranges, right_ranges, fillvalue=None)]

    def set_file(self, is_primary: bool, path: str) -> None:
        key = "fileOneEntry_Full" if is_primary else "fileTwoEntry_Full"
        side = 0 if is_primary else 1
        if path != (self.ctx.settings.fileOneEntry_Full if is_primary else self.ctx.settings.fileTwoEntry_Full):
            (self.analysis_a if is_primary else self.analysis_b).clear()    # another track: its analysis is void
            if self.pair_ranges:
                self.pair_ranges[0][side] = None                             # and its range is void too
        self.ctx.binder.set_value(key, path)
        if self.pairs:
            self.pairs = []
            self.ctx.binder.set_value("DualBatch_inputPaths", [])
            self.pair_ranges = self.pair_ranges[:1]
        self._store_pair_ranges()
        self._refresh_keytempo_note()
        # the open track window follows its row: showing the file from before, a range set in it
        # would be dropped because its file is not the row's
        dialog = self._track_dialogs.get(is_primary)
        try:
            if dialog is not None and path and dialog.isVisible() and dialog.path() != path:
                dialog.set_path(path, None, emit=False)
        except RuntimeError:
            pass

    def select_file(self, is_primary: bool) -> None:
        from uvr6.ui import folder_wake

        start = folder_wake.ready(self.ctx.settings.lastDir or "")
        path, _ = QFileDialog.getOpenFileName(self, tr("Select Audio File"), start, audio_file_filter())
        if path:
            self.ctx.binder.set_value("lastDir", os.path.dirname(path))
            self.set_file(is_primary, path)

    def _open_file_folder(self, is_primary: bool) -> None:
        from uvr6.platform import open_path

        path = self.ctx.settings.fileOneEntry_Full if is_primary else self.ctx.settings.fileTwoEntry_Full
        if path and os.path.isfile(path):
            open_path(os.path.dirname(path))
        else:
            self.message.emit(tr("No valid input files were selected."))

    def set_pairs(self, pairs: list[tuple[str, str]], ranges: list | None = None) -> None:
        """The batch of pairs (and their ranges, aligned with them; None keeps none)."""
        before = self.input_pairs()
        self.pairs = [tuple(p) for p in pairs]
        self.ctx.binder.set_value("DualBatch_inputPaths", [list(p) for p in self.pairs])
        if self.pairs:
            self.ctx.binder.set_value("fileOneEntry_Full", self.pairs[0][0])
            self.ctx.binder.set_value("fileTwoEntry_Full", self.pairs[0][1])
        if not before or not self.pairs or tuple(before[0]) != tuple(self.pairs[0]):
            self.analysis_a.clear()
            self.analysis_b.clear()
        self.pair_ranges = self._load_pair_ranges(ranges) if ranges is not None else []
        while len(self.pair_ranges) < len(self.pairs):
            self.pair_ranges.append([None, None])
        self.pair_ranges = self.pair_ranges[:max(1, len(self.pairs))]
        self._store_pair_ranges()
        self._refresh_keytempo_note()

    def _refresh_file_rows(self) -> None:
        from uvr6.ui.widgets.track_range import describe_track

        s = self.ctx.settings
        cache = self.ctx.waveform_cache() if hasattr(self.ctx, "waveform_cache") else None
        if len(self.pairs) > 1:
            ranged = sum(1 for pair in self.pair_ranges[:len(self.pairs)] for r in pair if r)
            # each row says what its own side holds, as the other input rows do: a side may hold more
            # files than the other, the unmatched ones wait for a partner
            for row, side in ((self.file_one, 0), (self.file_two, 1)):
                names = [p[side] for p in self.pairs if p[side]]
                if len(names) > 1:
                    text = tr("{0} files selected  ({1}, ...)").format(len(names), os.path.basename(names[0]))
                else:
                    text = describe_track(names[0], self.pair_range(0, side), None) if names else ""
                row.set_text(text)
            queued = tr("{0} pairs queued").format(len(self.input_pairs()))
            if ranged:
                queued += "   " + tr("{0} with a range").format(ranged)
            self.pairs_label.setText(queued)
        else:
            for row, path, side in ((self.file_one, s.fileOneEntry_Full, 0), (self.file_two, s.fileTwoEntry_Full, 1)):
                duration = cache.duration(path) if (cache is not None and path) else None
                row.set_text(describe_track(path or "", self.pair_range(0, side), duration))
            self.pairs_label.setText("")
        self.pairs_label.setVisible(bool(self.pairs_label.text()))
        self._refresh_pair_visible()

    def _refresh_pair_visible(self) -> None:
        """The row under the two files shows only while it holds something: Analyze Both (Key & Tempo
        Match), the queued pairs or a note. The batch link is the tall button beside the rows."""
        holds = (not self.analyze_button.isHidden() or bool(self.pairs_label.text()) or bool(self.note.text()))
        self.pair_row.setVisible(holds)

    def input_pairs(self) -> list[tuple[str, str]]:
        """What a two file tool should process: the batch pairs, or the two chosen files. A pair still
        missing a file (one batch list longer than the other) is left out, as Batch Dual Processing says."""
        if self.pairs:
            return [p for p in self.pairs if p[0] and p[1]]
        s = self.ctx.settings
        if s.fileOneEntry_Full and s.fileTwoEntry_Full:
            return [(s.fileOneEntry_Full, s.fileTwoEntry_Full)]
        return []

    # --- Apollo model -----------------------------------------------------------------------------
    @property
    def model_arch(self) -> str:
        """The architecture folder the picker lists for the chosen tool (Apollo unless the tool says)."""
        return MODEL_TOOLS.get(self.current_tool, c.APOLLO_TYPE)

    def refresh_models(self) -> None:
        """The picker lists the tool's installed models and shows the one its setting names. A saved
        model that is no longer installed leaves the picker on Choose Model, and the setting follows
        it, so Start asks for a model instead of running one the window does not show."""
        arch = self.model_arch
        setting = MODEL_SETTING.get(self.current_tool, "apollo_model")
        names = self.ctx.registry.display_names(arch)
        saved = getattr(self.ctx.settings, setting)
        # each model with its network tag, as the Separation list
        from uvr6.models.families import resolve_family

        badge = resolve_family(arch).badge
        self.model_combo.set_models(names, self.model_actions(), current=saved, families={n: badge for n in names},
                                    locked=self._gated_rows(arch, names))
        shown = self.model_combo.current_model()
        self._on_model_selected(shown, persist=shown != saved, quiet=True)

    def _gated_rows(self, arch: str, names: list) -> dict:
        """The models of ``arch`` UVR can't download (their makers ask for a sign-in) and that are not
        installed: grayed out in the list with their tag, chosen they show how to get them (the
        Audio to MIDI tool's MuScriptor). A catalog that can't be read lists none."""
        from uvr6.models.model_catalog import GATED_ARCHS
        from uvr6.ui.dialogs.gated_model import SIGN_IN_FIRST

        self._gated = {}
        if arch not in GATED_ARCHS or arch != c.MIDI_TYPE:
            return {}           # only the Audio to MIDI tool lists such a model: the other tools read nothing
        try:
            from uvr6.models.catalog import gated_offline

            for entry in gated_offline(self.ctx.paths, arch):
                if entry.display_name not in names and not entry.is_installed(self.ctx.paths):
                    self._gated[entry.display_name] = entry
        except Exception:  # noqa: BLE001 (the installed models are listed whatever the catalog holds)
            import logging

            logging.getLogger(__name__).warning("the models behind a sign-in were not listed", exc_info=True)
            self._gated = {}
        return {name: SIGN_IN_FIRST for name in self._gated}

    def gated_entry(self, name: str):
        """The catalog entry of a grayed out model of the list (None for any other name)."""
        return getattr(self, "_gated", {}).get(name)

    def reload_from_settings(self) -> None:
        """The two files and the batch of pairs as the settings hold them now (after a preset or a
        reset wrote them directly). Pairs that are gone take their ranges and analyses with them."""
        s = self.ctx.settings
        self.pairs = [tuple(p) for p in (s.DualBatch_inputPaths or []) if isinstance(p, (list, tuple)) and len(p) == 2]
        if not self.input_pairs():
            self.analysis_a.clear()
            self.analysis_b.clear()
            if any(side for pair in self.pair_ranges for side in pair):
                self.pair_ranges = []
                self.ctx.binder.set_value("dual_ranges", [])
        self._refresh_file_rows()
        self._refresh_keytempo_note()
        # Change Pitch's Quality box reads two keys, so the binder cannot refresh it by itself
        self._sync_pitch_quality()
        self._refresh_rubberband_controls()

    def _on_model_selected(self, name: str, persist: bool = True, quiet: bool | None = None) -> None:
        setting = MODEL_SETTING.get(self.current_tool, "apollo_model")
        if persist:
            self.ctx.binder.set_value(setting, name)
        win = self.window()
        if setting == "apollo_model" and hasattr(win, "describe_apollo_model"):
            # an unrecognized model's setup is offered when the user chooses it, not at every refresh
            win.describe_apollo_model(self, name, quiet=not persist if quiet is None else quiet)
        else:
            self.apply_model_info(None)

    def apply_model_info(self, info: dict | None) -> None:
        """Nothing in the grid depends on the Apollo model, the window handles unknown models."""

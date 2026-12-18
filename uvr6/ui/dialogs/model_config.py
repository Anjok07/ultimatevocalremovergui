"""Define or edit a model's settings (UVR5 pop_up_vr_param, pop_up_mdx_model,
pop_up_mdx_c_param). Opened when a model's hash is unknown, from "Install
Model" and from "Edit Model Config". Writes the same {hash}.json UVR5 wrote.

The dialog returns the parameter dict through `result_params`, or None.
"""
from __future__ import annotations

import logging
import math
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QStackedWidget, QVBoxLayout,
    QWidget,
)

from uvr6 import constants as c
from uvr6.ui import strings as S
from uvr6.ui import theme
from uvr6.ui.context import UIContext
from uvr6.ui.i18n import tr, tr_noop
from uvr6.ui.widgets.common import OptionCombo, hint_label, title_label
from uvr6.ui.widgets.numeric import number_box

log = logging.getLogger(__name__)

# the two rows of the MDX-Net family box (shown through tr, the box is read by its index)
MDX_CLASSIC = tr_noop("MDX-Net (ONNX / .ckpt)")
MDX_YAML = tr_noop("MDX23C, Roformer, SCNet, Bandit (yaml config)")


def _probe_vr_file(model_path: str) -> dict:
    """What the weights of a VR .pth say: a vocal-remover v6 network reports its version, complex
    flag and n_fft; a v5 network reports nothing (its capacity comes from the file size or the user)."""
    try:
        from uvr6.archs.vr_network.nets_v6 import describe_state_dict
        from uvr6.inference.checkpoint import load_checkpoint

        state = load_checkpoint(model_path, map_location="cpu")
        v6 = describe_state_dict(state) if isinstance(state, dict) else None
        if v6:
            return {"vr_version": 6, **v6}
        # a v5 network: what its layers say about its settings (uvr6.models.vr_guess), kept under a
        # key of its own so the v6 check of the callers ("is there a vr_version") is unaffected
        from uvr6.models.vr_guess import read_weights

        read = read_weights(state) if isinstance(state, dict) else None
        return {"v5_read": read} if read else {}
    except Exception as e:
        log.debug("could not probe %s: %s", model_path, e)
        return {}


def _probe_mdx_file(model_path: str) -> dict:
    """Read dim_f, dim_t, n_fft and the stem from the model file when it carries them."""
    info: dict = {}
    try:
        if model_path.endswith(c.ONNX):
            import onnx

            model = onnx.load(model_path, load_external_data=False)
            shape = [[d.dim_value for d in i.type.tensor_type.shape.dim] for i in model.graph.input][0]
            info = {"dim_f": shape[2], "dim_t": int(math.log(shape[3], 2)), "n_fft": 6144}
        elif model_path.endswith(c.CKPT):
            from uvr6.inference.checkpoint import load_checkpoint

            params = load_checkpoint(model_path, map_location="cpu", weights_only=False)
            if isinstance(params, dict) and "hyper_parameters" in params:
                hp = params["hyper_parameters"]
                info = {"dim_f": hp["dim_f"], "dim_t": int(math.log(hp["dim_t"], 2)), "n_fft": hp["n_fft"], "is_ckpt": True}
                target = str(hp.get("target_name", "")).lower()
                for stem in c.STEM_SET_MENU:
                    if target == stem.lower():
                        info["primary_stem"] = c.INST_STEM if target == c.OTHER_STEM.lower() else stem
            else:
                info = {"is_yaml_model": True}
    except Exception as e:
        log.debug("could not probe %s: %s", model_path, e)
    return info


def _probe_denoiser_nfft(model_path: str) -> int:
    """The STFT size a historical denoiser checkpoint implies (0 when the file cannot be read)."""
    try:
        from uvr6.archs.historical_denoiser import describe_state_dict
        from uvr6.inference.checkpoint import load_checkpoint

        state = load_checkpoint(model_path, map_location="cpu")
        return describe_state_dict(state).n_fft if isinstance(state, dict) else 0
    except Exception:
        return 0


def _as_int(value, fallback: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return fallback


def _as_float(value, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if number == number else fallback


STEM_NAME_RULE_TEXT = tr_noop("A stem name can only use letters, in up to three words, for example Lead Vocals. "
                              "Please change it and try again.")


# Reading an unknown VR model's settings from its file (uvr6.models.vr_guess).
# Off by default. Off, the window asks exactly as UVR5 did.
VR_GUESS_FROM_FILE = False

VR_READ_51_TEXT = tr_noop("UVR read the model file: this is a VR 5.1 model with Out Channels {nout} and {nout_lstm}, "
                          "so those are filled in.")
VR_ONE_FITS_TEXT = tr_noop('Only the "{param}" parameters fit it, so they are selected. You only need to choose the '
                           "Primary Stem.")
VR_GUESS_51_TEXT = tr_noop('Only the parameters that fit it are listed. "{param}" is the most common of them, so it is '
                           "selected as a guess. If the model sounds wrong, change it here and try the next one.")
VR_NONE_FIT_TEXT = tr_noop("None of UVR's parameter sets fit it. This model needs a parameter file from its author.")
VR_GUESS_OLD_TEXT = tr_noop('This model file does not say which parameters it needs. "{param}" is the most common set, so '
                            "it is selected as a guess. If the model sounds wrong, change it here and try another one, or "
                            "ask the model's author.")


class ModelConfigDialog(QDialog):
    def __init__(self, ctx: UIContext, arch: str, model_hash: str, model_path: str, found_settings: dict | None = None,
                 parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.arch = arch
        self.model_hash = model_hash
        self.model_path = model_path
        self.found = dict(found_settings or {})
        self.result_params: dict | None = None
        self.setWindowTitle(tr("Model Settings"))
        self.setMinimumWidth(theme.pixel(520))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(theme.pixel(20), theme.pixel(16), theme.pixel(20), theme.pixel(16))
        layout.setSpacing(theme.current().row_gap)
        layout.addWidget(title_label("Model Settings"))
        layout.addWidget(hint_label(tr("{name}\nHash: {model_hash}").format(name=os.path.basename(model_path), model_hash=model_hash),
                                    translate=False))

        if arch == c.VR_ARCH_TYPE:
            layout.addWidget(self._build_vr())
        elif arch == c.APOLLO_TYPE:
            layout.addWidget(self._build_apollo())
        elif arch == c.MEDLEYVOX_TYPE:
            layout.addWidget(self._build_medleyvox())
        elif arch == c.HISTORICAL_DENOISER_TYPE:
            layout.addWidget(self._build_historical_denoiser())
        elif arch == c.UNIVERSR_TYPE:
            layout.addWidget(self._build_universr())
        elif arch == c.AUDIOSR_TYPE:
            layout.addWidget(self._build_audiosr())
        elif arch == c.MIDI_TYPE:
            layout.addWidget(self._build_midi())
        else:
            layout.addWidget(self._build_mdx())

        # the model's Pre-process Model choice (uvr6.models.preproc_choice), stored on Save
        from uvr6.models import preproc_choice

        self.pre_proc_choice = None
        if preproc_choice.has_choice(arch):
            from uvr6.ui.dialogs.install_model import PreProcChoiceRow

            self.pre_proc_choice = PreProcChoiceRow(ctx, auto_save=False)
            self.pre_proc_choice.set_model(arch, preproc_choice.model_key(model_path))
            layout.addWidget(self.pre_proc_choice)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # --- stem picker with "Input Stem Name" -----------------------------------------------
    def _stem_picker(self, form: QFormLayout, current: str | None) -> tuple[OptionCombo, QLineEdit]:
        combo = OptionCombo(list(c.STEM_SET_MENU) + [c.INPUT_STEM_NAME])
        custom = QLineEdit()
        custom.setPlaceholderText(tr("Custom stem name"))
        custom.setVisible(False)
        if current and current in c.STEM_SET_MENU:
            combo.setCurrentText(current)
        elif current:
            combo.setCurrentText(c.INPUT_STEM_NAME)
            custom.setText(current)
            custom.setVisible(True)
        combo.currentTextChanged.connect(lambda _t: custom.setVisible(combo.currentText() == c.INPUT_STEM_NAME))
        form.addRow(QLabel(tr("Primary Stem")), combo)
        form.addRow(QLabel(""), custom)
        return combo, custom

    @staticmethod
    def _stem_value(combo: OptionCombo, custom: QLineEdit) -> str:
        """The chosen stem, or the typed one. A typed name is checked as UVR5 checked it
        (REG_INPUT_STEM_NAME): letters only, at most three words, so "AC/DC" or "..\\x" never reaches
        an output file name."""
        if combo.currentText() == c.INPUT_STEM_NAME:
            typed = custom.text().strip()
            if typed and not c.is_valid_input(c.REG_INPUT_STEM_NAME, typed):
                raise ValueError(tr(STEM_NAME_RULE_TEXT))
            return typed
        return combo.currentText()

    def _karaoke_rows(self, form: QFormLayout) -> None:
        self.karaoke = QCheckBox(tr("Karaoke model (removes lead vocals, keeps backing)"))
        self.karaoke.setChecked(bool(self.found.get(c.IS_KARAOKEE, False)))
        self.bv = QCheckBox(tr("Backing vocal model"))
        self.bv.setChecked(bool(self.found.get(c.IS_BV_MODEL, False)))
        self.bv_rebalance = OptionCombo([str(v) for v in c.BALANCE_VALUES])
        self.bv_rebalance.setCurrentText(str(self.found.get(c.IS_BV_MODEL_REBAL, 0)))
        form.addRow(self.karaoke)
        form.addRow(self.bv)
        form.addRow(QLabel(tr("Backing vocal rebalance")), self.bv_rebalance)

    # --- VR -----------------------------------------------------------------------------------
    def _build_vr(self) -> QWidget:
        self.vr6 = _probe_vr_file(self.model_path)
        v5_read = self.vr6.pop("v5_read", None)
        if not self.vr6 and str(self.found.get("vr_version", "")) == "6":
            self.vr6 = {"vr_version": 6}
        box = QGroupBox(tr("VR ARCHITECTURE v6") if self.vr6 else tr("VR ARCHITECTURE"))
        form = QFormLayout(box)
        params_dir = self.ctx.paths.vr_modelparams_dir
        names = sorted(p.stem for p in params_dir.glob("*.json"))
        # a model UVR does not know: what its own file says is filled in, and the rest is offered as
        # a guess that is called one. A model that already has settings keeps them.
        self.vr_guess = None
        if VR_GUESS_FROM_FILE and v5_read and not self.vr6 and "vr_model_param" not in self.found:
            from uvr6.models.vr_guess import guess_from

            self.vr_guess = guess_from(v5_read, str(params_dir), getattr(self.ctx.metadata, "vr_table", None))
        if self.vr_guess is not None and self.vr_guess.is_51:
            if self.vr_guess.choices:
                names = list(self.vr_guess.choices)
            self.found.setdefault("nout", self.vr_guess.nout)
            self.found.setdefault("nout_lstm", self.vr_guess.nout_lstm)
        self.vr_param = OptionCombo(names)
        guessed = self.vr_guess.param if self.vr_guess is not None else "4band_v3"
        self.vr_param.setCurrentText(str(self.found.get("vr_model_param", guessed)))
        if self.vr6:
            # a v6 network: the weights say complex or magnitude, the window and the capacity. The two
            # values they cannot say are asked here (tsurumeso's inference.py takes them as arguments);
            # the parameter file of the v5 models does not apply and is not shown
            self._build_vr6_rows(form)
        else:
            if self.vr_guess is not None:
                self.vr_guess_note = hint_label(self.vr_guess_text(), translate=False)
                form.addRow(self.vr_guess_note)
            form.addRow(QLabel(tr("Model Parameters")), self.vr_param)
            self.ctx.hints.add(self.vr_param, S.VR_MODEL_PARAM_HELP)
        self.stem_combo, self.stem_custom = self._stem_picker(form, self.found.get("primary_stem", c.VOCAL_STEM))
        self.is_51 = QCheckBox(tr(S.VR_51_MODEL_TEXT))
        self.is_51.setChecked("nout" in self.found)
        if self.vr6:
            self.is_51.setEnabled(False)
        self.nout = number_box(1, 512, presets=(16, 32, 48, 64, 128))
        self.nout.setValue(_as_int(self.found.get("nout", 32), 32))
        self.nout_lstm = number_box(1, 1024, presets=(64, 128, 256, 512))
        self.nout_lstm.setValue(_as_int(self.found.get("nout_lstm", 128), 128))
        form.addRow(self.is_51)
        form.addRow(QLabel(tr("Out Channels")), self.nout)
        form.addRow(QLabel(tr("Out Channels (LSTM layer)")), self.nout_lstm)
        for w in (self.nout, self.nout_lstm):
            w.setEnabled(self.is_51.isChecked())
        self.is_51.toggled.connect(lambda on: [w.setEnabled(on) for w in (self.nout, self.nout_lstm)])
        if self.vr6:
            for w in (self.is_51, self.nout, self.nout_lstm):
                w.hide()
            form.labelForField(self.nout).hide()
            form.labelForField(self.nout_lstm).hide()
        self._karaoke_rows(form)
        return box

    def vr_guess_text(self) -> str:
        """What was read from an unknown VR model's file and what is only a guess, in plain words."""
        found = self.vr_guess
        if found is None:
            return ""
        if not found.is_51:
            return tr(VR_GUESS_OLD_TEXT).format(param=found.param)
        read = tr(VR_READ_51_TEXT).format(nout=found.nout, nout_lstm=found.nout_lstm)
        if not found.fits:
            return read + " " + tr(VR_NONE_FIT_TEXT)
        if found.certain:
            return read + " " + tr(VR_ONE_FITS_TEXT).format(param=found.param)
        return read + " " + tr(VR_GUESS_51_TEXT).format(param=found.param)

    VR6_SAMPLE_RATES = (44100, 48000, 32000)

    def _build_vr6_rows(self, form: QFormLayout) -> None:
        """What the weights of a v6 model said, then the hop length and the sample rate they cannot say."""
        n_fft = _as_int(self.vr6.get("n_fft"), 0)
        kind_text = tr("complex") if self.vr6.get("is_complex") else tr("magnitude")
        facts = tr("Read from the weights: {0} model, window {1}, capacity {2}/{3}.").format(
            kind_text, n_fft or "?", self.vr6.get("nout", "?"), self.vr6.get("nout_lstm", "?"))
        form.addRow(hint_label(facts, translate=False))
        hops = [str(n_fft // d) for d in (2, 4, 8) if n_fft and n_fft // d > 0] or ["1024"]
        self.vr6_hop = OptionCombo(hops, editable=True)
        found_hop = _as_int(self.found.get("vr6_hop_length"), 0)
        self.vr6_hop.setCurrentText(str(found_hop if found_hop > 0 else hops[0]))
        form.addRow(QLabel(tr("Hop Length")), self.vr6_hop)
        self.ctx.hints.topic(self.vr6_hop, "vr6_hop_length")
        self.vr6_sr = OptionCombo([str(r) for r in self.VR6_SAMPLE_RATES], editable=True)
        found_sr = _as_int(self.found.get("vr6_sample_rate"), 0)
        self.vr6_sr.setCurrentText(str(found_sr if found_sr > 0 else self.VR6_SAMPLE_RATES[0]))
        form.addRow(QLabel(tr("Sample Rate")), self.vr6_sr)
        self.ctx.hints.topic(self.vr6_sr, "vr6_sample_rate")

    def _vr6_values(self) -> tuple:
        """(hop length, sample rate) from the v6 rows, checked: the hop a positive number no larger
        than the window, the rate a positive number."""
        n_fft = _as_int(self.vr6.get("n_fft"), 0)
        hop = _as_int(self.vr6_hop.currentText(), 0)
        if hop <= 0 or (n_fft and hop > n_fft):
            raise ValueError(tr("The hop length must be a whole number between 1 and the window ({0}).").format(n_fft or "?"))
        sr = _as_int(self.vr6_sr.currentText(), 0)
        if sr < 8000:
            raise ValueError(tr("The sample rate must be a whole number of hertz (44100 is the usual value)."))
        return hop, sr

    def _vr6_param_name(self, hop: int, sr: int) -> str:
        """The v5 style parameter file recorded beside a v6 model's own settings (older code reads
        it): the one band file matching the rate, window and hop when there is one, else the one
        matching the window, else the 44.1 kHz 2048 file."""
        import json as _json

        n_fft = _as_int(self.vr6.get("n_fft"), 0)
        params_dir = self.ctx.paths.vr_modelparams_dir
        by_window = []
        for p in sorted(params_dir.glob("1band_*.json")):
            try:
                data = _json.loads(p.read_text(encoding="utf-8"))
                band = data["band"]["1"] if "1" in data["band"] else data["band"][1]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if int(band.get("n_fft", 0)) != n_fft:
                continue
            if int(data.get("sr", 0)) == sr and int(band.get("hl", 0)) == hop:
                return p.stem
            by_window.append(p.stem)
        if by_window:
            return by_window[0]
        return self.vr_param.currentText() or "1band_sr44100_hl1024"

    # --- MDX -----------------------------------------------------------------------------------
    def _build_mdx(self) -> QWidget:
        box = QGroupBox(tr("MDX-NET"))
        layout = QVBoxLayout(box)
        probe = _probe_mdx_file(self.model_path)
        self.kind = OptionCombo([tr(MDX_CLASSIC), tr(MDX_YAML)])
        layout.addWidget(QLabel(tr("Model Family")))
        layout.addWidget(self.kind)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        classic = QWidget()
        form = QFormLayout(classic)
        self.n_fft = number_box(256, 65536, presets=(2048, 4096, 5120, 6144, 7680, 8192, 12288, 16384))
        self.n_fft.setValue(_as_int(self.found.get("mdx_n_fft_scale_set", probe.get("n_fft", 6144)), 6144))
        self.dim_f = number_box(32, 16384, presets=(1024, 2048, 3072, 4096))
        self.dim_f.setValue(_as_int(self.found.get("mdx_dim_f_set", probe.get("dim_f", 2048)), 2048))
        self.dim_t = number_box(1, 16, presets=tuple(range(1, 17)))
        self.dim_t.setValue(_as_int(self.found.get("mdx_dim_t_set", probe.get("dim_t", 8)), 8))
        self.compensate = number_box(0.001, 100.0, decimals=3, presets=(1.0, 1.009, 1.01, 1.022, 1.03, 1.035, 1.04, 1.05, 1.08, 1.1))
        self.compensate.setValue(_as_float(self.found.get("compensate", 1.035), 1.035))
        form.addRow(QLabel(tr("N_FFT Scale")), self.n_fft)
        form.addRow(QLabel("Dim_f"), self.dim_f)
        form.addRow(QLabel("Dim_t"), self.dim_t)
        form.addRow(QLabel(tr("Volume Compensation")), self.compensate)
        self.ctx.hints.add(self.n_fft, S.MDX_N_FFT_SCALE_SET_HELP)
        self.ctx.hints.add(self.compensate, S.COMPENSATE_HELP)
        self.stem_combo, self.stem_custom = self._stem_picker(form, self.found.get("primary_stem", probe.get("primary_stem", c.VOCAL_STEM)))
        self._karaoke_rows(form)
        self.stack.addWidget(classic)

        yaml_page = QWidget()
        yform = QFormLayout(yaml_page)
        self.config_yaml = OptionCombo(self.ctx.metadata.list_mdx_c_configs())
        # a model with no config yet starts on none: the first yaml of the list stood there before
        # (BS_Inst_EXP_VRL.yaml, a BS-Roformer's), and a Save that only set the type paired a
        # Mel-Band checkpoint with it without a word, which a screen reader user could not see
        # (17 December 2026). Save asks for a choice
        self.config_yaml.setPlaceholderText(tr("Choose the model's config"))
        self.config_yaml.setCurrentIndex(-1)
        self.config_yaml.setCurrentText(str(self.found.get("config_yaml", "")))
        from uvr6.inference import variants as V

        types = tuple(c.SET_MODEL_TYPE_MENU) + V.community_kinds()
        self.model_type = OptionCombo(types)
        # what the model has is shown and, unless the user changes it, saved as it was: a type the
        # menu lacks is added rather than read as MDX23C, and a Roformer the tables record by
        # is_roformer alone (no model_type, as UVR5 left it) shows the type the backend works out
        # from its yaml (so a BS-Roformer is not saved as an MDX23C)
        shown = str(self.found.get("model_type") or self._implied_model_type())
        if shown not in types:
            self.model_type.addItem(shown)
        self.model_type.setCurrentText(shown)
        self._shown_model_type = shown
        yform.addRow(QLabel(tr("Config (yaml)")), self.config_yaml)
        yform.addRow(QLabel(tr("Model Type")), self.model_type)
        yform.addRow(hint_label("Configs live in models/MDX_Net_Models/model_data/mdx_c_configs. "
                                "Drop a new yaml there and reopen this dialog to pick it."))
        self.yaml_karaoke = QCheckBox(tr("Karaoke model"))
        self.yaml_karaoke.setChecked(bool(self.found.get(c.IS_KARAOKEE, False)))
        yform.addRow(self.yaml_karaoke)
        self.stack.addWidget(yaml_page)

        is_yaml = "config_yaml" in self.found or probe.get("is_yaml_model") or (
            self.model_path.endswith(c.CKPT) and not probe.get("is_ckpt"))
        self.kind.setCurrentIndex(1 if is_yaml else 0)
        self.stack.setCurrentIndex(1 if is_yaml else 0)
        self.kind.currentIndexChanged.connect(self.stack.setCurrentIndex)
        return box

    def _implied_model_type(self) -> str:
        """The model type a yaml model without one runs as: a Roformer is BS or Mel-Band by its yaml
        (``F.roformer_variant``, the rule of ``variants.legacy_for``), anything else MDX23C."""
        if not self.found.get("is_roformer"):
            return c.MDX23C_MODEL_TYPE
        from uvr6.models import families as F

        section = None
        try:
            from uvr6.models.metadata import load_yaml_config

            path = self.ctx.metadata.mdx_c_config_path(str(self.found.get("config_yaml", "")))
            config = load_yaml_config(path, is_get_dict=True) if path.is_file() else None
            section = config.get("model") if isinstance(config, dict) else None
        except Exception as e:
            log.debug("could not read the yaml of %s: %s", self.model_path, e)
        variant = F.roformer_variant(section if hasattr(section, "keys") else None)
        return c.MELRO_MODEL_TYPE if variant == F.MEL_ROFORMER else c.BSRO_MODEL_TYPE

    # --- Apollo ----------------------------------------------------------------------------------
    def _build_apollo(self) -> QWidget:
        box = QGroupBox(tr("APOLLO"))
        form = QFormLayout(box)
        folder = self.ctx.paths.apollo_config_dir
        names = sorted(p.name for p in folder.glob("*.yaml")) if folder.is_dir() else []
        self.apollo_yaml = OptionCombo(names)
        self.apollo_yaml.setCurrentText(str(self.found.get("config_yaml", "")))
        form.addRow(QLabel(tr("Config (yaml)")), self.apollo_yaml)
        return box

    def _build_medleyvox(self) -> QWidget:
        """A MedleyVox model's one setting: which json (the repository's ``{target}.json``) describes it."""
        box = QGroupBox(tr("MEDLEYVOX"))
        form = QFormLayout(box)
        folder = self.ctx.paths.medleyvox_config_dir
        names = sorted(p.name for p in folder.glob("*.json")) if folder.is_dir() else []
        self.medleyvox_json = OptionCombo(names)
        self.medleyvox_json.setCurrentText(str(self.found.get("config_yaml", "")))
        form.addRow(QLabel(tr("Config (json)")), self.medleyvox_json)
        return box

    def _build_universr(self) -> QWidget:
        """A UniverSR model's one setting: which yaml (the repository's ``config.yaml``) describes it."""
        box = QGroupBox(tr("UNIVERSR"))
        form = QFormLayout(box)
        folder = self.ctx.paths.universr_config_dir
        names = sorted(p.name for p in folder.glob("*.yaml")) if folder.is_dir() else []
        self.universr_yaml = OptionCombo(names)
        self.universr_yaml.setCurrentText(str(self.found.get("config_yaml", "")))
        form.addRow(QLabel(tr("Config (yaml)")), self.universr_yaml)
        return box

    def _build_historical_denoiser(self) -> QWidget:
        """A historical denoiser's one setting: the sample rate its weights cannot say, proposed from
        the STFT size they do say."""
        from uvr6.inference.historical_denoiser_model_data import SAMPLE_RATE_KEY, sample_rate_for_nfft

        box = QGroupBox(tr("HISTORICAL DENOISER"))
        form = QFormLayout(box)
        n_fft = _probe_denoiser_nfft(self.model_path)
        if n_fft:
            form.addRow(hint_label(tr("Read from the weights: STFT {0} points, hop {1}.").format(n_fft, n_fft // 4), translate=False))
        rates = [str(r) for r in c.HISTORICAL_DENOISER_RATES]
        self.denoiser_rate = OptionCombo(rates, editable=True)
        found_rate = _as_int(self.found.get(SAMPLE_RATE_KEY), 0)
        self.denoiser_rate.setCurrentText(str(found_rate if found_rate > 0 else sample_rate_for_nfft(n_fft or 1024)))
        form.addRow(QLabel(tr("Sample Rate")), self.denoiser_rate)
        self.ctx.hints.topic(self.denoiser_rate, "historical_denoiser_sample_rate")
        return box

    def _build_audiosr(self) -> QWidget:
        """An AudioSR checkpoint has no per model settings: the weights say everything, the record
        only names the published variant."""
        box = QGroupBox(tr("AUDIOSR"))
        form = QFormLayout(box)
        variant = str(self.found.get("audiosr_variant", "unknown"))
        form.addRow(QLabel(tr("Published model")), QLabel(variant))
        form.addRow(hint_label(tr("The network is read from the weights. The DDIM steps, the guidance scale, the seed, the cutoff "
                                  "and the stereo handling are the Upscale Audio tool's own controls."), translate=False))
        return box

    def _midi_record(self) -> dict:
        """A transcription model's record: what was saved for it, with what the file itself says
        for anything the record lacks (read from the header, no tensor is loaded)."""
        from uvr6.models import families as F
        from uvr6.models import installer as I

        read = I.read_muscriptor_file(self.model_path) or {}
        return {F.MIDI_NETWORK_KEY: I.KIND_MUSCRIPTOR, **read, **self.found}

    def _build_midi(self) -> QWidget:
        """A transcription model has no per model settings: the weights say everything, the record
        only names the network and its size."""
        from uvr6.models import families as F
        from uvr6.models import installer as I

        box = QGroupBox(tr("MIDI"))
        form = QFormLayout(box)
        record = self._midi_record()
        form.addRow(QLabel(tr("Network")), QLabel(str(record.get(F.MIDI_NETWORK_KEY, ""))))
        size = I.MUSCRIPTOR_SIZES.get(_as_int(record.get("dim"), 0))
        if size:
            form.addRow(QLabel(tr("Size")), QLabel(tr(size)))
        form.addRow(hint_label(tr("The network is read from the weights, so there is nothing to set here. What gets written "
                                  "to the MIDI file is chosen in the Audio to MIDI tool."), translate=False))
        return box

    # --- result -------------------------------------------------------------------------------------
    def _accept(self) -> None:
        try:
            self.result_params = self._collect()
        except ValueError as e:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, tr("Model Settings"), str(e))
            return
        self.ctx.metadata.save_override(self.arch, self.model_hash, self.result_params)
        if self.pre_proc_choice is not None:
            self.pre_proc_choice.save()
        self.accept()

    def _collect(self) -> dict:
        # every result starts from the settings the model had and changes only what the form edits:
        # a key the form has no control for (a Bandit v2's sample_rate, the capabilities the model
        # catalog adds, a declared variant) is kept, never dropped by a Save
        if self.arch == c.VR_ARCH_TYPE:
            stem = self._stem_value(self.stem_combo, self.stem_custom)
            if not stem:
                raise ValueError(tr("Please enter a stem name."))
            params = dict(self.found)
            params.update({"vr_model_param": self.vr_param.currentText(), "primary_stem": stem})
            if self.vr6:
                hop, sr = self._vr6_values()
                params.pop("nout", None)
                params.pop("nout_lstm", None)
                params["vr_version"] = 6
                params["vr6_hop_length"] = hop
                params["vr6_sample_rate"] = sr
                params["vr_model_param"] = self._vr6_param_name(hop, sr)
            else:
                for key in ("vr_version", "vr6_hop_length", "vr6_sample_rate"):
                    params.pop(key, None)
                if self.is_51.isChecked():
                    params["nout"] = int(self.nout.value())
                    params["nout_lstm"] = int(self.nout_lstm.value())
                else:
                    params.pop("nout", None)
                    params.pop("nout_lstm", None)
            params[c.IS_KARAOKEE] = self.karaoke.isChecked()
            params[c.IS_BV_MODEL] = self.bv.isChecked()
            params[c.IS_BV_MODEL_REBAL] = float(self.bv_rebalance.currentText())
            return params
        if self.arch == c.APOLLO_TYPE:
            if not self.apollo_yaml.currentText():
                raise ValueError(tr("Please choose a config file."))
            return {**self.found, "config_yaml": self.apollo_yaml.currentText()}
        if self.arch == c.AUDIOSR_TYPE:
            return {**self.found, "audiosr_variant": str(self.found.get("audiosr_variant", "unknown"))}
        if self.arch == c.MIDI_TYPE:
            return self._midi_record()
        if self.arch == c.MEDLEYVOX_TYPE:
            if not self.medleyvox_json.currentText():
                raise ValueError(tr("Please choose a config file."))
            return {**self.found, "config_yaml": self.medleyvox_json.currentText()}
        if self.arch == c.UNIVERSR_TYPE:
            if not self.universr_yaml.currentText():
                raise ValueError(tr("Please choose a config file."))
            return {**self.found, "config_yaml": self.universr_yaml.currentText()}
        if self.arch == c.HISTORICAL_DENOISER_TYPE:
            from uvr6.inference.historical_denoiser_model_data import SAMPLE_RATE_KEY

            rate = _as_int(self.denoiser_rate.currentText(), 0)
            if rate <= 0:
                raise ValueError(tr("Please enter a sample rate."))
            return {**self.found, SAMPLE_RATE_KEY: rate}
        # a model set up as the other family (a yaml model made a classic one, or the reverse) starts
        # from nothing, so the old family's keys cannot decide what it is
        was_yaml = "config_yaml" in self.found
        if self.stack.currentIndex() == 1:
            if not self.config_yaml.currentText():
                raise ValueError(tr("Please choose a config file."))
            params = dict(self.found) if was_yaml else {}
            params["config_yaml"] = self.config_yaml.currentText()
            params[c.IS_KARAOKEE] = self.yaml_karaoke.isChecked()
            model_type = self.model_type.currentText()
            if not was_yaml or model_type != self._shown_model_type:
                # a type the user chose: it is the network, so a variant recorded for another goes
                params["model_type"] = model_type
                params["is_roformer"] = "Roformer" in model_type
                if was_yaml:
                    params.pop("variant", None)
            elif "model_type" in params and "is_roformer" not in params:
                params["is_roformer"] = "Roformer" in model_type
            if params.get("model_type"):
                # the type must fit the yaml: a BS-Roformer yaml for a Mel-Band Roformer is refused
                # here with the yaml's name, not later as options a network "does not have"
                from uvr6.models import installer as I

                kind = I.spec_of(c.MDX_ARCH_TYPE).kind_from_params(params, self.model_path)
                mismatch = I.config_mismatch(kind, self.ctx.metadata.mdx_c_config_path(params["config_yaml"]))
                if mismatch:
                    raise ValueError(mismatch)
            return params
        stem = self._stem_value(self.stem_combo, self.stem_custom)
        if not stem:
            raise ValueError(tr("Please enter a stem name."))
        params = {} if was_yaml else dict(self.found)
        params.update({
            "compensate": float(self.compensate.value()),
            "mdx_dim_f_set": int(self.dim_f.value()),
            "mdx_dim_t_set": int(self.dim_t.value()),
            "mdx_n_fft_scale_set": int(self.n_fft.value()),
            "primary_stem": stem,
            c.IS_KARAOKEE: self.karaoke.isChecked(),
            c.IS_BV_MODEL: self.bv.isChecked(),
            c.IS_BV_MODEL_REBAL: float(self.bv_rebalance.currentText()),
        })
        return params

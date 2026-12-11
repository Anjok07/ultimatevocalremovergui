"""What a VR model's own file says about its settings, for a model UVR does not know by its hash.

Installing an unknown VR model needs its parameters, and a user often
does not know them. Two kinds of VR network
exist, and the weights tell them apart:

- a VR 5.1 network (the one with the LSTM layers) says nearly everything. Out Channels is the width
  of its last layer, Out Channels (LSTM layer) is the size of its LSTM, and the LSTM's input is half
  the number of frequency bins, which only a few parameter sets have. So the VR 5.1 box, both
  numbers and the short list of sets that fit are read here, and nothing has to be known.
- an older network is all convolutions: it loads with every parameter set, so its file cannot say
  which one it was trained with. The most common set among the models UVR knows is offered as a
  guess, and the window says that it is one.

Primary Stem is never in the file. No Qt.
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

FULL_BAND_LSTM = "stg3_full_band_net.lstm_dec2.lstm.weight_ih_l0"
OLD_FIRST_LAYER = "stg1_low_band_net.enc1.conv1.conv.0.weight"
NOT_A_MODEL_SET = ("ensemble",)     # the parameter file of the ensemble tool, never a model's
FALLBACK_SET = "4band_v3"           # the set offered when no known model ranks one


@dataclass
class VRGuess:
    param: str                      # the parameter set to select
    is_51: bool = False             # read from the file: a VR 5.1 network
    nout: int = 0                   # read from the file (VR 5.1 only)
    nout_lstm: int = 0              # read from the file (VR 5.1 only)
    bins: int = 0                   # read from the file (VR 5.1 only)
    choices: list = field(default_factory=list)     # the sets that fit a VR 5.1 network (empty: every set loads)
    fits: bool = True               # False: a VR 5.1 network none of the sets fit

    @property
    def certain(self) -> bool:
        """The set is the only one that fits, so it is not a guess."""
        return self.is_51 and self.fits and len(self.choices) == 1


def _shape(value) -> tuple:
    try:
        return tuple(int(n) for n in value.shape)
    except Exception:  # noqa: BLE001 (not a tensor)
        return ()


def read_weights(state_dict) -> dict | None:
    """``{"is_51": True, "nout", "nout_lstm", "bins"}`` for a VR 5.1 network, ``{"is_51": False}`` for
    an older one, None when the keys are neither (a v6 network is told apart before this is asked)."""
    try:
        keys = state_dict.keys()
    except Exception:  # noqa: BLE001
        return None
    if FULL_BAND_LSTM in keys and "out.weight" in keys:
        lstm, out = _shape(state_dict[FULL_BAND_LSTM]), _shape(state_dict["out.weight"])
        if len(lstm) != 2 or len(out) != 4 or min(lstm) <= 0 or out[1] <= 0:
            return None
        # the full band LSTM is bidirectional with hidden_size = nout_lstm // 2, so its input weights
        # are (2 * nout_lstm, bins // 2)
        return {"is_51": True, "nout": out[1], "nout_lstm": lstm[0] // 2, "bins": lstm[1] * 2}
    if OLD_FIRST_LAYER in keys:
        return {"is_51": False}
    return None


def bins_of_sets(params_dir) -> dict:
    """Every model parameter set in ``params_dir`` with its number of bins."""
    out: dict[str, int] = {}
    try:
        names = sorted(os.listdir(params_dir))
    except OSError:
        return out
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() != ".json" or stem in NOT_A_MODEL_SET:
            continue
        try:
            with open(os.path.join(params_dir, name), encoding="utf-8") as handle:
                data = json.load(handle)
            out[stem] = int(data.get("n_bins", data.get("bins", -1)))
        except Exception as e:  # noqa: BLE001 (a damaged file is not offered, as before)
            log.debug("could not read the VR parameter set %s: %s", name, e)
    return out


def _most_common(names, table, is_51: bool) -> str:
    """The set among ``names`` that the most known models of this kind use (then of any kind, then
    the fallback set, then the first by name)."""
    names = list(names)
    if not names:
        return ""
    entries = [v for v in (table or {}).values() if isinstance(v, dict) and str(v.get("vr_version", "")) != "6"]
    for pool in ([v for v in entries if ("nout" in v) == is_51], entries):
        counts = Counter(str(v.get("vr_model_param", "")) for v in pool)
        ranked = sorted((n for n in names if counts.get(n)), key=lambda n: (-counts[n], n))
        if ranked:
            return ranked[0]
    return FALLBACK_SET if FALLBACK_SET in names else sorted(names)[0]


def guess(state_dict, params_dir, table=None) -> VRGuess | None:
    """The settings to offer for an unknown VR model, or None when its weights are not a VR 5 network
    UVR can read (the window then asks for every setting)."""
    return guess_from(read_weights(state_dict), params_dir, table)


def guess_from(read, params_dir, table=None) -> VRGuess | None:
    """``guess`` from what ``read_weights`` returned (the window keeps that, not the weights)."""
    if read is None:
        return None
    sets = bins_of_sets(params_dir)
    if not sets:
        return None
    if not read["is_51"]:
        return VRGuess(param=_most_common(sets, table, False))
    # an odd number of bins halves to the same LSTM input
    fitting = sorted(name for name, bins in sets.items() if bins in (read["bins"], read["bins"] + 1))
    found = VRGuess(param="", is_51=True, nout=read["nout"], nout_lstm=read["nout_lstm"], bins=read["bins"],
                    choices=fitting, fits=bool(fitting))
    found.param = _most_common(fitting or sets, table, True)
    return found

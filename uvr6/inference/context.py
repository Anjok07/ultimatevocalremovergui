"""What a separation job needs besides the settings.

UVR5's ModelData reached into the Tk root for the ensemble dropdowns, the
"Only" checkbox labels and the dialog that asks the user to define an
unknown model. JobContext carries those explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from uvr6 import constants as c
from uvr6.models.metadata import MetadataTables
from uvr6.models.registry import ModelRegistry
from uvr6.paths import AppPaths

# Called when a model's hash is unknown. Receives (arch, model_hash, model_path, found_settings)
# and returns the parameter dict the user defined, or None to give up.
ParamResolver = Callable[[str, str, str, dict | None], dict | None]


@dataclass
class EnsembleSelection:
    """The ensemble panel state (UVR5 did not persist it between runs)."""
    main_stem: str = c.CHOOSE_STEM_PAIR
    algorithm: str = c.MAX_MIN
    selected_models: list[str] = field(default_factory=list)
    name: str = c.CHOOSE_ENSEMBLE_OPTION
    # how many times a model counts in an average (model tag -> a whole number above 1). A model that
    # is not here counts once, so an empty table is a plain ensemble
    weights: dict[str, int] = field(default_factory=dict)

    def weight_of(self, tag: str) -> int:
        from uvr6.audio.ensemble_algorithms import clean_weight

        return clean_weight(self.weights.get(tag, 1)) if isinstance(self.weights, dict) else 1

    @property
    def primary_stem(self) -> str:
        return self.main_stem.partition("/")[0]

    @property
    def secondary_stem(self) -> str:
        return self.main_stem.partition("/")[2]

    @property
    def is_4_stem(self) -> bool:
        return self.main_stem == c.FOUR_STEM_ENSEMBLE

    @property
    def is_multi_stem(self) -> bool:
        return self.main_stem == c.MULTI_STEM_ENSEMBLE


@dataclass
class StemLabels:
    """Text of the two "Only" checkboxes, which UVR5 compared against
    "Vocals Only" and "Instrumental Only" to decide what to save."""
    primary: str = c.PRIMARY_STEM_ONLY
    secondary: str = f"{c.SECONDARY_STEM} Only"

    @classmethod
    def for_stem(cls, primary_stem: str | None, secondary: str | None = None) -> "StemLabels":
        if not primary_stem or primary_stem == c.ALL_STEMS or primary_stem == c.PRIMARY_STEM:
            return cls()
        return cls(f"{primary_stem} Only", f"{secondary or c.secondary_stem(primary_stem)} Only")


@dataclass
class JobContext:
    paths: AppPaths
    registry: ModelRegistry
    metadata: MetadataTables
    process_method: str = c.MDX_ARCH_TYPE
    ensemble: EnsembleSelection = field(default_factory=EnsembleSelection)
    stem_labels: StemLabels = field(default_factory=StemLabels)
    param_resolver: ParamResolver | None = None
    # what the user asked for and this job cannot do (an enhancement model that is not installed):
    # one plain sentence each, shown in the console and the Process Log before the first file
    notes: list = field(default_factory=list)

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

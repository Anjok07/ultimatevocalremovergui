"""Output Stems for a two stem result, as one choice.

UVR5 asked twice: a "Vocals Only" box and an "Instrumental Only" box under
the grid. The result of a two stem model is one of three things, so UVR6
asks once, in the Output Stems cell:

    Vocals + Instrumental
    Vocals Only
    Instrumental Only

Underneath are the two flags UVR5 kept (``is_primary_stem_only`` and
``is_secondary_stem_only``, or the Demucs pair), so presets, saved
settings, the pipeline and the CLI see exactly what they always saw. The
combo reads both flags through the binder and writes both at once. Until
a model's stems are known it shows "All Stems" and cannot be changed.
"""
from __future__ import annotations

from PySide6.QtWidgets import QWidget

from uvr6 import constants as c
from uvr6.ui import i18n
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import OptionCombo

BOTH, PRIMARY_ONLY, SECONDARY_ONLY = 0, 1, 2


class StemOutputCombo(OptionCombo):
    def __init__(self, binder, primary_key: str = "is_primary_stem_only", secondary_key: str = "is_secondary_stem_only",
                 parent: QWidget | None = None):
        super().__init__([c.ALL_STEMS], parent=parent)
        self.binder = binder
        self._keys = (primary_key, secondary_key)
        self._pair: tuple[str, str] | None = None
        self.setEnabled(False)
        self.binder.bind_custom(self, self._keys, self.refresh)
        self.activated.connect(self._on_activated)    # the user's own picks, never a programmatic change
        i18n.bind(self, self._relabel)

    # --- what it stands for -------------------------------------------------------------------
    def keys(self) -> tuple[str, str]:
        return self._keys

    def set_keys(self, primary_key: str, secondary_key: str) -> None:
        """Bind to another pair of flags (the Demucs pair for Demucs models)."""
        if (primary_key, secondary_key) == self._keys:
            return
        self.binder.unbind(self)
        self._keys = (primary_key, secondary_key)
        self.binder.bind_custom(self, self._keys, self.refresh)

    def pair(self) -> tuple[str, str] | None:
        return self._pair

    def set_pair(self, primary: str | None, secondary: str | None = None, keep_flags: bool = False) -> None:
        """Name the two stems of the result. None (or All Stems): nothing to choose, flags off.
        ``keep_flags``: only the display goes blank and the saved "Only" choice stays (a panel being
        built, or a model whose stems are not known yet: writing False there would lose Vocals Only or
        Instrumental Only at every start and workflow switch)."""
        if not primary or primary in (c.ALL_STEMS, c.PRIMARY_STEM):
            self._pair = None
            self.blockSignals(True)
            self.clear()
            self.addItem(tr(c.ALL_STEMS))
            self.setCurrentIndex(0)
            self.blockSignals(False)
            self.setEnabled(False)
            if not keep_flags:
                self.binder.set_values({self._keys[0]: False, self._keys[1]: False}, source=self)
            return
        self._pair = (primary, secondary or c.secondary_stem(primary))
        self._relabel()
        self.setEnabled(True)
        self.refresh()

    def _relabel(self) -> None:
        if self._pair is None:
            if self.count():
                self.setItemText(0, tr(c.ALL_STEMS))
            return
        primary, secondary = self._pair
        labels = [tr("{0} + {1}").format(primary, secondary), tr("{0} Only").format(primary), tr("{0} Only").format(secondary)]
        self.blockSignals(True)
        current = self.currentIndex() if self.count() == 3 else 0
        self.clear()
        self.addItems(labels)
        self.setCurrentIndex(max(0, current))
        self.blockSignals(False)

    # --- the flags ---------------------------------------------------------------------------
    def choice(self) -> int:
        """BOTH, PRIMARY_ONLY or SECONDARY_ONLY, from the flags (both set counts as primary only)."""
        primary, secondary = (bool(self.binder.settings.get(k)) for k in self._keys)
        return PRIMARY_ONLY if primary else SECONDARY_ONLY if secondary else BOTH

    def refresh(self) -> None:
        if self._pair is None or self.count() != 3:
            return
        index = self.choice()
        if self.currentIndex() != index:
            self.blockSignals(True)
            self.setCurrentIndex(index)
            self.blockSignals(False)

    def _on_activated(self, index: int) -> None:
        if self._pair is None:
            return
        self.binder.set_values({self._keys[0]: index == PRIMARY_ONLY, self._keys[1]: index == SECONDARY_ONLY}, source=self)
        self.choice_changed()

    def choice_changed(self) -> None:
        """Hook for a panel that shows the choice elsewhere (the Ensemble summary)."""


__all__ = ["StemOutputCombo", "BOTH", "PRIMARY_ONLY", "SECONDARY_ONLY"]

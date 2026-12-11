"""The Run Options button: GPU Conversion and Sample Mode in one place.

UVR5 has a GPU Conversion box and a Sample Mode box on every process
method's screen. They are options of a run, the same whatever the
workflow, so UVR6 keeps them in one small menu beside Start Processing.
The menu holds the two switches with their explanations. The settings
behind them are UVR5's (``is_gpu_conversion``, ``model_sample_mode``),
so presets, the pipeline and the Settings Guide read them as they are.

It is a compact icon button (the Run
Branch artwork) in the action bar's right pair: [Settings] [Help]
[Start Processing] [Run Options]
[Results]. While a job runs the Stop button takes the same slot (the
window swaps the two, both are one icon square). What is on stays one
hover away (the Help Hint's detail line, "This run: GPU, Sample Mode
(30s).") and in ``summary`` for a screen reader.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu

from uvr6.ui import i18n
from uvr6.ui import strings as S
from uvr6.ui.i18n import tr
from uvr6.ui.widgets.common import IconButton

RUN_OPTIONS_ICON = "run_branch.svg"


class RunOptionsButton(IconButton):
    """An icon button that opens the Run Options menu (GPU Conversion, Sample Mode)."""

    def __init__(self, ctx, parent=None):
        super().__init__(RUN_OPTIONS_ICON, parent=parent)
        self.ctx = ctx
        self._summary = ""
        self.menu = QMenu(self)
        self.menu.setProperty("indicators", "box")
        self.gpu_action = QAction(self.menu)
        self.gpu_action.setCheckable(True)
        self.gpu_action.toggled.connect(lambda on: self._set("is_gpu_conversion", bool(on)))
        self.sample_action = QAction(self.menu)
        self.sample_action.setCheckable(True)
        self.sample_action.toggled.connect(lambda on: self._set("model_sample_mode", bool(on)))
        self.menu.addAction(self.gpu_action)
        self.menu.addAction(self.sample_action)
        self.menu.setToolTipsVisible(True)
        # the menu opens under the button on a click (Space and Enter click it too); no menu
        # indicator is painted on the square
        self.clicked.connect(self.open_menu)
        self._syncing = False
        self.ctx.binder.changed.connect(self._on_setting_changed)
        i18n.bind_text(self, "Run Options", "setAccessibleName")
        i18n.bind(self, self._retranslate)
        # the full state ("This run: GPU, Sample Mode (30s).") is one hover away
        self.ctx.hints.set_detail(self, self.detail_line)
        self.set_gpu_available(getattr(ctx, "is_gpu_available", None))
        self._sync()

    def menu_origin(self) -> QPoint:
        """Where the menu opens, on the screen: under the button from its left edge, or ending at
        its right edge when it would otherwise run past the window's side (the button stands at the
        window's right)."""
        from uvr6.ui import popup_motion

        origin = self.mapToGlobal(QPoint(0, self.height() + 1))
        width = self.menu.sizeHint().width()
        bounds = popup_motion.window_bounds(self)
        if origin.x() + width - 1 > bounds.right() - popup_motion.EDGE_MARGIN:
            right = self.mapToGlobal(QPoint(self.width(), 0)).x()
            origin.setX(max(bounds.left() + popup_motion.EDGE_MARGIN, right - width))
        return origin

    def open_menu(self) -> None:
        self.menu.popup(self.menu_origin())

    def summary(self) -> str:
        """What is on, for a screen reader ("GPU", "CPU, Sample 30s")."""
        return self._summary

    # --- state ---------------------------------------------------------------------------------
    def _set(self, key: str, value: bool) -> None:
        if self._syncing:
            return
        if bool(self.ctx.settings.get(key)) != value:
            self.ctx.binder.set_value(key, value)
        self._sync()

    def _on_setting_changed(self, key: str, _value) -> None:
        if key in ("is_gpu_conversion", "model_sample_mode", "model_sample_mode_duration"):
            self._sync()

    def set_gpu_available(self, available: bool | None) -> None:
        """No supported GPU: the switch is shown disabled, the run says CPU. None means the device
        probe has not answered yet (the first second after launch): the button shows the setting."""
        self.gpu_action.setEnabled(available is None or bool(available))
        self._sync()

    def is_gpu_on(self) -> bool:
        return bool(self.ctx.settings.is_gpu_conversion)

    def is_sample_mode_on(self) -> bool:
        return bool(self.ctx.settings.model_sample_mode)

    def _sync(self) -> None:
        self._syncing = True
        try:
            self.gpu_action.setChecked(self.is_gpu_on())
            self.sample_action.setChecked(self.is_sample_mode_on())
        finally:
            self._syncing = False
        self._retranslate()

    def device_text(self) -> str:
        return tr("GPU") if (self.is_gpu_on() and self.gpu_action.isEnabled()) else tr("CPU")

    def detail_line(self) -> str:
        """The run as it is set, in full, for the Help Hint: the device, and the sample mode when on."""
        s = self.ctx.settings
        if self.is_sample_mode_on():
            return tr("This run: {0}, Sample Mode ({1}s).").format(self.device_text(), s.model_sample_mode_duration)
        return tr("This run: {0}.").format(self.device_text())

    def _retranslate(self) -> None:
        s = self.ctx.settings
        self.gpu_action.setText(tr(S.GPU_CONVERSION_MAIN_LABEL))
        self.sample_action.setText(tr("Sample Mode ({0}s)").format(s.model_sample_mode_duration))
        from uvr6.ui import help_topics

        self.gpu_action.setToolTip(tr(help_topics.simple("is_gpu_conversion")))
        self.sample_action.setToolTip(tr(help_topics.simple("model_sample_mode")))
        device = self.device_text()
        if self.is_sample_mode_on():
            self._summary = tr("{0}, Sample {1}s").format(device, s.model_sample_mode_duration)
        else:
            self._summary = device
        # the accessible description is the Help Hint's text and the detail line, written by the hint
        # registry itself: refreshing the detail refreshes both
        self.ctx.hints.refresh_detail(self)


__all__ = ["RunOptionsButton", "RUN_OPTIONS_ICON"]

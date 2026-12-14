"""Run with python -m unittest discover -s tests."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QUrl
from PySide6.QtGui import QFileOpenEvent
from PySide6.QtWidgets import QApplication, QMainWindow, QPushButton

from uvr6.paths import AppPaths
from uvr6.ui import accessibility
from uvr6.ui.macos import FinderOpens, install_menus


class ModelPaths(unittest.TestCase):
    def test_mac_defaults_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp, patch("uvr6.paths.IS_MACOS", True), \
                patch.dict(os.environ, UVR_MODELS_DIR=""):
            base = Path(tmp)
            data = base / "Application Support"
            self.assertEqual(AppPaths(base, data).models_dir, data / "models")
            (base / "models").mkdir()
            self.assertEqual(AppPaths(base, data).models_dir, base / "models")
            with patch("uvr6.paths._frozen_base", return_value=base):
                self.assertEqual(AppPaths(base, data).models_dir, data / "models")
                os.environ["UVR_MODELS_DIR"] = str(base / "external")
                self.assertEqual(AppPaths(base, data).models_dir, base / "external")
                self.assertEqual(AppPaths(base, data, base / "cli").models_dir, base / "cli")


class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_open_before_and_after_window(self):
        receiver = FinderOpens(self.app)
        self.addCleanup(self.app.removeEventFilter, receiver)
        self.app.sendEvent(self.app, QFileOpenEvent("/tmp/one song.wav"))
        self.app.sendEvent(self.app, QFileOpenEvent(QUrl("https://example.org/song")))
        window = Mock()
        window.windowState.return_value = QMainWindow().windowState()
        window.tool_inputs_window_applies.return_value = False
        receiver.attach(window)
        self.app.sendEvent(self.app, QFileOpenEvent("/tmp/two.wav"))
        self.assertTrue(receiver.timer.isActive())
        receiver.timer.stop()
        receiver.flush()
        window.add_inputs.assert_called_once_with(["/tmp/one song.wav", "/tmp/two.wav"])
        window.tool_inputs_window_applies.return_value = True
        window.tools.tool_inputs.return_value = ["/tmp/existing.wav"]
        self.app.sendEvent(self.app, QFileOpenEvent("/tmp/three.wav"))
        receiver.timer.stop()
        receiver.flush()
        window.tools.set_tool_inputs.assert_called_once_with(["/tmp/existing.wav", "/tmp/three.wav"])

    def test_menu_shortcuts_follow_buttons(self):
        window = QMainWindow()
        for name in ("select_input_folder", "_open_output_folder", "open_install_model",
                     "open_installed_models", "open_help"):
            setattr(window, name, Mock())
        window.start_button = QPushButton(window)
        window.stop_button = QPushButton(window)
        window.results_button = QPushButton(window)
        slots = {row.action: Mock() for row in accessibility.SHORTCUTS}
        actions = install_menus(window, slots)
        self.assertEqual(set(actions), set(slots) - {"context_help"})
        for name, action in actions.items():
            self.assertEqual(action.shortcut().toString(), accessibility.shortcut_keys(name))
        actions["start"].trigger()
        slots["start"].assert_called_once_with()
        window.start_button.setEnabled(False)
        self.assertFalse(actions["start"].isEnabled())
        window.close()


BUNDLE = Path(__file__).resolve().parents[1] / "dist" / "Ultimate Vocal Remover.app"


@unittest.skipUnless(BUNDLE.is_dir(), "build the Mac app to check the packaged files")
class AppBundle(unittest.TestCase):
    def test_signed_bundle_with_native_model_dependencies(self):
        import plistlib
        import subprocess

        contents = BUNDLE / "Contents"
        with (contents / "Info.plist").open("rb") as stream:
            info = plistlib.load(stream)
        self.assertIn("public.audio", info["CFBundleDocumentTypes"][0]["LSItemContentTypes"])
        # onnx2pytorch imports torchvision, whose operations load this library indirectly.
        vision = contents / "Frameworks" / "torchvision"
        self.assertTrue(list(vision.glob("_C*.so")), "missing TorchVision native operators")
        self.assertFalse((contents / "Frameworks" / "models").exists())
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(BUNDLE)], check=True)

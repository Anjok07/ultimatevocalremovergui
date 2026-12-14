import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from uvr6 import native_engine
from uvr6.settings import Settings


class NativeEngineTests(unittest.TestCase):
    def test_inventory_and_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            folder = models / "MDX_Net_Models"
            folder.mkdir(parents=True)
            (folder / "song.onnx").touch()
            output = StringIO()
            with redirect_stdout(output):
                code = native_engine.main(["--models-dir", str(models), "--user-data-dir", tmp, "list-models"])
            self.assertEqual(code, 0)
            info = json.loads(output.getvalue())["catalog"]
            self.assertEqual(info["models"][0]["method"], "mdx")
            self.assertEqual(info["models"][0]["file"], "song")
            for family in ("vr", "demucs", "mdx"):
                options = [opt for group in ("Processing", "Output", "Stems", family)
                           for opt in info["groups"][group]]
                keys = [opt["key"] for opt in options]
                self.assertEqual(len(keys), len(set(keys)))
                self.assertTrue(set(keys).issubset(Settings.KEYS))
                self.assertNotIn("user_code", keys)
                self.assertNotIn("export_path", keys)

    def test_reporter(self):
        reporter = native_engine.Reporter()
        with patch.object(native_engine, "send") as send:
            reporter.on_console("Running…\n")
            send.assert_called_with(message="Running…")
            reporter.on_progress(32.5)
            send.assert_called_with(progress=32.5)

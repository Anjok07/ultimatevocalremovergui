"""Start the Model Catalog Editor:

    python tools/catalog_editor/run_catalog_editor.py [a catalog file]

Without a file it opens the catalog bundled with UVR (uvr6/data/model_catalog.json).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.catalog_editor.editor import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

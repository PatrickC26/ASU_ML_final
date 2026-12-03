"""UCI Covertype forest-cover classification package."""

import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

_PACKAGES_DIR = str(Path(__file__).resolve().parent.parent / ".packages")
if _PACKAGES_DIR not in sys.path:
    sys.path.insert(0, _PACKAGES_DIR)

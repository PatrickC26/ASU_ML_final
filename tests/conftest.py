"""Ensure project root and local .packages are importable during pytest."""

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = str(_ROOT / ".packages")
if _PACKAGES_DIR not in sys.path:
    sys.path.insert(0, _PACKAGES_DIR)
if str(_ROOT) not in sys.path:
    sys.path.insert(1, str(_ROOT))

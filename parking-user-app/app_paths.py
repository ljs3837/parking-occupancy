"""Locate the shared parking code for an in-repository or sibling installation."""

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR.parent
if not (PROJECT / "src" / "parking" / "__init__.py").is_file():
    PROJECT = PROJECT / "parking-occupancy"

sys.path.insert(0, str(PROJECT / "src"))

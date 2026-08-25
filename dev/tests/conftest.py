"""Test setup: make `scripts/` importable without installing the bundle."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_ROOT = REPO_ROOT / "src" / "vastaiagent-skill"
SCRIPTS_DIR = BUNDLE_ROOT / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

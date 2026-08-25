"""Recorded vast.ai API response shapes. No network access in tests."""

import json
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent


def load(name):
    with (FIXTURE_DIR / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)

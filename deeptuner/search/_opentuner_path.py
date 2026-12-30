"""Utility to ensure the bundled opentuner directory is on sys.path."""
from __future__ import annotations

import os
import sys


def ensure_opentuner_path() -> None:
    """Add deeptuner/opentuner to sys.path if it exists and is not already there."""
    package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    opentuner_dir = os.path.join(package_dir, 'opentuner')
    if os.path.exists(opentuner_dir) and opentuner_dir not in sys.path:
        sys.path.insert(0, opentuner_dir)

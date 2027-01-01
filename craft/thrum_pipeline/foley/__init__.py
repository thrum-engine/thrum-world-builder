"""Offline procedural sound effects. No audio device or recording is required."""

from .bank import build, install, verify
from .voices import VOICES

__all__ = ["VOICES", "build", "install", "verify"]

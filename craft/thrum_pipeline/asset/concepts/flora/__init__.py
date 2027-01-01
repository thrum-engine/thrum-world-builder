"""An isolated leaf study to a wind-weighted, rooted family of editable plants."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..api import Task


DESCRIPTION = "Grow trees, shrubs or rosettes from one isolated leaf. Add a specimen for crown proportions."
BUILD_TARGETS = ("triangles",)
SLOTS = ("leaf-top", "leaf", "hero")
OPTIONS = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "form": {"type": "string", "enum": ["tree", "shrub", "rosette"], "default": "shrub"},
        "height_m": {"type": "number", "minimum": 0.06, "maximum": 16},
        "variants": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
        "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647, "default": 41},
        "texture": {"type": "integer", "enum": [256, 512, 1024], "default": 1024,
                    "description": "Side length in pixels of the four-age blade atlas."},
        "arrangement": {"type": "string", "enum": ["alternate", "opposite"], "default": "alternate"},
        "tip": {"type": "string", "enum": ["up", "right", "down", "left", "auto"], "default": "up"},
        "crop": {"type": "array", "minItems": 4, "maxItems": 4,
                 "items": {"type": "integer", "minimum": 0},
                 "description": "Left, top, width and height in pixels of one isolated blade."},
        "delight": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.76},
        "roughness": {"type": "number", "minimum": 0.28, "maximum": 0.92, "default": 0.57},
        "density": {"type": "number", "minimum": 0.4, "maximum": 1.8, "default": 1.0},
        "droop": {"type": "number", "minimum": -0.5, "maximum": 0.8, "default": 0.12,
                  "description": "Downward deflection of a blade tip as a fraction of its length."},
    },
}


def fit(task: Task, out: Path) -> dict:
    from .measure import measure
    return measure(task, out)


def build(task: Task, fit: dict, out: Path) -> dict:
    from .produce import produce
    return produce(task, fit, out)

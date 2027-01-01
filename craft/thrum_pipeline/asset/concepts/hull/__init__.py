"""Calibrated visual hulls and projected surfaces for solid, non-articulated props."""

from ..geometry.finish import FINISHES

DESCRIPTION = ("Build a closed prop from an isolated level front plus one or more matching orthographic "
               "profile, top, base or back views. For a flat cutout use the front and an explicit depth. "
               "Hidden cavities, independently moving parts and glass need a specialist.")
SLOTS = ("isolated", "front")
OPTIONS = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "depth_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 1000,
                    "description": "Distance from back to front. Required if no depth view or size_m."},
        "resolution": {"type": "integer", "minimum": 48, "maximum": 224, "default": 144,
                       "description": "Cells along the longest side before surface reduction."},
        "bevel_m": {"type": "number", "minimum": 0, "maximum": 1,
                    "description": "Round the intersections of the measured profiles."},
        "tolerance": {"type": "number", "minimum": .005, "maximum": .22, "default": .065,
                      "description": "Maximum allowed relative disagreement of physical view proportions."},
        "min_overlap": {"type": "number", "minimum": .65, "maximum": 1, "default": .90,
                        "description": "Minimum silhouette IoU on every supplied construction view."},
        "texture": {"enum": [256, 512, 768, 1024], "default": 512,
                    "description": "Pixels per face in a single packed 3 by 2 atlas before mip reduction."},
        "material": {"enum": list(FINISHES), "default": "paint"},
        "delight": {"type": "number", "minimum": 0, "maximum": 1, "default": .75},
        "relief": {"type": "number", "minimum": 0, "maximum": 3, "default": 1},
        "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647, "default": 19},
        "triangles": {"type": "integer", "minimum": 256, "maximum": 120000, "default": 15000},
    },
}


def fit(task, out):
    from .measure import solve
    return solve(task, out)


def build(task, fit, out):
    from .assemble import manufacture
    return manufacture(task, fit, out)

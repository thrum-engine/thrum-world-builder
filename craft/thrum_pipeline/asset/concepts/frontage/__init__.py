"""Image-led construction of static elevations with independently hinged doors."""

DESCRIPTION = "Rectify one frontal image, measure storeys and entrances, build an enterable facade and two sealed LODs."
SLOTS = ("frontage", "front", "hero")


def _vector(n):
    return {"type": "array", "minItems": n, "maxItems": n,
            "items": {"type": "number", "minimum": 0, "maximum": 1}}


OPTIONS = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "crop": {**_vector(4), "description": "Image-relative left, top, right, bottom of the complete elevation."},
        "quad": {"type": "array", "minItems": 4, "maxItems": 4, "items": _vector(2),
                 "description": "Rectify four image-relative corners clockwise from the upper left."},
        "depth_m": {"type": "number", "minimum": 3.2, "maximum": 32},
        "arcade": {"type": "boolean", "description": "Project an upper gallery on a continuous row of arches."},
        "door_columns": {"type": "array", "maxItems": 16, "minItems": 1, "uniqueItems": True,
                         "items": {"type": "integer", "minimum": 1, "maximum": 48},
                         "description": "One-based bays from the left with hinged ground-floor entrances."},
        "roof": {"enum": ["pitched", "parapet"]},
        "leaf": {"enum": ["panelled", "planked", "flush"],
                 "description": "Override inferred door construction while retaining the measured locations."},
        "texture_px": {"enum": [512, 1024, 2048]},
    },
}


def fit(task, out):
    from .measure import solve
    return solve(task, out)


def build(task, fit, out):
    from .deliver import compile_front
    return compile_front(task, fit, out)

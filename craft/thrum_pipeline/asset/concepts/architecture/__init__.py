"""From isolated elevations to modular buildings with measurable access."""
DESCRIPTION = ("Read an isolated elevation, including sparse battlements, hip roofs and gables. "
               "Build a room with a swinging door, sealed frontage, through arch or linking wall.")
SLOTS = ("elevation", "front", "frontage", "hero")
BUILD_OPTIONS = ("coverage", "depth_m", "texture_px", "mirror", "bays", "finish", "seed")

_box = dict(type="array", minItems=4, maxItems=4, items=dict(type="number", minimum=0, maximum=1))
OPTIONS = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "crop": dict(**_box, description="Left, top, right, bottom as fractions of the original sheet."),
        "roof": {"enum": ["gable", "hip", "flat", "battlement"]},
        "eave": {"type": "number", "minimum": .06, "maximum": .94,
                 "description": "Distance down from the ridge as a fraction of visible building height."},
        "openings": {"type": "array", "maxItems": 64,
                     "description": "Replace measured openings. Boxes relative to the tight silhouette, left/top/right/bottom.",
                     "items": {"type": "object", "additionalProperties": False, "required": ["kind", "box"],
                               "properties": {"kind": {"enum": ["door", "window"]}, "box": _box}}},
        "coverage": {"enum": ["auto", "enterable", "street", "passage", "wall"]},
        "depth_m": {"type": "number", "minimum": 1, "maximum": 32},
        "texture_px": {"enum": [256, 512, 1024, 2048]},
        "mirror": {"type": "boolean", "description": "Mirror the measured architecture. Doors still swing inwards on the left."},
        "bays": {"type": "integer", "minimum": 2, "maximum": 24,
                 "description": "Count of repeating merlons on a derived curtain wall."},
        "finish": {"enum": ["auto", "timber", "stone"]},
        "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647}
    }
}


def fit(task, out):
    from .measure import solve
    return solve(task, out)


def build(task, fit, out):
    from .assemble import build_kit
    return build_kit(task, fit, out)

"""An isolated front image to a metric axisymmetric hard-surface asset."""

DESCRIPTION = ("Measure a round prop from its full outline, lift paint and wear, and build three "
               "relightable tiers. Use a level front view with margin around a single object.")
SLOTS = ("isolated", "front", "profile", "hero")
OPTIONS = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "crop": {"type": "array", "minItems": 4, "maxItems": 4,
                 "items": {"type": "integer", "minimum": 0},
                 "description": "Left, top, width, height in source pixels including a margin."},
        "height_m": {"type": "number", "minimum": .005, "maximum": 200},
        "hollow": {"type": "boolean", "default": False},
        "wall_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "material": {"type": "string", "enum": ["clay", "glaze", "brass", "steel", "wood", "paint", "stone"]},
        "roughness": {"type": "number", "minimum": .08, "maximum": .99},
        "metallic": {"type": "number", "minimum": 0, "maximum": 1},
        "delight": {"type": "number", "minimum": 0, "maximum": 1, "default": .96},
        "relief": {"type": "number", "minimum": 0, "maximum": 3, "default": 1},
        "texture": {"enum": [256, 512, 1024, 2048], "default": 1024},
        "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647},
        "segments": {"type": "integer", "minimum": 24, "maximum": 160, "multipleOf": 4, "default": 80},
        "bands": {"type": "array", "maxItems": 24,
                  "description": "Optional material changes by fraction of total height above the foot.",
                  "items": {"type": "object", "additionalProperties": False, "required": ["from", "to", "material"],
                            "properties": {"from": {"type": "number", "minimum": 0, "maximum": 1},
                                           "to": {"type": "number", "minimum": 0, "maximum": 1},
                                           "material": {"enum": ["clay", "glaze", "brass", "steel", "wood", "paint", "stone"]}}}},
    },
}


def fit(task, out):
    from .measure import solve
    return solve(task, out)


def build(task, fit, out):
    from .assemble import manufacture
    return manufacture(task, fit, out)

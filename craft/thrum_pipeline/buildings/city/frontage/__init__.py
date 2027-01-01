"""Single-draw, sealed infill on the same plot as a playable waterside lot."""

from dataclasses import dataclass, field, replace
import re


@dataclass(frozen=True)
class Plan:
    id: str
    label: str
    profile: str
    sign: str
    width: float
    depth: float
    plaster: str
    paint: str
    roof: str
    seed: int
    time: str = "10:10"
    variants: dict = field(default_factory=dict)

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", self.id) or not self.label.strip():
            raise ValueError("Invalid frontage name")
        if not self.sign.strip() or not re.fullmatch(r"[A-Z0-9 &-]{1,14}", self.sign):
            raise ValueError("Use a short trade sign")
        if self.profile not in {"tower", "gallery", "customs"}:
            raise ValueError("Unknown building profile")
        if not (6.2 <= self.width <= 7.6 and 5.55 <= self.depth <= 7.2):
            raise ValueError("Expected a 6.2–7.6 × 5.55–7.2 m lot")
        if self.plaster not in {"Peach", "Mint", "Ochre", "Bath", "Stucco"}:
            raise ValueError("Unknown limewash")
        if self.paint not in {"Pine", "Lagoon", "Marine", "Indigo", "Navy", "Claret", "Oxide"}:
            raise ValueError("Unknown trim")
        if self.roof not in {"Patina", "Zinc", "Barrel", "Burnt", "SunTile", "Slate"}:
            raise ValueError("Unknown roof")
        if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", self.time) or type(self.seed) is not int:
            raise ValueError("Use a 24-hour clock and integer seed")
        if self.profile == "tower" and self.variants:
            raise ValueError("Tower and row have different sightlines. Publish separately")
        for key, changes in self.variants.items():
            if key == self.id or not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", key):
                raise ValueError("Invalid alternate name")
            if set(changes) - {"profile", "sign", "paint", "roof", "plaster", "seed"}:
                raise ValueError("Keep the lot dimensions fixed")
            if self.variant(key).profile == "tower":
                raise ValueError("Publish a tower separately")

    def variant(self, key):
        return replace(self, id=key, variants={}, **self.variants[key])

    @property
    def a(self):
        return self.width * .5

    @property
    def b(self):
        return self.depth * .5

    @property
    def footprint(self):
        return [[-self.a, -self.b], [self.a, -self.b], [self.a, self.b], [-self.a, self.b]]

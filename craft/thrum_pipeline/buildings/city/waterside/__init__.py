"""Waterside lots. The origin is at the centre of the finished ground floor."""

from dataclasses import dataclass, field, replace
from math import ceil, isfinite
import re


@dataclass(frozen=True)
class Plan:
    id: str
    label: str
    sign: str
    width: float
    depth: float
    eave: float
    rise: float
    pier_depth: float
    paint: str
    use: str
    seed: int
    style: str = "timber"
    plaster: str = "Ochre"
    shade: str = "canvas"
    tile: str = "Barrel"
    balcony: str = "none"
    variants: dict = field(default_factory=dict)
    tide: dict | None = None
    water_history: dict | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", self.id):
            raise ValueError("Invalid lot id")
        if not self.label.strip() or not re.fullmatch(r"[A-Z0-9 &-]{1,14}", self.sign):
            raise ValueError("Supply a label and a short sign")
        if self.style == "timber":
            if not (5.6 <= self.width <= 9 and 5.2 <= self.depth <= 10):
                raise ValueError("Check pole-frame span and depth")
            if not (2.85 <= self.eave <= 3.6 and 1.5 <= self.rise <= 3.2 and 1 <= self.pier_depth <= 5):
                raise ValueError("Check roof or foundation height")
        elif self.style == "arcade":
            if not (6.2 <= self.width <= 8 and 5.6 <= self.depth <= 8 and self.pier_depth == 0):
                raise ValueError("Arcades require a level shop pad with room for stairs")
            if not (5.95 <= self.eave <= 6.85 and 0.85 <= self.rise <= 2.2):
                raise ValueError("Check arcade roof height")
            if self.plaster not in {"Ochre", "Peach", "Mint", "Bath", "Stucco"}:
                raise ValueError("Unknown limewash")
            if self.shade not in {"canvas", "stripe", "eaves"} or self.tile not in {"Barrel", "Burnt", "SunTile"}:
                raise ValueError("Unknown sunshade or tile family")
            if self.balcony not in {"none", "juliet", "rail"}:
                raise ValueError("Unknown balcony treatment")
        else:
            raise ValueError("Unknown waterside style")
        if self.water_history is not None and (not self.tide or not isinstance(self.water_history, dict)):
            raise ValueError("A pile history needs local water levels")
        if self.tide is not None:
            if self.style != "timber" or not isinstance(self.tide, dict):
                raise ValueError("Tidal supports require a timber landing")
            levels = ("low_m", "mean_m", "high_m", "surge_m", "embed_m")
            if (set(self.tide) - {"profile"} != set(levels)
                    or not all(type(self.tide[k]) in (float, int) and isfinite(self.tide[k]) for k in levels)):
                raise ValueError("Provide the complete local tide and embedment envelope")
            low, mean, high, surge, embed = (self.tide[key] for key in levels)
            if "profile" in self.tide:
                from .tide import validate_profile
                validate_profile(self)
            elif not (embed > 0 and -self.pier_depth + embed < low < mean < high < surge < -.34):
                raise ValueError("Reserve pile embedment below low water and keep the surge below the bearers")
        if self.paint not in {"Pine", "Marine", "Oxide", "Navy", "Olive", "Claret", "Lagoon", "Indigo"}:
            raise ValueError("Unknown paint")
        if self.use not in {"landing", "store"} or type(self.seed) is not int:
            raise ValueError("Expected a landing or store and an integer seed")
        for key, changes in self.variants.items():
            if not re.fullmatch(r"[a-z][a-z0-9-]{0,20}", key) or key in {"raised", "shell", "piles-dry", "unmarked"}:
                raise ValueError("Invalid streetscape variant id")
            if set(changes) - {"paint", "plaster", "shade", "eave", "rise", "tile", "seed", "sign", "balcony"}:
                raise ValueError("Streetscape variants must share the same footprint and entry")
            self.variant(key)

    def variant(self, key):
        return replace(self, variants={}, **self.variants[key])

    @property
    def a(self):
        return self.width / 2

    @property
    def b(self):
        return self.depth / 2

    @property
    def height(self):
        return self.eave + self.rise

    @property
    def footprint(self):
        return [[-self.a, -self.b], [self.a, -self.b], [self.a, self.b], [-self.a, self.b]]

    @property
    def stair(self):
        """Left-wall flight with a landing at each end. Finished heights in metres."""
        rise, risers = 3.0, 17
        going = min(0.28, (self.depth - 1.9) / (risers - 1))
        y = -going * (risers - 1) / 2
        return dict(x=-self.a + 0.746, start=y, end=-y, width=1.080,
                    risers=risers, rise=rise / risers, going=going, floor=rise,
                    cut=y + going * (ceil((rise - 2.3) * risers / rise) - 1))

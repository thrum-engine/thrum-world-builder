"""Static sailing craft and quayside rigging. Metres, +Y up, local −Z bow."""
from dataclasses import dataclass
from math import isfinite
import re

PAINT = {"Oxide", "Lagoon", "Marine", "Pine", "Navy", "Indigo", "Olive", "Claret"}


def physical(value, low, high):
    return type(value) in (float, int) and isfinite(value) and low <= value <= high


def label(text):
    return isinstance(text, str) and text.strip() and re.fullmatch(r"[A-Z0-9 &-]{1,10}", text)


@dataclass(frozen=True)
class Vessel:
    name: str
    rig: str
    length_m: float
    beam_m: float
    draft_m: float
    mast_height_m: float
    paint: str
    canvas: str

    def __post_init__(self):
        if not label(self.name) or self.rig not in {"schooner", "cutter"}:
            raise ValueError("Provide a short uppercase vessel name and supported rig")
        n = self.length_m
        if not physical(n, 11.5 if self.two else 8.6, 16 if self.two else 11.5):
            raise ValueError("Check hull length for the chosen rig")
        if not (physical(self.beam_m, .285 * n, .377 * n) and physical(self.draft_m, .065 * n, .124 * n)
                and physical(self.mast_height_m, .907 * n, 1.238 * n)):
            raise ValueError("Check beam, draft and mast height relative to length")
        if self.paint not in PAINT or self.canvas not in {"Linen", "Cream", "Terracotta", "Bath", "Paper"}:
            raise ValueError("Unknown paint or sailcloth")

    @property
    def two(self):
        return self.rig == "schooner"

    @property
    def scale(self):
        return self.length_m / 13.2

    @property
    def deck_m(self):
        return .495 + .047 * self.length_m

    def y(self, t):
        """Lengthwise station. Zero at transom, one at stem, positive forward."""
        return self.length_m * (t - .5)

    def beam(self, t):
        # A fine entrance, full midship and a narrow, square transom.
        # The denominator normalises the maximum half breadth at t≈.4153.
        return self.beam_m * .5 * (1 - .978 * (.49 * (1 - t)**5 + t**4)) / .938157951

    def deck(self, t):
        return self.deck_m + (.327 * t**5 + .218 * (1 - t)**5) * self.scale

    def rail(self, t):
        return self.deck(t) + .258 + self.scale * (.127 + .152 * t**4)


@dataclass(frozen=True)
class Gear:
    span_m: float
    pole_height_m: float
    net_width_m: float
    trade: str
    paint: str

    def __post_init__(self):
        if not label(self.trade) or self.paint not in PAINT:
            raise ValueError("Choose a short trade sign and marine colour")
        if not (physical(self.span_m, 3, 10) and physical(self.pole_height_m, 4.6, 8)
                and physical(self.net_width_m, 2.4, 4.5)):
            raise ValueError("Check festival light span, signal height and net width")
        if self.anchor - self.drop - .394 < 2.6:
            raise ValueError("Raise the festoon above the public path")

    @property
    def anchor(self):
        return self.pole_height_m - .992

    @property
    def drop(self):
        return self.span_m * .083


@dataclass(frozen=True)
class Plan:
    id: str
    label: str
    seed: int
    fleet: dict
    gear: dict

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", self.id) or not self.label.strip():
            raise ValueError("Invalid harbour kit name")
        if type(self.seed) is not int or not isinstance(self.fleet, dict) or not 1 <= len(self.fleet) <= 2:
            raise ValueError("Specify a seed and one or two vessel profiles")
        if set(self.fleet) & {"net", "signal", "trade", "festoon"}:
            raise ValueError("Use distinct names for ships and landing equipment")
        for key, design in self.fleet.items():
            if not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", key):
                raise ValueError("Invalid vessel key")
            Vessel(**design)
        Gear(**self.gear)

    @property
    def ships(self):
        order = sorted(self.fleet, key=lambda key: (-self.fleet[key]["length_m"], key))
        return {key: Vessel(**self.fleet[key]) for key in order}

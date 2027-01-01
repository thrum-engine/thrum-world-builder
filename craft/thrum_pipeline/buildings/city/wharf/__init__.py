"""Generate an interchangeable set of dock fixtures, goods and market stalls."""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re

import numpy as np

from ..geometry import Lot
from ...surfaces import MATERIALS
from ..static_family import build_family, measure, vector
from ..waterside import fixtures
from .review import panels
from .market import stand
from .rigging import barrel, crate, fender, mooring, rope, ship_light


@dataclass(frozen=True)
class Plan:
    id: str
    label: str
    paint: str
    canopy: str
    sign: str
    seed: int
    goods: str = "fish"
    variants: dict = field(default_factory=dict)
    water_history: dict | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", self.id) or not self.label.strip():
            raise ValueError("Provide a wharf id and label")
        if not re.fullmatch(r"[A-Z0-9 &-]{1,14}", self.sign) or not self.sign.strip():
            raise ValueError("Use a short upper-case trade sign")
        if type(self.seed) is not int:
            raise ValueError("The wharf seed must be an integer")
        stock = {"Oxide", "Lagoon", "Marine", "Pine", "Navy", "Indigo", "Olive", "Claret"}
        if self.paint not in stock or self.canopy not in stock | {"Petrol", "Ochre"}:
            raise ValueError("Unknown marine paint or canvas")
        if self.goods not in {"fish", "tea", "sailcloth"}:
            raise ValueError("Choose fish, tea or sailcloth")
        for key, changes in self.variants.items():
            if not re.fullmatch(r"[a-z][a-z0-9-]{0,20}", key) or set(changes) - {"goods", "canopy", "paint", "sign", "seed"}:
                raise ValueError("Stall variants must share the same dimensions and sockets")
            self.variant(key)

    def variant(self, key):
        return replace(self, variants={}, **self.variants[key])


# Recipes place these anchors on the named support. A model never includes
# invisible geometry to force a particular bounding box.
PARTS = {
    "stall": (stand, "ground", "market"),
    "mooring": (mooring, "ground", "berth"),
    "fender": (fender, "hook", "berth"),
    "crate": (crate, "ground", "cargo"),
    "keg": (barrel, "ground", "cargo"),
    "rope": (rope, "ground", "deck"),
    "lantern": (ship_light, "hook", "light"),
}


def author(p, batch):
    MATERIALS["Petrol"] = ("417c84", .91, 0, "stone")
    MATERIALS["CanvasOchre"] = ("be7e2a", .89, 0, "stone")
    members = {}
    stalls = {"stall": p, **{"stall-" + k: p.variant(k) for k in sorted(p.variants)}}
    parts = {**PARTS, **{key: PARTS["stall"] for key in stalls}}
    for key, (generate, pivot, zone) in parts.items():
        s = Lot(stalls.get(key, p))
        s.level = key
        s.compact = False
        generate(s)
        result = batch.export(key, s, limit=7200)
        low, high = result.low, result.high
        if abs((high if pivot == "hook" else low)[1]) > .0001:
            raise ValueError(f"{key} lost its {pivot} anchor")
        if np.min(high - low) < .02 or np.max(high - low) > 3.5:
            raise ValueError(f"Invalid wharf scale on {key}")
        members[key] = dict(**result.facts(), pivot=pivot, zone=zone, centre_m=vector((low + high) / 2),
                            clearance_radius_m=result.radius)
    for key, variant in stalls.items():
        if members[key]["bounds_m"] != members["stall"]["bounds_m"]:
            raise ValueError("Stall variants must retain the market row's outer dimensions")
        members[key]["sockets"] = dict(vendor=[0, 0, -0.981], shopper=[0, 0, 1.117],
                                       lamp=[-0.785, 2.003, 0.267])
        members[key].update(footprint_m=[2.28, 1.077], sign=variant.sign, goods=variant.goods)
    members["mooring"]["sockets"] = dict(fender=[0.319, 0.852, 0])
    if settings := p.water_history:
        from ..exposure import History
        from ..exposure.model import repaint
        for key, column in sorted(settings["columns"].items()):
            if not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", key):
                raise ValueError("Invalid mooring history name")
            state = History(**column, **settings["history"])
            file = "mooring-" + key + ".glb"
            batch.models[file] = repaint(batch.kit / "mooring.glb", batch.kit / file, settings, [([0, 0], state)])
            facts = measure(batch.kit / file, 1800).facts()
            if facts["bounds_m"] != members["mooring"]["bounds_m"]:
                raise ValueError("Mooring variant changed the berth clearance")
            member = dict(members["mooring"], water_history=dict(column, **settings["history"],
                          spray_line_m=round(state.spray_line, 5), control="mooring"))
            member.update(facts)
            members["mooring-" + key] = member
    members["crate"]["sockets"] = dict(stack=[0, members["crate"]["size_m"][1], 0])
    members["lantern"]["point_light"] = dict(position=[0, -0.466, 0], intensity=44.0, range=4.3,
                                              color=[1.0, 0.729, 0.47])
    return dict(forward="+Z", units="metres", up="+Y", members=members)


def build(brief, job, **options):
    plan = Plan(**json.loads(brief.read_text()))
    dependencies = [*Path(__file__).parent.glob("*.py"), Path(fixtures.__file__)]
    return build_family(plan, job, command="wharf", kind="family", entry="stall.glb",
                        source="Original Thrum trade and marine fixtures with reviewed Grove driftwood albedo.",
                        dependencies=dependencies, author=author, panels=panels, **options)

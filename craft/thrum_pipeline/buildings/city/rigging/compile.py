"""Fit the fleet to its waterline and publish socketed accessories."""
import json
from pathlib import Path

from ..geometry import Lot
from ..static_family import Frame, build_family
from . import Gear, Plan, deck, hull, shore, spars


def vessel(s, p):
    sockets = {}
    hull.shell(s, p)
    hull.portlights(s, p)
    hull.rails(s, p, sockets)
    deck.house(s, p, sockets)
    deck.cargo(s, p, sockets)
    deck.safety(s, p)
    spars.rig(s, p, sockets)
    return dict(pivot="waterline", zone="berth", sockets=sockets, forward="-Z",
                use="moored", vessel=p.name, rig=p.rig, waterline_m=0, draft_m=p.draft_m,
                hull_m=[p.beam_m, p.length_m], mast_height_m=p.mast_height_m,
                clear_depth_m=round(p.draft_m + .32, 4))


def author(p, batch):
    ships, gear = p.ships, Gear(**p.gear)
    members = {}
    for key in [*ships, "net", "signal", "festoon", "trade"]:
        s = Lot(p)
        s.level, s.compact = key, True
        if key in ships:
            facts = vessel(s, ships[key])
            budget = 32000 if ships[key].two else 19200
        else:
            facts = getattr(shore, key)(s, gear)
            budget = 7600
        model = batch.export(key, s, limit=budget)
        low, high = model.low, model.high
        if key in ships:
            design = ships[key]
            if abs(low[1] + design.draft_m) > .018 or abs(high[1] - design.mast_height_m) > .032:
                raise ValueError(f"{key} lost its waterline or mast height")
            # Keep longitudinal bounds asymmetric around the real hull
            # centre so a projecting bowsprit is never mistaken for a stern.
            facts.update(berth_m=dict(port=round(float(-low[0]) + .58, 3),
                                      starboard=round(float(high[0]) + .58, 3),
                                      bow=round(float(-low[2]) + .79, 3),
                                      aft=round(float(high[2]) + .79, 3)))
        if facts["pivot"] == "ground" and abs(low[1]) > .0001:
            raise ValueError(f"{key} lost its ground pivot")
        for joint, point in facts["sockets"].items():
            if not all(a - .014 <= x <= b + .014 for a, b, x in zip(low, high, point, strict=True)):
                raise ValueError(f"{key} socket {joint} misses its support")
        members[key] = dict(**model.facts(), **facts, clearance_radius_m=model.radius)
    return dict(units="metres", up="+Y", forward="+Z", members=members)


def panels(p):
    ships = p.ships
    big, small = next(iter(ships)), next(reversed(ships))
    a, b = ships[big], ships[small]
    span = Gear(**p.gear)
    origin = (0, 0, 0)
    rig = [("signal", (-span.span_m / 2, 0, 0)), ("signal", (span.span_m / 2, 0, 0)),
           ("festoon", (-span.span_m / 2, 0, span.anchor))]
    rake = max(a.length_m, a.mast_height_m)
    alt = max(b.length_m, b.mast_height_m)
    day = (.51, -.86, -.85)
    return [
        Frame("bow", [(big, origin)], (1.493 * rake, 1.047 * rake, .62 * rake),
              (0, .068 * rake, .459 * a.mast_height_m), 48, day),
        Frame("stern", [(small, (0, 0, b.draft_m))], (-1.78 * alt, -.73 * alt, .906 * alt),
              (0, .062 * alt, .466 * b.mast_height_m + .5 * b.draft_m), 45),
        Frame("berth", [(big, origin)], (.71 * rake, -.61 * rake, .419 * rake),
              (0, -.117 * rake, .13 * a.mast_height_m), 43),
        Frame("gear", [("net", origin)], (1.86, -1.353 * span.net_width_m, 1.746),
              (0, 0, 1.177), 42),
        Frame("sign", [("trade", (0, 0, 1.316))], (2.353, -1.977, 1.703), (0, -.733, 1.07), 48),
        Frame("lamps", rig, (span.span_m * .4, -span.span_m * 1.37, span.anchor - 1.285),
              (.416, 0, span.anchor - .78), 35, dusk=True),
    ]


def build(brief, job, **options):
    plan = Plan(**json.loads(brief.read_text()))
    here = Path(__file__).parent
    dependencies = [*here.glob("*.py"), here.parent / "frontage" / "trim.py"]
    return build_family(plan, job, command="rigging", kind="family", entry=next(iter(plan.ships)) + ".glb",
                        source="Original Thrum coastal traders and rigging with reviewed Grove driftwood albedo.",
                        dependencies=dependencies, author=author, panels=panels, **options)

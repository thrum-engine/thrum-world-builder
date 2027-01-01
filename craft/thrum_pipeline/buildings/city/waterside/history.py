"""Fit the authored treatment to this generation's piles and actual water survey."""
from dataclasses import asdict, replace
from pathlib import Path

from ....receipts import atomic_write_json
from ..exposure import History
from ..exposure.model import repaint
from .tide import seating


def apply(p, scene, kit: Path):
    settings = p.water_history
    profile = p.tide.get("profile")
    points = seating(p)["piles_xz_m"]
    wet = []
    for i, point in enumerate(points):
        if profile:
            sample = profile["bearings"][i]
            local = dict(sample, kind=profile["kind"])
            del local["xz_m"]
        else:
            local = {k: p.tide[k] for k in ("low_m", "mean_m", "high_m", "surge_m")}
            local.update(settings["bank"])
        h = History(**local, **settings["history"])
        if abs(point[0]) < p.a - .22 and abs(point[1]) < p.b - .22:
            h = replace(h, shelter=settings["covered_shelter"])
        wet.append((point, h))
    # A shorter surveyed pile can use fewer timber segments. Derive the
    # surface envelope from the actual cut and verify complete side area.
    surfaces = [dict(s) for s in settings["surfaces"]]
    surfaces[0].update(y_m=[-p.pier_depth, surfaces[0]["y_m"][1]])
    surfaces[0].pop("triangles", None)
    spec = dict(settings, surfaces=surfaces)
    raised, dry = p.id + "-raised.glb", p.id + "-piles-dry.glb"
    neutral = scene["site"]["unmarked"]
    clean = [(xz, replace(h, connected=False, age_years=0)) for xz, h in wet]
    level = scene["level"]
    reports = {
        # A dry control retains the original gauge. Offline replay can restore
        # its weathering byte for byte. The unmarked member omits the gauge.
        dry: repaint(kit / raised, kit / dry, spec, clean),
        neutral: repaint(kit / neutral, kit / neutral, spec, clean),
        raised: repaint(kit / raised, kit / raised, spec, wet),
        level: repaint(kit / level, kit / level, spec, wet, level=True),
    }
    if reports[level]["triangles"] != reports[raised]["triangles"]:
        raise ValueError("The level and weathered SDK model disagree")
    for name, result in reports.items():
        costs = {k: result[k] for k in ("glb_sha256", "bytes", "materials", "nodes", "images", "triangles", "primitives")}
        if name == level:
            scene["geometry"] = costs
        else:
            scene["models"][name] = costs
    scene["site"]["water_history"] = dict(model=raised, control=dry,
        bearings=[dict(at=xz, **asdict(h), spray_line_m=round(h.spray_line, 5)) for xz, h in wet])
    atomic_write_json(kit.parent / "history.json", reports)

"""Compile one civic landmark or a coordinated set of sealed street alternatives."""
import json
from pathlib import Path

from ..geometry import Lot
from ..static_family import build_family
from . import Plan
from .review import panels


def author(p, batch):
    members = {}
    for plan in [p, *(p.variant(key) for key in p.variants)]:
        s = Lot(plan)
        s.level = plan.profile
        s.compact = True
        if plan.profile == "tower":
            from .tower import tower
            features = tower(s)
        else:
            from .merchant import merchant
            features = merchant(s)
        model = batch.export(plan.id, s, limit=16000 if plan.profile == "tower" else 9800)
        low, high = model.low, model.high
        if abs(low[1]) > .0001 or high[1] > 22 or high[1] < 4:
            raise ValueError("Check plaza datum, height and units")
        if max(-low[0], high[0]) > p.a + .18 or -low[2] > p.b + .21 or high[2] > p.b + 1.2:
            raise ValueError(f"{model.model} exceeds the site envelope {low}, {high}")
        members[model.model] = dict(**model.facts(), **features, profile=plan.profile, sign=plan.sign,
                                    paint=plan.paint, plaster=plan.plaster, roof=plan.roof,
                                    enterable=False, ridge_m=round(float(high[1]), 5))
    return dict(origin="finished-floor-centre", footprint=p.footprint, apron=[0, 0, p.b + 1.35],
                entrance=[0, 0, p.b], outward=[0, 0, 1], up="+Y", units="metres", doors=[],
                frontage_m=1.2, eave_side_m=.18, foundation_m=0, street=members, enterable=False)


def build(brief, job, **options):
    p = Plan(**json.loads(brief.read_text()))
    chosen = "tower" if p.profile == "tower" else "merchant"
    here = Path(__file__).parent
    dependencies = [here / (name + ".py") for name in ("__init__", "compile", "trim", "review", chosen)]
    return build_family(p, job, command="frontage", kind="building", entry=p.id + ".glb",
                        source="Original Thrum civic and market construction with reviewed Grove driftwood albedo.",
                        dependencies=dependencies, author=author, panels=panels, **options)

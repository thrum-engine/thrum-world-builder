"""Build candidate GLBs and retain the original catalogue unchanged."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import subprocess

from ....receipts import atomic_write_json, sha256_file
from ....verify.glb_audit import parse_glb_chunks
from ..package import stats
from . import History
from .model import repaint


def bridge(**query):
    run = subprocess.run(["node", str(Path(__file__).with_name("source.mjs"))],
                         input=json.dumps(query, allow_nan=False, default=str), capture_output=True, text=True)
    if run.returncode:
        raise ValueError(run.stderr.strip())
    return json.loads(run.stdout)


def build(brief, job, library, *, game=None, world=None, anchor=None, size=448, samples=8, measure_only=False):
    r = json.loads(brief.read_text())
    if r.get("schema") != 1 or type(r.get("seed")) is not int or not 0 <= r["seed"] < 2**31:
        raise ValueError("Supply a v1 history and integer seed")
    if not (128 <= size <= 1536 and 1 <= samples <= 128 and 1 <= len(r["views"]) <= 8 and
            all(re.fullmatch(r"[a-z][a-z0-9-]{0,40}", row["name"]) for row in r["views"])):
        raise ValueError("Choose valid review settings and camera names")
    source = bridge(recipe=r, library=library, game=game, world=world, anchor=anchor)
    model, displayed = Path(source.pop("path")), Path(source.pop("preview"))
    cover = {tuple(c["at"]): c["shelter"] for c in r.get("cover", [])}
    if len(cover) != len(r.get("cover", [])) or set(cover) - set(map(tuple, source["points"])):
        raise ValueError("Each canopy position must refer to a distinct support")
    wet = []
    for p, column in zip(source["points"], source["columns"], strict=True):
        state = History(**column, **r["history"])
        if tuple(p) in cover:
            state = replace(state, shelter=cover[tuple(p)])
        wet.append((p, state))
    dry = [(p, replace(c, connected=False, age_years=0)) for p, c in wet]
    job.mkdir(parents=True, exist_ok=False)
    summary = dict(source=source, glb_sha256=sha256_file(model), bytes=model.stat().st_size,
                   original=stats(parse_glb_chunks(model)[0]), history=[dict(at=p, **asdict(c),
                   spray_line_m=round(c.spray_line, 5)) for p, c in wet])
    paths = [job / name for name in ("dry.glb", "weathered.glb")]
    if source["sha256"] != summary["glb_sha256"]:
        raise ValueError("Source model changed during survey")
    for target, rows in zip(paths, (dry, wet), strict=True):
        summary[target.stem] = repaint(model, target, r, rows)
    summary["validation"] = bridge(validate=paths)
    if source["sha256"] != sha256_file(model):
        raise ValueError("Source model changed during finishing")
    atomic_write_json(job / "recipe.json", r)
    atomic_write_json(job / "report.json", summary)
    if not measure_only:
        from .review import compare
        compare({"Published": displayed, "Dry control": paths[0], "Weathered": paths[1]},
                wet[0][1], r, job, size, samples)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("brief", type=Path)
    p.add_argument("job", type=Path)
    p.add_argument("--assets", required=True, dest="library", type=Path)
    p.add_argument("--game", type=Path)
    p.add_argument("--world")
    p.add_argument("--anchor")
    p.add_argument("--size", type=int, default=448)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--measure-only", action="store_true")
    args = p.parse_args()
    report = build(**vars(args))
    print(json.dumps({k: v for k, v in report["weathered"].items() if k != "surfaces"}, indent=2))

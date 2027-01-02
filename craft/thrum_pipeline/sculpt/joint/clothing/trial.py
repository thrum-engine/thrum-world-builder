"""No outfit goes to the page before it has walked, run, reached and raised its arms, and is still on and whole.

    python -m thrum_pipeline.sculpt.joint.clothing.trial [actor ...] [--set dress] [--light] [--wasm web/lab/clothing/cloth.new.wasm]

Without actor ids, use the latest loose garment fixtures in each family.
Without --set, try every loose outfit.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree

from ....contract import ROOT
from . import moves, sew, under
from .body import Form

PACKED = ROOT / "web/public/lab/clothing"
SECONDS = {"stand": 3, "walk": 20, "run": 12, "arms up": 7, "reach": 6}  # any other film: 6, or once through
HEM = 25  # millimetres a shirt's hem may have wandered by the end
TURNED = 25  # millimetres of all hems together that may be folded up by then: a wrinkle that ends there, not a hem that stays inside out
LONGEST = 1.3  # times what it was cut
SLIPPED = 0.1  # seconds in which an arm, a leg or the neck may be outside the opening that goes round it
BULGE = 45  # millimetres further off the skin than in standing, in front and for six tenths of a second, for a shirt that walks against the air. A skirt may


# Millimetres an opening has to stay outside the underwear: where its straps are taken away for clothes with a bare back, and elsewhere. Both lie on the same skin, so
# folding it brings their edges nearer but never past each other; elsewhere the thickness of a hem is enough.
CUT, HOLE = 10, 1


def covers(form: Form, who: str, style: under.Style, worn: np.ndarray) -> bool:
    """For clothes that ask the page to take the underwear's straps away: whether what stays of it is covered in every movement. Both lie on the skin and go
    with it, so neither can slip past the other. What changes is how much skin there is between them, where it folds."""
    if not style.bares:
        return True
    pieces = under.mark(style.fine or form, style, worn)[0]
    P = vstack([p.patch.P[r] for p in pieces for n, r in p.edges if n in under.OPENINGS]).tocsr()
    P = (P @ style.fine.up).tocsr() if style.fine else P
    own, low = under.built_in(form), under.bodice(form)
    there = np.flatnonzero((own > 0) & (form.x[:, 1] < low) & (form.x[:, 1] > form.m["waist_y"]))
    far, k = cKDTree(form.x[there]).query(P @ form.x)
    P, k = P[far < 0.04], there[k[far < 0.04]]
    cut = (own[k] > 0.012) & (low - form.x[k, 1] < 0.012)
    use, row = np.unique(np.r_[P.indices, k], return_inverse=True)
    P = csr_matrix((P.data, row[: len(P.indices)], P.indptr), (P.shape[0], len(use)))
    k, bone, weight = row[len(P.indices) :], form.bone[use].astype(int), form.weight[use] / form.weight[use].sum(1, keepdims=True)
    least = {}
    for name, poses in moves.all_moves(form, who).items():
        d = np.full(len(k), np.inf)
        for J in poses.reshape(len(poses), -1, 4, 4)[::3]:
            x = np.einsum("nk,nkji,nj->ni", weight, J[bone], np.column_stack([form.x[use], np.ones(len(use))]))[:, :3]
            d = np.minimum(d, np.linalg.norm(P @ x - x[k], axis=1))
        least[name] = [round(1000 * float(v), 1) for v in (d[cut].min(), d[~cut].min())]
    worst = np.min(list(least.values()), 0)
    fine = bool(worst[0] >= CUT and worst[1] >= HOLE)
    print(("  passed  " if fine else "  FAILED  ") + json.dumps({"covers": style.name, "at_the_cut_mm": worst[0], "elsewhere_mm": worst[1], "in": [min(least, key=lambda n: least[n][i]) for i in (0, 1)]}), flush=True)
    return fine


def selected_moves(clips: dict, only: list[str] | None) -> dict:
    """Keep the starting pose, and require every requested movement to run."""
    if not only:
        return clips
    wanted = {name.casefold() for name in only}
    missing = wanted.difference(name.casefold() for name in clips)
    if missing:
        raise ValueError(f"Unknown movement: {', '.join(sorted(missing))}. Available: {', '.join(clips)}")
    return {k: v for k, v in clips.items() if k == "stand" or k.casefold() in wanted}


def trial(form: Form, who: str, outfit: Path, wasm: Path | None = None, only: list[str] | None = None, soft: bool = True) -> tuple[bool, list[dict]]:
    """`outfit` is the json file of a packed outfit. True if it may go out, and what was measured in each movement."""
    clips = selected_moves(moves.all_moves(form, who), only)
    flesh = soft and (ROOT / f"web/public/lab/softbody/{who}/flesh.json").is_file()
    job, at, meet, under_her = {"flesh": who, "moves": []}, 0, moves.speeds(who), moves.grounds(who)
    for name, p in clips.items():
        # A landing or a seated pose loads the cloth too. Use the same body throughout.
        job["moves"].append({"name": name, "from": at, "count": len(p), "seconds": SECONDS.get(name, max(6, len(p) / moves.RATE)), "flesh": bool(flesh), "meet": meet.get(name, 0), **under_her.get(name, {})})
        at += len(p)
    out, fine = [], True
    with tempfile.TemporaryDirectory(prefix="thrum-clothing-") as tmp:
        t = Path(tmp)
        (t / "job.json").write_text(json.dumps(job))
        (t / "job.bin").write_bytes(np.concatenate(list(clips.values())).astype("<f4").tobytes())
        run = subprocess.Popen(["node", str(sew.LAB / "trial.mjs"), str(outfit), str(t / "job.json"), str(t / "job.bin"), *([str(wasm)] if wasm else [])], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in run.stdout:
            r = json.loads(line)
            r["passed"] = abs(r["hem_moved_mm"]) <= HEM and not r["overlong_threads"] and not r["overlong_drawn"] and r["hem_turned_up_mm"] <= TURNED and all(s <= SLIPPED for _, s in r["slipped"].values()) and (r["skirt"] or not r["meets_air_m_s"] or r["stands_off_mm"] <= BULGE)
            fine &= r["passed"]
            out.append(r)
            print(("  passed  " if r["passed"] else "  FAILED  ") + json.dumps(r), flush=True)
        if run.wait():
            raise RuntimeError(f"The trial stopped: {run.stderr.read()[-2000:]}")
    return fine, out


def body(outfit: Path) -> Path:
    """The character an outfit was sewn for, found by its fingerprint. One published since with another head but the same body will do as well."""
    mark = json.loads(outfit.read_text())["sha256"]
    now = ROOT / "web/public/actors" / outfit.parent.name / "actor.json"
    if now.is_file():
        about = json.loads(now.read_text())
        if mark in (about["sha256"], *about.get("same_body_as", [])):
            return now.with_name("character.glb")
    for about in sorted((ROOT / "workspace/joint").glob("*/*/actor/actor.json")):
        if json.loads(about.read_text()).get("sha256") == mark:
            return about.with_name("character.glb")
    raise FileNotFoundError(f"No character in workspace/joint is the one {outfit.parent.name}'s clothes were sewn for. Sew them once more.")


def loose(folder: Path, name: str | None) -> list[dict]:
    listed = folder / "wardrobe.json"
    if listed.is_file():
        sets = json.loads(listed.read_text())["sets"]
    elif (folder / "outfit.json").is_file():
        sets = [{"id": "casual", "kind": "loose", "file": "outfit", "light": "light"}]
    else:
        return []
    return [s for s in sets if s["kind"] == "loose" and name in (None, s["id"])]


def examples(packed: Path, name: str | None = None) -> list[str]:
    """Loose garment tests stay with the body they were sewn for, even after it leaves the menu."""
    latest = {}
    for folder in sorted(packed.iterdir()):
        if not folder.is_dir() or not loose(folder, name):
            continue
        tag = re.search(r"-v(\d+)$", folder.name)
        family, version = (folder.name[:tag.start()], int(tag[1])) if tag else (folder.name, -1)
        if family not in latest or version > latest[family][0]:
            latest[family] = (version, folder.name)
    return [latest[k][1] for k in sorted(latest)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="*")
    p.add_argument("--set", help="one set of clothes by its name in wardrobe.json")
    p.add_argument("--light", action="store_true", help="the outfit for phones")
    p.add_argument("--wasm", type=Path, help="another build of the solver")
    p.add_argument("--only", nargs="+", help="some of the movements")
    p.add_argument("--stiff", action="store_true", help="without the soft body")
    o = p.parse_args()
    from .body import CACHE

    ids = o.ids or examples(PACKED, o.set)
    if not ids:
        p.error("No loose clothes to test. Build a loose outfit before replacing the solver.")
    good = True
    for who in ids:
        sets = loose(PACKED / who, o.set)
        if not sets:
            p.error(f"{who} has no loose outfit matching {o.set!r}")
        for outfit in (PACKED / who / f"{s['light' if o.light else 'file']}.json" for s in sets):
            form = Form(body(outfit), CACHE)
            form.measure()
            print(who, outfit.stem, flush=True)
            good &= trial(form, who, outfit, o.wasm, o.only, not o.stiff)[0]
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()

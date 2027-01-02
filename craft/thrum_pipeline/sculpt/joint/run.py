"""Sculpt one character from a workspace of ten views.

    python -m thrum_pipeline.sculpt.joint.run workspace/joint/ciara2 --tag v7

The workspace holds `views/`, `maps/` (see `maps.py` and `closeup.py`) and `cameras.json`. The steps go from coarse to fine:

- `body`    one body shape, one pose and small changes per photograph, with the cameras, by Newton steps
- `lock`    the front photograph is copied as closely as it can be and locked, then each other view in turn adds what
            the locked ones could not see
- `settle`  all ten together, with one shared set of normals
- `toes`    five toes are set into each of the body model's smooth feet and fitted to the photographs
- `refine`  head, arms and legs are moved until each looks like its sharp pictures (`refine.py`), after the cameras of a
            character sheet's heads have been found (`stand.py`). Two minutes a part on a
            rented GPU, an hour on a Mac: `python -m thrum_pipeline.sculpt.joint.pod do ...` runs it there
- `ears`    the ears are fitted as things of their own (`ears.py`)
- `nails`   fingers and toes get their nails (`nails.py`), whose plates `actor.py` adds as a part of their own
- `creases` the skin of hands and feet gets its folds and lines (`creases.py`)
- `detail`  creases and skin folds of everything the steps before it did not work on
- `export`  the viewer's files

Each step is saved, so `--from` resumes at any of them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.detail import Fine, pose_fine, solve_detail
from thrum_pipeline.sculpt.joint.eyes import close_lips, meet_lids
from thrum_pipeline.sculpt.joint.fit import State, _freeze, camera, correspond, fit_body, pose_body, search_arms, seen, through_lens, view_rotvec
from thrum_pipeline.sculpt.joint.model import VIEW_ORDER, Skin, View, load_views, raster, vertex_normals
from thrum_pipeline.sculpt.joint.lock import lay_over, load_depths, settle, solve_locked
from thrum_pipeline.sculpt.joint.newton import fit_newton
from thrum_pipeline.sculpt.joint.toes import wear
from thrum_pipeline.sculpt.sparse_multires import compute_vertex_normals

STEPS = ("body", "lock", "settle", "toes", "refine", "ears", "nails", "creases", "detail", "export")


def solved_cameras(views: list[View], st: State) -> dict:
    """The fitted cameras in the orbit form the audit and the Sculpt Inspector read."""
    out = {}
    for k, vw in enumerate(views):
        r, u, _, ppm, cx, cy = _freeze(camera(st, vw, k))
        target = -(cx - vw.width / 2) / ppm * r + (cy - vw.height / 2) / ppm * u
        far = float(st.lens) < 0.02
        dist = 4.0 if far else 1.0 / float(st.lens)
        d = {"camera_mode": "ortho" if far else "pinhole", "mode": "ortho" if far else "pinhole", "azimuth_deg": vw.az0 + float(np.degrees(st.cam[k, 0])), "elevation_deg": vw.el0 + float(np.degrees(st.cam[k, 1])),
             "distance_m": dist, "focal_mm": 85.0 if far else ppm * dist * 36.0 / vw.width, "sensor_width_mm": 36.0, "ortho_scale_m": vw.width / ppm, "width": 1664, "height": 2496,
             "target_blender_m": [float(x) for x in target], "target_gltf_m": [float(target[0]), float(target[2]), float(-target[1])]}
        out[vw.name] = {"camera": d, "stats": {}}
    return {"views": out}


def calibrated(skin: Skin, ws: Path, height: int, st: State) -> list[View]:
    """Views whose predicted normals have had each image's own tilt removed, judged against the current body."""
    views = load_views(ws, height)
    rest, j = skin.rest(st.beta)
    for k, vw in enumerate(views):
        v, true, _ = seen(skin, st, vw, k, rest + st.offset, j)
        n = vertex_normals(true, skin.tris_t).numpy()
        correspond(skin, v.numpy().astype(np.float64), n, _freeze(camera(st, vw, k)), vw, 20.0, 20000, np.random.default_rng(0), True)
    return views


def score(true: np.ndarray, tris: np.ndarray, view: View, cam, lens: float) -> dict:
    """Outline and normal agreement for one view, measured in millimetres and degrees."""
    r, u, t, ppm, cx, cy = cam
    v = through_lens(true, cam, view, lens)
    c, (tid, _) = raster(v, tris, r, u, t, ppm, cx, cy, view.width, view.height)
    hit = tid >= 0
    from thrum_pipeline.sculpt.joint.model import contour_points
    p, _ = contour_points(hit)
    mm = 1000.0 / ppm
    d1 = view.tree.query(p)[0] * mm
    from scipy.spatial import cKDTree
    d2 = cKDTree(p).query(view.contour)[0] * mm
    d = np.concatenate([d1, d2])
    vn = compute_vertex_normals(true, tris)
    ys, xs = np.nonzero(hit & view.mask & (view.inside > 3))
    sel = np.random.default_rng(0).choice(len(ys), min(200000, len(ys)), replace=False)
    ys, xs = ys[sel], xs[sel]
    tr = tris[tid[ys, xs]]
    n = vn[tr].mean(1) @ np.stack([r, u, t], 1)
    n /= np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
    a = np.degrees(np.arccos(np.clip((n * view.normal[ys, xs]).sum(1), -1, 1)))
    return {"iou": round(float((hit & view.mask).sum() / (hit | view.mask).sum()), 4), "spill_pct": round(100 * float((hit & ~view.mask).sum() / view.mask.sum()), 2),
            "outline_mm_p50": round(float(np.median(d)), 2), "outline_mm_p90": round(float(np.percentile(d, 90)), 2), "normal_deg_p50": round(float(np.median(a)), 2), "normal_deg_p90": round(float(np.percentile(a, 90)), 2)}


def score_all(skin, views, st, x=None, fine=None) -> dict:
    out = {}
    for mode in ("per_view_pose", "one_pose"):
        out[mode] = {}
        for k, vw in enumerate(views):
            s2 = st if mode == "per_view_pose" else State(st.beta, st.pose, torch.zeros_like(st.view_pose), st.cam, st.offset, st.lens)
            if x is None:
                rest, j = skin.rest(s2.beta)
                v = pose_body(skin, s2, rest + s2.offset, j, view_rotvec(skin, s2, k))[0].numpy().astype(np.float64)
                tris = skin.tris
            else:
                v, tris = pose_fine(skin, fine, s2, x, k), fine.tris
            out[mode][vw.name] = score(v, tris, vw, _freeze(camera(st, vw, k)), float(st.lens))
    return out


def show(rep: dict, label: str) -> None:
    for mode, rows in rep.items():
        print(f"-- {label} [{mode}]")
        for n, m in rows.items():
            print(f"   {n:10s} iou {m['iou']:.3f} spill {m['spill_pct']:4.1f}%  outline {m['outline_mm_p50']:4.1f}/{m['outline_mm_p90']:5.1f} mm  normal {m['normal_deg_p50']:4.1f}/{m['normal_deg_p90']:4.1f} deg", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--from", dest="start", choices=STEPS, default="body")
    ap.add_argument("--to", dest="stop", choices=STEPS, default="export")
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ws, out = a.workspace, a.workspace / a.tag
    out.mkdir(parents=True, exist_ok=True)
    todo = STEPS[STEPS.index(a.start) : STEPS.index(a.stop) + 1]
    t0 = time.monotonic()
    skin = Skin()
    lm = marks = None
    if {"body", "lock", "settle", "detail"} & set(todo) and (ws / "views").is_dir():
        cache = ws / "landmarks.pt"
        if not cache.is_file():
            from thrum_pipeline.sculpt.joint.landmarks import detect

            torch.save(detect(skin, ws), cache)
        lm = torch.load(cache)
    if "body" in todo:
        v = load_views(ws, 624)
        st = fit_body(skin, v, search_arms(skin, State.initial(skin, len(v)), v[VIEW_ORDER.index("front")]), steps=200, landmarks=lm)
        cache = ws / "hand_marks.pt"
        if not cache.is_file():
            from thrum_pipeline.sculpt.joint.hand_marks import detect as find_hands

            torch.save(find_hands(skin, ws, st, load_views(ws, 1248)), cache)
        marks = torch.load(cache, weights_only=False)
        v = load_views(ws, 832)
        st = fit_newton(skin, v, st, landmarks=lm, marks=marks, rounds=8)
        st = fit_newton(skin, v, st, landmarks=lm, marks=marks, rounds=8, w_shape=1e-4, w_pose=0.2, reach=(24, 8))
        st.save(out / "body.npz")
        show(score_all(skin, calibrated(skin, ws, 1248, st), st), "body")
    if "lock" in todo:
        st, v = State.load(out / "body.npz"), load_views(ws, 1664)
        if (ws / "hand_marks.pt").is_file():
            marks = torch.load(ws / "hand_marks.pt", weights_only=False)
        st, record = solve_locked(skin, v, st, landmarks=lm, marks=marks, depths=load_depths(ws, v), each=lambda name, now: now.save(out / f"stage_{name}.npz"))
        st.save(out / "locked.npz")
        (out / "locks.json").write_text(json.dumps(record, indent=1))
    if "settle" in todo:
        st, b = State.load(out / "locked.npz"), State.load(out / "body.npz")
        plain = State(b.beta, b.pose, st.view_pose, st.cam, torch.zeros_like(st.offset), st.lens)  # the body as it was before any sculpting
        st = settle(skin, load_views(ws, 1664), st, lay_over(skin, plain), landmarks=lm)
        st.save(out / "surface.npz")
        show(score_all(skin, calibrated(skin, ws, 1248, st), st), "surface")
    if "toes" in todo:
        st, v = State.load(out / "surface.npz"), load_views(ws, 2496)
        np.save(out / "toes_rest.npy", wear(skin, Fine(skin), v, st).astype(np.float32))
    fine, latest = Fine(skin), lambda *names: next((out / f"{n}_rest.npy" for n in names if (out / f"{n}_rest.npy").is_file()), None)
    if "refine" in todo and (ws / "maps" / "sharp.json").is_file():
        from thrum_pipeline.sculpt.joint.refine import GROUPS, find_points, listing, refine
        from thrum_pipeline.sculpt.joint.stand import listed_heads, stand

        if not (ws / "maps" / "closeup_points.npz").is_file():
            find_points(ws, skin)
        x, facts, have = np.load(out / "toes_rest.npy").astype(np.float64), {}, {e["part"] for e in listing(ws).values()}
        if listed_heads(ws):  # heads of a character sheet, each with a camera of its own
            stand(ws, a.tag, skin, x)
        for group, parts in GROUPS.items():
            if have & set(parts):
                x, told = refine(ws, a.tag, skin, fine, x, parts=(group,))
                facts |= told
        np.save(out / "refined_rest.npy", x)
        np.save(out / "free.npy", fine.free.astype(np.float32))
        (out / "refined_rest.json").write_text(json.dumps(facts, indent=1))
    if "ears" in todo and any((ws / "maps" / n).is_file() for n in ("closeup.json", "sharp.json")):
        from thrum_pipeline.sculpt.joint.ears import ears

        if (out / "free.npy").is_file():
            fine.free = np.load(out / "free.npy").astype(np.float64)
        np.save(out / "ears_rest.npy", ears(ws, a.tag, skin, fine, np.load(latest("refined", "toes")).astype(np.float64)))
        np.save(out / "free_after_ears.npy", fine.free.astype(np.float32))
    if "nails" in todo and (ws / "maps" / "sharp.json").is_file():
        from thrum_pipeline.sculpt.joint.nails import keep, nails

        for held in ("free_after_ears.npy", "free.npy"):
            if (out / held).is_file():
                fine.free = np.load(out / held).astype(np.float64)
                break
        x, told = nails(ws, a.tag, skin, fine, np.load(latest("ears", "refined", "toes")).astype(np.float64))
        np.save(out / "nails_rest.npy", x)
        np.save(out / "free_after_nails.npy", fine.free.astype(np.float32))
        keep(out / "nails.npz", told)
    if "creases" in todo and (ws / "maps" / "sharp.json").is_file():
        from thrum_pipeline.sculpt.joint import creases

        for held in ("free_after_nails.npy", "free_after_ears.npy", "free.npy"):
            if (out / held).is_file():
                fine.free = np.load(out / held).astype(np.float64)
                break
        x, told = creases.creases(ws, a.tag, skin, fine, np.load(latest("nails", "ears", "refined", "toes")).astype(np.float64), nails=out / "nails.npz")
        creases.keep(out, x, fine, told)
    if "detail" in todo:
        st = State.load(out / "surface.npz")
        start = latest("creases", "nails", "ears", "refined", "toes")
        base = np.load(start).astype(np.float64) if start else None
        for held in ("free_after_creases.npy", "free_after_nails.npy", "free_after_ears.npy", "free.npy"):
            if (out / held).is_file():
                fine.free = np.load(out / held).astype(np.float64)
                break
        v = calibrated(skin, ws, 2496, st)
        x = solve_detail(skin, fine, v, st, base=base)
        if lm:
            x = x + fine.P @ meet_lids(skin, st, x[: len(skin.index)], lm["front"], v[0])
        x = x + fine.P @ close_lips(skin, x[: len(skin.index)])
        np.save(out / "detail_rest.npy", x)
        if (out / "form_rest.npy").is_file():  # made from the sculpt before this one (form.py, onto_cast.py)
            (out / "form_rest.npy").replace(out / "form_rest_before.npy")
        rep = score_all(skin, calibrated(skin, ws, 1248, st), st, x, fine)
        (out / "scores.json").write_text(json.dumps(rep, indent=1))
        show(rep, "detail")
    if "export" in todo:
        from thrum_pipeline.sculpt.joint.export import export

        st = State.load(out / "surface.npz")
        export(skin, fine, st, np.load(out / "detail_rest.npy"), load_views(ws, 624), ws, out)
    print(f"[joint {ws.name}/{a.tag}] {', '.join(todo)} in {time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

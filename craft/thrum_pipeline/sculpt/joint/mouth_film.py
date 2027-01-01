"""What a person's mouth does while they talk, read from films of them: how far the jaw is open, how much of both rows of teeth shows, and the outline of the opening.

    python -m thrum_pipeline.sculpt.joint.mouth_film <name>=<workspace>/<tag> [clip.mp4 ...] --frames [--moments 120]     lays the moments out in DIR/<name>/film
    python -m thrum_pipeline.sculpt.joint.filmed parts DIR/<name>/film                                                   marks lips, teeth and tongue in them (needs a graphics card)
    python -m thrum_pipeline.sculpt.joint.mouth_film <name>=<workspace>/<tag> [clip.mp4 ...] [--moments 120] [--pictures DIR] [--out DIR]

Stills of expressions (`mouth_moods`) say little about speech: there the lower lip hangs, and in talking it covers the lower teeth nearly all the time. So the
same is read from frames of the person's talking films, by default DIR/<person>/<person>_clip_talk_*.mp4 and <person>_say_*.mp4. The evaluation lines and unseen
recordings are kept out of the fit, even at rest. The face of every frame as numbers, and the lens, come from `filmed.reading`. Of all frames those moments are taken that differ most from each other in the
shape of the mouth, so that a rare wide "ee" counts as much as the many half open mouths. The teeth are the person's own from `mouth_fit` and are not changed.

Teeth that show say how far the jaw is open. Teeth that do not show say something too: they are behind the lower lip, so the jaw is open at least that far.

Writes DIR/<name>/films.json, a row for each moment with the face's numbers, which `mouth_data` hands to the page. Run again, it goes on where it stopped.
About 10 s for each moment, 4 GB.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...contract import ROOT
from . import filmed
from .lip_boundary import line_end, middle
from .model import Skin
from .mouth import Arches, Dental, landmarks, turned
from .mouth_data import Character
from .mouth_fit import folder, miss, overlay
from .mouth_moods import in_picture, incisors, lifted, lower_seen, middle_edges, opening, rim, rim_slots, seen_lips, shows, tips
from .teeth import SEEN, Fit, Moves, Shot

COVER = 0.4  # mm that a lip which hides the lower teeth reaches past their edge
RIM = 0.35  # mm that the marks reach past a tooth's edge, in the middle of all frames where the edge itself was found

# These are script ids, shared by every performer (workspace/studies/mouth/PLAN.md).
EVALUATION = frozenset("say_letters say_help say_boxes say_fury say_back say_same_calm say_same_sad say_goose_laugh_b".split())


def for_training(key: str) -> bool:
    return "unseen" not in key.lower() and key not in EVALUATION


def training_clips(folder: Path, who: str, selected: list[Path]) -> list[Path]:
    candidates = selected or [c for q in ("clip_talk_*.mp4", "say_*.mp4") for c in sorted(folder.glob(f"{who}_{q}"))]
    keep = [c for c in candidates if for_training(filmed.short(c))]
    if selected and len(keep) < len(selected):
        names = ", ".join(c.name for c in selected if c not in keep)
        raise ValueError(f"Reserved for evaluation, cannot learn from {names}")
    return keep


def spread(shapes: np.ndarray, count: int) -> list[int]:
    """Those rows that lie furthest from each other: each new one is the one furthest from all before it, beginning with the most unusual."""
    far = np.linalg.norm(shapes - np.median(shapes, 0), axis=1)
    out = [int(far.argmax())]
    near = np.linalg.norm(shapes - shapes[out[0]], axis=1)
    while len(out) < min(count, len(shapes)):
        out.append(int(near.argmax()))
        near = np.minimum(near, np.linalg.norm(shapes - shapes[out[-1]], axis=1))
    return out


def shot(name: str, img: np.ndarray, lens: float, points: np.ndarray, unsure: np.ndarray, fit: Fit, margin: float = 0.35) -> Shot:
    """One frame as the fit wants it, with the points that the face was read from."""
    s = Shot(name, img, img[:8, :8], 1.0, (0.0, 0.0), lens, False, points, unsure)
    p = s.uv[fit.slot][fit.is_lip]
    a, b = p.min(0), p.max(0)
    m = margin * (b[0] - a[0])
    (x0, y0), (x1, y1) = np.maximum(0, np.floor(a - m)).astype(int), np.ceil(b + m).astype(int)
    s.corner, s.crop = (float(x0), float(y0)), s.whole[y0:y1, x0:x1].copy()
    return s


def settled(fit: Fit, s, v, marks: np.ndarray, log=None) -> tuple[object, dict]:
    """The head and the jaw put where the marks in the picture say the teeth are."""
    up, low = middle_edges(fit)
    (u, mm), (d, _) = in_picture(turned(up, fit.up, fit.cu), s, v), in_picture(turned(low, v.low, fit.cl), s, v)
    x = (u[:, 0].mean() + d[:, 0].mean()) / 2 + s.corner[0]
    m = middle(marks, x, 3.0 * mm)
    say = {"marks": {k: None if q is None else round(q / mm, 2) for k, q in m.items() if k.endswith("high")}}
    if m["top"] is None:
        return v, say
    # The upper teeth's edge shows if there is something else than lip below it.
    if (m["upper_high"] or 0) > 0.8 * mm and (m["under"] or 0) > 0.8 * mm:
        off = (m["upper"] - s.corner[1] - u[:, 1].mean()) / mm  # further down in the picture than in the fit
        say["edge"] = round(float(off), 2)
    angles = np.arange(-3.0, 40.0, 0.25)
    path = np.array([in_picture(turned(low, z, fit.cl), s, v)[0][:, 1].mean() for z in fit.arc(angles)]) + s.corner[1]
    path = np.maximum.accumulate(path) + 1e-9 * np.arange(len(path))
    at = lambda y: float(np.interp(y, path, angles))
    was = opening(fit, s, v)
    high, seen = (m["bottom"] - m["top"]) / mm, (m["lower_high"] or 0) / mm
    if seen > 0.5 and m["lower"] is not None and not (m["upper"] is not None and m["lower"] - m["upper"] < 0.3 * mm):
        now, sure = at(m["lower"]), True  # their own edge
    elif seen > 0.5:
        now, sure = min(was, at((m["upper"] or m["lower"]) + 0.3 * mm)), True  # behind the upper ones: closed at least that far
    elif high > 1.5:
        now, sure = max(was, at(m["bottom"] + COVER * mm)), False
    else:
        now, sure = was, False
    if log:
        log("   ", say, "jaw", round(was, 1), "->", round(now, 1), "sure" if sure else "")
    if abs(now - was) > 0.1:
        v.low = fit.arc(np.array([now]))[0]
    return v, {**say, "jaw_before": round(was, 2), "jaw_seen": sure}


class Reader:
    """Everything one process needs to read frames of one person."""

    def __init__(self, name: str, body: str, out: Path) -> None:
        import torch

        torch.set_num_threads(2)
        self.skin = skin = Skin()
        dental, (slot, at) = Dental(skin.adapter), landmarks(skin.adapter)
        ch = Character.load(skin, dental, name, ROOT / "workspace/joint" / body.removeprefix("workspace/joint/"))
        self.fit, self.known, self.where = Fit(skin, dental, Arches(dental).allow_single(SEEN).allow_arch(), ch.v, Moves(skin.adapter, at)), np.load(out / "joint.npz"), out / "film"
        for k in ("tau", "up", "bite", "H"):
            setattr(self.fit, k, self.known[k])
        self.slots = rim_slots(skin)
        self.rest_x = [ch.v[at[[int(np.flatnonzero(slot == k)[0]) for k in q]], 0] for q in self.slots]

    def read(self, key: str, frame: int, seconds: float, lens: float, psi: np.ndarray, points: np.ndarray, unsure: np.ndarray) -> dict:
        fit, t0, f = self.fit, time.monotonic(), self.where / f"{key}_{frame:03d}_film.jpg"
        marks = np.asarray(Image.open(f.with_name(f.stem + "_parts.png")))
        s = shot(f"{key}_{frame:03d}", np.asarray(Image.open(f).convert("RGB")), lens, points, unsure, fit)
        v = fit.run([s], plan=((None, 6),), teeth_sd=(1.5, 1.5), frozen=True, lens_sd=2.0)[0]
        v = fit.run([s], plan=((0.8, 3), (0.6, 2)), views=[fit.place_jaw(s, v)], frozen=True, lens_sd=2.0)[0]
        find = lambda v: rim(s.whole, *(s.uv[q] for q in self.slots), incisors(fit, s, v))
        edges = find(v)
        v, up = lifted(fit, s, v, edges)
        if up:
            edges = find(v)
        v, told = settled(fit, s, v, marks)
        # Teeth that are together have no dark below them that their edge could be found by. There the marks say it.
        if (off := told.get("edge", RIM) - RIM) and 0.8 < abs(off) < 4:
            v.t = v.t + v.R @ [0, -off * 1e-3, 0]
            up, edges = up - off, find(v)
            v, told = settled(fit, s, v, marks)
        assert np.allclose(fit.bite, self.known["bite"]), "the bite moved, and every angle is counted from it"
        sure = fit.support([s], [v])[1].get(s.name, 9.0)
        row = {"film": key, "frame": frame, "time": round(seconds, 3), "raised": round(up, 2), "open": round(opening(fit, s, v), 2), **{k: None if q is None else float(q) for k, q in shows(fit, s, v, edges).items()}, **told, "support": sure, "lower_places": lower_seen(fit, s, v), **miss(fit, s, v)}
        overlay(fit, s, v, self.where / f"{s.name}.png")
        print({k: q for k, q in row.items() if k not in ("found", "of", "time")}, f"{time.monotonic() - t0:.0f} s", flush=True)
        return {**row, "lips": seen_lips(s, v, edges, self.slots, self.rest_x), "red": borders(marks), "camera": {"R": v.R.ravel().round(6).tolist(), "t": np.round(v.t, 6).tolist(), "f": round(float(v.f), 2), "c": [s.whole.shape[1] / 2, s.whole.shape[0] / 2]}, "psi": np.round(psi, 4).tolist()}


READER: Reader | None = None


def _begin(*a) -> None:
    global READER
    READER = Reader(*a)


def _one(a: tuple) -> dict:
    return READER.read(*a)


def borders(marks: np.ndarray, count: int = 31) -> dict | None:
    """Where the red of both lips ends, above and below, as points in the picture from the corner on the left to the one on the right."""
    out, lips = {}, np.isin(marks, (filmed.UPPER_LIP, filmed.LOWER_LIP))
    xs = np.flatnonzero(lips.sum(0) > 1)
    if len(xs) < 60:
        return None
    wide = xs[-1] - xs[0]
    for name, k, end in (("upper", filmed.UPPER_LIP, np.min), ("lower", filmed.LOWER_LIP, np.max)):
        m = cv2.morphologyEx((marks == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, parts, about, _ = cv2.connectedComponentsWithStats(m)
        m = parts == 1 + int(np.argmax(about[1:, cv2.CC_STAT_AREA])) if len(about) > 1 else m > 0
        line = []
        for x in np.linspace(xs[0] + 0.05 * wide, xs[-1] - 0.05 * wide, count):
            y = [float(end(np.flatnonzero(m[:, c]))) for c in range(int(x) - 1, int(x) + 2) if m[:, c].any()]
            if y:
                line.append([round(float(x), 1), round(float(np.median(y)) + (0 if k == filmed.UPPER_LIP else 1), 1)])
        if len(line) < 0.7 * count:
            return None
        out[name] = line
    return out


def ends(img: np.ndarray, corners: np.ndarray, lips: dict | None, camera: dict) -> list:
    """Where the mouth ends in the picture, left and right: x, y, and 1 where the lips part right up to there, 0 where they touch before it. None where nothing says it.
    corners: the detector's points there. lips, camera: as in a row of films.json."""
    out, mm = [], camera["f"] / (1e3 * abs((np.array(camera["R"]).reshape(3, 3) @ [0, 1.52, 0.09] + camera["t"])[2]))
    for side, k in ((-1, 0), (1, -1)):
        c = np.asarray(corners[k], float)
        if lips:
            up, low = (np.array(lips[n]["line"]) for n in ("upper", "lower"))
            inside = up[k, 0] - side * 1.5 * mm
            gap = np.interp(inside, low[:, 0], low[:, 1]) - np.interp(inside, up[:, 0], up[:, 1])
            c = (up[k] + low[k]) / 2
            if gap > 0.5 * mm:
                out.append([round(float(c[0]), 1), round(float(c[1]), 1), 1])
                continue
        found = line_end(img, c, side, mm)
        out.append(None if found is None else [round(float(c[0] + side * found[0] * mm), 1), round(float(c[1] + found[1] * mm), 1), 0])
    return out


def sharp(img: np.ndarray, row: dict) -> list[float]:
    """Takes the outline of a row that was read before `rim` went on to the true corners there as well, in place, and says how far each end moved out."""
    lips = row["lips"]
    old, line = {n: np.array(lips[n]["line"], float) for n in ("upper", "lower")}, {}
    line["upper"], line["lower"], moved = tips(img, old["upper"], old["lower"], lips["f"] / (1e3 * abs((np.array(lips["R"]).reshape(3, 3) @ [0, 1.52, 0.09] + lips["t"])[2])))
    for n, l in line.items():
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        l = np.stack([np.interp(np.linspace(0, way[-1], len(old[n])), way, l[:, i]) for i in (0, 1)], 1)
        m, d, at = len(l) - 1, np.diff(l, axis=0), []
        for s in lips[n]["at"]:  # the detector's points, on the new line
            i = min(int(s * m), m - 1)
            p = old[n][i] * (1 - s * m + i) + old[n][i + 1] * (s * m - i)
            t = np.clip(((p - l[:-1]) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            j = int(np.argmin(np.linalg.norm(l[:-1] + t[:, None] * d - p, axis=1)))
            at.append((j + t[j]) / m)
        at = np.maximum.accumulate(at)
        at[0], at[-1] = 0.0, 1.0
        lips[n] = {"line": l.round(1).tolist(), "x": lips[n]["x"], "at": np.round(at, 4).tolist()}
    row["tips"] = [round(v, 2) for v in moved]
    return moved


def middle_of(row: dict) -> list[float]:
    """The middle of the picture that a row's outline and camera are given for."""
    return row["camera"].get("c") or (row.get("lips") or {}).get("c") or [512.0, 512.0]


def with_ends(rows: list[dict], clips: list[Path], skin: Skin) -> list[dict]:
    """The rows with `ends`, looked for in the films themselves."""
    slots, films, out = rim_slots(skin)[0][[0, -1]], {filmed.short(c): c for c in clips}, [dict(r) for r in rows]
    for name in dict.fromkeys(r["film"] for r in rows):
        if name not in films:
            continue
        seen, mine, film = filmed.reading(films[name])["points"], {}, cv2.VideoCapture(str(films[name]))
        for r in out:
            if r["film"] == name:
                mine.setdefault(r["frame"], []).append(r)
        for i in range(max(mine) + 1):
            ok, img = film.read()
            if ok and i in mine:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                for r in mine[i]:
                    k = 2 * middle_of(r)[0] / img.shape[1]  # outline and camera may be given for the picture at another size
                    at = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k != 1 else rgb
                    if r.get("lips") and "tips" not in r:
                        sharp(at, r)
                    r["ends"] = ends(at, np.asarray(seen[i])[slots][:, :2] * k, r.get("lips"), r["camera"])
    return out


def fresh(rows: list[dict], clips: list[Path], where: Path) -> list[dict]:
    """The same moments with the faces' numbers as `filmed.reading` gives them now: those are read better from time to time, the teeth and the outline of the lips stay as they were seen.
    And with the borders of the red, out of the marks beside the frames."""
    faces = {}
    for c in clips:
        if (name := filmed.short(c)) in {r["film"] for r in rows}:
            psi = filmed.reading(c)["psi"]
            faces[name] = psi - np.median(psi[filmed.REST], 0)  # against the frames before the person begins, as everywhere
    out = []
    for r in rows:
        marks = where / f"{r['film']}_{r['frame']:03d}_film_parts.png"
        red = borders(np.asarray(Image.open(marks))) if marks.is_file() else r.get("red")
        out.append({**r, "red": red, **({"psi": [round(float(v), 4) for v in faces[r["film"]][r["frame"]]]} if r["film"] in faces else {})})
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("person")
    ask.add_argument("clips", nargs="*", type=Path)
    ask.add_argument("--moments", type=int, default=120)
    ask.add_argument("--frames", action="store_true", help="only write the frames")
    ask.add_argument("--numbers", action="store_true", help="only bring the faces' numbers of the moments already read up to date")
    ask.add_argument("--ends", action="store_true", help="only look again where the mouth ends in the moments already read")
    ask.add_argument("--rest", action="store_true", help="take the moments before the person begins, two of each film, which say where the mouth ends at rest")
    ask.add_argument("--workers", type=int, default=1, help="processes side by side, 4 GB each")
    ask.add_argument("--pictures", type=Path, default=ROOT / "workspace/studies/pictures")
    ask.add_argument("--out", type=Path, default=ROOT / "workspace/studies/mouth/real")
    a = ask.parse_args()
    name, body = a.person.split("=")
    who = name if (a.pictures / name).is_dir() else re.sub(r"-v\d+$", "", name)
    out = a.out.resolve() / name
    where, plan = out / "film", out / "film/moments.npz"
    where.mkdir(parents=True, exist_ok=True)
    pictures = folder(a.pictures)
    clips = training_clips(pictures / who, who, a.clips)
    if a.ends or a.numbers:
        file = out / "films.json"
        rows = [r for r in json.loads(file.read_text()) if for_training(r["film"])]
        if not rows:
            raise SystemExit("No training moments left in films.json. Run --frames with the training films.")
        changed = with_ends(rows, clips, Skin()) if a.ends else fresh(rows, clips, where)
        file.write_text(json.dumps(changed))
        return
    if a.frames or not plan.is_file():
        if not clips:
            raise SystemExit("no talking film of this person")
        skin = Skin()
        _, at = landmarks(skin.adapter)
        is_lip = (np.asarray(skin.adapter.vertex_groups["upper_lip"]) > 0.5)[at] | (np.asarray(skin.adapter.vertex_groups["lower_lip"]) > 0.5)[at]
        basis = np.asarray(skin.adapter.expression_basis)[:, np.unique(at[is_lip])].reshape(len(skin.adapter.expression_basis), -1)
        reads = [(filmed.short(c), filmed.reading(c)) for c in clips]
        faces = [r["psi"] - np.median(r["psi"][filmed.REST], 0) for _, r in reads]  # against the frames before the person begins, as everywhere
        first = np.cumsum([0] + [len(p) for p in faces])
        chosen = [(k := int(np.searchsorted(first, i, side="right") - 1), int(i - first[k])) for i in spread(np.concatenate(faces) @ basis, a.moments)] if not a.rest else []
        chosen = sorted({*chosen, *((k, i) for k in range(len(clips)) for i in (filmed.REST.start + 1, filmed.REST.stop - 2))})
        for k, clip in enumerate(clips):
            want, film = {i for q, i in chosen if q == k}, cv2.VideoCapture(str(clip))
            want = {i for i in want if not (where / f"{reads[k][0]}_{i:03d}_film.jpg").exists()}
            for i in range(max(want, default=-1) + 1):  # one after the other: jumping lands beside the frame in some films
                ok, img = film.read()
                if ok and i in want:
                    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(where / f"{reads[k][0]}_{i:03d}_film.jpg", quality=97)
        pick = lambda f: np.array([f(reads[k][1], k, i) for k, i in chosen])
        np.savez_compressed(plan, film=pick(lambda r, k, i: reads[k][0]), frame=pick(lambda r, k, i: i), seconds=pick(lambda r, k, i: i / float(r["fps"])), lens=pick(lambda r, k, i: float(r["focal"])), psi=pick(lambda r, k, i: faces[k][i]),
                            points=pick(lambda r, k, i: r["points"][i]), unsure=pick(lambda r, k, i: r["unsure"][i]))
        print(f"{len(chosen)} moments of {len(clips)} films in {where}. Next, on a machine with a graphics card: python -m thrum_pipeline.sculpt.joint.filmed parts {where}")
        if a.frames:
            return
    with np.load(plan) as z:
        moments = [dict(zip(z.files, q)) for q in zip(*(z[k] for k in z.files))]
    if any(not for_training(str(m["film"])) for m in moments):
        raise SystemExit("Cached moments include evaluation recordings. Regenerate with --frames.")
    if bare := [m for m in moments if not (where / f"{m['film']}_{m['frame']:03d}_film_parts.png").exists()]:
        raise SystemExit(f"{len(bare)} of {len(moments)} moments have no marks yet: python -m thrum_pipeline.sculpt.joint.filmed parts {where}")
    file = out / "films.json"
    now = {(m["film"], m["frame"]) for m in moments}
    saved = json.loads(file.read_text()) if file.exists() else []
    rows = [r for r in saved if "marks" in r and (r["film"], r["frame"]) in now]
    done = {(r["film"], r["frame"]) for r in rows}
    ask_ = [(str(m["film"]), int(m["frame"]), float(m["seconds"]), float(m["lens"]), m["psi"], m["points"], m["unsure"]) for m in moments if (m["film"], m["frame"]) not in done]
    if a.workers > 1:
        import multiprocessing as mp

        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # or every process takes all the cores there are, and they wait for each other
            os.environ[k] = "2"
        with mp.get_context("spawn").Pool(a.workers, _begin, (name, body, out)) as pool:
            for r in pool.imap_unordered(_one, ask_):
                rows.append(r)
                file.write_text(json.dumps(rows))
    elif ask_:
        _begin(name, body, out)
        for m in ask_:
            rows.append(_one(m))
            file.write_text(json.dumps(rows))
    if not ask_ and len(rows) != len(saved):
        file.write_text(json.dumps(rows))
    print(f"{len(rows)} moments in {file}")


if __name__ == "__main__":
    main()

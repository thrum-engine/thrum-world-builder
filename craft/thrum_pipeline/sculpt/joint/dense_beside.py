"""The shapes that a person's films add to a face, learned beside that person's photographs instead of in their place.

    python -m thrum_pipeline.sculpt.joint.dense_beside workspace/joint/ciara2 --tag v8 --id ciara-v8 [--trial <folder laid out like web/public>]     2 min, 4 GB; instead of `dense learn` and `dense page`

Films and photographs both know the full cheek of a smile, so the films' shapes once replaced the photographs' relief in the lower face. The films have no folds in them, though, so folds had to
be drawn, and looked it. Here the relief of the photographs is played for every picture of a film exactly as the page does it (face.js, `explain`), and only what is then still missing is learned.
In a face read from a film the photographs say how far skin stands out, folds and all, but not where the red of the lips lies: the numbers of the film know that better. So `relief_band`, which
the page plays there, is the relief as dense.py lets a point wear it: all of it out of the skin, none along the skin on the red.
The tracker follows skin, not folds: what is narrower than about SOFT it shows as if it were smooth. Compared with the relief as it is, the films would fill every fold up again, so they are
compared with the relief as softly as they see it themselves. And skin that goes into a fold is lost to the tracker, so inside one the shapes are carried over from the skin on both sides.

Writes workspace/filmed/<id>_shapes.npz and, in the page's face file, `film`, `film_rule` and `relief_band`, with `film_beside: photographs`, by which face.js knows that both belong together.
Has to run again after folds.py, because it is learned beside what that wrote."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from . import dense, folds
from .expressions import HOME

SOFT = 6.0  # mm: what the tracker cannot tell from smooth skin
FOLD = (0.30, 0.60)  # mm: a relief that differs this much from itself 4 mm softer is no fold yet, and one for certain


def softly(shape, a: np.ndarray, mm: float) -> np.ndarray:
    """The same values at the points (sets, points, 3), spread over so many mm along the skin, never from one lip to the other."""
    from scipy import sparse

    i, j = np.concatenate([shape.quads[:, [k, (k + 1) % 4]] for k in range(4)] + [shape.quads[:, [(k + 1) % 4, k]] for k in range(4)]).T
    x = shape.x.numpy().astype(np.float64) * 1e3
    n = len(x)
    d2 = ((x[i] - x[j]) ** 2).sum(1)
    W = sparse.csr_matrix((1 / np.maximum(d2, 0.04), (i, j)), (n, n))
    A = sparse.diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1e-9)) @ W
    step = 0.125 * float(np.median(d2))  # what one half step spreads each way, mm squared
    a = a.transpose(1, 0, 2).reshape(n, -1).astype(np.float64)
    for _ in range(int(round(mm**2 / 2 / step))):
        a = 0.5 * a + 0.5 * (A @ a)
    return a.reshape(n, -1, 3).transpose(1, 0, 2).astype(np.float32)


class Relief:
    """The photographs' relief as the page plays it for given numbers."""

    def __init__(self, base: Path, shape) -> None:
        about, raw = json.loads(base.with_suffix(".json").read_text()), base.with_suffix(".bin").read_bytes()
        a = {k: np.frombuffer(raw, v["type"], int(np.prod(v["shape"])), v["at"]).reshape(v["shape"]) for k, v in about["arrays"].items()}
        space, A = json.loads((HOME / "space.json").read_text()), a["shapes"].sum(1).astype(np.float64)  # moods, 112
        self.parts, row = [], 0
        for n, *_ in space["regions"].values():
            self.parts.append((slice(row, row + n), A[:, row : row + n]))
            row += n
        at = dense.on_page(shape.points)
        page = np.full(len(shape.points), -1)
        page[at[at >= 0]] = np.flatnonzero(at >= 0)
        there, p = page >= 0, np.maximum(page, 0)
        relief = np.where(there[None, :, None], a["relief"][:, p] * 1e-6, 0).astype(np.float32)
        # How the lower face wears it when a film moves it.
        out, along = dense.lower_face(shape)
        n = shape.normals(shape.x[None])[0].numpy()
        o = np.einsum("mpc,pc->mp", relief, n)[..., None] * n
        band = (o * out[:, None] + (relief - o) * along[:, None]).astype(np.float32)
        inner, front, share = dense.behind(shape)
        band[:, inner] = band[:, front] * share[None, :, None]
        self.on_page = np.rint(1e6 * np.concatenate([band, 0 * band[:, :1]], 1)[:, at]).clip(-32767, 32767).astype(np.int16)  # the last: for vertices that are none of our points
        fine = np.linalg.norm(band - softly(shape, band, 4.0), axis=2).max(0) * 1e3  # how much of a fold any photograph has here, mm
        self.fold = np.clip((softly(shape, np.repeat(fine[None, :, None], 3, 2), 1.5)[0, :, 0] - FOLD[0]) / (FOLD[1] - FOLD[0]), 0, 1)
        self.shape, self.relief, self.band = shape, softly(shape, relief, SOFT), softly(shape, band, SOFT)
        self.low = np.where(there, a["relief_low"][p] / 255, 0)
        q = np.clip((shape.x.numpy()[:, 0] + 0.005) / 0.01, 0, 1)
        self.left = q * q * (3 - 2 * q)

    def across(self, film: np.ndarray) -> np.ndarray:
        """Shapes (sets, points, 3) with what lies in a fold taken from beside it."""
        out = 1 - self.fold
        w = softly(self.shape, np.repeat(out[None, :, None], 3, 2), 4.0)[0, :, :1]
        return film * out[:, None] + softly(self.shape, film * out[:, None], 4.0) / np.maximum(w, 0.02) * self.fold[:, None]

    def shares(self, n: np.ndarray) -> np.ndarray:
        """How much of each expression is in given numbers (pictures, 112), for the left and the right upper face and the lower one, as face.js finds it."""
        return np.stack([dense.explained(n[:, s], A) for s, A in self.parts])

    def __call__(self, n: np.ndarray, on: np.ndarray) -> np.ndarray:
        w, low, left = self.shares(n), self.low[on], self.left[on]
        by = [left * (1 - low), (1 - left) * (1 - low), low]
        return sum(np.einsum("tm,mnc->tnc", w[k].astype(np.float32), (self.relief if k < 2 else self.band)[:, on] * by[k][None, :, None].astype(np.float32)) for k in range(3))


class Beside(dense.Playable):
    """Films with what the photographs' relief does in them taken off already."""

    def __init__(self, shape, relief: Relief) -> None:
        super().__init__(shape)
        self.photographs = relief

    def take(self, film: str, every: int = 1, frames=None, name: str | None = None) -> None:
        super().take(film, every, frames, name)
        f = self.films[name or film]
        f["left"] = f["left"] - torch.as_tensor(self.photographs(f["n"].numpy().astype(np.float64), self.on))

    def fit(self, *a, **k):
        shapes, rule, share = super().fit(*a, **k)
        whole = np.zeros((len(shapes), len(self.photographs.shape.x), 3), np.float32)
        whole[:, self.on] = shapes.numpy()
        return torch.as_tensor(self.photographs.across(whole)[:, self.on]), rule, share


def learn(ws: Path, tag: str, name: str, trial: Path | None = None, log=print) -> None:
    t0 = time.monotonic()
    films = dense.ready(re.sub(r"-v\d+$", "", name))
    if not films:
        return log(f"[beside] {name}: no film of this person has been followed, so the photographs' relief stays as it is", flush=True)
    live, shape = HOME / name / "face", dense.Shape(ws, tag, device="cpu")
    base = there if trial and (there := trial / "lab" / "expressions" / name / "face").with_suffix(".json").is_file() else live
    relief = Relief(base, shape)
    play = Beside(shape, relief)
    for f in films:
        play.take(f, every=2)
    shapes, rule, share = play.fit(films)
    film = np.zeros((len(shapes), len(shape.x) + 1, 3), np.float32)  # the last for the few vertices of the page that are none of our points
    film[:, play.on] = play.worn(shapes).numpy()
    inner, front, part = dense.behind(shape)
    film[:, inner] = film[:, front] * part[None, :, None]
    where = dense.on_page(shape.points)
    film, rule = np.rint(1e6 * film[:, where]).clip(-32767, 32767).astype(np.int16), rule.numpy().astype(np.float32)
    np.savez_compressed((trial or dense.FILMS) / f"{name}_shapes.npz", film=film, film_rule=rule, film_most=1.15, covers=np.r_[play.where, 0.0][where].astype(np.float32), films=np.array(films))
    if trial and base == live:
        base = trial / "lab" / "expressions" / name / "face"
        base.parent.mkdir(parents=True, exist_ok=True)
        for k in (".json", ".bin"):
            base.with_suffix(k).write_bytes(live.with_suffix(k).read_bytes())
    about = json.loads(base.with_suffix(".json").read_text())
    folds.add(base, {**about, "film_most": 1.15, "film_from": films, "film_beside": "photographs"}, {"film": film, "film_rule": rule, "relief_band": relief.on_page})
    log(f"[beside] {name}: {len(film)} shapes from {len(films)} films hold {share:.0%} of the rule; {(relief.fold[play.on] > 0.5).mean():.0%} of the skin lies in some fold; {time.monotonic() - t0:.0f}s; {base}.bin", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--trial", type=Path)
    o = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    learn(o.workspace, o.tag, o.id, o.trial)

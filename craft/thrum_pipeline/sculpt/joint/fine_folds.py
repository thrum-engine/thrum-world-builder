"""The finest folds of every expression, each read from its own photograph, for the page to show with that expression.

    python -m thrum_pipeline.sculpt.joint.fine_folds ciara-v8 [--trial <folder laid out like web/public>]     half a minute, 2 GB; after `folds.py` and after every `living person`

The body's points lie up to 2 mm apart beside the mouth, so they carry only what is wider than that (folds.py). What is finer comes from here: as height, which the page turns into the skin's
slopes, and as darkness, only where the photograph is still darker than all of that shape makes it. No common set of lines can say this for all expressions: the stack of lines on a sad forehead
and the fan on a disgusted nose are nowhere else.

Writes web/public/lab/living/<id>/moods.webp, two expressions to a square of the picture and the squares one below the other, and in own.json there `moods` (names, how much height a full step means,
where the lower face begins) and `eyes` (how high they are, by which the page tells the nose from cheeks and chin). `living person` writes own.json anew, and `furrows page` adds the films' folds to it
afterwards. For a trial the folds are read from <trial>/<id>.npz, if they are there."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from . import folds, living
from .expressions import HOME

MOST = 0.8  # mm: what is higher or deeper is no fine fold but a mistake at an edge


def round_eyes(window, size: int) -> list[np.ndarray]:
    """The skin around each eye, as pictures of the face's window of the skin's map."""
    from .detail import Fine
    from .model import Skin

    skin = Skin()
    sheet = folds.Sheet(skin, Fine(skin), tuple(window), size)
    under = living.tables()["under"].copy()  # the points of the body's model that each point of the page's mesh lies between
    under[:, 1:] += under[:, :1]
    return [sheet.spread((np.asarray(skin.groups[f"{s}_orbital_region"]) > 0.5)[under[sheet.face]].mean(1, keepdims=True)).squeeze() > 0.5 for s in ("left", "right")]


def page(name: str, trial: Path | None = None, log=print) -> dict:
    import cv2

    from .skin import save_picture

    live = living.HOME / name
    read = trial / f"{name}.npz" if trial and (trial / f"{name}.npz").is_file() else living.FOLDS / f"{name}.npz"
    z = np.load(read, allow_pickle=True)
    seen, height, shade, moods = z["seen"].astype(np.float32) / 255, z["height"].astype(np.float32), z["shade"].astype(np.float32), [str(m) for m in z["moods"]]
    many, size, mm = len(moods), height.shape[-1], 960 * 0.26 / height.shape[-1]
    eyes = round_eyes(z["window"], size)
    blur = lambda im, wide: cv2.GaussianBlur(im, (0, 0), wide / mm)
    inner = np.stack([living.within(q, mm, eyes) for q in seen])
    dark = np.clip(-np.nan_to_num(shade), 0, 1) * inner
    dark *= living.ease(0.010, 0.028, np.stack([blur(q, 1.2) for q in dark]))  # what is fainter is the grain of the picture
    high = np.clip(np.nan_to_num(height), -MOST, MOST)  # as it is: folds.py has reckoned with its light, so whatever is changed here would be missing or too much in the picture
    span = float(np.clip(np.quantile(np.abs(high)[np.abs(high) > 0.02], 0.999), 0.1, MOST))
    code = lambda v: np.clip(np.rint(v), 0, 255).astype(np.uint8)
    get = lambda q, k: q[k] if k < many else np.zeros((size, size), np.float32)
    squares = [np.dstack([code(128 + 127 * get(high, k) / span), code(255 * get(dark, k)), code(128 + 127 * get(high, k + 1) / span), code(255 - 255 * get(dark, k + 1))]) for k in range(0, many, 2)]
    out = trial / "lab" / "living" / name if trial else live
    out.mkdir(parents=True, exist_ok=True)
    if out != live:
        for n in ("lines.webp", "own.bin", "films.webp"):
            if (live / n).is_file():
                shutil.copy2(live / n, out / n)
    save_picture(np.concatenate(squares), out / "moods.webp", exact=True)
    face = json.loads((HOME / name / "face.json").read_text())
    q = face["arrays"]["relief_low"]
    low = np.frombuffer((HOME / name / "face.bin").read_bytes(), q["type"], int(np.prod(q["shape"])), q["at"])
    begins = float(np.median(folds.poses(name, [{}])[0][(low > 90) & (low < 165), 1]))
    about = json.loads((live / "own.json").read_text()) | {
        "moods": {"names": moods, "file": "moods.webp", "span": round(span, 4), "low": round(begins, 5)},
        "eyes": round(float(np.mean([e["centre"][1] for e in face["eyes"].values()])), 5),
    }
    whole = out / "own.json.new"
    whole.write_text(json.dumps(about))
    whole.replace(out / "own.json")
    log(f"[folds] {name}: the finest folds of {many} expressions, up to {span:.2f} mm, {(out / 'moods.webp').stat().st_size / 1e3:.0f} kB in {out}")
    return about["moods"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--trial", type=Path)
    o = ap.parse_args()
    page(o.id, o.trial)

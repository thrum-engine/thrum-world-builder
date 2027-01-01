"""Do a character's expressions have the folds of that person's own photographs, as furrows and in the photograph's colour?

    python -m thrum_pipeline.sculpt.joint.fold_check ciara-v8 --pictures ciara [--draw] [--keep <folder of pictures>]

Every expression is compared with the photograph of the same expression, laid out as skin (line_depth.py), each after its own calm picture is taken away: what is left is what the
expression does to the light. Ends with 1 and says which folds of which expression are wrong:

missing      the photograph has a fold there and ours is hardly darker than at rest
too deep     ours is much darker than the photograph
a line       ours is dark there, but the skin beside it does not catch the light as it does beside a furrow, so somebody drew it
its colour   the fold is redder or greyer than hers: skin in a fold loses green faster than red, but not by any amount

--draw takes the pictures first (needs the running page). Without it, the ones that line_depth took last are judged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Y = np.array([0.2126, 0.7152, 0.0722])
MISSING, DEEP, FLANK, COLOUR = 0.5, 1.6, 0.45, 0.28  # shares of the photograph's; and how far red against green may be from the photograph's
FAINT = 0.05  # logarithm of the light: a fold fainter than this in the photograph may be missing


def measure(photo: np.ndarray, ours: np.ndarray, lines: np.ndarray, sure: np.ndarray, step: float) -> dict[str, float]:
    """One place of one expression. photo, ours: what the expression does to the light (natural logarithm, rows, columns, red green blue); lines: where the photograph has folds;
    sure: how well the camera saw the skin, 0 to 1; step: millimetres a texel. Neither minds if ours lies half a millimetre beside."""
    f = sure.astype(np.float32) + 1e-4
    soft = lambda a, mm: cv2.GaussianBlur(a.astype(np.float32) * (f if a.ndim == 2 else f[..., None]), (0, 0), mm / step) / (lambda s: s if a.ndim == 2 else s[..., None])(np.maximum(cv2.GaussianBlur(f, (0, 0), mm / step), 1e-4))
    within = lambda mm: cv2.dilate(lines.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(mm / step) + 1,) * 2)) > 0
    core, around = within(1.0) & (sure > 0.5), within(4.5) & ~within(1.2) & (sure > 0.5)
    P, O = (soft(np.clip(a, -1.4, 1.4), 0.2) - soft(np.clip(a, -1.4, 1.4), 7.0) for a in (photo, ours))
    dark, lit = (lambda a: float(np.maximum(-(a @ Y), 0)[core].mean())), (lambda a: float(np.maximum(a @ Y, 0)[around].mean()))
    red = lambda a: (lambda r, g: float((r * g).sum() / max(1e-6, float((g * g).sum()))))(a[..., 0][core], np.minimum(a[..., 1], 0)[core])  # where green falls
    return dict(photo=dark(P), share=dark(O) / max(dark(P), 1e-6), flank=lit(O) / max(lit(P), 1e-6), red=red(O), red_photo=red(P))


def judge(q: dict[str, float]) -> str | None:
    """What is wrong with one place, if anything."""
    if q["photo"] < FAINT:
        return None
    if q["share"] < MISSING:
        return f"missing: {100 * q['share']:.0f} % of the photograph's darkness"
    if q["share"] > DEEP:
        return f"too deep: {q['share']:.1f} times as dark as the photograph"
    if q["flank"] < FLANK:
        return f"a line: the skin beside it catches {100 * q['flank']:.0f} % of the light it does in the photograph"
    if abs(q["red"] - q["red_photo"]) > COLOUR:
        return f"its colour: red falls {q['red']:.2f} as much as green, in the photograph {q['red_photo']:.2f}"
    return None


def look(who: str, name: str, folder: Path) -> list[tuple[str, str, dict[str, float]]]:
    """Every place of every expression where the photograph has a fold."""
    from . import line_depth as D
    from .portrait import scene

    laid, face = D.SHOTS / f"laid_{who}.npz", D.F.HOME / who / "face.bin"
    if not laid.exists() or laid.stat().st_mtime < face.stat().st_mtime:
        D.lay_out(who, name)
    z = D.Laid(who, name)
    photo, ours = np.log(np.maximum(np.load(D.SHOTS / f"laid_{who}.npz")["light"].astype(np.float32), 0.004)), []
    for s, k, x in zip(z.stems, z.cams, z.X):
        im = np.asarray(Image.open(folder / f"{s}.png").convert("RGB"))
        y = x @ np.array(k["R"]).T + np.array(k["T"])
        at = k["focal"] * y[:, :2] / y[:, 2:] + np.array(k["size"]) / 2
        cx, cy, h = k["crop"]
        at = z.sheet.spread((at - [cx - h * D.TIGHT, cy + D.DOWN * h - h * D.TIGHT]) / (2 * h * D.TIGHT) * im.shape[0] - 0.5).astype(np.float32)
        ours.append(np.log(np.maximum(scene(cv2.remap(cv2.GaussianBlur(im, (0, 0), 0.6), at[..., 0], at[..., 1], cv2.INTER_LINEAR)), 0.004)).astype(np.float32))
    out = []
    for m in range(1, len(z.moods)):
        w = z.seen(m) * (z.lips < 0.4)
        for place, where in D.PLACES.items():
            lines = (z.read[m - 1] > 0.08) & (w > 0.9) & where(z.x, z.y)
            if lines.sum() * z.step**2 > 12:  # square millimetres
                out.append((z.moods[m], place, measure(photo[m] - photo[0], ours[m] - ours[0], lines, w, z.step)))
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("--pictures", required=True, help="the person's name in workspace/studies/pictures")
    a.add_argument("--draw", action="store_true")
    a.add_argument("--keep", type=Path, help="folder of the page's pictures")
    o = a.parse_args()
    from . import line_depth as D

    folder = o.keep or D.F.ROOT / "workspace/studies/living/lines" / o.id
    if o.draw:
        D.pictures(o.id, o.pictures, folder)
    wrong = 0
    for mood, place, q in look(o.id, o.pictures, folder):
        said = judge(q)
        wrong += said is not None
        print(f"{mood:11s} {place:14s} hers {q['photo']:.2f}, ours {100 * q['share']:4.0f} %, light beside it {100 * q['flank']:4.0f} %, red against green {q['red']:.2f} (hers {q['red_photo']:.2f}){'   WRONG, ' + said if said else ''}")
    print(f"[folds] {wrong} places are wrong" if wrong else "[folds] every fold of the photographs is there, as a furrow and in its colour")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()

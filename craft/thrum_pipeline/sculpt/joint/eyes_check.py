"""Whether finished eyes are still wet and still shut tight: numbers with limits.

    python -m thrum_pipeline.sculpt.joint.eyes_check ciara-v8 [--photo face] [--sheet out.jpg]

The page photographs both lower lids through a sharp portrait's own camera and in its own light (web/lab/beside.html, port 5173).

    tears   the bright thread where the lower lid meets the eyeball. How bright its brightest tenth is against the white of the eye, over how many millimetres of the lid
            it shines, and how wide it is, in the photograph and in ours. An eye without it looks dry, and it has been lost unnoticed before
    lids    a blink, looking ahead and down, from five sides: the eyeball seen in front of a lid or between shut lids, and holes one looks through
    page    the eyes are there, and no shader failed

It ends with 1 if something lies outside its limit. A photograph that shows no such thread asks for none.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import signal
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates

from . import film

ROOT = Path(__file__).resolve().parents[3]
WIDE, TALL, AT, PER = 30.0, 11.0, (1.0, -5.5, 8.0), 50.0  # mm of the picture of a lid; its middle, from the eye's own; pixels to a mm
SPARK = 1.25  # so much brighter than both sides of it the thread shines
LIMITS = {"tears, how bright": (0.8, 1.3), "tears, how long": (0.6, 1.7), "tears, how wide in mm": (0.10, 0.60)}  # the first two: ours over the photograph's, both eyes together
NONE = 1.12, 0.06  # less bright or on a smaller share of the lid than this, a photograph has no thread to speak of
LEAK = 0.10  # mm² of anything else that must not be seen, in one picture
LUM = np.array([0.25, 0.6, 0.15])


def lower_edge(eye: dict, shape: dict, many: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Where the lower lid's edge touches the eyeball in the photograph: places along it (0 outer corner, 1 inner) and points in metres. The formulas are form.js's."""
    A, F, U, g = (np.array(eye[k], float) for k in ("A", "F", "U", "gaze"))
    t = np.linspace(0.05, 0.90, many)
    phi = np.interp(t, np.linspace(0, 1, len(eye["lower"])), eye["lower"])
    lam = eye["ends"][0] + (eye["ends"][1] - eye["ends"][0]) * t
    d = np.cos(lam)[:, None] * A + np.sin(lam)[:, None] * (np.cos(phi)[:, None] * F + np.sin(phi)[:, None] * U)
    x = np.minimum(1, (np.arccos(np.clip(d @ g, -1, 1)) / shape["end"]) ** 2)
    high = shape["ball"] * eye["size"] + eye["size"] * (1 - x) ** 2 * np.polyval(shape["bulge"][::-1], x)
    return t, d * high[:, None] / 1000 + np.array(eye["centre"])


def on_picture(points: np.ndarray, middle: np.ndarray, camera: dict, size: tuple[int, int]) -> np.ndarray:
    """Pixels of points in a picture of PER pixels to a millimetre round `middle`."""
    turn, eye = np.array([camera["right"], camera["up"], camera["back"]], float), np.array(camera["position"], float)
    see = lambda p: (lambda q: q[..., :2] / -q[..., 2:])((p - eye) @ turn.T)
    k = PER * 1000 * -((middle - eye) @ turn.T)[2]
    return (see(points) - see(middle)) * [k, -k] + [size[1] / 2 - 0.5, size[0] / 2 - 0.5]


def thread(picture: np.ndarray, edge: np.ndarray, soft: float) -> dict:
    """The bright line along `edge` (pixels) in a picture of a lid."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
    n = np.arange(0, d[-1], 0.1 * PER)
    way = gaussian_filter1d(np.stack([np.interp(n, d, edge[:, i]) for i in (0, 1)], 1), 4, axis=0, mode="nearest")
    g = np.gradient(way, axis=0)
    up = np.stack([g[:, 1], -g[:, 0]], 1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    up *= np.sign(-up[:, 1:].mean())
    light = film.scene(film.linear(cv2.GaussianBlur(picture.astype(np.float64), (0, 0), soft))) @ LUM
    o = np.arange(-1.4, 1.61, 0.02)
    q = way[:, None] + up[:, None] * o[None, :, None] * PER
    v = map_coordinates(light, [q[..., 1], q[..., 0]], order=1, mode="nearest")
    # The thread runs smoothly: the brightest place across the lid, smoothed along it.
    at = np.argmax(np.where(np.abs(o) <= 0.55, v, -1), 1)
    at = np.rint(gaussian_filter1d(np.median([np.roll(at, j) for j in (-2, -1, 0, 1, 2)], 0), 2)).astype(int)
    peak = np.array([v[j, max(0, c - 6) : c + 7].max() for j, c in enumerate(at)])
    beside = np.array([max(np.median(v[j][(o - o[c] >= a) & (o - o[c] <= b)]) for a, b in ((0.30, 0.75), (-0.75, -0.30))) for j, c in enumerate(at)])
    spark = peak > SPARK * beside
    band = cv2.fillPoly(np.zeros(light.shape, np.uint8), [np.rint(np.r_[way + up * 0.8 * PER, (way + up * 3.0 * PER)[::-1]]).astype(np.int32)], 1) > 0
    white = float(np.percentile(light[band], 82))  # past the iris
    wide = []
    for j in np.flatnonzero(spark):
        a = b = int(np.argmax(np.where(np.abs(o - o[at[j]]) <= 0.13, v[j], -1)))
        half = (peak[j] + beside[j]) / 2
        while a > 0 and v[j, a] > half:
            a -= 1
        while b < len(o) - 1 and v[j, b] > half:
            b += 1
        wide.append((b - a) * 0.02)
    return {"bright": float(np.sort(peak)[-max(1, len(peak) // 10) :].mean() / white), "share": float(spark.mean()), "mm": float(spark.sum() * 0.1), "wide": float(np.median(wide)) if wide else 0.0}


def judge(hers: list[dict], ours: list[dict]) -> tuple[dict, list[str]]:
    """Both eyes together. Returns the numbers and what lies outside its limit."""
    if all(h["bright"] < NONE[0] or h["share"] < NONE[1] for h in hers):
        return {}, []
    both = lambda k, x: float(np.mean([e[k] for e in x]))
    got = {"tears, how bright": both("bright", ours) / both("bright", hers), "tears, how long": both("mm", ours) / max(both("mm", hers), 0.1), "tears, how wide in mm": both("wide", ours)}
    wrong = [f"{k}: {v:.2f}, wanted {LIMITS[k][0]:.2f} to {LIMITS[k][1]:.2f}" for k, v in got.items() if not LIMITS[k][0] <= v <= LIMITS[k][1]]
    for side, h, o in zip(("left", "right"), hers, ours):  # one dry eye is not made up for by the other
        if h["share"] > NONE[1] and h["bright"] > NONE[0] and (o["share"] < 0.4 * h["share"] or o["bright"] < 0.7 * h["bright"]):
            wrong.append(f"tears, {side} eye: hardly any, {o['mm']:.1f} mm against {h['mm']:.1f}")
    return got, wrong


def shoot(who: str, photo: str, lids: bool = True) -> dict:
    """Both lower lids, photograph above and ours below, and what is seen through the lids in a blink."""
    from playwright.sync_api import sync_playwright

    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)

    def late(*_):
        raise TimeoutError("the page took too long")

    signal.signal(signal.SIGALRM, late)
    signal.alarm(240)
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 1200, "height": 800}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:5173/lab/beside.html?c={who}&photo={photo}&light=Photograph&only=skin,eyes,hair&keep=1", wait_until="domcontentloaded")
        page.wait_for_function("document.title.endsWith('beside the photograph')", timeout=200_000)
        out = page.evaluate(
            """async([photo,wide,tall,at,width])=>{
  beside.hold(true)
  const {closeup}=await import('/lab/eyes/closeup.js'),e=beside.stage.others.eyes,out={pictures:{}}
  if(!e)return {pictures:{},faults:['the eyes are not there',...beside.features.said]}
  e.idle=false
  const half=(e.forms[0].centre[0]-e.forms[1].centre[0])/2*1000,before=e=>{e.still=true;e.pupil.size=3;Object.assign(e.gaze,{on:true,yaw:0,pitch:0})}
  for(const [side,s] of [['left',1],['right',-1]]){const c=await closeup(beside,photo,{wide,tall,at:[s*half+at[0],at[1],at[2]],width,steps:8,before,light:'Photograph'});out.pictures[side]=c.toDataURL('image/png')}
  return {...out,faults:beside.features.said}
}""",
            [photo, WIDE, TALL, AT, int(WIDE * PER)],
        )
        if lids and out["pictures"]:
            out["lids"] = page.evaluate("async()=>{const {leaks}=await import('/lab/eyes/check.js');const r=await leaks(beside.stage,beside.stage.others.eyes,{level:0,steps:6,gazes:[[0,0],[0,-25]]});return {pictures:r.pictures,beyond:r.beyond,shut:r.shut,hole:r.hole,area:r.area,worst:r.worst}}")
        signal.alarm(20)
        b.close()
        signal.alarm(0)
    return out


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("id")
    a.add_argument("--photo", help="a portrait of targets.json; without it the one the lids were made from")
    a.add_argument("--sheet", type=Path, help="keep the pictures: photograph above, ours below, left eye first")
    a.add_argument("--no-lids", action="store_true", help="only the tears")
    o = a.parse_args(argv)
    about = json.loads((ROOT / f"web/public/lab/eyes/{o.id}/lids.json").read_text())
    book = json.loads((ROOT / f"web/public/actors/{o.id}/targets.json").read_text())
    photo = o.photo or next((k for k in (Path(about["portrait"]).stem, "face", "head") if k in book), None)
    if photo not in book:
        print(f"[eyes] {o.id} has no portrait {photo or 'to be compared with'}: run portrait.py first")
        return 1
    got = shoot(o.id, photo, not o.no_lids)
    wrong, hers, ours, sheets = [f"page: {str(s)[:300]}" for s in got["faults"]], [], [], []
    if got["pictures"]:
        middle = (np.array(about["eyes"][0]["centre"]) + np.array(about["eyes"][1]["centre"])) / 2
        half = abs(about["eyes"][0]["centre"][0] - about["eyes"][1]["centre"][0]) / 2
        for eye in about["eyes"]:
            both = np.asarray(Image.open(io.BytesIO(base64.b64decode(got["pictures"][eye["side"]].split(",")[1]))).convert("RGB"))
            sheets.append(both)
            h, s = (both.shape[0] - 6) // 2, 1 if eye["side"] == "left" else -1
            _, points = lower_edge(eye, about["eye"])
            edge = on_picture(points, middle + np.array([s * half, 0, 0]) + np.array(AT) / 1000, book[photo]["camera"], (h, both.shape[1]))
            hers.append(thread(both[:h], edge, 0.6))
            ours.append(thread(both[-h:], edge, 1.5))  # as soft as the photograph, which has fewer pixels
            for who, x in (("photograph", hers[-1]), ("ours      ", ours[-1])):
                print(f"[eyes] tears, {eye['side']:5} {who} {x['bright']:.2f} times the white, on {x['mm']:4.1f} mm of the lid, {x['wide']:.2f} mm wide")
        numbers, bad = judge(hers, ours)
        wrong += bad
        print("[eyes] " + (", ".join(f"{k} {v:.2f}" for k, v in numbers.items()) or "the photograph shows no thread of tears, so none is asked for"))
    if "lids" in got:
        x = got["lids"]
        print(f"[eyes] lids, {x['pictures']} pictures of a blink: eyeball before a lid {x['beyond']}, between shut lids {x['shut']}, holes {x['hole']} pixels; worst of all {x['area']:.3f} mm² ({x['worst']})")
        wrong += [f"lids: {x['beyond'] + x['shut'] + x['hole']} pixels show what lids should cover"] * bool(x["beyond"] + x["shut"] + x["hole"]) + [f"lids: {x['worst']}"] * (x["area"] > LEAK)
    if o.sheet and sheets:
        Image.fromarray(np.vstack(sheets)).save(o.sheet, quality=93)
    for s in wrong:
        print("[eyes] OUTSIDE  " + s)
    print("[eyes] " + ("in order" if not wrong else f"{len(wrong)} outside their limits"))
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())

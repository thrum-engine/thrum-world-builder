"""How a finished character stands beside the photographs of the person: a sheet to look at, and numbers with limits.

    python -m thrum_pipeline.sculpt.joint.finished workspace/joint/ciara2 --tag v8 --id ciara-v8 [--photos head,face,…] [--sheet out.jpg]

The page photographs the character through each portrait's own camera and in its own light (`portrait.py`, web/lab/beside.html, port 5173). Then the same places
are read in both pictures:

    shape     distances between the features of the face, in millimetres
    colour    lightness and tint of the skin in seventeen places, and of brows, lips, irises and hair
    freckles  how many there are on a square centimetre, how dark, and how strong they are together
    grain     how much finer and coarser pattern the skin shows, ours over the photograph's. Skin that shows half of it looks like plastic, one that shows more looks dirty
    body      with --whole, a photograph of the person from head to foot: hue and mottling of the skin on arms, legs and chest. The two stand differently and light
              falls off along a real body, so lightness is only told, not judged
    page      every part of the character is there, and no shader failed

It ends with 1 if something lies outside its limit. The limits say when a difference is seen, not when a picture is good: look at the sheet as well.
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

from .likeness import points

TURNED = 15.0  # degrees; from further to the side the far half of a face is not judged, and lines across it only say how far the head is turned
ACROSS = ("face width", "jaw width", "mouth width", "nose width")
EYES_MM = 63.0  # distance of the pupils that a picture's scale is read from
ROWS = {"eye opening, right": (159, 145), "eye opening, left": (386, 374), "eye width, right": (33, 133), "eye width, left": (263, 362), "lid to brow, right": (159, 105), "lid to brow, left": (386, 334), "brow length, right": (70, 107),
        "brow length, left": (300, 336), "mouth width": (61, 291), "upper lip": (0, 13), "lower lip": (14, 17), "nose width": (98, 327), "nose length": (168, 2), "nose to lip": (2, 0), "chin": (17, 152), "face width": (234, 454), "jaw width": (172, 397), "face height": (10, 152)}
SKIN = {"forehead": (151, 0, -0.02), "forehead, left": (299, 0, -0.05), "forehead, right": (69, 0, -0.05), "between the brows": (9, 0, 0), "bridge of the nose": (195, 0, 0), "tip of the nose": (4, 0, 0), "side of the nose, left": (429, -0.01, -0.02),
        "side of the nose, right": (209, 0.01, -0.02), "cheek, left": (425, 0.03, 0), "cheek, right": (205, -0.03, 0), "outer cheek, left": (352, -0.02, 0.06), "outer cheek, right": (123, 0.02, 0.06), "above the lip": (164, 0, 0), "chin": (199, 0, 0),
        "jaw, left": (397, -0.05, -0.02), "jaw, right": (172, 0.05, -0.02), "throat": (152, 0, 0.22)}
PARTS = {"brow, right": (70, 63, 105, 66, 107, 55, 65, 52, 53, 46), "brow, left": (300, 293, 334, 296, 336, 285, 295, 282, 283, 276), "upper lip": (39, 37, 0, 267, 269, 312, 13, 82), "lower lip": (87, 14, 317, 405, 314, 17, 84, 181)}
AREAS = {"forehead": (109, 338, 296, 336, 107, 66), "cheek, right": (117, 50, 205, 36, 101, 118), "cheek, left": (346, 280, 425, 266, 330, 347), "nose": (6, 4, 49, 279)}
LIMITS = {"shape, middle of all points": 0.6, "shape, nine in ten": 1.2, "shape, one feature": 1.6, "skin, lightness": 2.0, "skin, tint": 1.5, "skin, lightness by place": 3.0, "skin, tint by place": 2.6, "skin, least pattern": 0.7, "skin, most pattern": 1.15, "parts": 6.0, "body, hue in degrees": 6.0}
# From one joint of the pose finder toward another, and how far along. The other side of the body has the next number.
BODY = {"upper arm": (11, 13, 0.55), "forearm": (13, 15, 0.5), "thigh": (23, 25, 0.6), "above the knee": (23, 25, 0.86), "knee": (23, 25, 1.0), "shin": (25, 27, 0.4), "lower shin": (25, 27, 0.75)}
WHOLE = "&only=motion,skin,eyes,mouth,softbody,hair,living,expressions"  # in base underwear, so that arms and legs are free


PORTRAITS = ("head", "face", "hair_front", "hair_front_west", "hair_front_east")


def shoot(who: str, names: list[str], folder: Path, extra: str = "", high: int = 1600, book: str = "targets") -> dict:
    """Every portrait and our picture of it, as <name>_photo.png and <name>_ours.png. Returns which parts of the character were there and what went wrong."""
    from playwright.sync_api import sync_playwright

    folder.mkdir(parents=True, exist_ok=True)
    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)

    def late(*_):
        raise TimeoutError("the page took too long")

    signal.signal(signal.SIGALRM, late)
    signal.alarm(280)
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:5173/lab/beside.html?c={who}&photo={names[0]}&light=Photograph&high={high}&keep=1&book={book}{extra}", wait_until="domcontentloaded")
        page.wait_for_function("document.title.endsWith('beside the photograph')", timeout=200_000)
        page.evaluate("()=>{beside.hold(true)}")
        for n in names:
            got = page.evaluate(f"async()=>{{await beside.show('{n}',{{light:'Photograph'}});const q=beside.pair({high});return [q.photo.toDataURL('image/png'),q.ours.toDataURL('image/png')]}}")
            for k, url in zip(("photo", "ours"), got):
                Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB").save(folder / f"{n}_{k}.png")
        facts = page.evaluate("()=>({parts:Object.fromEntries([...beside.features.list.values()].map(f=>[f.topic,f.state==='on'?'on':f.state+(f.note?': '+f.note:'')])),faults:beside.features.said})")
        signal.alarm(20)
        b.close()
        signal.alarm(0)
    return facts


def lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((np.asarray(rgb, np.float32).reshape(1, -1, 3) / 255), cv2.COLOR_RGB2LAB)[0]


def scale(p: np.ndarray) -> float:
    return EYES_MM / np.linalg.norm(p[468] - p[473])


def turned(cam: dict) -> float:
    """How far a portrait is taken from the side, in degrees: above zero from the person's left."""
    return float(np.degrees(np.arctan2(cam["back"][0], cam["back"][2])))


def in_sight(name: str, turn: float) -> bool:
    """Whether a camera that stands so far to the side sees this place well enough to judge it."""
    return abs(turn) < TURNED or not name.endswith(", right" if turn > 0 else ", left") and name not in ACROSS


def shape(p: np.ndarray, r: np.ndarray, mm: float | None = None) -> dict:
    """p, r: the finder's points in the photograph and in our picture. mm: how large a pixel of the photograph is; without it, as the distance of the pupils says."""
    a, b = p - p.mean(0), r - r.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    q, mm = b @ (u @ vt) * s.sum() / (b**2).sum(), mm or scale(p)
    far = np.linalg.norm(a - q, axis=1) * mm
    rows = {k: (float(np.linalg.norm(a[i] - a[j]) * mm), float(np.linalg.norm(q[i] - q[j]) * mm)) for k, (i, j) in ROWS.items()}
    return {"rows": rows, "middle": float(np.median(far)), "nine in ten": float(np.percentile(far, 90))}


def colours(photo: np.ndarray, ours: np.ndarray, p: np.ndarray, r: np.ndarray) -> dict:
    out = {"skin": {}, "parts": {}}
    size = np.linalg.norm(p[454] - p[234])
    for k, (i, dx, dy) in SKIN.items():
        both = []
        for im, q in ((photo, p), (ours, r)):
            n, (x, y) = int(0.022 * size), (q[i] + np.array([dx, dy]) * size).astype(int)
            both.append(lab(np.median(im[max(0, y - n) : y + n, max(0, x - n) : x + n].reshape(-1, 3), 0))[0].tolist())
        out["skin"][k] = both
    for k, ids in PARTS.items():
        both = []
        for im, q in ((photo, p), (ours, r)):
            m = np.zeros(im.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.rint(q[list(ids)]).astype(np.int32)), 1)
            both.append(lab(im[m > 0].mean(0))[0].tolist())
        out["parts"][k] = both
    return out


def freckles(im: np.ndarray, p: np.ndarray, mm: float | None = None) -> dict:
    """A freckle is a small round dip in the logarithm of brightness. Both pictures are read at the same softness."""
    g, mm, out = np.log(np.maximum((im.astype(np.float32) / 255) ** 2.2 @ np.array([0.3, 0.59, 0.11], np.float32), 0.004)), mm or scale(p), {}
    dip = np.maximum(cv2.GaussianBlur(g, (0, 0), 2.2 / mm) - cv2.GaussianBlur(g, (0, 0), 0.45 / mm), 0)
    for k, ids in AREAS.items():
        m = np.zeros(g.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.rint(p[list(ids)]).astype(np.int32)), 1)
        n, name = cv2.connectedComponents(((dip > 0.05) & (m > 0)).astype(np.uint8), connectivity=8)
        deep = np.zeros(max(n, 1))
        np.maximum.at(deep, name.ravel(), dip.ravel() * (name.ravel() > 0))
        out[k] = {"strength": float(np.sqrt(np.mean(dip[m > 0] ** 2))), "a_cm2": (n - 1) / (m.sum() * mm * mm / 100), "dark": float(np.percentile(deep[1:], 90)) if n > 1 else 0.0}
    return out


def joints(im: np.ndarray) -> np.ndarray | None:
    """The 33 points of the pose finder, in pixels."""
    import mediapipe as mp

    model = Path(__file__).resolve().parents[3] / ".cache/body83/pose_landmarker_full.task"
    with mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)))) as finder:
        found = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im))).pose_landmarks
    return np.array([[q.x * im.shape[1], q.y * im.shape[0]] for q in found[0]]) if found else None


def body(im: np.ndarray) -> dict:
    """Skin of arms, legs and chest: Lab in the middle of each part, hue in degrees, and how strongly brightness and red vary over 1.5 to 6 mm, and red over 6 to 25 mm."""
    q = joints(im)
    if q is None:
        return {}
    mm = 1640 * 0.485 / np.mean([np.linalg.norm(q[23 + s] - q[27 + s]) for s in (0, 1)])  # hip to ankle is 48.5% of anybody's height
    full = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    fine = cv2.GaussianBlur(full, (0, 0), max(1.5 / mm, 0.6)) - cv2.GaussianBlur(full, (0, 0), 6 / mm)
    skin = cv2.erode(((np.hypot(full[..., 1], full[..., 2]) > 8) & (full[..., 1] > 5) & (full[..., 0] > 30) & (full[..., 0] < 90)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    soft = lambda mm_: cv2.GaussianBlur(full[..., 1] * skin, (0, 0), mm_ / mm) / np.maximum(cv2.GaussianBlur(skin, (0, 0), mm_ / mm), 1e-3)
    broad = soft(6) - soft(25)  # the red net of cold legs, without the edge of the limb
    out = {}
    for name, (a, b, at) in BODY.items():
        rows, vary, blotch = [], [], []
        for s in (0, 1):
            c = q[a + s] + (q[b + s] - q[a + s]) * at
            n = max(3, round(14 / mm))
            box = np.s_[max(0, int(c[1]) - n) : int(c[1]) + n, max(0, int(c[0]) - n) : int(c[0]) + n]
            v = full[box].reshape(-1, 3)
            if len(v) and np.hypot(*np.median(v[:, 1:], 0)) > 8:  # skin, not cloth
                rows.append(np.median(v, 0))
                vary.append(fine[box].reshape(-1, 3)[:, :2].std(0) / np.median(v[:, 0]) * 70)
                n = max(3, round((30 if a == 23 or a == 25 else 18) / mm))  # legs are broader than arms
                box = np.s_[max(0, int(c[1]) - n) : int(c[1]) + n, max(0, int(c[0]) - n) : int(c[0]) + n]
                blotch.append(broad[box][skin[box] > 0].std() / np.median(v[:, 0]) * 70)
        if rows:
            m = np.mean(rows, 0)
            out[name] = {"lab": m.tolist(), "hue": float(np.degrees(np.arctan2(m[2], m[1]))), "mottled": np.mean(vary, 0).tolist(), "blotched": float(np.mean(blotch))}
    return out


BANDS = {"fine": (0.4, 1.5), "coarse": (1.5, 5.0)}  # millimetres


def skin_in(full: np.ndarray) -> np.ndarray:
    """Where a picture, in Lab, shows skin that is neither in deep shade nor blown out."""
    c = np.hypot(full[..., 1], full[..., 2])
    m = ((full[..., 0] > 38) & (full[..., 0] < 93) & (c > 9) & (c < 33) & (full[..., 1] < 27)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))


def grain(photo: np.ndarray, ours: np.ndarray, p: np.ndarray, r: np.ndarray, mm: float | None = None) -> dict:
    """Our picture laid over the photograph. How strongly lightness varies within each band of sizes, on skin that both show, ours over the photograph's."""
    mm, (h, w) = mm or scale(p), photo.shape[:2]
    A = cv2.estimateAffinePartial2D(r[:, :2].astype(np.float32), p[:, :2].astype(np.float32), method=cv2.LMEDS)[0]
    ours = cv2.warpAffine(ours, A, (w, h), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
    a, b = (cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for im in (photo, ours))
    hull, zone = cv2.convexHull(p[:, :2].astype(np.float32)), np.zeros((h, w), np.uint8)
    c = hull.mean(0)
    cv2.fillConvexPoly(zone, ((hull - c) * 1.35 + c).astype(np.int32), 1)  # the face, and what of neck and ears lies about it
    m = (cv2.erode(skin_in(a) & skin_in(b), np.ones((5, 5), np.uint8)) * zone).astype(np.float32)
    soft = lambda q, s: cv2.GaussianBlur(q[..., 0] * m, (0, 0), s / mm) / np.maximum(cv2.GaussianBlur(m, (0, 0), s / mm), 1e-3)
    inside = cv2.erode(m, np.ones((int(3 / mm) * 2 + 1,) * 2)) > 0  # a border of the mask is no pattern
    if inside.sum() * mm * mm < 400:  # four square centimetres
        return {}
    return {k: float(np.std((soft(b, lo) - soft(b, hi))[inside]) / max(np.std((soft(a, lo) - soft(a, hi))[inside]), 1e-3)) for k, (lo, hi) in BANDS.items() if mm < 0.8 * lo}


def judge(report: dict) -> list[str]:
    """What lies outside its limit, in words."""
    bad = [f"{k} is {v}" for k, v in report["page"]["parts"].items() if v != "on"] + [f"a shader failed: {f[:160]}" for f in report["page"]["faults"]]
    for k, (a, b) in report.get("body", {}).items():
        if abs(b["hue"] - a["hue"]) > LIMITS["body, hue in degrees"]:
            bad.append(f"body: skin of the {k} is too {'yellow' if b['hue'] > a['hue'] else 'red'}, hue {b['hue']:.0f} degrees, the photograph {a['hue']:.0f}")
        if b["mottled"][1] < 0.6 * a["mottled"][1] or b["mottled"][1] > 1.3 * a["mottled"][1] + 0.1:
            bad.append(f"body: skin of the {k} is {'too even' if b['mottled'][1] < a['mottled'][1] else 'too blotchy'}, its red varies by {b['mottled'][1]:.2f}, the photograph's by {a['mottled'][1]:.2f}")
        if "blotched" in a and "blotched" in b and b["blotched"] > 1.3 * a["blotched"] + 0.1:
            bad.append(f"body: skin of the {k} has red blotches, over 6 to 25 mm its red varies by {b['blotched']:.2f}, the photograph's by {a['blotched']:.2f}")
    for name, r in report["photos"].items():
        s, far = r["shape"], abs(r.get("turned", 0)) > TURNED
        if s["middle"] > LIMITS["shape, middle of all points"] * (1 + far) or s["nine in ten"] > LIMITS["shape, nine in ten"] * (1 + far):  # two pictures from the side are two draws of the same person
            bad.append(f"{name}: features lie {s['middle']:.2f} mm off, nine in ten under {s['nine in ten']:.2f}")
        bad += [f"{name}: {k} {b - a:+.1f} mm" for k, (a, b) in s["rows"].items() if abs(b - a) > LIMITS["shape, one feature"] * (1 + far)]
        d = np.array([np.subtract(b, a) for a, b in r["colour"]["skin"].values()])
        if abs(d[:, 0].mean()) > LIMITS["skin, lightness"] or np.abs(d[:, 1:].mean(0)).max() > LIMITS["skin, tint"]:
            bad.append(f"{name}: skin is off by {np.round(d.mean(0), 1).tolist()} (lighter, redder, yellower)")
        if d[:, 0].std() > LIMITS["skin, lightness by place"] or d[:, 1:].std(0).max() > LIMITS["skin, tint by place"]:
            worst = max(r["colour"]["skin"].items(), key=lambda kv: np.linalg.norm(np.subtract(*kv[1])))[0]
            bad.append(f"{name}: skin differs from place to place by {np.round(d.std(0), 1).tolist()}, most at: {worst}")
        for k, (a, b) in r["colour"]["parts"].items():
            if np.linalg.norm(np.subtract(b, a)) > LIMITS["parts"]:
                bad.append(f"{name}: {k} is off by {np.round(np.subtract(b, a), 1).tolist()} (lighter, redder, yellower)")
        for k, v in r.get("grain", {}).items():
            if not LIMITS["skin, least pattern"] < v < LIMITS["skin, most pattern"]:
                bad.append(f"{name}: skin shows {v:.2f} of the photograph's {k} pattern ({BANDS[k][0]} to {BANDS[k][1]} mm), {'like plastic' if v < 1 else 'too rough or too speckled'}")
        if name != report["sharpest"]:
            continue
        for k, (a, b) in r["freckles"].items():
            if a["a_cm2"] > 2 and b["a_cm2"] < 0.6 * a["a_cm2"]:
                bad.append(f"{name}: {k} has {b['a_cm2']:.1f} freckles on a square centimetre, the photograph {a['a_cm2']:.1f}")
            if b["dark"] > 1.15 * a["dark"] + 0.02 or b["strength"] > 1.15 * a["strength"] + 0.004:
                bad.append(f"{name}: freckles on {k} are {b['dark'] / max(a['dark'], 1e-3):.1f} times as dark as in the photograph")
    return bad


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--id", required=True)
    a.add_argument("--photos", help="names in targets.json; without it every one of her portraits that has hair")
    a.add_argument("--whole", help="a photograph from head to foot, as it is called in controls.json")
    a.add_argument("--sheet", type=Path)
    a.add_argument("--again", action="store_true", help="read the pictures of the last run once more, without the page")
    o = a.parse_args()
    from .skin import _faces

    known = json.loads((Path(__file__).resolve().parents[3] / "web/public/actors" / o.id / "targets.json").read_text())
    names, folder = o.photos.split(",") if o.photos else [n for n in PORTRAITS if n in known], o.ws / o.tag / "finished"
    page = json.loads((folder / "report.json").read_text())["page"] if o.again else shoot(o.id, names, folder)
    if o.whole and not o.again:
        shoot(o.id, [o.whole], folder, WHOLE, book="controls")
    finder, report, rows = _faces()[1], {"id": o.id, "page": page, "photos": {}, "sharpest": ""}, []
    finest = np.inf
    for n in names:
        photo, ours = (np.asarray(Image.open(folder / f"{n}_{k}.png").convert("RGB")) for k in ("photo", "ours"))
        p, r = points(photo, finder), points(ours, finder)
        if p is None or r is None:
            print(f"{n}: no face found")
            continue
        cam = known[n]["camera"]
        mm, turn = 2e3 * cam["metres_away"] * np.tan(np.radians(cam["fov_y_deg"]) / 2) / photo.shape[0], turned(cam)
        see = lambda d: {k: v for k, v in d.items() if in_sight(k, turn)}
        c, form = {k: see(v) for k, v in colours(photo, ours, p, r).items()}, shape(p, r, mm)
        fa, fb = freckles(photo, p, mm), freckles(ours, r, mm)
        report["photos"][n] = {"mm": mm, "turned": turn, "shape": {**form, "rows": see(form["rows"])}, "colour": c, "freckles": see({k: (fa[k], fb[k]) for k in fa}), "grain": grain(photo, ours, p, r, mm)}
        if mm < finest:
            finest, report["sharpest"] = mm, n
        rows.append(np.hstack([cv2.resize(im, (round(im.shape[1] * 900 / im.shape[0]), 900), interpolation=cv2.INTER_AREA) for im in (photo, ours)]))
    for n, r in report["photos"].items():
        d = np.array([np.subtract(b, a) for a, b in r["colour"]["skin"].values()])
        print(f"{n}: features {r['shape']['middle']:.2f} mm off, nine in ten under {r['shape']['nine in ten']:.2f}; skin {np.round(d.mean(0), 1).tolist()} on average, {np.round(d.std(0), 1).tolist()} from place to place; pattern " + ", ".join(f"{k} {v:.2f}" for k, v in r["grain"].items()))
        print("   " + "; ".join(f"{k} {np.round(np.subtract(b, a), 1).tolist()}" for k, (a, b) in r["colour"]["parts"].items()))
        print("   freckles, photograph and ours: " + "; ".join(f"{k} {a['a_cm2']:.1f} and {b['a_cm2']:.1f} a cm2, dark {a['dark']:.2f} and {b['dark']:.2f}" for k, (a, b) in r["freckles"].items()))
    if o.whole:
        pair = [np.asarray(Image.open(folder / f"{o.whole}_{k}.png").convert("RGB")) for k in ("photo", "ours")]
        a, b = (body(im) for im in pair)
        report["body"] = {k: (a[k], b[k]) for k in a if k in b}
        rows.append(np.hstack([cv2.resize(im, (round(im.shape[1] * 900 / im.shape[0]), 900), interpolation=cv2.INTER_AREA) for im in pair]))
        for k, (a, b) in report["body"].items():
            print(f"body, {k:<15} photograph {np.round(a['lab'], 1).tolist()} hue {a['hue']:.0f}, mottled {np.round(a['mottled'], 2).tolist()}; ours {np.round(b['lab'], 1).tolist()} hue {b['hue']:.0f}, mottled {np.round(b['mottled'], 2).tolist()}; blotches {a['blotched']:.2f} and {b['blotched']:.2f}")
    bad = report["outside"] = judge(report)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    if rows:
        wide = max(r.shape[1] for r in rows)
        Image.fromarray(np.vstack([np.pad(r, ((0, 8), (0, wide - r.shape[1]), (0, 0))) for r in rows])).save(o.sheet or folder / "sheet.jpg", quality=92)
    print("\n".join(["outside the limits:", *("  " + b for b in bad)]) if bad else "everything lies inside its limits")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())

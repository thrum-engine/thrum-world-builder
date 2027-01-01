"""A face that moves, beside a film of the same person, through the film's own camera and in its light.

    python -m thrum_pipeline.sculpt.joint.filmed lay workspace/joint/ciara2 --tag v8 --id ciara-v8 clip.mp4 [clip.mp4 ...] [--every 6] [--book filmed]
    python -m thrum_pipeline.sculpt.joint.filmed relight ciara-v8 --lamps lamps.json                                     (the light as skin_light_page.py measured it)
    python -m thrum_pipeline.sculpt.joint.filmed person workspace/joint/ciara2 --tag v8 --id ciara-v8 --pictures ciara    (both, for every film the person's own lines were taken from)
    python -m thrum_pipeline.sculpt.joint.filmed shoot ciara-v8 --out folder [--as replay|speech] [--only plain,happy] [--film plain]

    python -m thrum_pipeline.sculpt.joint.filmed parts folder             (about a second a picture here)
    python -m thrum_pipeline.sculpt.joint.filmed judge ciara-v8 folder [--as replay|speech]
    python -m thrum_pipeline.sculpt.joint.filmed check ciara-v8                               shoot, parts and judge for the person's own lines; ends with 1 outside the limits

lay reads the face in every picture of a clip (face_reader.py) and writes, for one picture in every few, camera, lamp and face numbers into
web/public/actors/<id>/filmed.json. shoot opens the page and photographs our person in the same pose: `replay` gives her the film's own movement, `speech` lets her say
the line herself. What is wrong in a replay is the face's fault; what is wrong only when she speaks is the speech's.
relight puts the first guess at the light, which lay makes, right: the light is measured on the page itself, on the first picture of each film.
parts marks lips, teeth and tongue in every picture (Sapiens2), judge compares what both mouths show.
--film makes a film of the pair instead of single pictures, with the clip's sound: lay it with --every 1 in a book of its own first.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess as sp
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...contract import ROOT

KEEP = ROOT / "workspace" / "filmed"  # what was read from each clip
WEB = ROOT / "web" / "public" / "actors"
PAGE = "http://127.0.0.1:5173/lab/beside.html"
REST = slice(1, 6)  # pictures at the start of a clip in which the person has not begun


def short(clip: Path) -> str:
    """ciara_clip_talk_plain_s1 -> plain_s1, ciara_say_boxes -> say_boxes"""
    return clip.stem.split("_", 1)[-1].removeprefix("clip_").removeprefix("talk_")


def reading(clip: Path, log=print) -> dict:
    """The face in every picture of the clip as numbers, read once and kept."""
    from . import face_reader

    clean = KEEP / f"{clip.stem}_clean.npz"  # the same numbers, fitted to brows, lids, lips and the direction of the skin as well (film_reader.py)
    if clean.is_file() and clean.stat().st_mtime > clip.stat().st_mtime:
        return dict(np.load(clean))
    f = KEEP / f"{clip.stem}.npz"
    if not f.is_file() or f.stat().st_mtime < clip.stat().st_mtime:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **face_reader.read([clip], log=log))
    return dict(np.load(f))


def similar(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Size, turn and shift that lay points a over points b."""
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    u, s, vt = np.linalg.svd(((b - mb) * w[:, None]).T @ (a - ma))
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    turn = u @ np.diag(d) @ vt
    size = float((s * d).sum() / (w @ ((a - ma) ** 2).sum(1)))
    return size, turn, mb - size * turn @ ma


def cameras(r: dict, body: np.ndarray, slots: np.ndarray) -> tuple[list[dict], np.ndarray, float]:
    """For every picture of a clip the camera around the resting head, how the head is turned against the first pictures, and how far off (mm) the resting face is."""
    from .face_reader import Head

    h = Head(r["index"])
    rest = np.median(r["psi"][REST], 0)
    x = h.mean + np.tensordot(r["beta"], h.shape, 1) + np.tensordot(rest, h.face, 1)
    moves = np.sqrt((h.face**2).sum((0, 2)))  # how much a face moves this point: brow, lips and chin a lot, skull and ears hardly
    w = 1 / (0.002 + moves[slots]) ** 2 * h.rigid[slots]
    size, turn, shift = similar(x[slots], body, w)
    off = np.linalg.norm(size * x[slots] @ turn.T + shift - body, axis=1)
    H, W = (int(v) for v in r["size"])
    out = []
    for R, t in zip(r["turn"], r["place"]):
        A = R @ turn.T
        out.append({"position": (size * turn @ (-R.T @ t) + shift).tolist(), "right": A[0].tolist(), "up": (-A[1]).tolist(), "back": (-A[2]).tolist(), "fov_y_deg": float(np.degrees(2 * np.arctan(H / 2 / float(r["focal"])))),
                    "aspect": W / H, "lens_mm": float(r["focal"]) * 36 / max(W, H), "metres_away": float(size * np.linalg.norm(t)), "face_mm": [round(1e3 * float(np.median(off)), 2), round(1e3 * float(np.percentile(off, 90)), 2)]})
    first = r["turn"][REST][len(r["turn"][REST]) // 2]
    return out, np.array([turn @ R.T @ first @ turn.T for R in r["turn"]]), 1e3 * float(np.average(off, weights=w))


def turned(lamp: dict, A: np.ndarray) -> dict:
    """The lamp stands still in the room while the head turns under it."""
    a, e = np.radians([lamp["key"]["az"], lamp["key"]["el"]])
    d = A @ np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    return {**lamp, "key": {**lamp["key"], "az": round(float(np.degrees(np.arctan2(d[0], d[2]))), 1), "el": round(float(np.degrees(np.arcsin(np.clip(d[1], -1, 1)))), 1)}}


def axes(cam: dict) -> np.ndarray:
    return np.stack([cam["right"], cam["up"], cam["back"]], 1).astype(float)


def moved(lamp: dict, was: dict, now: dict) -> dict:
    """The light of one picture of a film in another one: camera and room stand still, and the head has turned between the two."""
    A = axes(now) @ axes(was).T
    d = lamp["dome"]
    w, h = d["width"], d["height"]
    room = np.frombuffer(base64.b64decode(d["half"]), np.float16).reshape(h, w, 3).astype(np.float32)
    v, u = np.meshgrid((np.arange(h) + 0.5) / h * np.pi - np.pi / 2, (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi, indexing="ij")
    g = np.stack([np.cos(v) * np.sin(u), np.sin(v), np.cos(v) * np.cos(u)], -1) @ A  # where each direction pointed then
    x = ((np.arctan2(g[..., 0], g[..., 2]) + np.pi) / (2 * np.pi) * w - 0.5) % w
    y = np.clip((np.arcsin(np.clip(g[..., 1], -1, 1)) + np.pi / 2) / np.pi * h - 0.5, 0, h - 1)
    i, j = np.floor(x).astype(int), np.minimum(np.floor(y).astype(int), h - 2)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    at = lambda q, r: room[r, q % w]
    room = (at(i, j) * (1 - fx) + at(i + 1, j) * fx) * (1 - fy) + (at(i, j + 1) * (1 - fx) + at(i + 1, j + 1) * fx) * fy
    return {**turned(lamp, A), "dome": {**d, "half": base64.b64encode(room.astype(np.float16).tobytes()).decode()}}


def firsts(who: str, book_name: str = "filmed") -> list[str]:
    """The first picture of every film in a book: the face still at rest, so its light can be measured on the page (skin_light_page.py)."""
    book, first = json.loads((WEB / who / f"{book_name}.json").read_text()), {}
    for k, v in sorted(book.items(), key=lambda q: q[1]["frame"]):
        first.setdefault(v["film"], k)
    return list(first.values())


def relight(who: str, lamps: dict, book_name: str = "filmed", log=print) -> Path:
    """Give every picture of a film the light that was measured on one of them."""
    from .portrait import backdrop_of

    where = WEB / who / f"{book_name}.json"
    book = json.loads(where.read_text())
    for name, lamp in lamps.items():
        one = book[name]
        wall = backdrop_of(np.asarray(Image.open(WEB / who / one["picture"]).convert("RGB")))
        mine = [k for k, v in book.items() if v["film"] == one["film"]]
        for k in mine:
            book[k]["lamp"] = moved({q: w for q, w in lamp.items() if q != "skin_tint"} | {"backdrop": wall}, one["camera"], book[k]["camera"])
        log(f"[filmed] {one['film']}: {len(mine)} pictures in the light of {name}, {lamp['left_over']:.0%} unexplained, wall {wall}")
    fresh = where.with_suffix(".part")
    fresh.write_text(json.dumps(book))
    fresh.replace(where)
    return where


def lay(ws: Path, tag: str, who: str, clips: list[Path], every: int = 6, takes: dict[str, dict] | None = None, book_name: str = "filmed", log=print) -> Path:
    from .face_reader import frames
    from .landmarks import _build_glr_to_body_index_map
    from .model import Skin
    from .portrait import Head, backdrop_of, room_behind
    from .skin_light import light_of
    from .detail import Fine
    from .skin import Body

    skin = Skin()
    head = Head(ws, tag, skin, who)
    head.shine = np.asarray(Fine(skin).P @ Body().shine)
    head.shine[:, 0] /= 0.25
    slots, at = _build_glr_to_body_index_map(skin.adapter, "vit_large")
    remap = np.full(skin.adapter.num_vertices, -1)
    remap[skin.index] = np.arange(len(skin.index))
    keep = remap[at] >= 0
    slots, body = slots[keep], head.x[: len(skin.index)][remap[at][keep]]
    out = WEB / who / "filmed"
    out.mkdir(parents=True, exist_ok=True)
    where = out.parent / f"{book_name}.json"
    book = json.loads(where.read_text()) if where.is_file() else {}
    for clip in clips:
        t0, name, r = time.monotonic(), short(clip), reading(clip, log)
        cams, turns, off = cameras(r, body, slots)
        pictures, fps = frames([clip])
        mid = REST.start + 2
        lamp = room_behind(light_of(pictures[mid], cams[mid], head), cams[mid], backdrop_of(pictures[mid]))
        rest, said = np.median(r["psi"][REST], 0), (takes or {}).get(name)
        book = {k: v for k, v in book.items() if v.get("film") != name}
        for i in range(0, len(pictures), every):
            f = f"filmed/{name}_{i:03d}.jpg"
            Image.fromarray(pictures[i]).save(WEB / who / f, quality=95)
            book[f"{name}_{i:03d}"] = {"picture": f, "film": name, "clip": str(clip.resolve().relative_to(ROOT)), "frame": i, "fps": fps, "light": "Studio", "camera": cams[i], "lamp": turned(lamp, turns[i]),
                                       "face": np.round(r["psi"][i] - rest, 4).tolist(), "gaze": np.round(r["gaze"][i], 4).tolist(), "bald": True, **({"say": {"take": said, "t": round(i / fps - said["offset"], 4)}} if said else {})}
        log(f"[filmed] {name}: {len(range(0, len(pictures), every))} of {len(pictures)} pictures, {cams[mid]['lens_mm']:.0f} mm lens from {cams[mid]['metres_away']:.2f} m; the resting face lies {off:.1f} mm off the sculpt where a face hardly moves, "
            f"{cams[mid]['face_mm'][0]} mm on the whole; light {lamp['left_over']:.0%} unexplained; {time.monotonic() - t0:.0f}s")
    where.write_text(json.dumps(book))
    return where


def person(ws: Path, tag: str, who: str, pictures: str, every: int = 6, log=print) -> int:
    """Every film that the person's own lines were taken from, with the sounds of its line, and the light of each measured on the finished page. How many there were."""
    book = ROOT / "web/public/lab/speech" / re.sub(r"-v\d+$", "", who) / "speech.json"
    said = json.loads(book.read_text()) if book.is_file() else {"voices": [], "takes": []}
    first, films, takes = next(iter(said["voices"]), None), [], {}
    for t in said["takes"]:
        film = (t.get("face") or {}).get("film")
        clip = ROOT / f"workspace/studies/pictures/{pictures}/{film}.mp4"
        if film and t["voice"] == first and clip.is_file() and (KEEP / f"{film}_clean.npz").is_file() and clip not in films:
            films.append(clip)
            takes[short(clip)] = {"offset": t["face"]["begins"]} | {k: v for k, v in t.items() if k != "face"}
    if not films:
        log(f"[filmed] nobody has filmed {who} talking")
        return 0
    lay(ws, tag, who, films, every, takes, log=log)
    mine, lamps = {short(f) for f in films}, KEEP / f"{who}_lamps.json"
    shots = json.loads((WEB / who / "filmed.json").read_text())
    first = [k for k in firsts(who) if shots[k]["film"] in mine]
    sp.run([sys.executable, "-W", "ignore", "-m", "thrum_pipeline.sculpt.joint.skin_light_page", who, "--names", ",".join(first), "--book", "filmed", "--out", str(lamps)], cwd=ROOT, check=True)
    relight(who, json.loads(lamps.read_text()), log=log)
    return len(films)


class Page:
    def __init__(self, who: str, high: int, driven: str, book: str) -> None:
        from playwright.sync_api import sync_playwright

        exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
        self.play, self.high, self.said = sync_playwright().start(), high, []
        self.browser = self.play.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--disable-background-timer-throttling"])
        self.page = self.browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        self.page.on("pageerror", lambda e: self.said.append(str(e)[:300]))
        self.page.goto(f"{PAGE}?c={who}&book={book}&light=Photograph&high={high}&keep=1&as={driven}&only=motion,skin,eyes,mouth,softbody,hair,living,expressions,speech", wait_until="domcontentloaded")
        self.page.wait_for_function("window.beside&&document.title.endsWith('beside the photograph')", timeout=240_000)
        self.page.evaluate("()=>beside.hold(true)")

    def pair(self, name: str, wait: float) -> tuple[Image.Image, Image.Image]:
        got = self.page.evaluate(f"async([n,w])=>{{await beside.show(n,{{wait:w}});beside.hold(true);const q=beside.pair({self.high});return [q.photo,q.ours].map(c=>c.toDataURL('image/jpeg',.96))}}", [name, wait])
        return tuple(Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))).convert("RGB") for u in got)

    def close(self) -> list[str]:
        off = self.page.evaluate("()=>[...beside.features.list.values()].filter(f=>f.state!=='on').map(f=>f.topic+' '+(f.note||f.state)).concat(beside.features.said??[])")
        self.browser.close()
        self.play.stop()
        return [*self.said, *off]


def shoot(who: str, out: Path, driven: str = "replay", only: list[str] | None = None, film: str | None = None, high: int = 1024, book_name: str = "filmed", log=print, names: list[str] | None = None) -> list[str]:
    book = json.loads((WEB / who / f"{book_name}.json").read_text())
    names = names or [n for n, s in book.items() if (s["film"] == film if film else not only or any(s["film"].startswith(o) for o in only))]
    if not names:
        raise SystemExit(f"nothing laid out for {who} by that name")
    out.mkdir(parents=True, exist_ok=True)
    page, t0 = Page(who, high, driven, book_name), time.monotonic()
    try:
        for k, n in enumerate(names):
            film_, ours = page.pair(n, 1.0 if k == 0 or not film else 0.15)
            film_.save(out / f"{n}_film.jpg", quality=95)
            ours.save(out / f"{n}_{driven}.jpg", quality=95)
    finally:
        faults = page.close()
    log(f"[filmed] {len(names)} pairs in {time.monotonic() - t0:.0f}s" + (f"; the page says: {'; '.join(faults)}" if faults else ""))
    if film:
        joined(who, [book[n] for n in names], names, out, driven, log)
    return names


# Meta's, under the Sapiens2 License (accepted by the owner on 29 December 2026). The large one on a rented card, the small one on this machine.
SEG, SEG_HERE = ("facebook/sapiens2-seg-1b", "60cf0b3584d68dccca9adb3b59677b72a5611378"), ("facebook/sapiens2-seg-0.4b", "449b3c5335e6722bb94990abdd1aa6e612432f22")
LOWER_LIP, UPPER_LIP, LOWER_TEETH, UPPER_TEETH, TONGUE = 24, 25, 26, 27, 28


def parts(folder: Path, log=print, *, names: list[str] | None = None) -> None:
    """Which pixel is lip, upper teeth, lower teeth or tongue, in every picture of the folder: <picture>_parts.png beside it."""
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    device = "cuda" if torch.cuda.is_available() else "mps"
    name, revision = SEG if device == "cuda" else SEG_HERE
    path = snapshot_download(name, revision=revision, local_files_only=device != "cuda", allow_patterns=["*.json", "model*.safetensors*"])
    net = transformers.Sapiens2ForSemanticSegmentation.from_pretrained(path, dtype=torch.float16, local_files_only=True).to(device).eval()
    mean, std = (torch.tensor(v, device=device)[None, :, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    t0, files = time.monotonic(), [f for f in sorted(folder.glob("*.jpg")) if f.stem.endswith(("_film", "_replay", "_speech"))]
    if names is not None:
        # A check has just shot these pairs. Regenerate both masks even
        # when this volume rounds timestamps to the same second.
        files = [folder / f"{n}_{k}.jpg" for n in names for k in ("film", "replay")]
    else:
        files = [f for f in files if not (q := f.with_name(f.stem + "_parts.png")).is_file() or q.stat().st_mtime < f.stat().st_mtime]
    for f in files:
        im = Image.open(f).convert("RGB")
        W, H = im.size
        h = 0.8 * H  # the lower face, three to four like the pictures the model learned from
        w = min(0.75 * h, W)
        box = (W / 2 - w / 2, H - h, W / 2 + w / 2, H)
        x = torch.from_numpy(np.asarray(im.resize((768, 1024), Image.BICUBIC, box=box)).copy()).to(device).permute(2, 0, 1)[None].float() / 255
        with torch.inference_mode():
            y = net(pixel_values=((x - mean) / std).half()).logits.float()
        y = torch.nn.functional.interpolate(y, size=(round(h), round(w)), mode="bilinear", align_corners=False)[0].argmax(0).byte().cpu().numpy()
        out = np.zeros((H, W), np.uint8)
        a, b = H - y.shape[0], round(box[0])
        out[a : a + y.shape[0], b : b + y.shape[1]] = y
        Image.fromarray(out).save(f.with_name(f.stem + "_parts.png"))
    log(f"[filmed] parts of {len(files)} pictures in {time.monotonic() - t0:.0f}s")


def mouth_of(rgb: np.ndarray, m: np.ndarray, mm: float) -> dict:
    """What a mouth shows, in mm and square mm: m says which pixel is what (parts), mm how large one is there."""
    import cv2
    from scipy.ndimage import binary_fill_holes

    lips = np.isin(m, (LOWER_LIP, UPPER_LIP))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(np.isin(m, range(LOWER_LIP, TONGUE + 1)).astype(np.uint8))
    if n < 2 or not lips.any():
        return {}
    whole = binary_fill_holes(lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    hole = whole & ~lips
    ys, xs = np.nonzero(whole)
    red = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    # The last half centimetre before each corner: how much darker than the lips themselves. Lips that end in a clean point stay near zero, a smear does not.
    lum, across = red[..., 0], np.arange(m.shape[1])[None].repeat(m.shape[0], 0)
    ends = lips & ((across < xs.min() + 5 / mm) | (across > xs.max() - 5 / mm))
    dark = float(lum[ends].mean() - np.median(lum[lips])) if ends.any() else np.nan
    out = {"wide": np.ptp(xs) * mm, "high": np.ptp(ys) * mm, "open": hole.sum() * mm**2, "corners": dark, "outline": whole, "hole": hole}
    for name, k in (("upper lip", UPPER_LIP), ("lower lip", LOWER_LIP), ("upper teeth", UPPER_TEETH), ("lower teeth", LOWER_TEETH), ("tongue", TONGUE)):
        out[name] = (m == k).sum() * mm**2
    for name, k in (("upper lip colour", UPPER_LIP), ("lower lip colour", LOWER_LIP)):
        out[name] = np.median(red[m == k], 0) if (m == k).any() else np.full(3, np.nan)
    inside = red[..., 0][hole]
    out["black"] = float((inside < 12).sum() * mm**2)
    return out


def beside(a: np.ndarray, b: np.ndarray, mm: float) -> float:
    """How far apart two outlines are, in mm on average."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    if not a.any() or not b.any():
        return np.nan
    ea, eb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    return float((distance_transform_edt(~ea)[eb].mean() + distance_transform_edt(~eb)[ea].mean()) / 2 * mm)


def judge(who: str, folder: Path, driven: str = "replay", book_name: str = "filmed", log=print, *, names: list[str] | None = None) -> dict:
    """Mouths of film and page, picture by picture, and what differs over all of them."""
    book, rows = json.loads((WEB / who / f"{book_name}.json").read_text()), {}
    selected = book.keys() if names is None else names
    for n in selected:
        s = book[n]
        f, o = (folder / f"{n}_{k}.jpg" for k in ("film", driven))
        if not all(p.is_file() and p.with_name(p.stem + "_parts.png").is_file() for p in (f, o)):
            continue
        a, b = (np.asarray(Image.open(p).convert("RGB")) for p in (f, o))
        c = s["camera"]
        mm = 2e3 * c["metres_away"] * np.tan(np.radians(c["fov_y_deg"] / 2)) / a.shape[0]
        q, r = (mouth_of(im, np.asarray(Image.open(p.with_name(p.stem + "_parts.png"))), mm) for im, p in ((a, f), (b, o)))
        if q and r:
            rows[n] = {"film": q, "ours": r, "outline": beside(q["outline"], r["outline"], mm), "hole": beside(q["hole"], r["hole"], mm) if min(q["open"], r["open"]) > 25 else np.nan}
    if names is not None:
        missing = [n for n in names if n not in rows]
        if missing:
            raise ValueError(f"{who}: {len(missing)} of {len(names)} pairs missing or unreadable: {', '.join(missing)}")
    if not rows:
        raise SystemExit("nothing to compare: run shoot, then parts")
    get = lambda side, k: np.array([np.asarray(v[side][k], float) for v in rows.values()])
    mid = lambda v: float(np.nanmedian(v))
    log(f"[filmed] {who}, {len(rows)} pictures, {driven}. Outline of the lips {mid([v['outline'] for v in rows.values()]):.1f} mm off (nine in ten under {np.nanpercentile([v['outline'] for v in rows.values()], 90):.1f}), "
        f"the opening {mid([v['hole'] for v in rows.values()]):.1f} (under {np.nanpercentile([v['hole'] for v in rows.values()], 90):.1f})")
    say = {"outline": {"apart": mid([v["outline"] for v in rows.values()])}}
    for k, unit in (("wide", "mm"), ("high", "mm"), ("open", "mm2"), ("upper teeth", "mm2"), ("lower teeth", "mm2"), ("tongue", "mm2"), ("black", "mm2"), ("upper lip", "mm2"), ("lower lip", "mm2"), ("corners", "L")):
        f, o = get("film", k), get("ours", k)
        same = float(np.corrcoef(f, o)[0, 1]) if len(f) > 3 and f.std() and o.std() else np.nan
        say[k] = {"film": mid(f), "ours": mid(o), "apart": mid(np.abs(f - o)), "same": same}
        log(f"  {k:12} film {np.percentile(f, 10):6.1f} {mid(f):6.1f} {np.percentile(f, 90):6.1f}   ours {np.percentile(o, 10):6.1f} {mid(o):6.1f} {np.percentile(o, 90):6.1f} {unit:3}  apart {mid(np.abs(f - o)):5.1f}  same course {same:.2f}")
    for k in ("upper lip colour", "lower lip colour"):
        f, o = np.nanmedian(get("film", k), 0), np.nanmedian(get("ours", k), 0)
        say[k] = {"film": f.round(1).tolist(), "ours": o.round(1).tolist()}
        log(f"  {k}: film {f.round(1)}, ours {o.round(1)}")
    return say


# What may differ between a film of somebody talking and the page moved by the same film, over all pictures: (what, which number, most, or least where negative)
LIMITS = (("outline", "apart", 1.6), ("wide", "apart", 2.5), ("open", "same", -0.85), ("upper teeth", "same", -0.7), ("corners", "apart", 9.0))


def check(who: str, each: int = 5, log=print) -> int:
    """Does the mouth do on the page what it does in the person's films? Ends with 1 and says what does not."""
    if each < 1:
        raise ValueError("Frame interval must be positive")
    book = json.loads((WEB / who / "filmed.json").read_text()) if (WEB / who / "filmed.json").is_file() else {}
    names, folder = [n for n, s in book.items() if "say" in s][::each], KEEP / "check" / who
    if not names:
        log(f"[filmed] no talking frames for {who} in {WEB / who / 'filmed.json'}. Run filmed lay before checking.")
        return 1
    if shoot(who, folder, names=names, log=log) != names:
        log(f"[filmed] incomplete capture for {who}")
        return 1
    parts(folder, log, names=names)
    say, bad = judge(who, folder, log=log, names=names), []
    for k, number, most in LIMITS:
        v = say[k][number]
        if not np.isfinite(v) or (v > most if most > 0 else v < -most):
            bad.append(f"{k}: {number} {v:.2f}, allowed {'up to' if most > 0 else 'from'} {abs(most)}")
    a, b = say["black"]["film"], say["black"]["ours"]
    if not (np.isfinite(a) and np.isfinite(b)) or b > a + 20:
        bad.append(f"black inside the mouth: {b:.0f} square mm, in the films {a:.0f}")
    log("[filmed] " + ("the mouth moves as in the films" if not bad else "NOT AS IN THE FILMS: " + "; ".join(bad)))
    return int(bool(bad))


def joined(who: str, shots: list[dict], names: list[str], out: Path, driven: str, log=print) -> None:
    """Film left, ours right, as one film with the clip's sound."""
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    for k, n in enumerate(names):
        a, b = Image.open(out / f"{n}_film.jpg"), Image.open(out / f"{n}_{driven}.jpg")
        o = Image.new("RGB", (a.width + b.width, a.height))
        o.paste(a, (0, 0)), o.paste(b, (a.width, 0))
        d = ImageDraw.Draw(o)
        d.text((20, a.height - 44), "film", font=font, fill=(90, 90, 90)), d.text((a.width + 20, a.height - 44), {"replay": "ours, moved by the film", "speech": "ours, speaking by itself"}[driven], font=font, fill=(90, 90, 90))
        o.save(out / f"join_{k:04d}.jpg", quality=95)
    rate, clip = shots[0]["fps"] / (shots[1]["frame"] - shots[0]["frame"]), ROOT / shots[0]["clip"]
    to = out / f"{who}_{shots[0]['film']}_{driven}.mp4"
    sp.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{rate}", "-i", str(out / "join_%04d.jpg"), "-i", str(clip), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(to)], check=True)
    for f in out.glob("join_*.jpg"):
        f.unlink()
    log(f"[filmed] {to}")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = a.add_subparsers(dest="what", required=True)
    p = what.add_parser("lay")
    p.add_argument("ws", type=Path)
    p.add_argument("clips", type=Path, nargs="+")
    p.add_argument("--tag", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--every", type=int, default=6)
    p.add_argument("--book", default="filmed")
    p.add_argument("--takes", type=Path, nargs="*", default=[], help="json files with the sounds of a clip (speech study), named like it: they let her say the line herself")
    p = what.add_parser("relight")
    p.add_argument("id")
    p.add_argument("--lamps", type=Path, required=True, help="what skin_light_page.py wrote; without the file, the names it is to be asked for are said")
    p.add_argument("--book", default="filmed")
    p = what.add_parser("person")
    p.add_argument("ws", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--pictures", required=True, help="the person's folder in workspace/studies/pictures")
    p = what.add_parser("check")
    p.add_argument("id")
    p.add_argument("--each", type=int, default=5, help="every how many of the pictures that lay has laid out")
    p = what.add_parser("shoot")
    p.add_argument("id")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--as", dest="driven", choices=("replay", "speech"), default="replay")
    p.add_argument("--only")
    p.add_argument("--film")
    p.add_argument("--high", type=int, default=1024)
    p.add_argument("--book", default="filmed")
    p = what.add_parser("parts")
    p.add_argument("folder", type=Path)
    p = what.add_parser("judge")
    p.add_argument("id")
    p.add_argument("folder", type=Path)
    p.add_argument("--as", dest="driven", choices=("replay", "speech"), default="replay")
    p.add_argument("--book", default="filmed")
    o = a.parse_args()
    if o.what == "relight":
        print(relight(o.id, json.loads(o.lamps.read_text()), o.book) if o.lamps.is_file() else ",".join(firsts(o.id, o.book)))
    elif o.what == "check":
        sys.exit(check(o.id, o.each))
    elif o.what == "person":
        person(o.ws, o.tag, o.id, o.pictures)
    elif o.what == "judge":
        judge(o.id, o.folder, o.driven, o.book)
    elif o.what == "parts":
        parts(o.folder)
    elif o.what == "lay":
        said = {short(f): json.loads(f.read_text()) for f in o.takes}
        takes = {k: {"offset": d.get("before", 0)} | d["take"] for k, d in said.items()}  # a film made to a take begins `before` seconds ahead of it
        print(lay(o.ws, o.tag, o.id, o.clips, o.every, takes, o.book))
    else:
        shoot(o.id, o.out, o.driven, o.only.split(",") if o.only else None, o.film, o.high, o.book)


if __name__ == "__main__":
    main()

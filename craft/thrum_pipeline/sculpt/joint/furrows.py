"""Folds that a person's films show and the page does not draw yet: light and dark on the skin's map, one map for each of the person's own expressions.

    python -m thrum_pipeline.sculpt.joint.furrows learn workspace/joint/ciara2 --tag v8 --id ciara-v8                   10 min on a graphics card that can draw the page (pod_draw.sh)
    python -m thrum_pipeline.sculpt.joint.furrows learn … --test ciara_say_unseen [...]                                 the same without these films, then how well they are foretold
    python -m thrum_pipeline.sculpt.joint.furrows page --id ciara-v8                                                    puts what was learned on the page, again after living.py has run

learn takes the moments of all films in which the face does most (dense.py has followed every point of the skin through them), lets the page draw the same moments through the same camera in
the same light, and lays both on the skin's map. Then it asks what the film has of light and dark beyond its own rest that the page has not beyond its own. So nothing that the page draws
already is counted twice, whoever drew it, and lines that a face has at rest are none of its business. If something on the page changes, learn again: it draws without what it learned before.

Each expression gets one map, texel by texel, from all films at once, with the amounts of the person's own expressions that the page itself reads from a face. Folds deepen faster than the
face moves (POWER), but never past what a film has shown (`most`). The lines of the films are laid on each other first, a millimetre at most. They still lie a little apart, so their mean is
flatter than any one of them; by how much is measured and made good. What only one film says is left out, and so are spots: a fold is long. What a film shows of one side of the face only
counts for the other side as well, for less. Hairs of brows and lashes are no folds. Not all of a map arrives in the picture, and folds have a colour of their own; both are measured, in the
films and on the page, and the page dims red, green and blue so that they come out as in the films (`tint`). Strength 1 is therefore as deep as in the films.

Writes workspace/filmed/<id>_furrows.npz and, for the page, web/public/lab/living/<id>/films.webp with a few lines about it in own.json there (`films`): layers of 1024 x 1024 below each
other, four expressions to a layer (red, green, blue, alpha), the window of moods.webp. 128 is nothing, 255 is `span` darker (natural logarithm of the light), 1 as much lighter. living.js
plays it: map times amount times (all amounts together) ** (power - 1) times strength, for the left and the right upper face and the lower face by themselves, on the finished light and not on
the pigment, with every face that was read from a film. Whole expressions have the folds of their own photographs (folds.py).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from ...contract import ROOT
from . import dense, filmed, folds

LIVING = ROOT / "web" / "public" / "lab" / "living"
SIZE, PLAYED = 768, 1024  # texels along a side while learning (a third of a millimetre each) and on the page (lines.js, SIDE)
FINE, WIDE = 0.45, 5.0  # mm: what is finer than the one or wider than the other is no fold: pores and noise, or the form of the face
POWER = 2.5  # 1 would let a fold deepen as fast as the face moves. Of 1, 2, 2.5, 3 and 4 this foretold films left out best
ROUGH = 0.5  # what a film says that is this far (logarithm) from what the others say counts half
FEW = 1.0  # as many moments, seen squarely, as nothing at all counts for
OTHER_SIDE = 0.35  # what one side of the face shows counts this much for the other one where that is not to be seen
AGREE = 2.0  # how many times stronger a line has to be than the films contradict each other about it
FAINT = (0.01, 0.03)  # logarithm of the light: below the one nobody sees it, above the other it is all there
STRAY = 1.2  # mm: how far a film's lines may lie beside those of the others
CORNER = (4.0, 9.0)  # mm from the corners of the mouth in which this gives way to mouth.js


def ease(a: float, b: float, v):
    t = (v - a) / (b - a)
    t = t.clamp(0, 1) if hasattr(t, "clamp") else np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def light(picture: np.ndarray, at: np.ndarray, wide: float) -> np.ndarray:
    """What a picture shows at each texel of the map as the logarithm of light before the film curve: all of it, and red, green and blue by themselves. `at` in shares of its width."""
    from .portrait import scene

    q = (at * picture.shape[1] - 0.5).astype(np.float32)
    seen = scene(cv2.remap(cv2.GaussianBlur(picture, (0, 0), wide), q[..., 0], q[..., 1], cv2.INTER_LINEAR)).astype(np.float32)
    return np.log(np.maximum(np.concatenate([(seen @ np.float32([0.2126, 0.7152, 0.0722]))[None], np.moveaxis(seen, -1, 0)]), 0.01))


def table(base: Path, key: str) -> np.ndarray:
    q = json.loads(base.with_suffix(".json").read_text())["arrays"][key]
    return np.frombuffer(base.with_suffix(".bin").read_bytes(), q["type"], int(np.prod(q["shape"])), q["at"]).reshape(q["shape"])


def amounts(name: str, raw: np.ndarray) -> np.ndarray:
    """How much of each own expression is in these faces (rows of 383 numbers, less those at rest): for the left and the right upper face and the lower one, as `explain` in face.js."""
    from .expressions import HOME

    n = np.asarray(raw, np.float64) @ table(HOME / "space", "pick").astype(np.float64).T
    shapes, got = table(HOME / name / "face", "shapes").astype(np.float64).sum(1), []
    for row, k in ((0, 24), (24, 24), (48, 64)):
        got.append(dense.explained(n[:, row : row + k], shapes[:, row : row + k]))
    return np.stack(got, 1)


def grown(w, power: float = POWER):
    """How deep the folds of each expression are at these amounts of all of them (last axis)."""
    return w * w.sum(-1, keepdims=True).clip(1e-6, 1.25) ** (power - 1)


# ---- moments of films, and the page at the same moments


def take(does: np.ndarray, count: int) -> list[int]:
    """The pictures of one film to look at: as many as asked, closer together where the face does more."""
    v = np.r_[np.zeros(min(8, len(does))), does[8:]] + 1e-6
    c = np.cumsum(v) / v.sum()
    return sorted({min(int(i), len(does) - 1) for i in np.searchsorted(c, (np.arange(count) + 0.5) / count)} - {dense.REST})


_head = {}  # what every film needs, once in each process


def _begin(ws: str, tag: str, name: str) -> None:
    from .detail import Fine
    from .landmarks import _build_glr_to_body_index_map
    from .model import Skin
    from .portrait import Head
    from .skin import Body

    if _head:
        return
    skin = Skin()
    head = Head(Path(ws), tag, skin, name)
    head.shine = np.asarray(Fine(skin).P @ Body().shine)
    head.shine[:, 0] /= 0.25
    slots, at = _build_glr_to_body_index_map(skin.adapter, "vit_large")
    remap = np.full(skin.adapter.num_vertices, -1)
    remap[skin.index] = np.arange(len(skin.index))
    keep = remap[at] >= 0
    _head.update(head=head, slots=slots[keep], body=head.x[: len(skin.index)][remap[at][keep]])


def _light(film: str, picture: np.ndarray, cam: dict) -> dict:
    """The light of a film, read from its resting picture. That takes a minute and stays the same as long as the film does."""
    from .portrait import backdrop_of, room_behind
    from .skin_light import light_of

    kept = dense.FILMS / f"{film}_light.json"
    if not kept.is_file() or kept.stat().st_mtime < (dense.FILMS / f"{film}_clean.npz").stat().st_mtime:
        kept.write_text(json.dumps(room_behind(light_of(picture, cam, _head["head"]), cam, backdrop_of(picture))))
    return json.loads(kept.read_text())


def _one(film: str, clip: str, want: list[int]) -> tuple[dict, dict]:
    from .face_reader import frames

    r = dict(np.load(dense.FILMS / f"{film}_clean.npz"))
    cams, _, _ = filmed.cameras(r, _head["body"], _head["slots"])
    pictures, fps = frames([Path(clip)])
    lamp = _light(film, pictures[dense.REST], cams[dense.REST])
    with np.load(dense.FILMS / f"{film}_dense.npz") as z:
        sure = z["sure"]
    book, files = {}, {}
    for i in [dense.REST, *(i for i in want if i < len(pictures) and sure[i].max() > 0)]:
        n = f"{film}@{i:03d}"
        out = io.BytesIO()
        Image.fromarray(pictures[i]).save(out, "JPEG", quality=90)
        files[f"furrows_{n}.jpg"] = out.getvalue()
        book[n] = {"picture": f"filmed/furrows_{n}.jpg", "film": film, "clip": clip, "frame": i, "fps": fps, "light": "Studio", "camera": cams[i], "lamp": filmed.moved(lamp, cams[dense.REST], cams[i]),
                   "face": np.round(r["psi"][i] - r["rest"], 4).tolist(), "gaze": np.round(r["gaze"][i], 4).tolist(), "bald": True}
    return book, files


def clip_of(film: str) -> Path | None:
    return next(iter(sorted((ROOT / "workspace" / "studies" / "pictures").glob(f"*/{film}.mp4"))), None)


def lay(ws: Path, tag: str, name: str, films: list[str], many: int, log=print) -> tuple[dict, dict[str, bytes]]:
    """A book of moments as beside.js reads it, and its pictures: more of a film the more the face does in it, and the resting picture of each."""
    does = {}
    for f in films:
        with np.load(dense.FILMS / f"{f}_clean.npz") as r:
            does[f] = (amounts(name, r["psi"] - r["rest"]) ** 2).sum((1, 2))
    whole = sum(float(v[8:].sum()) for v in does.values()) + 1e-9
    jobs = [(f, str(clip_of(f)), take(v, int(np.clip(round(many * float(v[8:].sum()) / whole), 4, 26)))) for f, v in does.items() if clip_of(f)]
    linux = sys.platform == "linux"
    if linux:  # so that the others are born with it
        _begin(str(ws), tag, name)
    book, files, t0 = {}, {}, time.monotonic()
    with ProcessPoolExecutor(12 if linux else 3, mp_context=multiprocessing.get_context("fork" if linux else "spawn"), initializer=_begin, initargs=(str(ws), tag, name)) as pool:
        for b, f in pool.map(_one, *zip(*jobs)):
            book.update(b)
            files.update(f)
    log(f"[furrows] {len(book)} moments of {len(jobs)} films laid out in {time.monotonic() - t0:.0f}s", flush=True)
    return book, files


class Page(filmed.Page):
    """beside.html with this book, and with these maps instead of what the person has. Both are answered from memory: no live file is touched."""

    def __init__(self, name: str, book: dict, files: dict[str, bytes], maps: dict | None = None, high: int = 1024) -> None:
        from playwright.sync_api import sync_playwright

        about = json.loads((LIVING / name / "own.json").read_text())
        about.pop("films", None)
        served = {f"/actors/{name}/furrows.json": json.dumps(book).encode(), **{f"/actors/{name}/filmed/{k}": v for k, v in files.items()}}
        if maps:
            picture, lines = pictured(maps)
            about["films"] = {**lines, "strength": 1.0}
            served[f"/lab/living/{name}/films.webp"] = picture
        served[f"/lab/living/{name}/own.json"] = json.dumps(about).encode()
        kind = {"json": "application/json", "jpg": "image/jpeg", "webp": "image/webp"}
        exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
        self.play, self.high, self.said = sync_playwright().start(), high, []
        self.browser = self.play.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--disable-background-timer-throttling"])
        self.page = self.browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        self.page.on("pageerror", lambda e: self.said.append(str(e)[:300]))
        self.page.route(lambda url: urlsplit(url).path in served, lambda route: (lambda p: route.fulfill(status=200, content_type=kind[p.rsplit(".", 1)[1]], body=served[p]))(urlsplit(route.request.url).path))
        self.page.goto(f"{filmed.PAGE}?c={name}&book=furrows&light=Photograph&high={high}&keep=1&as=replay&only=motion,skin,eyes,mouth,softbody,hair,living,expressions,speech", wait_until="domcontentloaded")
        self.page.wait_for_function("window.beside&&document.title.endsWith('beside the photograph')", timeout=240_000)
        self.page.evaluate("()=>beside.hold(true)")

    def ours(self, moment: str, wait: float = 0.3) -> np.ndarray:
        got = self.page.evaluate(f"async([n,w])=>{{await beside.show(n,{{wait:w}});beside.hold(true);return beside.pair({self.high}).ours.toDataURL('image/jpeg',.97)}}", [moment, wait])
        return cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(got.split(",")[1]), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def draw(name: str, book: dict, files: dict[str, bytes], maps: dict | None = None, log=print) -> dict[str, np.ndarray]:
    """Every moment of the book as the page draws it. A page that lacks a part is no page to learn from: what is missing there would be learned as a fold. A card that others
    fill may throw a page off, so it gets three tries."""
    for again in (30, 60, 0):
        t0, page, drawn = time.monotonic(), Page(name, book, files, maps), {}
        try:
            for n in book:
                drawn[n] = page.ours(n, 0.3 if drawn else 1.5)
                if len(drawn) == 1 and (page.said or page.page.evaluate("()=>(beside.features.said??[]).length")):
                    break
        finally:
            faults = page.close()
        if not faults:
            log(f"[furrows] the page drew {len(drawn)} moments {'with' if maps else 'without'} the folds of films in {time.monotonic() - t0:.0f}s", flush=True)
            return drawn
        log(f"[furrows] {name}: the page is not whole after {len(drawn)} moments: {'; '.join(faults)}", flush=True)
        time.sleep(again)
    raise SystemExit(f"[furrows] {name}: nothing is learned from a page that is not whole")


# ---- both on the skin's map


class Chart:
    """The skin's map of one person, and what may be said where."""

    def __init__(self, ws: Path, tag: str, name: str, size: int = SIZE, device: str = "cuda") -> None:
        import torch
        from scipy.ndimage import distance_transform_edt

        from .detail import Fine
        from .model import Skin
        from .skin import FACE

        self.name, self.size, self.dev = name, size, device
        self.f = lambda v: torch.as_tensor(np.array(v), device=device, dtype=torch.float32)
        self.skin = skin = Skin()
        self.fine = fine = Fine(skin)
        self.sheet = sheet = folds.Sheet(skin, fine, FACE, size)
        whole = np.load(ws / tag / "detail_rest.npy", mmap_mode="r")
        self.rest, x0 = whole[sheet.src[sheet.face]].astype(np.float64), np.array(whole[: len(skin.index)])
        place = sheet.spread(self.rest)
        self.step = step = float(1e3 * np.median(np.linalg.norm(np.diff(place, axis=1)[sheet.on[:, 1:] & sheet.on[:, :-1]], axis=1)))  # mm a texel
        red_ = np.clip(skin.groups["upper_lip"] + skin.groups["lower_lip"], 0, 1).astype(float)
        red = sheet.spread(fine.P[sheet.src[sheet.face]] @ red_)[..., 0]
        _, clear = folds.clear(skin, x0, self.rest)
        clear, rim = sheet.spread(clear[:, None])[..., 0], distance_transform_edt(~((red > 0.5) & sheet.on)) * step
        self.rim = self.f(cv2.erode(sheet.on.astype(np.uint8), np.ones((3, 3), np.uint8)) * clear * np.clip(1 - 2 * red, 0, 1) * ease(1.0, 3.0, rim))  # where a picture says something of skin
        lips = np.flatnonzero((red_ > 0.5) & ~skin.cavity)
        corners = x0[[lips[np.argmin(x0[lips, 0])], lips[np.argmax(x0[lips, 0])]]]
        apart = 1e3 * np.linalg.norm(place[:, :, None] - corners, axis=3).min(2)
        # An upper lid slides under its fold as it opens: what lies there in a film lies elsewhere on the page. Lids are eyes.js's. Beside the eye's outer corner lines may
        # begin, but light there would sit on the ends of the lashes.
        g, lids, glints = skin.groups, np.ones((size, size)), np.ones((size, size))
        eyes = x0[skin.cavity & (g["left_orbital_region"] + g["right_orbital_region"] + g["eye_sockets"] > 0.5)]
        for side in (1, -1):
            eye = eyes[side * eyes[:, 0] > 0] * [side, 1, 1]
            (inner, low), (outer, high) = np.quantile(eye[:, :2], 0.02, axis=0), np.quantile(eye[:, :2], 0.98, axis=0)
            x, y, top = 1e3 * side * place[..., 0], 1e3 * (place[..., 1] - (low + high) / 2), 1e3 * (high - low) / 2
            over = ease(1e3 * inner - 3, 1e3 * inner, x) * ease(top + 22, top + 16, y)
            lids *= 1 - over * ease(1e3 * outer + 3, 1e3 * outer, x) * ease(0, 3, y)
            glints *= 1 - over * ease(1e3 * outer + 11, 1e3 * outer + 6, x) * ease(-4, -1, y)
        self.may = (clear * ease(1.0, 2.5, rim) * ease(*CORNER, apart) * lids).astype(np.float32)  # where a fold may be put
        self.lighter = glints.astype(np.float32)  # and where it may be lighter than the skin around it
        begins = json.loads((LIVING / name / "own.json").read_text())["moods"]["low"]  # the lower face, as living/shader.js has it
        low, left = np.clip((begins - place[..., 1]) / 0.008 + 0.5, 0, 1), ease(-0.005, 0.005, place[..., 0])
        self.parts = self.f(np.stack([left * (1 - low), (1 - left) * (1 - low), low]))
        rc, quads, under = (torch.as_tensor(v.astype(np.int64), device=device) for v in (sheet.rc, sheet.quads, sheet.under))
        self.flat, self.quads, self.corner, self.w = rc[:, 0] * size + rc[:, 1], quads, quads[under], self.f(sheet.w)
        self.brows = None

    def spread(self, a):
        import torch

        out = torch.zeros(self.size**2, a.shape[1], device=self.dev)
        out[self.flat] = (a[self.corner] * self.w[..., None]).sum(1)
        return out.T.reshape(-1, self.size, self.size)

    def normals(self, x):
        import torch

        a, b, c, d = (x[self.quads[:, k]] for k in range(4))
        n, out = torch.linalg.cross(c - a, d - b), torch.zeros_like(x)
        for k in range(4):
            out.index_add_(0, self.quads[:, k], n)
        return unit(self.spread(torch.nn.functional.normalize(out, dim=1)))

    def hairs(self, grey: np.ndarray) -> np.ndarray:
        """How much each vertex is brow in a picture laid out as skin, with a tail that may run on for a centimetre past the end of the head model's."""
        from .expression_library import Places

        p, brows = Places.find(self.skin), folds.Brows(self.skin, self.fine, self.sheet, grey, self.step, lambda *a, **k: None)
        x, near = 1e3 * (self.fine.P[self.sheet.src[self.sheet.face]] @ p.mean[self.skin.index][:, 0]), brows.near
        for k, side in enumerate(("Left", "Right")):
            end, low = 1e3 * p.mean[p.at[f"browOut{side}"]][0], brows.off[:, k]
            past = np.sign(end) * x - abs(end)
            near = np.maximum(near, ease(-2, 0, past) * ease(12, 9, past) * ease(-9, -6, low) * ease(9, 6.5, low))
        return near

    def blur(self, a, mm: float):
        return blur(a, mm / self.step)

    def band(self, a, f):
        """Only what is as wide as folds are; f says where the picture is to be believed."""
        q = [self.blur((a * f)[None], mm)[0] / self.blur(f[None], mm)[0].clamp_min(1e-4) for mm in (FINE, WIDE)]
        return q[0] - q[1]

    def far_in(self, w):
        """Away from the edge of what a camera saw: there half a millimetre beside is all the difference between skin and wall."""
        import torch

        r = round(2.5 / self.step)
        m = -torch.nn.functional.max_pool2d(-(w > 0.15).float()[None, None], 2 * r + 1, 1, r)[0, 0]
        return self.blur(m[None], 1.2)[0] * m


def unit(n):
    import torch

    return torch.nn.functional.normalize(n, dim=0, eps=1e-6)


def blur(a, wide: float):
    """Pictures (count, rows, columns), `wide` in texels."""
    import torch

    r = max(1, int(3 * wide + 0.5))
    k = torch.exp(-(torch.arange(-r, r + 1, device=a.device).float() ** 2) / 2 / wide**2)
    k, conv = k / k.sum(), torch.nn.functional.conv2d
    return conv(conv(a[:, None], k.view(1, 1, 1, -1), padding=(0, r)), k.view(1, 1, -1, 1), padding=(r, 0))[:, 0]


def laid(chart: Chart, book: dict, drawn: dict[str, np.ndarray], colour: bool = False, log=print) -> dict:
    """Every moment on the skin's map: `want`, what the film has of folds beyond its rest that the page has not beyond its own; `lines`, what the film has alone; `sure`, 0 to 1.
    With `colour` also `hue`: `want` for red, green and blue."""
    import torch

    from .face_reader import frames

    t0, f = time.monotonic(), chart.f
    names = [n for n in book if n in drawn]
    raw = [{"raw": book[n]["face"]} for n in names]
    X = dict(zip(names, np.concatenate([folds.poses(chart.name, raw[a : a + 60]) for a in range(0, len(raw), 60)]).astype(np.float32)))
    out, films, some = {k: [] for k in ("names", "want", "lines", "sure", "hue")}, {}, slice(None if colour else 1)
    for n in names:
        films.setdefault(book[n]["film"], []).append(n)

    def view(x, A, p, focal, size):  # where the skin's map lies in a picture (as shares of its width), and how squarely and how far from its edge
        v, (w, h) = (x - p) @ A.T, size
        at = chart.spread(focal * v[:, :2] / v[:, 2:] + f([w / 2, h / 2])) / w
        N, away = chart.normals(x), unit(chart.spread(x) - p[:, None, None])
        edge = torch.minimum(torch.minimum(at[0], 1 - at[0]), torch.minimum(at[1], h / w - at[1])) * w
        return at.permute(1, 2, 0).cpu().numpy(), ease(0.22, 0.55, -(N * away).sum(0)) * chart.rim * ease(3, 14, edge)

    with ThreadPoolExecutor(8) as pool:
        for film, mine in films.items():
            r, z = np.load(dense.FILMS / f"{film}_clean.npz"), np.load(dense.FILMS / f"{film}_dense.npz")
            (H, W), focal, points, move, sure, cam, one = (int(v) for v in r["size"]), float(z["focal"]), z["points"], z["move"], z["sure"], z["camera"].astype(np.float32), float(z["unit"])
            slot = np.full(max(chart.sheet.src.max(), points.max()) + 1, -1)
            slot[points] = np.arange(len(points))
            seat = slot[chart.sheet.src[chart.sheet.face]]
            have, pictures = seat >= 0, frames([ROOT / book[mine[0]]["clip"]])[0]

            def in_film(t, y):  # where the tracks say this skin is; y where they say nothing
                x = chart.rest.astype(np.float32).copy()
                x[have] += move[t][seat[have]] * one
                x[~have] = y[~have]
                at, w = view(f(x), f(cam[t][:9]).reshape(3, 3), f(cam[t][9:]), focal, (W, H))
                seen = chart.spread(f(np.where(have, sure[t][np.maximum(seat, 0)] / 255.0, 0))[:, None])[0]
                return pool.submit(light, pictures[t], at, 0.5), w * (2 * seen).clamp(0, 1)

            def seen_by(n):  # how the page's camera stands: its axes, its place, its focal length
                c, h = book[n]["camera"], drawn[n].shape[0]
                return np.array([c["right"], -np.array(c["up"]), -np.array(c["back"])]), np.array(c["position"]), h / 2 / np.tan(np.radians(c["fov_y_deg"] / 2))

            def on_page(n):
                (A, p, long), (h, w) = seen_by(n), drawn[n].shape[:2]
                at, s = view(f(X[n]), f(A), f(p), long, (w, h))
                return pool.submit(light, drawn[n], at, 0.5), s

            first = next(n for n in mine if book[n]["frame"] == dense.REST)
            calm = [in_film(t, X[first]) for t in range(filmed.REST.start, filmed.REST.stop)]
            film0, sure0 = torch.stack([f(c[0].result()[some]) for c in calm]).median(0).values, calm[2][1]
            page0, w0 = on_page(first)
            page0, sure0 = f(page0.result()[some]), torch.minimum(sure0, w0)
            if chart.brows is None:  # hairs are no folds, neither those of the film nor those of the page
                near = 0
                for im, (A, p, long) in ((pictures[dense.REST], (cam[dense.REST][:9].reshape(3, 3), cam[dense.REST][9:], focal)), (drawn[first], seen_by(first))):
                    v, (h, w) = (chart.rest - p) @ A.T, im.shape[:2]
                    grey = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 0.8)
                    near = np.maximum(near, chart.hairs(folds.unwrap(grey, (long * v[:, :2] / v[:, 2:] + [w / 2, h / 2]) / w, chart.sheet)))
                chart.brows = f(1 - chart.sheet.spread(near)[..., 0])
            rest_of = [(n, in_film(book[n]["frame"], X[n]), on_page(n)) for n in mine if n != first]
            for n, (a, wa), (b, wb) in rest_of:
                a, b, w = f(a.result()[some]) - film0, f(b.result()[some]) - page0, torch.minimum(torch.minimum(wa, wb), sure0) * chart.brows
                believed = (3 * w).clamp(0, 1) + 1e-4
                w = w * chart.far_in(w)
                out["names"].append(n)
                more = [chart.band(v, believed).half() for v in (a - b).clamp(-1.2, 1.2)]
                out["want"].append(more[0])
                out["lines"].append(chart.band(a[0].clamp(-1.2, 1.2), believed).half())
                if colour:
                    out["hue"].append(torch.stack(more[1:]))
                out["sure"].append(((2 * believed).clamp(0, 1) ** 2 * (w > 0)).half())
    for k in ("want", "lines", "sure", "hue")[: 4 if colour else 3]:
        out[k] = torch.stack(out[k])
    out["film"] = [book[n]["film"] for n in out["names"]]
    out["amounts"] = grown(amounts(chart.name, np.array([book[n]["face"] for n in out["names"]])))
    log(f"[furrows] {len(out['names'])} moments on the skin's map in {time.monotonic() - t0:.0f}s", flush=True)
    return out


# ---- what they have in common


def told(maps, amounts_, parts):
    """What the maps say about one moment: (expressions, rows, columns), (3, expressions), (3, rows, columns)."""
    import torch

    return torch.einsum("im,ihw,mhw->hw", amounts_, parts, maps)


def moved(a, u):
    """Pictures with their lines pushed by u (count, 2, rows, columns; texels)."""
    import torch

    size = a.shape[-1]
    g = torch.arange(size, device=a.device).float()
    y, x = torch.meshgrid(g, g, indexing="ij")
    at = torch.stack([(x - u[:, 0]) / (size - 1) * 2 - 1, (y - u[:, 1]) / (size - 1) * 2 - 1], -1)
    return torch.nn.functional.grid_sample(a[:, None], at, mode="bilinear", align_corners=True)[:, 0]


def solve(want, sure, amounts_, parts, film, keep):
    """One texel at a time: how much each expression does to it, and how far the films contradict each other about that (the square of it)."""
    import torch

    count, size, M = len(want), want.shape[-1], amounts_.shape[2]
    maps, doubt = torch.zeros(M, size**2, device=want.device), torch.zeros(M, size**2, device=want.device)
    films = int(film.max()) + 1
    for k in keep.split(8000):
        w, y = sure.reshape(count, -1)[:, k].float(), want.reshape(count, -1)[:, k].float()
        g, u = torch.einsum("tim,ip->tpm", amounts_, parts.reshape(3, -1)[:, k]), w
        for _ in range(3):
            A = torch.einsum("tp,tpm,tpn->pmn", u, g, g) + FEW * torch.eye(M, device=want.device)
            x = torch.linalg.solve(A, torch.einsum("tp,tpm,tp->pm", u, g, y)[..., None])[..., 0]
            e = y - torch.einsum("tpm,pm->tp", g, x)
            u = w / (1 + (e / ROUGH) ** 2)
        pulls = torch.zeros(films, len(k), M, device=want.device).index_add_(0, film, (u * e)[..., None] * g)
        pulls = torch.einsum("fpm,pmn->fpn", pulls, torch.linalg.inv(A))
        maps[:, k], doubt[:, k] = x.T, (pulls**2).sum(0).T
    return maps.reshape(M, size, size), doubt.reshape(M, size, size)


def stray(want, sure, says, step: float):
    """How far the lines of one picture lie beside those that the maps have there: smooth over the skin, and never far."""
    import torch

    pad = torch.nn.functional.pad
    dx, dy = lambda h: pad((h[..., :, 2:] - h[..., :, :-2]) / 2, (1, 1)), lambda h: pad((h[..., 2:, :] - h[..., :-2, :]) / 2, (0, 0, 1, 1))
    p, both, u = blur(says[None], 0.4 / step)[0], torch.stack([want, sure]).float(), torch.zeros(1, 2, *want.shape, device=want.device)
    gx, gy = dx(p), dy(p)
    for _ in range(3):
        y, w = moved(both, u.expand(2, -1, -1, -1))
        a, b, c, r, s = blur(torch.stack([w * gx * gx, w * gx * gy, w * gy * gy, w * gx * (y - p), w * gy * (y - p)]), 5.0 / step)
        few = 2.5e-5 + 0.02 * (a + c)
        a, c = a + few, c + few
        u = u + 0.8 * torch.stack([c * r - b * s, a * s - b * r])[None] / (a * c - b * b)
        u = u * (STRAY / (u.norm(dim=1, keepdim=True) * step).clamp_min(STRAY))
    return moved(both, u.expand(2, -1, -1, -1))


def long_ones(maps, step: float):
    """1 where something is long, 0 where it is a spot: what is left of it when it is averaged along its best direction."""
    import torch

    r = int(6.0 / step)
    g = torch.arange(-r, r + 1, device=maps.device).float() * step
    y, x = torch.meshgrid(g, g, indexing="ij")
    along = [np.pi * k / 12 for k in range(12)]
    rows = torch.stack([torch.exp(-((x * np.cos(a) + y * np.sin(a)) ** 2) / 2 / 2.2**2 - (y * np.cos(a) - x * np.sin(a)) ** 2 / 2 / 0.3**2) for a in along])
    rows = (rows / rows.sum((1, 2), keepdim=True))[:, None]
    q = round(0.7 / step)
    out = []
    for m in maps:
        best = torch.nn.functional.conv2d(m[None, None], rows, padding=r)[0].abs().amax(0)
        most = torch.nn.functional.max_pool2d(blur(m[None], 0.3 / step).abs()[None], 2 * q + 1, 1, q)[0, 0]
        out.append(ease(0.3, 0.55, best / most.clamp_min(1e-4)))
    return blur(torch.stack(out), 0.5 / step)


def fit(rows: dict, parts, step: float, without: list[str] = (), laps: int = 2, mirror: bool = True, log=print) -> np.ndarray:
    """One map for each expression (above zero darker), from all moments of all films but those left out."""
    import torch

    t0, dev = time.monotonic(), rows["want"].device
    use = torch.tensor([f not in without for f in rows["film"]], device=dev)
    names = sorted({f for f in rows["film"] if f not in without})
    want, sure, S = rows["want"][use], rows["sure"][use], torch.as_tensor(rows["amounts"], device=dev, dtype=torch.float32)[use]
    film = torch.tensor([names.index(f) for f in rows["film"] if f not in without], device=dev)
    if mirror:  # every picture once more, the other way round, where it shows nothing itself
        hidden = torch.stack([(1 - 1.5 * blur((w[None] > 0.1).float(), 2.0 / step)[0]).clamp(0, 1) for w in sure])
        want, sure = torch.cat([want, want.flip(2)]), torch.cat([sure, (sure.flip(2).float() * OTHER_SIDE * hidden).half()])
        S, film = torch.cat([S, S[:, [1, 0, 2]]]), torch.cat([film, film])
    keep = torch.nonzero((sum(w.float() for w in sure) > 2).reshape(-1))[:, 0]
    maps, doubt = solve(want, sure, S, parts, film, keep)
    y, w = torch.empty_like(want), torch.empty_like(sure)
    for _ in range(laps):
        for t in range(len(want)):
            y[t], w[t] = stray(want[t], sure[t], told(maps, S[t], parts), step).half()
        maps, doubt = solve(y, w, S, parts, film, keep)
    # Laid on each other the lines of different films still lie a little apart, so that their mean is flatter than any one of them. As strong as the films is too strong, because that counts
    # their noise as folds; closest to the films is too weak. In between (as ratios) lies what a line has to be.
    q = np.zeros(3)
    for t in range(int(use.sum())):
        p, a, b = told(maps, S[t], parts), y[t].float(), w[t].float()
        q += [float((b * v).sum()) for v in (a * a, p * p, a * p)]
    gain = min(max(float(np.sqrt(q[2] / q[1] * np.sqrt(q[0] / q[1]))), 1.0), 1.5)
    agreed = (1 - AGREE * blur(doubt, 0.7 / step) / blur(maps**2, 0.7 / step).clamp_min(1e-9)).clamp(0, 1)
    maps = maps * ease(0, 0.5, agreed)
    maps = maps * long_ones(maps, step)
    maps = gain * maps * ease(*FAINT, blur(maps**2, 1.2 / step).clamp_min(0).sqrt())
    log(f"[furrows] learned from {len(names)} films in {time.monotonic() - t0:.0f}s; their mean made {gain:.2f} times as strong, as single films show it", flush=True)
    return -maps.cpu().numpy()


def missed(rows: dict, maps: np.ndarray, parts, films: list[str]) -> dict[str, float]:
    """How far page and film differ in their folds at the moments of these films, as a share of the film's own, before and after; how many times stronger the maps would come closest; and
    how many times stronger they would be as strong as what is missing, wherever it lies."""
    import torch

    dev, q = rows["want"].device, np.zeros(5)
    m, S = -torch.as_tensor(np.array(maps), device=dev, dtype=torch.float32), torch.as_tensor(rows["amounts"], device=dev, dtype=torch.float32)
    for t, f in enumerate(rows["film"]):
        if f in films:
            y, l, w, p = rows["want"][t].float(), rows["lines"][t].float(), rows["sure"][t].float(), told(m, S[t], parts)
            q += [*(float((w * v**2).sum()) for v in (y, y - p, l, p)), float((w * y * p).sum())]
    return {"before": q[0] / q[2], "after": q[1] / q[2], "closest": q[4] / max(q[3], 1e-9), "as strong": (q[0] / max(q[3], 1e-9)) ** 0.5}


def tints(plain: dict, folded: dict, maps: np.ndarray, parts) -> tuple[np.ndarray, np.ndarray]:
    """How much of what the maps say comes to be seen, and by how much the page has to dim red, green and blue for a fold to look as it does in the films: for dark and for light, in the
    upper and in the lower face. `plain` was drawn without the maps, `folded` with them and no tint; both with colour."""
    import torch

    dev = plain["want"].device
    came, should, whole = np.zeros((2, 2, 4)), np.zeros((2, 2, 4)), np.zeros((2, 2, 1))
    m, S = torch.as_tensor(np.array(maps), device=dev, dtype=torch.float32), torch.as_tensor(folded["amounts"], device=dev, dtype=torch.float32)
    at = {n: t for t, n in enumerate(plain["names"])}
    for t, n in enumerate(folded["names"]):
        k, say = at[n], told(m, S[t], parts)
        lacks, still = (torch.cat([q["want"][i][None], q["hue"][i]]).float() for q, i in ((plain, k), (folded, t)))  # what the film has more of light than the page, before and after
        w = torch.minimum(folded["sure"][t], plain["sure"][k]).float()
        for i, face in enumerate((parts[2] < 0.5, parts[2] >= 0.5)):
            for j, way in enumerate((say > 0.02, say < -0.02)):
                q = w * face * way * say
                came[i, j] += (q * (still - lacks)).sum((1, 2)).cpu().numpy()
                should[i, j] += (q * -lacks).sum((1, 2)).cpu().numpy()
                whole[i, j] += float((q * say).sum())
    seen = whole[..., 0] > 0
    came, should = np.where(whole > 0, came / np.maximum(whole, 1e-9), 1), np.where(whole > 0, should / np.maximum(whole, 1e-9), 1)
    colour = np.clip(should[..., 1:] / np.maximum(should[..., :1], 0.1), 0.3, 1.7)
    return np.where(seen, came[..., 0], 1), np.where(seen[..., None], colour / np.maximum(came[..., 1:], 0.3), 1)


# ---- the page's file


def pictured(maps: dict) -> tuple[bytes, dict]:
    """The maps as the page reads them: the picture, and the lines about it."""
    big = np.stack([cv2.resize(np.clip(d.astype(np.float32), -0.6, 0.9), (PLAYED, PLAYED), interpolation=cv2.INTER_CUBIC) for d in maps["dark"]])
    span = max(0.05, float(np.quantile(np.abs(big), 0.99995)))
    code = np.rint(np.clip(128 + 127 * big / span, 1, 255)).astype(np.uint8)
    code = np.concatenate([code, np.full((-len(code) % 4, PLAYED, PLAYED), 128, np.uint8)])
    out = io.BytesIO()
    Image.fromarray(np.concatenate([np.moveaxis(code[k : k + 4], 0, -1) for k in range(0, len(code), 4)]), "RGBA").save(out, "WEBP", lossless=True, exact=True)
    return out.getvalue(), {"names": [str(n) for n in maps["own"]], "file": "films.webp", "span": round(span, 4), "low": float(maps["begins"]), "power": float(maps["power"]),
                             **({"most": np.round(maps["most"], 3).tolist()} if "most" in maps else {}), "tint": np.round(np.reshape(maps["tint"], (4, 3)), 3).tolist()}


def page(name: str, strength: float = 1.0, log=print) -> bool:
    """Put what was learned on the page."""
    f, home = dense.FILMS / f"{name}_furrows.npz", LIVING / name
    if not f.is_file():
        log(f"[furrows] {name}: nothing learned from films", flush=True)
        return False
    picture, lines = pictured(dict(np.load(f)))
    about = json.loads((home / "own.json").read_text())
    for path, data in ((home / lines["file"], picture), (home / "own.json", json.dumps({**about, "films": {**lines, "strength": strength}}).encode())):
        fresh = path.with_suffix(".part")
        fresh.write_bytes(data)
        fresh.replace(path)
    log(f"[furrows] {name}: {len(lines['names'])} maps on the page, {len(picture) // 1024} KB, strength {strength:g}", flush=True)
    return True


def leave_out(name: str, log=print) -> None:
    """The page without them, as for somebody of whom there are no films, until they are learned again. `page` brings them back."""
    f = LIVING / name / "own.json"
    about = json.loads(f.read_text())
    if about.pop("films", None):
        fresh = f.with_suffix(".part")
        fresh.write_text(json.dumps(about))
        fresh.replace(f)
    log(f"[furrows] {name}: no folds of films on the page", flush=True)


def learn(ws: Path, tag: str, name: str, films: list[str] | None = None, without: list[str] = (), many: int = 400, log=print) -> Path | None:
    import torch

    from .expressions import HOME

    names = dense.ready(re.sub(r"-v\d+$", "", name), films)
    names += [f for f in without if f not in names and (dense.FILMS / f"{f}_dense.npz").is_file()]
    if not [f for f in names if f not in without]:
        return log(f"[furrows] {name}: no film of this person has been followed, so there is nothing to learn from", flush=True)
    book, files = lay(ws, tag, name, names, many, log)
    plain = draw(name, book, files, log=log)
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 7.5e9 else "cpu"  # the card may be full of other people's pages
    chart = Chart(ws, tag, name, device=dev)
    rows = laid(chart, book, plain, log=log)
    # Folds deepen faster than the face moves, but how deep they get past what any film has shown, nobody knows: there they stay as deep as they were.
    most = rows["amounts"][[f not in without for f in rows["film"]]].max((0, 1))
    rows["amounts"] = np.minimum(rows["amounts"], most)
    dark = fit(rows, chart.parts, chart.step, without, log=log) * chart.may
    dark = np.where(dark < 0, dark * chart.lighter, dark)
    maps = {"dark": dark, "most": most, "own": np.array(json.loads((HOME / name / "face.json").read_text())["own"]), "power": POWER, "tint": np.ones((2, 2, 3)), "step": chart.step,
            "begins": json.loads((LIVING / name / "own.json").read_text())["moods"]["low"], "films": np.array([f for f in names if f not in without])}
    # colour, and how much of them arrives: at the moments in which the maps say most
    m, S = torch.as_tensor(np.array(dark), device=dev, dtype=torch.float32), torch.as_tensor(rows["amounts"], device=dev, dtype=torch.float32)
    say = {n: float((told(m, S[t], chart.parts) ** 2 * rows["sure"][t]).sum()) for t, n in enumerate(rows["names"])}
    some = set(sorted(say, key=say.get, reverse=True)[:60])

    def on_map(drawn, colour=False):
        r = laid(chart, few, drawn, colour, log)
        return {**r, "amounts": np.minimum(r["amounts"], most)}

    def with_rest(some):
        return {n: v for n, v in book.items() if n in some or (v["frame"] == dense.REST and any(book[k]["film"] == v["film"] for k in some))}

    few = with_rest(some)
    del rows["lines"]
    came, maps["tint"] = tints(on_map(plain, True), on_map(draw(name, few, files, maps, log), True), dark, chart.parts)
    (a, b), (c, d) = came
    if min(a, c) < 0.25:
        return log(f"[furrows] {name}: hardly anything of the maps came to be seen ({a:.2f} and {c:.2f}): this page does not play them (living.js), or something stands before them", flush=True)
    log(f"[furrows] of what the maps say arrives: {a:.2f} of dark and {b:.2f} of light in the upper face, {c:.2f} and {d:.2f} in the lower one. Dimmed for it, and for the colour that folds have in the "
        f"films, by (red, green, blue): {', '.join('/'.join(f'{v:.2f}' for v in q) for q in np.reshape(maps['tint'], (4, 3)))}", flush=True)
    if without:
        few = with_rest({n for n in rows["names"] if book[n]["film"] in without})
        rows, after = on_map(plain), on_map(draw(name, few, files, maps, log))
        for f in [*without, None]:
            who = [f] if f else list(without)
            told_, seen = missed(rows, dark, chart.parts, who), missed(after, 0 * dark, chart.parts, who)
            log(f"[furrows] {f or 'all left out'}: page and film differed in their folds by {told_['before']:.2f} of the film's own, with the maps by {seen['before']:.2f} as drawn "
                f"({told_['after']:.2f} foretold); closest at strength {told_['closest']:.2f}, as strong as the film at {told_['as strong']:.2f}", flush=True)
        return None
    out = dense.FILMS / f"{name}_furrows.npz"
    np.savez_compressed(out, **{**maps, "dark": dark.astype(np.float16)})
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = a.add_subparsers(dest="what", required=True)
    p = what.add_parser("learn")
    p.add_argument("ws", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--films", nargs="*", help="only these; without it all that dense.py has followed")
    p.add_argument("--test", nargs="*", default=[], help="leave these out, say how well they are foretold, and write nothing")
    p.add_argument("--moments", type=int, default=400)
    p.add_argument("--strength", type=float, default=1.0)
    p = what.add_parser("page")
    p.add_argument("--id", required=True)
    p.add_argument("--strength", type=float, default=1.0, help="to try others: 1 is what was measured")
    p.add_argument("--none", action="store_true", help="take them off the page, for instance until they are learned again")
    o = a.parse_args()
    if o.what == "learn":
        import torch

        torch.set_grad_enabled(False)
        torch.set_num_threads(8)
        if not learn(o.ws, o.tag, o.id, o.films, o.test, o.moments):
            return
    if o.what == "page" and o.none:
        return leave_out(o.id)
    page(o.id, o.strength)


if __name__ == "__main__":
    main()

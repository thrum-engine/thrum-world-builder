"""The face from the sides: where such a picture lies (`frame`, `part_of`; second.py draws it), and the OLD way to give it freckles.

    sides <person> freckles front_west=<draft> front_east=<draft> west=<draft> east=<draft> --ws <workspace> --tag <tag>
                                                             one set of freckles for all views: maps in <person>/head/<view>_pigment.png, side faces in <person>/master/second/face_<view>.png
    sides <person> tint                                      the side faces in the skin tone of the front
    sides <person> again --ws <workspace> --tag <tag>        both once more, from the same drafts, on a new body: a freckle has to lie where that body has it. Free; 1 minute, 4.5 GB, so through turn.py.
                                                             Does nothing when the fitted surface is the same as last time (finer detail alone changes nothing here)

In the old way the marks of the front were painted into the sides, because each picture had its own. Now a side is drawn over the sharp picture of that side, keeps its marks, and is checked
against it (agrees.py): nothing is painted any more, and `again` only serves people whose sides still come from the old way.
A side face covers as many millimetres as <person>/master/second/face.png.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator

from . import JOINT, PICTURES, crops, graft, people, pigment, second
from . import queue_ as q
from .ways import TALL

VIEWS = ("front_west", "front_east", "west", "east")
ALL = ("front", "front_west", "front_east", "west", "east", "back_west", "back_east", "back", "above", "below")
SOURCES = ("front", "west", "east")
WITH_POINTS = ("front", "front_west", "front_east", "above", "below")  # where the 478 face points can be found


def covers(person: str) -> tuple[float, float]:
    """Width and height of a face picture in millimetres, from the front and from the sides."""
    p = second.part_of(person, "face")
    high = p["at"][2] / p["px"]
    return round(high * TALL[0] / TALL[1], 2), round(high, 2)


def head(person: str) -> dict:
    return json.loads((PICTURES / person / "head/index.json").read_text())


def parts(person: str) -> dict:
    return json.loads((PICTURES / person / "parts/parts.json").read_text())["parts"]


def points(person: str, kind: str, view: str) -> np.ndarray | None:
    """The 478 face points of a head picture, in pixels of the turnaround photograph."""
    e = head(person)[kind][view]
    im = np.asarray(Image.open(PICTURES / e["file"].replace(".png", "_half.png")).convert("RGB").resize((1536, 1536), Image.LANCZOS))
    p = crops.face(im)
    return None if p is None else p[:, :2] * e["box"][2] / 1536 + e["box"][:2]


def frame(person: str, view: str) -> list[float]:
    """The square of the turnaround photograph (left, top, right, bottom) that belongs to a face picture of this view."""
    WIDE_MM, HIGH_MM = covers(person)
    k = parts(person)[f"head_{view}"]["px_per_mm"]
    if "at" in people.own(person, "second").get("face", {}):  # a frame that was laid by hand
        face = np.asarray(Image.open(PICTURES / person / "master/second/face_half.png").convert("RGB").resize((1433, 1792), Image.LANCZOS))
        m = crops.face(face)[[10, 152], 1] / 1792 * HIGH_MM  # brow and chin in millimetres from the top of the master
    else:  # known from the way second.framed lays it, so the side faces need not wait for the finished front
        m = np.array([.32, 1.32]) * HIGH_MM / 1.6
    f = points(person, "bald", "front")[[10, 152], 1]
    top = float(f.mean() - m.mean() * k)
    seen = [parts(person)[f"{s}_ear_{view}"] for s in ("left", "right")]
    ear = max(seen, key=lambda t: t["seen"])["box"]
    west = view.endswith("west")
    b = head(person)["bald"][view]
    im = np.asarray(Image.open(PICTURES / b["file"].replace(".png", "_half.png")).convert("L").resize((1024, 1024)))
    rows = slice(int((f[0] - b["box"][1]) / b["box"][2] * 1024), int((f[1] - b["box"][1]) / b["box"][2] * 1024))
    cols = np.flatnonzero((im[rows] < 236).mean(0) > .02)
    tip = (cols.min() if west else cols.max()) / 1024 * b["box"][2] + b["box"][0]  # the point of the nose, or the far cheek
    back = ear[0] + ear[2] * (.5 + (.32 if west else -.32))  # the box of a part is about half as large again as the part
    mid = (tip + back) / 2
    return [mid - WIDE_MM * k / 2, top, mid + WIDE_MM * k / 2, top + HIGH_MM * k]


def part_of(person: str, view: str, kind: str = "hair") -> dict:
    """The same square as a share of the hair picture."""
    e = head(person)[kind][view]
    x0, y0, x1, y1 = frame(person, view)
    bx, by, bs = e["box"]
    return {"file": e["file"], "part": [(x0 - bx) / bs, (y0 - by) / bs, (x1 - bx) / bs, (y1 - by) / bs], "as_it_is": True}


def fitted(ws: str, tag: str) -> str:
    """A fingerprint of a body's fitted surface. The name is not enough: a body can be fitted anew under the same one."""
    d, h = np.load(JOINT / ws / tag / "surface.npz"), hashlib.sha1()
    for k in sorted(d.files):
        h.update(k.encode() + d[k].tobytes())
    return h.hexdigest()[:12]


def surface(person: str, ws: str, tag: str) -> Path:
    """For every pixel of every head photograph: where the same place of the skin lies in the front, west and east photographs, how squarely that camera saw it, and whether it saw it at all."""
    out = PICTURES / person / "master/second/drafts/start" / f"_same_place_{tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    body = fitted(ws, tag)
    if out.exists():
        d = np.load(out)
        if "body" in d.files and str(d["body"]) == body:
            return out
    import torch
    from ..fit import State, _freeze, camera, seen
    from ..model import VIEW_ORDER, Skin, barycentric, raster, vertex_normals
    torch.set_num_threads(2)
    root = JOINT / ws
    skin, st = Skin(), State.load(root / tag / "surface.npz")
    # only the cameras are needed, not the photographs, masks and normals that `load_views` brings along
    cams, views = json.loads((root / "cameras.json").read_text()), []
    for n in VIEW_ORDER:
        w_, h_ = Image.open(root / "views" / f"{n}.png").size  # reads the size only
        c = cams[n]["camera"]
        views.append(SimpleNamespace(width=w_, height=h_, full=None, middle=(w_ / 2, h_ / 2), az0=float(c["azimuth_deg"]), el0=float(c["elevation_deg"]), scale0=float(c["ortho_scale_m"])))
    rest, joints = skin.rest(st.beta)
    tris = skin.tris
    tri_t = torch.as_tensor(np.asarray(tris)[:, :3].astype(np.int64))

    def stand(view: str):
        k = VIEW_ORDER.index(view)
        v = seen(skin, st, views[k], k, rest + st.offset, joints)[0]
        n = vertex_normals(v, tri_t).numpy()
        v = v.detach().numpy().astype(np.float64)
        r, u, t_, ppm, cx, cy = _freeze(camera(st, views[k], k))
        cam, (tid, z) = raster(v, tris, r, u, t_, ppm, cx, cy, views[k].width, views[k].height)
        uv, zc = cam.project(v)
        return SimpleNamespace(v=v, cam=cam, tid=tid, z=z, uv=uv, zc=zc, facing=n @ t_)

    source = {s: stand(s) for s in SOURCES}
    rec = {}
    for view in ALL:
        g = source.get(view) or stand(view)
        x, y, s = (round(c) for c in head(person)["bald"][view]["box"])
        ys, xs = np.nonzero(g.tid[y: y + s, x: x + s] >= 0)
        tri = g.tid[ys + y, xs + x]
        w = barycentric(g.cam, g.v, tris, tri, np.c_[xs + x, ys + y].astype(np.float64))
        T = np.asarray(tris)[tri][:, :3]
        mix = lambda a_: np.einsum("nk,nk...->n...", w, a_[T])
        rec[view + "_at"] = np.array([x, y, s])
        for name, f in source.items():
            spot, deep, face = mix(f.uv), mix(f.zc), mix(f.facing)
            zb = f.z[np.clip(np.rint(spot[:, 1]).astype(int), 0, f.z.shape[0] - 1), np.clip(np.rint(spot[:, 0]).astype(int), 0, f.z.shape[1] - 1)]
            m = np.full((s, s, 4), np.nan, np.float32)
            m[ys, xs] = np.c_[spot, face, deep < zb + .004]  # last: nothing stands in front of it there
            rec[f"{view}<{name}"] = m
    np.savez_compressed(out, body=body, **rec)
    return out


def smooth(m: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Even out a map that has holes."""
    on = np.isfinite(m[..., 0]).astype(np.float32)
    k = lambda a_: cv2.GaussianBlur(a_, (0, 0), sigma)
    return np.dstack([k(np.where(on > 0, m[..., i], 0)) / np.maximum(k(on), 1e-3) for i in range(m.shape[2])]), on


class Way:
    """From any picture (its square of the photograph `b`, its size w x h) to the same place of the skin in one of the source photographs."""

    def __init__(self, person: str, ws: str, tag: str, view: str, source: str, b: list[float], w: int, h: int) -> None:
        d = np.load(surface(person, ws, tag))
        m, on = smooth(d[f"{view}<{source}"], 1.2)
        x0, y0, s = d[view + "_at"]
        self.seen: dict = {}
        ps, pv = (points(person, "bald", v) if v in WITH_POINTS else None for v in (source, view))
        if view != source and ps is not None and pv is not None:  # the fitted surface is a few millimetres off here and there: let the face points pull the map straight
            q_ = (pv - [x0, y0]).astype(np.float32)
            in_ = (q_ >= 0).all(1) & (q_ < s - 1).all(1)
            at = lambda c: cv2.remap(m[..., c], q_[:, 0:1], q_[:, 1:2], cv2.INTER_LINEAR)[:, 0]
            good = in_ & (at(2) > .45) & (cv2.remap(on, q_[:, 0:1], q_[:, 1:2], cv2.INTER_LINEAR)[:, 0] > .99)
            off, k = ps - np.c_[at(0), at(1)], parts(person)[f"head_{source}"]["px_per_mm"]
            far = np.hypot(*(off - np.median(off[good], 0)).T) / k  # a point at the rim of the chin or the cheek may fall on what lies behind it: such points say nothing
            good &= far < max(6.0, 3 * float(np.median(far[good])))
            mid = np.median(off[good], 0)
            pct = lambda e: [round(float(np.percentile(np.hypot(*e.T) / k, p)), 2) for p in (50, 95)]
            self.seen = {"points": int(good.sum()), "off_mm_before": pct(off[good])}
            pull = RBFInterpolator(q_[good] / s, off[good] - mid, smoothing=3e-2, kernel="thin_plate_spline")
            gx, gy = np.meshgrid(*[np.linspace(0, s - 1, 41)] * 2)
            r = np.clip(pull(np.c_[gx.ravel(), gy.ravel()] / s).reshape(41, 41, 2), -6 * k, 6 * k).astype(np.float32)
            for c in (0, 1):
                m[..., c] += cv2.resize(r[..., c], (s, s), interpolation=cv2.INTER_CUBIC) + mid[c]
            self.seen["off_mm_after"] = pct((ps - np.c_[at(0), at(1)])[good])
        X = np.tile(((np.arange(w) + .5) / w * (b[2] - b[0]) + b[0] - x0 - .5).astype(np.float32), (h, 1))
        Y = np.tile((((np.arange(h) + .5) / h * (b[3] - b[1]) + b[1] - y0 - .5).astype(np.float32))[:, None], (1, w))
        up = lambda a_, how, v: cv2.remap(a_.astype(np.float32), X, Y, how, borderValue=v)
        self.x, self.y = up(m[..., 0], cv2.INTER_CUBIC, -1e4), up(m[..., 1], cv2.INTER_CUBIC, -1e4)  # pixels of the source photograph
        self.square = np.clip((up(m[..., 2], cv2.INTER_LINEAR, 0) - .40) / .16, 0, 1) * np.clip(up(np.where(on > 0, m[..., 3], 0), cv2.INTER_LINEAR, 0) * 2 - 1, 0, 1)

    def take(self, field: np.ndarray, box: list[float]) -> np.ndarray:
        """A map that covers the square `box` of the source photograph, fetched to here."""
        n = field.shape[1]
        k = n / (box[2] - box[0])
        at = lambda v, o: ((v + .5 - float(o)) * float(k) - .5).astype(np.float32)
        return cv2.remap(field, at(self.x, box[0]), at(self.y, box[1]), cv2.INTER_LINEAR, borderValue=0)


def master_in_front(person: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The master's freckles, and where its skin could be read, in the frame of the bald front head. The two are the same face from the same side, so 478 points are enough."""
    x, y, s = head(person)["bald"]["front"]["box"]
    pf = (points(person, "bald", "front") - [x, y]) / s * n
    fw = np.asarray(Image.open(PICTURES / person / "master/second/face_half.png").convert("RGB").resize((1433, 1792), Image.LANCZOS))
    pm = crops.face(fw)[:, :2] / 1433
    mx, my = graft.flow(pf[graft.STEADY], pm[graft.STEADY] * 1000, n, n)
    pig = cv2.imread(str(PICTURES / person / "master/second/face_pigment.png"), -1).astype(np.float32) / 65535 * 1.2
    clean = np.asarray(Image.open(PICTURES / person / "master/second/face_skin.png").convert("L")).astype(np.float32) / 255
    get = lambda f: cv2.remap(f, mx / 1000 * f.shape[1] - .5, my / 1000 * f.shape[1] - .5, cv2.INTER_LINEAR, borderValue=0)
    return get(pig), np.clip(get(clean) * 1.5 - .25, 0, 1)


def own_marks(im: np.ndarray, px: float) -> tuple[np.ndarray, ...]:
    """Freckles of a finished picture: log light, density, skin mask, what one unit takes from red, green and blue, and what has to be added to make them vanish."""
    h, w = im.shape[:2]
    d = graft.light(im)
    on = pigment.skin(cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA), px / 4)
    k, r = 8, 2.4 * px
    sd, so = cv2.resize(d, (w // k, h // k), interpolation=cv2.INTER_AREA), (cv2.resize(on, (w // k, h // k), interpolation=cv2.INTER_AREA) > .5).astype(np.float32)
    G = lambda a_: cv2.GaussianBlur(a_, (0, 0), r / k)
    fine = d - cv2.resize(G(sd * so[..., None]) / np.maximum(G(so)[..., None], .05), (w, h), interpolation=cv2.INTER_CUBIC)
    skin = cv2.resize(on, (w, h), interpolation=cv2.INTER_LINEAR)
    own = graft.marks(fine, px)
    strong = (own > .12) & (skin > .5)
    way = np.array([float(np.median(-fine[..., i][strong] / own[strong])) for i in range(3)], np.float32) if strong.sum() > 500 else graft.PIGMENT
    own = pigment.on_open_skin(pigment.spots(own * skin, px), d, skin, px)
    # never brighter than the skin around it: golden marks take less from red and green than the brown ones the measure `way` comes from
    return d, own, skin, way, np.minimum(own[..., None] * way, np.maximum(.03 - fine, 0))


def inside(im: np.ndarray, px: float) -> np.ndarray:
    """1 on the person, 0 on the white behind and within a millimetre of the outline. The fitted surface is a millimetre or two off here and there, and a mark must not land beside the nose."""
    k = 4
    s = cv2.resize(im, (im.shape[1] // k, im.shape[0] // k), interpolation=cv2.INTER_AREA)
    white = ((s.min(2) > 226) & (s.max(2).astype(int) - s.min(2) < 14)).astype(np.uint8)
    white[0], white[:, 0], white[:, -1] = np.maximum(white[0], s[0].min(1) > 215), np.maximum(white[:, 0], s[:, 0].min(1) > 215), np.maximum(white[:, -1], s[:, -1].min(1) > 215)
    n, lab = cv2.connectedComponents(white)
    rim = np.unique(np.concatenate([lab[0], lab[:, 0], lab[:, -1]]))
    out = np.isin(lab, rim[rim > 0]).astype(np.uint8)
    r = max(1, round(1.0 * px / k))
    on = 1 - cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    return np.clip(cv2.resize(cv2.GaussianBlur(on.astype(np.float32), (0, 0), .25 * px / k + .5), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR) * 2 - 1, 0, 1)


def tint(person: str) -> None:
    """The turned views come out a little pinker or yellower than the front, each its own way. One factor per colour, the same all over the person, gives them the skin tone of the front; how light they are stays. Kept in index.json as `tint`."""
    WIDE_MM, _ = covers(person)
    out = PICTURES / person / "master/second"
    f = out / "index.json"

    def tone(im: np.ndarray) -> np.ndarray:
        s = cv2.resize(im, (im.shape[1] // 8, im.shape[0] // 8), interpolation=cv2.INTER_AREA)
        return np.median(graft.light(s)[pigment.skin(s, im.shape[1] / WIDE_MM / 8) > .6], 0)

    want = tone(np.asarray(Image.open(out / "face.png").convert("RGB")))
    for view in VIEWS:
        e = json.loads(f.read_text())["parts"].get(f"face_{view}")
        if not e or "tint" in e:
            continue
        im = np.asarray(Image.open(PICTURES / e["file"]).convert("RGB"))
        off = want - tone(im)
        off -= off @ np.array([.2126, .7152, .0722])
        z = inside(im, im.shape[1] / WIDE_MM)[..., None]
        new = np.empty_like(im)
        for y in range(0, im.shape[0], 512):
            c = slice(y, y + 512)
            new[c] = graft.picture(graft.light(im[c]) + off.astype(np.float32) * z[c])
        Image.fromarray(new).save(PICTURES / e["file"], compress_level=4)
        Image.fromarray(new).resize((new.shape[1] // 2, new.shape[0] // 2), Image.LANCZOS).save((PICTURES / e["file"]).with_name(f"face_{view}_half.png"))
        ix = json.loads(f.read_text())
        ix["parts"][f"face_{view}"]["tint"] = {"factor_on_linear_light_rgb": [round(float(v), 4) for v in np.exp(off)]}
        f.write_text(json.dumps(ix, indent=1))
        print(view, "red, green, blue times", np.exp(off).round(3), flush=True)


def clear(person: str) -> str | None:
    """Why the spots that are found in the bald heads are no marks: those were drawn from words that name none. Only somebody with hundreds of freckles is drawn with them."""
    return people.own(person, "sides").get("clear") or (None if people.freckled(person) else "the words for the bald heads name no mark")


def least(person: str) -> float:
    """Millimetres. Pores and cut hairs look like small brown dots; they belong to the skin of each picture and do not travel. Moles do. Among hundreds of freckles everything counts."""
    return 0 if people.freckled(person) else .45


def large(own: np.ndarray, px: float, least: float) -> np.ndarray:
    n, lab, _, _ = cv2.connectedComponentsWithStats((own > .03).astype(np.uint8))
    keep = 2 * np.sqrt(np.bincount(lab[own > .06], minlength=n) / np.pi) / px >= least
    keep[0] = False
    return np.where(keep[lab], own, 0).astype(np.float32)


def sides(person: str, ws: str, tag: str, picks: dict[str, str], maps: bool = True) -> None:
    """One consistent set of freckles for the whole face. Where the front camera saw the skin squarely: the master's. Beyond: those of the two profile pictures. Every view gets the same marks,
    each where it lies on the body: as maps in the frame of the bald heads, and swapped into the side pictures `picks` (view: draft)."""
    WIDE_MM, _ = covers(person)
    out, least_mm, no_marks = PICTURES / person / "master/second", least(person), clear(person)
    J, n = q.read(q.JOBS, {}), Image.open(PICTURES / person / "head/bald_front.png").width
    x, y, s = head(person)["bald"]["front"]["box"]
    fbox = [x, y, x + s, y + s]
    field, marks_of = {}, {}

    def bald_marks(view: str) -> tuple:
        x_, y_, s_ = head(person)["bald"][view]["box"]
        im = np.asarray(Image.open(PICTURES / person / "head" / f"bald_{view}.png").convert("RGB"))
        _, own, skin, way, _ = own_marks(im, 1 / head(person)["bald"][view]["mm_per_px"])
        if no_marks:
            own, way = own * 0, graft.PIGMENT
        if view == "front":  # eyes, brows and lips are not skin to be judged
            pt = (points(person, "bald", view) - [x_, y_]) / s_ * im.shape[0]
            no = np.zeros(im.shape[:2], np.uint8)
            for ring in ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382], [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
                         [336, 296, 334, 293, 300, 276, 283, 282, 295, 285], [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]):
                cv2.fillPoly(no, [pt[ring].round().astype(np.int32)], 1)
            r_ = round(2.5 / head(person)["bald"][view]["mm_per_px"])
            skin = skin * (1 - cv2.dilate(no, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2)))
        return own, skin, [x_, y_, x_ + s_, y_ + s_], way

    if (out / "face_pigment.png").exists():
        mast, ok = master_in_front(person, n)
        if least_mm:
            mast = large(mast, 1 / head(person)["bald"]["front"]["mm_per_px"], least_mm)
        take0 = np.array(json.loads((out / "index.json").read_text())["parts"]["face"]["freckles"]["takes_from_rgb"], np.float32)
        marks_of["front"] = f"{person}/master/second/face.png"
    else:  # no second pass yet: the bald head's own marks
        mast, ok, _, take0 = bald_marks("front")
        marks_of["front"] = f"{person}/head/bald_front.png"
    for view in ("west", "east"):  # the profiles' own marks, without what the front sees better
        if view in picks:
            im = np.asarray(Image.open(PICTURES / J[picks[view]]["folder"] / f"{picks[view]}.png").convert("RGB"))
            _, own, skin, way, _ = own_marks(im, im.shape[1] / WIDE_MM)
            field[view], marks_of[view] = (own, skin, frame(person, view), way), f"{person}/master/second/face_{view}.png"
            px_ = im.shape[1] / WIDE_MM
        else:
            field[view], marks_of[view] = bald_marks(view), f"{person}/head/bald_{view}.png"
            px_ = 1 / head(person)["bald"][view]["mm_per_px"]
        own = np.minimum(cv2.GaussianBlur(field[view][0], (0, 0), .06 * px_), .7)  # the model draws some of them with hard edges
        if least_mm:
            own = large(own, px_, least_mm)
        field[view] = (own, *field[view][1:])
        print(view, "own marks take", field[view][3].round(2).tolist(), flush=True)

    def together(view: str, b: list[float], w: int, h: int):
        f = Way(person, ws, tag, view, "front", b, w, h)
        a_, sees = f.take(mast, fbox), f.square
        good = f.take(ok, fbox)
        first = a_ * sees * good
        rest, known, way = np.zeros_like(first), np.zeros_like(first), take0
        for name, (own, skin, box, way_) in field.items():
            if view.endswith("west" if name == "west" else "east") or view in ("above", "below", "back"):
                p = Way(person, ws, tag, view, name, b, w, h)
                share = p.square * p.take(skin, box) * (1 - sees)
                rest, known = rest + p.take(own, box) * share, known + share
                way = way_
        return first, rest, sees * good, known, way, f.seen

    f = PICTURES / person / "head/index.json"
    for view in ALL if maps else ():
        x, y, s = head(person)["bald"][view]["box"]
        first, rest, true, known, _, seen = together(view, [x, y, x + s, y + s], n, n)
        on = inside(np.asarray(Image.open(PICTURES / person / "head" / f"bald_{view}.png").convert("RGB").resize((n, n))), 1 / head(person)["bald"][view]["mm_per_px"])
        first, rest = first * on, rest * on
        at = PICTURES / person / "head"
        cv2.imwrite(str(at / f"{view}_pigment.png"), ((first + rest) / 1.2 * 65535).clip(0, 65535).astype(np.uint16))
        Image.fromarray((true * 255 + known * 128).clip(0, 255).astype(np.uint8)).resize((n // 4, n // 4), Image.BILINEAR).save(at / f"{view}_pigment_trust.png")
        ix = json.loads(f.read_text())
        ix["about_pigment"] = ("<view>_pigment.png: freckles and moles in the frame of bald_<view>.png, carried over the fitted surface to where each lies in this view. One set for all views: where the front camera saw the skin squarely (closer than about "
                               "60 degrees) they are those of the front picture, beyond that those of the two profiles (which pictures: `marks_from`). 16 bit, 65535 is a density of 1.2, light lost per unit in log of linear light: "
                               "1.0 red, 1.455 green, 2.56 blue (the same as face_pigment.png). <view>_pigment_trust.png, a quarter of the size: 255 the master's own, 128 from a profile, 0 nothing known (hair, eyes, brows, lips, the bald scalp), which does not mean skin without freckles.")
        ix["marks_from"] = marks_of
        if no_marks and not (out / "face_pigment.png").exists():
            ix["marks_note"] = "All maps are empty, and that is right: " + no_marks + ". The real marks come with the finished face, neck and arms; run this again then."
        ix.setdefault("pigment", {})[view] = {"file": f"{person}/head/{view}_pigment.png", "frame": f"{person}/head/bald_{view}.png", "surface": f"workspace/joint/{ws}/{tag}/surface.npz", "share_from_master": round(float((true > .5).mean()), 4),
                                               "share_from_profile": round(float((known > .5).mean()), 4), "freckles_cover": round(float((first + rest > .05).sum() / max(((true + known) > .5).sum(), 1)), 4), **seen}
        f.write_text(json.dumps(ix, indent=1))
        print(view, {k: v for k, v in ix["pigment"][view].items() if k not in ("file", "frame", "surface")}, flush=True)

    for view, draft in picks.items():
        im = np.asarray(Image.open(PICTURES / J[draft]["folder"] / f"{draft}.png").convert("RGB"))
        h, w = im.shape[:2]
        b = frame(person, view)
        d, own, skin, way, fill = own_marks(im, w / WIDE_MM)
        if least_mm:  # only what travels is taken out of the picture
            fill = fill * (large(own, w / WIDE_MM, least_mm) > 0)[..., None]
        first, rest, true, known, way2, seen = together(view, b, w, h)
        on = inside(im, w / WIDE_MM)
        first, rest = first * on, rest * on
        gone = np.clip(true + (known if view not in field else 0), 0, 1)
        new = first[..., None] * take0 + (rest[..., None] * way2 if view not in field else 0)
        pic = graft.picture(d + fill * gone[..., None] - new)
        name = f"face_{view}"
        Image.fromarray(pic).save(out / f"{name}.png", compress_level=4)
        Image.fromarray(pic).resize((w // 2, h // 2), Image.LANCZOS).save(out / f"{name}_half.png")
        cv2.imwrite(str(out / f"{name}_pigment.png"), ((first + rest) / 1.2 * 65535).clip(0, 65535).astype(np.uint16))
        ix = json.loads((out / "index.json").read_text())
        ix.setdefault("parts", {})[name] = {"file": f"{person}/master/second/{name}.png", "from": f"workspace/joint/{ws}/views/{view}.png", "laid_on": f"{ws}/{tag}", "laid_on_body": fitted(ws, tag), "box": [round(float(v), 1) for v in b], "px_per_mm": round(w / WIDE_MM, 2), "made_as": draft, "seed": J[draft]["seed"], "drawn_over": J[draft]["sources"][0]["file"],
                                            "freckles": "the same set as in every other view: the master's where the front sees the skin, beyond that the profile's own", "map": f"{person}/master/second/{name}_pigment.png", **seen}
        (out / "index.json").write_text(json.dumps(ix, indent=1))
        print("picture", view, seen, flush=True)


def main() -> None:
    a = sys.argv[1:]
    opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    person, what = a[:2]
    if what == "tint":
        tint(person)
    if what == "again":
        parts_ = json.loads((PICTURES / person / "master/second/index.json").read_text())["parts"]
        old = {v: parts_[f"face_{v}"] for v in VIEWS if f"face_{v}" in parts_}
        ws = opt.get("--ws", people.workspace(person))
        if not any("laid_on_body" in e for e in old.values()):
            print("nothing to do: every side face keeps the marks it was drawn with (agrees.py)")
            return
        if {e.get("laid_on_body") for e in old.values()} == {fitted(ws, opt["--tag"])}:
            print(f"nothing to do: {ws}/{opt['--tag']} has the same fitted surface as {old['west']['laid_on']}, on which the freckles were laid")
            return
        sides(person, ws, opt["--tag"], {v: e["made_as"] for v, e in old.items()})
        if any("tint" in e for e in old.values()):
            tint(person)
    if what == "freckles":
        sides(person, opt.get("--ws", people.workspace(person)), opt["--tag"], dict(p.split("=") for p in a[2:] if "=" in p), "--pictures-only" not in a)


if __name__ == "__main__":
    main()

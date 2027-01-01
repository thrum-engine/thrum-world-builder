"""Film in, clean face numbers out: what a filmed face does, picture by picture, in Google's 383 numbers, for anybody.

    python -m thrum_pipeline.sculpt.joint.film_reader see clip.mp4 [...]       needs a graphics card, see workspace/studies/tools/away.py; 1 min for 7 seconds of film
    python -m thrum_pipeline.sculpt.joint.film_reader read clip.mp4 [...]      on this Mac

face_reader.py explains the 729 points that Google's finder sees in a window of 448 pixels. Points say well where lips and jaw are, but nothing about skin between
them: a chin that bunches up, a corner pressed into the cheek, a cheek that fills. And the finder shrinks what brows and lower lids do. So every picture is looked at
a second time, by Sapiens2: which way the skin faces at each spot (normals), and which spot is lip, tooth or tongue. The numbers are then fitted again so that the
head model's own skin turns the way the filmed skin does, compared with the same skin at the start of the film, and its lips end where the filmed lips end.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_fill_holes, map_coordinates
from scipy.spatial.transform import Rotation

from ...contract import ROOT
from . import face_reader

FILMS = ROOT / "workspace" / "filmed"  # what was read from each film: <clip>.npz (points and numbers), <clip>_seen.npz (normals and parts)
SIDE = 448  # normals are kept at this size, over the square round the face
GROW = 1.12  # that square, against the height of the found face


def squares(r: dict) -> np.ndarray:
    """For every picture a square round the face, brow ridge to under the chin, steady from picture to picture: left, top, side, in the film's pixels."""
    head = face_reader.Head(r["index"])
    p = r["points"][:, head.rigid & (head.eye < 0)]
    lo, hi = p.min(1), p.max(1)
    side = GROW * float(np.median(hi[:, 1] - lo[:, 1]))
    mid = (lo + hi) / 2
    k = np.array([1, 2, 3, 2, 1]) / 9
    pad = np.pad(mid, ((2, 2), (0, 0)), "edge")
    mid = np.stack([np.convolve(pad[:, a], k, "valid") for a in (0, 1)], 1)
    return np.column_stack([mid - side / 2, np.full(len(mid), side)])


class Parts:
    """Resume the normal pass after a pre-emption on a shared workstation.

    A prefix is usable only with the same film bytes, crops, network,
    precision, fitting code and rendering backend. A separate final write
    lets earlier recordings remain available until segmentation succeeds.
    """

    def __init__(self, path: Path, clip: Path, box: np.ndarray, backend: str):
        from hashlib import sha256
        from .mocap.recording import digest
        from . import estimate

        stamp = sha256(box.tobytes())
        for s in (digest(clip), digest(Path(__file__)), digest(Path(estimate.__file__)), backend):
            stamp.update(s.encode())
        self.folder = path / ".normals" / stamp.hexdigest()
        self.block = 24
        self.length = len(box)
        self.files = []

    def next(self, start: int):
        return min(self.length, start + self.block)

    def file(self, start: int) -> Path:
        return self.folder / f"{start:06}.npy"

    def read(self, buf: np.ndarray) -> int:
        for i in range(0, self.length, self.block):
            path = self.file(i)
            dest = buf[i:self.next(i)]
            try:
                arr = np.load(path, allow_pickle=False)
            except (OSError, EOFError, ValueError):
                return i
            if arr.shape != dest.shape or arr.dtype != dest.dtype:
                return i
            dest[:] = arr
            self.files.append(path)
        return self.length

    def save(self, buf: np.ndarray, start: int) -> None:
        from .mocap.recording import writing

        with writing(self.file(start)) as f:
            np.save(f, buf[start:self.next(start)], allow_pickle=False)
        self.files.append(self.file(start))

    def done(self):
        for path in self.files:
            path.unlink(missing_ok=True)
        try:
            self.folder.rmdir()
        except OSError:
            pass  # another reader may still be saving


def see(clip: Path, batch: int = 6, log=print) -> Path:
    """Normals and parts of every picture of a film that was read with face_reader before."""
    import torch

    from .estimate import FLIP, MEAN, NET_H, NET_W, STD, Sapiens

    r = dict(np.load(FILMS / f"{clip.stem}.npz"))
    pictures, _ = face_reader.frames([clip])
    box, t0 = squares(r), time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    if device.type == "mps":
        # The Mac shares this memory with the browser and the rest of the studio.
        batch = 1
    mean, std = (torch.tensor(v, device=device)[None, :, None, None] for v in (MEAN, STD))

    def crops(i: int) -> tuple[np.ndarray, np.ndarray]:
        """The square as the middle of a picture three wide and four high, as the network wants it, and the way back."""
        x, y, side = box[i]
        s = side / 0.75 / NET_H
        M = np.array([[s, 0, x + 0.5 * s - 0.5], [0, s, y - side / 6 + 0.5 * s - 0.5]], np.float32)
        edge = tuple(float(v) for v in np.median(np.concatenate([pictures[i][0], pictures[i][:, 0], pictures[i][:, -1]]), 0))
        a = pictures[i] if s < 1.2 else cv2.GaussianBlur(pictures[i], (0, 0), 0.45 * s)
        return cv2.warpAffine(a, M, (NET_W, NET_H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=edge), M

    net = Sapiens("normal", "1b")
    flat = np.zeros((len(pictures), SIDE, SIDE, 2), np.int16)
    y0 = NET_H // 8  # the square inside the network's picture
    parts = Parts(FILMS, clip, box, f'normal/1b/{device}/{net.dtype}')
    start = a = parts.read(flat)
    waited = 0
    with torch.inference_mode():
        while a < len(pictures):
            x = torch.from_numpy(np.stack([crops(i)[0] for i in range(a, min(a + batch, parts.next(start)))])).to(device).permute(0, 3, 1, 2).float() / 255
            x = ((x - mean) / std).to(net.dtype)
            try:
                n = net.net(pixel_values=x).normals.float()
                m = net.net(pixel_values=x.flip(3)).normals.float().flip(3) * torch.tensor([-1, 1, 1], device=device)[None, :, None, None]
            except torch.OutOfMemoryError:  # somebody else is on the card as well: fewer at a time, and then wait for them
                (torch.mps if device.type == "mps" else torch.cuda).empty_cache()
                if batch > 1:
                    batch = batch // 2
                elif waited < 40:
                    waited += 1
                    time.sleep(15)
                else:
                    raise
                continue
            n = torch.nn.functional.interpolate(n + m, size=(NET_H, NET_W), mode="bilinear", align_corners=False) * torch.tensor(FLIP["normal"], device=device)[None, :, None, None]
            n = torch.nn.functional.interpolate(n[:, :, y0 : y0 + NET_W], size=(SIDE, SIDE), mode="area")
            n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-6)
            flat[a : a + len(n)] = (32767 * n[:, :2]).round().short().permute(0, 2, 3, 1).cpu().numpy()
            a += len(n)
            if a == parts.next(start):
                parts.save(flat, start)
                log(f"[film] {clip.stem}: normals {a} of {len(pictures)}", flush=True)
                start = a
            del n, m, x
    net.close()
    del net
    if device.type == "mps":
        torch.mps.empty_cache()
    log(f"[film] {clip.stem}: normals of {len(pictures)} pictures in {time.monotonic() - t0:.0f}s", flush=True)
    t0 = time.monotonic()
    out = FILMS / f"{clip.stem}_seen.npz"
    from .mocap.recording import writing
    with writing(out) as f:
        np.savez_compressed(f, normals=flat, box=box, **mouth_parts(pictures, box, local=device.type != "cuda"))
    parts.done()
    log(f"[film] {clip.stem}: parts in {time.monotonic() - t0:.0f}s, {out.stat().st_size / 1e6:.0f} MB", flush=True)
    return out


def mouth_parts(pictures: list[np.ndarray], box: np.ndarray, *, local: bool = False) -> dict:
    """The lip, tooth and tongue labels in one calibrated crop per frame.

    An older fitted performance may have lost the large normals archive.
    Recover these labels on their own with the local, cached model.
    """
    if not len(pictures) or box.shape != (len(pictures), 3) or not np.isfinite(box).all() or np.any(box[:, 2] <= 0):
        raise ValueError("Expected one finite, positive face crop per frame")
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    from .estimate import MEAN, STD
    from .filmed import SEG, SEG_HERE

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    mean, std = (torch.tensor(v, device=device)[None, :, None, None] for v in (MEAN, STD))
    model, revision = SEG_HERE if local else SEG
    path = snapshot_download(model, revision=revision, local_files_only=local or device.type != "cuda", allow_patterns=["*.json", "model*.safetensors*"])
    seg = transformers.Sapiens2ForSemanticSegmentation.from_pretrained(path, dtype=dtype, local_files_only=True).to(device).eval()
    kinds, where = [], np.zeros((len(pictures), 3))
    with torch.inference_mode():
        for i, picture in enumerate(pictures):
            x, y, side = box[i]
            h = 1.25 * side  # face and neck: the model learned from people, not from mouths
            w = 0.75 * h
            left, top = x + side / 2 - w / 2, y + side / 2 - h / 2 + 0.12 * side
            M = np.array([[h / 1024, 0, left + h / 2048 - 0.5], [0, h / 1024, top + h / 2048 - 0.5]], np.float32)
            edge = tuple(float(v) for v in np.median(np.concatenate([picture[0], picture[:, 0], picture[:, -1]]), 0))
            q = cv2.warpAffine(picture, M, (768, 1024), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=edge)
            v = (torch.from_numpy(q).to(device).permute(2, 0, 1)[None].float() / 255 - mean) / std
            y_ = seg(pixel_values=v.to(dtype)).logits.float()
            y_ = torch.nn.functional.interpolate(y_, size=(1024, 768), mode="bilinear", align_corners=False)[0, :, 460:972, 128:640]  # half of it, round the mouth
            kinds.append(y_.argmax(0).byte().cpu().numpy())
            where[i] = left + 128 * h / 1024, top + 460 * h / 1024, 512 * h / 1024
    return {"parts": np.stack(kinds), "parts_box": where, "size": np.array(pictures[0].shape[:2])}


# ---- the lids, by their colour. Both finders guess lids from the whole face: of a smile they expect narrow eyes, and say so when the eyes stay open.

FINE = 0.15  # mm a pixel in the close-ups of the eyes
PLACES = np.arange(-7.5, 7.6, 2.5)  # mm sideways from the middle of the eyeball, where the edges of the lids are looked for


def level(rgb: np.ndarray, middle: np.ndarray, way: np.ndarray, px: float, wide: int = 240, high: int = 160) -> np.ndarray:
    """A close-up of `rgb` round `middle`, turned so that `way` runs to the right. px: pixels a millimetre."""
    way = np.asarray(way) / np.linalg.norm(way)
    M = np.array([[way[0], -way[1]], [way[1], way[0]]]) * FINE * px
    return cv2.warpAffine(rgb, np.c_[M, np.asarray(middle) - M @ [(wide - 1) / 2, (high - 1) / 2]], (wide, high), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def lid_edges(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pupil (sideways, up) and at each of PLACES the upper and the lower edge of the eye, in mm from the middle of a close-up; nan where no eye is seen.
    Lids are red and eyes are not, between lashes as well."""
    q = cv2.cvtColor(cv2.GaussianBlur(close, (0, 0), 0.1 / FINE).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L, a = q[..., 0], q[..., 1]
    H, W = L.shape
    x, y = (np.arange(W) - (W - 1) / 2) * FINE, ((H - 1) / 2 - np.arange(H)) * FINE
    pupil, out = np.full(2, np.nan), np.full((len(PLACES), 2), np.nan)
    near = (np.abs(x)[None] < 6) & (np.abs(y)[:, None] < 5)
    dark = cv2.morphologyEx(((L < np.percentile(L[near], 2) + 9) & near & (a < 9)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, of, stat, mid = cv2.connectedComponentsWithStats(dark, connectivity=4)
    if n < 2:
        return pupil, out
    size = np.pi * (1.6 / FINE) ** 2
    k = 1 + int(np.argmax([min(stat[k, 4], size) / size - 0.12 * np.hypot((mid[k][0] - W / 2) * FINE, (mid[k][1] - H / 2) * FINE) for k in range(1, n)]))
    ys, xs = np.nonzero(of == k)
    rows = np.convolve(np.bincount(ys, minlength=H), np.ones(3) / 3, "same")
    half = np.percentile(rows[rows > 0], 90) / 2  # its widest row, because the upper lid may cover its top
    pupil = np.array([x[0] + FINE * np.median(xs), y[0] - FINE * (ys.max() - half + 0.5)])
    run = round(1.0 / FINE)
    for j, place in enumerate(PLACES):
        at = int(round((place - x[0]) / FINE))
        c = np.convolve(np.median(a[:, max(at - 3, 0) : at + 4], 1), [0.25, 0.5, 0.25], "same")
        start = int(np.argmin(np.abs(y - (pupil[1] - 0.6))))  # a little under the middle of the pupil an eye is open wherever it is open at all
        if c[start] > 9.5:
            start = max(start - 8, 0) + int(np.argmin(c[max(start - 8, 0) : start + 14]))
        # Twice: how red a lid is here is read far from the eye first, and then right beside the edge that this gives.
        # Upwards: the first place from which on it stays as red as a lid. What is only a warm ring round the pupil ends again.
        low, high = y[start] + 5, y[start] + 9
        for _ in range(2):
            skin = c[(y > low) & (y < high)]
            i = None
            if len(skin) > 5 and c[start] < (red := np.percentile(skin, 60) - 6) - 1:
                i = next((i for i in range(start, run, -1) if c[i] > red and (c[i - run + 1 : i + 1] > red).mean() > 0.85), None)
            if i is None or i >= start:
                break
            out[j, 0] = y[i + 1] + FINE * np.clip((red - c[i + 1]) / max(c[i] - c[i + 1], 1e-3), 0, 1)
            low, high = y[i] + 0.4, y[i] + 3.4
        # Downwards the edge is wet and pale, so a little more than half of the way to the red of the skin has to do.
        deep = start + int(np.argmin(c[start : start + 14]))
        low, high = y[start] - 9, y[start] - 5
        for _ in range(2):
            skin = c[(y > low) & (y < high)]
            i = None
            if len(skin) > 5 and np.percentile(skin, 60) - c[deep] > 4:
                red = c[deep] + 0.6 * (np.percentile(skin, 60) - c[deep])
                i = next((i for i in range(deep, H - 3) if c[i] > red and c[i + 1] > red), None)
            if i is None or i <= deep:
                break
            out[j, 1] = y[i - 1] - FINE * np.clip((red - c[i - 1]) / max(c[i] - c[i - 1], 1e-3), 0, 1)
            low, high = y[i] - 3.4, y[i] - 0.4
    # An edge is one smooth line. Where the light on the eye or a thick lash broke it, it says nothing.
    for side in (0, 1):
        v = out[:, side]
        ok = np.isfinite(v)
        for _ in range(3):
            if ok.sum() < 5:
                break
            off = v - np.polyval(np.polyfit(PLACES[ok], v[ok], 2), PLACES)
            worst = np.where(ok, np.abs(off), 0).argmax()
            if abs(off[worst]) < 0.35:
                break
            ok[worst] = False
        out[~ok, side] = np.nan
    return pupil, out


# ---- the numbers, fitted to what was seen

FACES = face_reader.FACES
TURNS = 0.10  # how far (as a length of the unit normal) the seen skin may turn otherwise before it counts as one unit off
SKIN = 900.0  # what all of the skin together may say, in such units; the 729 points have about as much
EDGE = 0.45  # mm that count as one for the outline of the lips
SECOND = 0.45  # mm that count as one for the second finder's brows and lids
LID = 0.2  # mm that count as one for the edges of the lids, where their colour shows them
# MediaPipe's points that say something Google's finder makes too small: brows, and the edges of the lids.
BROWS = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
LIDS = [33, 246, 161, 160, 159, 158, 157, 173, 133, 7, 163, 144, 145, 153, 154, 155, 263, 466, 388, 387, 386, 385, 384, 398, 362, 249, 390, 373, 374, 380, 381, 382]


def rims() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The edges of the head model's lids: for each eye the upper and the lower one, its points in order from the inner corner to the outer."""
    from . import eyes
    from .model import Skin

    skin = Skin()
    x, groups = skin.adapter.template_vertices, skin.adapter.vertex_groups
    of = dict(zip(*(v.tolist() for v in skin.adapter.compute_head_correspondence()[::-1])))
    return {s: tuple(np.array([of[int(v)] for v in skin.index[k]]) for k in eyes.lid_edges(skin, x[skin.index], eyes.sphere(x[groups[f"{s}_eye"] > 0.5])[0], s)) for s in ("left", "right")}


class Mask:
    """The skin of Google's head model: where it is, which way it faces, and how both follow the numbers."""

    def __init__(self, index: np.ndarray, beta: np.ndarray, lids: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        d = np.load(face_reader.HEAD, allow_pickle=True)
        group = dict(zip((str(n) for n in d["vertex_group_names"]), d["vertex_groups"] > 0.5))
        mean = d["template_vertex_positions"].astype(np.float64)
        self.x0 = mean + np.tensordot(beta, d["vertex_identity_basis"].astype(np.float64), 1)
        tri = d["triangles"].astype(np.int64)
        lips = group["upper_lip"] | group["lower_lip"]
        around = group["left_orbital_region"] | group["right_orbital_region"]
        skin = group["skin_exterior"] & ~group["ears"] & ~group["eye_sockets"] & ~lips & (mean[:, 1] > 0.178) & (mean[:, 2] > 0.045)
        at = tri[skin[tri].any(1)]
        self.seen = np.flatnonzero(skin & np.isin(np.arange(len(mean)), at))
        self.upper, self.lower = np.flatnonzero(group["upper_lip"]), np.flatnonzero(group["lower_lip"])
        # The rim of the red: lip vertices with skin of the outside next to them.
        rim = np.zeros(len(mean), bool)
        q = tri[lips[tri].any(1) & (group["skin_exterior"] & ~lips)[tri].any(1)]
        rim[np.unique(q)] = True
        self.rim = np.flatnonzero(rim & lips)
        self.above = group["upper_lip"][self.rim]
        used = np.unique(np.concatenate([at.ravel(), index, self.upper, self.lower, *lids["left"], *lids["right"], np.flatnonzero(group["skin_exterior"] & (mean[:, 1] > 0.178) & (mean[:, 2] > 0.045))]))
        to = np.full(len(mean), -1)
        to[used] = np.arange(len(used))
        self.used, self.tri = used, to[at]
        self.seen, self.upper, self.lower, self.rim, self.index = (to[v] for v in (self.seen, self.upper, self.lower, self.rim, index))
        self.x0, self.B = self.x0[used], d["expression_basis"][:, used].astype(np.float64)
        self.lids = {s: tuple(to[k] for k in two) for s, two in lids.items()}
        self.outside = np.flatnonzero(group["skin_exterior"][used])
        self.near_eye = around[used][self.seen]
        n = len(self.seen)
        row = np.full(len(used), -1)
        row[self.seen] = np.arange(n)
        t, k = np.nonzero(row[self.tri] >= 0)
        self.of, self.t = row[self.tri[t, k]], t  # every skin vertex with every triangle it belongs to
        area = np.zeros(n)
        np.add.at(area, self.of, np.linalg.norm(np.cross(*(self.x0[self.tri[t, a]] - self.x0[self.tri[t, 0]] for a in (1, 2))), axis=1))
        self.area = area / area.sum()
        self.pull = self.B.reshape(FACES, -1).T  # (3 used, numbers)

    def place(self, psi: np.ndarray) -> np.ndarray:
        return self.x0 + np.tensordot(psi, self.B, 1)

    def faces(self, x: np.ndarray, slopes: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """Unit normals at the skin vertices, and how they follow the numbers."""
        a, b, c = (x[self.tri[:, k]] for k in range(3))
        e, f = b - a, c - a
        cross = np.cross(e, f)
        n = np.zeros((len(self.seen), 3))
        np.add.at(n, self.of, cross[self.t])
        long = np.linalg.norm(n, axis=1, keepdims=True)
        u = n / long
        if not slopes:
            return u, None
        hat = lambda v: np.stack([np.stack([0 * v[:, 0], -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], 0 * v[:, 0], -v[:, 0]], 1), np.stack([-v[:, 1], v[:, 0], 0 * v[:, 0]], 1)], 1)
        E, F = hat(e)[self.t], hat(f)[self.t]
        rows, cols, vals = [], [], []
        for block, corner in ((F - E, 0), (-F, 1), (E, 2)):
            i, j = np.meshgrid(range(3), range(3), indexing="ij")
            rows.append((3 * self.of[:, None, None] + i).ravel())
            cols.append((3 * self.tri[self.t, corner][:, None, None] + j).ravel())
            vals.append(block.ravel())
        C = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * len(u), 3 * len(x)))
        J = (C @ self.pull).reshape(len(u), 3, FACES) / long[..., None]
        return u, J - u[:, :, None] * np.einsum("nk,nkm->nm", u, J)[:, None]


def soften(normals: np.ndarray, skin: np.ndarray, px: float) -> np.ndarray:
    """A picture of normals as coarse as the head model, without mixing in what is no skin (lips, teeth, background)."""
    m = skin.astype(np.float32)
    w = cv2.GaussianBlur(m, (0, 0), px)
    out = cv2.GaussianBlur(normals * m[..., None], (0, 0), px)
    return np.dstack([out / np.maximum(w, 1e-3)[..., None], w])


class Film:
    """What was seen in one film, and where in its pictures."""

    def __init__(self, clip: Path) -> None:
        self.r = dict(np.load(FILMS / f"{clip.stem}.npz"))
        s = np.load(FILMS / f"{clip.stem}_seen.npz")
        self.flat, self.box, self.parts, self.parts_box = s["normals"], s["box"], s["parts"], s["parts_box"]
        self.points = np.load(FILMS / f"{clip.stem}_second.npz")["points"]
        self.pictures = face_reader.frames([clip])[0]

    def lips(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """The whole mouth and the hole in it, as soft pictures in the frame of parts_box."""
        m = self.parts[i]
        red = np.isin(m, (24, 25))
        n, lab, st, _ = cv2.connectedComponentsWithStats(np.isin(m, range(24, 29)).astype(np.uint8))
        whole = binary_fill_holes(lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()) if n > 1 else red
        soft = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.2)
        return soft(whole), soft(whole & ~red)

    def skin(self, i: int, px: float) -> np.ndarray:
        """Softened normals of picture i, head on skin only."""
        x, y, side = self.box[i]
        a, b, big = self.parts_box[i]
        k = SIDE / side
        M = np.array([[big / self.parts.shape[2] * k, 0, (a - x) * k], [0, big / self.parts.shape[1] * k, (b - y) * k]], np.float32)
        lips = cv2.warpAffine(np.isin(self.parts[i], range(23, 29)).astype(np.float32), M, (SIDE, SIDE)) > 0.3
        n = self.flat[i].astype(np.float32) / 32767
        n = np.dstack([n, np.sqrt(np.clip(1 - (n**2).sum(-1), 0, 1))])
        return soften(n, ~cv2.dilate(lips.astype(np.uint8), np.ones((3, 3))).astype(bool), px)


def second(clip: Path, log=print) -> None:
    """The other finder's 478 points in every picture."""
    from .rest_pose import Finder

    out = FILMS / f"{clip.stem}_second.npz"
    if out.is_file() and out.stat().st_mtime > clip.stat().st_mtime:
        return
    t0, find = time.monotonic(), Finder()
    find.few = True
    np.savez_compressed(out, points=np.array([find(p) for p in face_reader.frames([clip])[0]]))
    log(f"[film] {clip.stem}: second finder in {time.monotonic() - t0:.0f}s", flush=True)


def crossing(soft: np.ndarray, u: np.ndarray, way: np.ndarray, reach: float) -> np.ndarray:
    """How far along `way` from the places u the edge of a soft mask lies, in its pixels; nan where there is none."""
    s = np.arange(-reach, reach + 0.01, 0.5)
    p = u[:, None] + s[None, :, None] * way[:, None]
    v = map_coordinates(soft, [p[..., 1], p[..., 0]], order=1, mode="nearest") - 0.5
    hit = (v[:, :-1] > 0) & (v[:, 1:] <= 0)  # from inside to outside
    at = s[:-1] + 0.5 * v[:, :-1] / np.maximum(v[:, :-1] - v[:, 1:], 1e-6)
    far = np.where(hit, np.abs(at), 1e9)
    k = far.argmin(1)
    return np.where(far.min(1) < 1e9, at[np.arange(len(u)), k], np.nan)


class Reader:
    def __init__(self, clip: Path, log=print) -> None:
        self.film, self.log = Film(clip), log
        r = self.film.r
        self.m = Mask(r["index"], r["beta"], rims())
        self.head = face_reader.Head(r["index"])
        self.f, self.c = float(r["focal"]), np.asarray(r["size"], float)[::-1] / 2
        first = r["psi"][1 : max(4, round(0.25 * float(r["fps"])))]
        self.rest, self.calm = np.median(first, 0), 1 + int(np.linalg.norm(first - np.median(first, 0), axis=1).argmin())
        self.brow, *lid = (np.isin(r["index"], self._points_of(*k)) for k in (("left_brow_region", "right_brow_region", "middle_brow_region", "forehead_region"), ("left_orbital_region",), ("right_orbital_region",)))
        self.of_lid = np.where(lid[0], 0, np.where(lid[1], 1, -1))  # which of `sides` a point belongs to the lids of
        self._eyes()
        self._begin()

    @staticmethod
    def _points_of(*names: str) -> np.ndarray:
        d = np.load(face_reader.HEAD, allow_pickle=True)
        g = dict(zip((str(n) for n in d["vertex_group_names"]), d["vertex_groups"] > 0.5))
        return np.flatnonzero(np.any([g[n] for n in names], 0))

    def _eyes(self) -> None:
        """Pupils and lids in every picture, in its pixels: lids (picture, eye, place, upper and lower, 2), pupils (picture, eye, 2), and which way is along
        the eyes and up there. And how far she looks past the lens, in degrees to her left and up, if she looked into it at the beginning."""
        r, h = self.film.r, self.head
        F = len(r["psi"])
        middle = np.stack([h.joint[2 + s] + np.tensordot(r["beta"], h.joint_shape[:, 2 + s], 1) for s in (0, 1)])
        self.sides = ("left", "right") if middle[0, 0] > 0 else ("right", "left")
        if self.sides[0] == "right":
            self.of_lid = np.where(self.of_lid < 0, -1, 1 - self.of_lid)
        self.way = np.zeros((F, 2, 2, 2))
        self.lids, self.pupils, off = np.full((F, 2, len(PLACES), 2, 2), np.nan), np.full((F, 2, 2), np.nan), np.full((F, 2, 2), np.nan)
        for i, rgb in enumerate(self.film.pictures):
            u, y = self.through(np.concatenate([middle, middle + [0.01, 0, 0]]), r["turn"][i], r["place"][i])
            for s in (0, 1):
                px, way = self.f / y[s, 2] / 1e3, (u[2 + s] - u[s]) / np.linalg.norm(u[2 + s] - u[s])
                up = np.array([way[1], -way[0]])
                self.way[i, s] = way, up
                pupil, edge = lid_edges(level(rgb, u[s], way, px))
                off[i, s] = pupil
                self.pupils[i, s] = u[s] + px * (pupil[0] * way + pupil[1] * up)
                self.lids[i, s] = u[s] + px * (PLACES[:, None, None] * way + edge[..., None] * up)
        first = slice(1, max(4, round(0.4 * float(r["fps"]))))
        off -= np.nanmedian(off[first], 0)
        self.aside = np.nan_to_num(np.degrees(np.arcsin(np.clip(np.nanmean(off, 1) / 10.5, -0.6, 0.6))))  # the pupil lies 10.5 mm before the middle of the eye

    def through(self, x: np.ndarray, R: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = x @ R.T + T
        return self.f * y[:, :2] / y[:, 2:] + self.c, y

    def lid_line(self, i: int, s: int, k: int, u: np.ndarray, y: np.ndarray) -> dict:
        """The upper (k 0) or lower edge of eye s in picture i, film against model, sideways of the middle of the eye wherever the film shows it: `miss`, how much higher
        it lies in the film, in pixels; `along`, how far that is from the inner corner of the model's lid to the outer; the points of the model on both sides of the
        place, the share of the second one, and how steep the edge is there."""
        line, saw, (way, up) = self.m.lids[self.sides[s]][k], self.lids[i, s, :, k], self.way[i, s]
        a, b, far = u[line] @ way, u[line] @ up, y[line, 2]
        p, high = saw @ way, saw @ up
        out = {"miss": np.full(len(p), np.nan), "along": np.zeros(len(p)), "pair": np.zeros((len(p), 2), int), "share": np.zeros(len(p)), "steep": np.zeros(len(p))}
        for j in np.flatnonzero(np.isfinite(p)):
            at = np.flatnonzero((a[:-1] <= p[j]) != (a[1:] <= p[j]))
            if len(at):
                q = at[np.argmin(far[at])]  # an edge that turns away behind the eye passes a place twice
                f = (p[j] - a[q]) / (a[q + 1] - a[q])
                out["miss"][j], out["along"][j] = high[j] - (b[q] + f * (b[q + 1] - b[q])), (q + f) / (len(line) - 1)
                out["pair"][j], out["share"][j], out["steep"][j] = (line[q], line[q + 1]), f, (b[q + 1] - b[q]) / (a[q + 1] - a[q])
        return out

    def look(self, i: int, x: np.ndarray, R: np.ndarray, T: np.ndarray) -> dict:
        """What picture i shows at the places where the skin x would be: normals in the head's own frame, how surely, and the edges of the lips."""
        m, film = self.m, self.film
        u, y = self.through(x, R, T)
        px = self.f / y[m.seen, 2].mean() / 1e3  # film pixels a millimetre
        a, b, side = film.box[i]
        k = SIDE / side
        n = film.skin(i, 1.8 * px * k)
        p = (u[m.seen] - [a, b] + 0.5) * k - 0.5
        got = np.stack([map_coordinates(n[..., q], [p[:, 1], p[:, 0]], order=1, mode="nearest") for q in range(4)], 1)
        flat = got[:, :3] / np.maximum(np.linalg.norm(got[:, :3], axis=1, keepdims=True), 1e-6) * [1, -1, -1]  # the camera's frame: x right, y down, z away
        whole, hole = film.lips(i)
        a, b, side = film.parts_box[i]
        k = whole.shape[1] / side
        rim = (u[m.rim] - [a, b] + 0.5) * k - 0.5
        mid = rim.mean(0)
        way = rim - mid
        way = way / np.array([np.ptp(rim[:, 0]), np.ptp(rim[:, 1])]) ** 2  # across an ellipse through the rim
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        off = crossing(whole, rim, way, 7 * px * k)
        return {"normal": flat @ R, "sure": np.clip(got[:, 3] * 1.5 - 0.5, 0, 1), "edge": off / k, "way": way, "px": px, "hole": hole, "k": k, "at": (a, b)}

    def _begin(self) -> None:
        """How the head model differs from this person already at rest, spot by spot: that much it may differ always."""
        r, i, m = self.film.r, self.calm, self.m
        x = m.place(self.rest)
        R, T = r["turn"][i], r["place"][i]
        saw, own = self.look(i, x, R, T), m.faces(x)[0]
        self.lean = saw["normal"] - own
        self.fits = (np.linalg.norm(self.lean, axis=1) < 0.6) & (saw["sure"] > 0.3) & ((own @ R.T)[:, 2] < -0.3)
        self.rim_off = saw["edge"] / saw["px"]  # mm that the painted edge lies outside the model's
        u, y = self.through(x, R, T)
        ahead = (m.faces(x)[0] @ R.T)[:, 2] < -0.15
        front = m.seen[ahead]
        ids = np.array(BROWS + LIDS)
        p = self.film.points[i][ids]
        d = np.linalg.norm(u[front][None] - p[:, None], axis=2)
        self.anchor, self.ids = front[d.argmin(1)], ids
        self.anchor_off = (p - u[self.anchor]) / saw["px"]
        # How much higher the edges of the lids lie at rest than the model's, in mm, from all of the first pictures, by the place along the lid: that holds from
        # wherever a head is seen, while one and the same place in the picture moves along the lid when a head turns. For what a turned head hid at rest the other eye
        # stands in, and what neither eye showed has nothing to be compared with later.
        first, found = np.arange(1, max(4, round(0.4 * float(r["fps"])))), {}
        for s in (0, 1):
            for k in (0, 1):
                got = []
                for j in first:
                    u, y = self.through(x, r["turn"][j], r["place"][j])
                    q = self.lid_line(j, s, k, u, y)
                    got.append((q["miss"] / (self.f / y[m.seen, 2].mean() / 1e3), np.where(np.isfinite(q["miss"]), q["along"], np.nan)))
                miss, along = (np.array(v) for v in zip(*got))
                ok = np.isfinite(miss).mean(0) > 0.6
                found[s, k] = np.stack([np.nanmedian(v[:, ok], 0) for v in (along, miss)], 1) if ok.any() else np.zeros((0, 2))
        self.lid_off = {}
        for (s, k), own in found.items():
            other = found[1 - s, k]
            more = other if not len(own) else other[(other[:, 0] < own[:, 0].min() - 0.05) | (other[:, 0] > own[:, 0].max() + 0.05)]
            both = np.concatenate([own, more])
            if len(both):
                self.lid_off[s, k] = both[np.argsort(both[:, 0])].T
        self.log(f"[film] at rest the skin leans {np.degrees(np.median(np.linalg.norm(self.lean[self.fits], axis=1))):.0f} degrees otherwise than the head model; {self.fits.sum()} of {len(self.fits)} spots count; lips end {np.nanmedian(self.rim_off):+.1f} mm outside", flush=True)

    def fit(self, i: int, start: tuple[np.ndarray, np.ndarray, np.ndarray], rounds: int = 4, parts=("points", "second", "lids", "skin", "lips")) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        r, m = self.film.r, self.m
        psi, R, T = (np.array(v) for v in start)
        gaze = r["gaze"][i]
        h, sure2 = self.head, r["unsure"][i]
        said = {}
        open_ = np.isfinite(self.lids[i]).all(-1).mean((1, 2)) > 0.4 if "lids" in parts else np.zeros(2, bool)
        seen = np.append(open_, False)[self.of_lid]  # points of an eye whose lids are seen by their colour
        spare = np.append(np.ones(len(BROWS), bool), ~open_[[0 if (v >= 249) == (self.sides[0] == "left") else 1 for v in LIDS]])
        for turn in range(rounds):
            x = m.place(psi)
            u, y = self.through(x, R, T)
            px = self.f / y[m.seen, 2].mean() / 1e3
            A, g = np.zeros((FACES + 6, FACES + 6)), np.zeros(FACES + 6)

            def take(name: str, J: np.ndarray, miss: np.ndarray, w: np.ndarray, count: bool = True) -> None:
                """miss: what is seen less what the head shows; w: square root of the weight, for each row."""
                nonlocal A, g
                Jw = J * w[:, None]
                A += Jw.T @ Jw
                g += Jw.T @ (miss * w)
                if count:
                    said[name] = float(np.sqrt(np.mean(miss**2)))

            def moves(v: np.ndarray, points=None, rotation=None) -> np.ndarray:
                """Derivative of a view with respect to the common front-camera pose."""
                points = y[v] if points is None else points
                z = points[:, 2]
                D = np.zeros((len(v), 2, 3))
                D[:, 0, 0] = D[:, 1, 1] = self.f / z
                D[:, :, 2] = -self.f * points[:, :2] / z[:, None] ** 2
                if rotation is not None:
                    D = D @ rotation
                t = y[v] - T
                S = np.zeros((len(v), 3, 3))
                S[:, 0, 1], S[:, 0, 2], S[:, 1, 0], S[:, 1, 2], S[:, 2, 0], S[:, 2, 1] = t[:, 2], -t[:, 1], -t[:, 2], t[:, 0], t[:, 1], -t[:, 0]
                return np.concatenate([np.einsum("nij,jk,mnk->nim", D, R, m.B[:, v]), D @ S, D], 2).reshape(2 * len(v), -1)

            if "points" in parts:
                see = r["points"][i] - u[m.index]
                ok = h.rigid & (h.eye < 0)
                w = 1 / np.maximum(sure2[ok], 0.35 * px * 0.5)  # as sure as the finder says, at best a sixth of a millimetre
                w *= np.where(self.brow[ok] & ("second" in parts), 0.35, 1) * np.where(seen[ok], 0.35, 1)
                e = see[ok]
                w = w / (1 + (e**2).sum(1) * w**2 / 36)
                take("points", moves(m.index[ok]), e.ravel() / 1, np.repeat(w, 2))
                said["points"] = float(np.sqrt((e**2).sum(1).mean()) / px)
                # Extra GLR observations stay in the normal equations during
                # refinement. A front-only second pass would discard the depth
                # the other lenses contributed to the initial expression.
                for k, extra in enumerate(r.get("other_points", ())):
                    v = m.index[ok]
                    Q = r["cameras"][k+1]
                    yz = y[v] @ Q.T + r["offsets"][k+1]
                    if np.any(yz[:, 2] <= 0):
                        raise ValueError("Face behind the calibrated camera")
                    delta = extra[i, ok] - (self.f * yz[:, :2] / yz[:, 2:] + self.c)
                    factor = self.f / yz[:, 2].mean() / 1e3
                    weight = 1 / np.maximum(r["other_sigmas"][k, i, ok], .35 * factor * .5)
                    weight /= 1 + (delta**2).sum(1) * weight**2 / 36
                    take(f"view{k+2}", moves(v, yz, Q), delta.ravel(), np.repeat(weight, 2))
                    said[f"view{k+2}"] = float(np.sqrt((delta**2).sum(1).mean()) / factor)
            if "second" in parts:
                p = self.film.points[i][self.ids] - self.anchor_off * px
                e = p - u[self.anchor]
                w = 1 / (SECOND * px) / (1 + (e**2).sum(1) / (3 * SECOND * px * 3) ** 2) * np.where(spare, 1, 0.1)
                J = moves(self.anchor)
                take("second", J[1::2], e[:, 1], w)  # only up and down: along a brow the finder slides
                said["second"] = float(np.sqrt((e[:, 1] ** 2).mean()) / px)
            if "lids" in parts:
                J, e = [], []
                for (s, k), off in self.lid_off.items():
                    q = self.lid_line(i, s, k, u, y)
                    ok = np.isfinite(q["miss"]) & (q["along"] > off[0][0] - 0.05) & (q["along"] < off[0][-1] + 0.05)
                    if not ok.any():
                        continue
                    one, two = (np.einsum("nim,ai->anm", moves(q["pair"][ok, c]).reshape(ok.sum(), 2, -1), self.way[i, s]) for c in (0, 1))
                    f, steep = q["share"][ok, None], np.clip(q["steep"][ok, None], -2, 2)
                    side, up = (1 - f) * one[0] + f * two[0], (1 - f) * one[1] + f * two[1]
                    J.append((up - steep * side) / np.sqrt(1 + steep**2))
                    e.append((q["miss"][ok] - px * np.interp(q["along"][ok], *off)) / np.sqrt(1 + steep[:, 0] ** 2))
                if e:
                    J, e = np.concatenate(J), np.concatenate(e)
                    take("lids", J, e, 1 / (LID * px) / (1 + e**2 / (6 * LID * px) ** 2))
                    said["lids"] = float(np.sqrt((e**2).mean()) / px)
            if "skin" in parts:
                saw = self.look(i, x, R, T)
                own, Jn = m.faces(x, slopes=True)
                want = saw["normal"] - self.lean
                want /= np.linalg.norm(want, axis=1, keepdims=True)
                e = want - own
                w = np.sqrt(SKIN * m.area) / TURNS * self.fits * saw["sure"] * ((own @ R.T)[:, 2] < -0.2)
                w = w / (1 + (e**2).sum(1) / 0.45**2)
                take("skin", np.concatenate([Jn, np.zeros((len(own), 3, 6))], 2).reshape(3 * len(own), -1), e.ravel(), np.repeat(w, 3))
                said["skin"] = float(np.degrees(np.sqrt((w**2 @ (e**2).sum(1)) / (w**2).sum())))
                if "lips" in parts:
                    e = saw["edge"] - self.rim_off * px
                    ok = np.isfinite(e)
                    if ok.sum() > 8:
                        J = moves(m.rim[ok]).reshape(ok.sum(), 2, -1)
                        w = 1 / (EDGE * px) / (1 + e[ok] ** 2 / (4 * EDGE * px) ** 2) * np.sqrt(24 / ok.sum())
                        take("lips", np.einsum("nij,ni->nj", J, saw["way"][ok]), e[ok], w)
                        said["lips"] = float(np.sqrt((e[ok] ** 2).mean()) / px)
            A[np.arange(FACES), np.arange(FACES)] += 1
            g[:FACES] -= psi
            d = np.linalg.solve(A + 1e-9 * np.eye(len(A)), g)
            psi = psi + d[:FACES]
            R = Rotation.from_rotvec(d[FACES : FACES + 3]).as_matrix() @ R
            T = T + d[FACES + 3 :]
            if np.abs(d[:FACES]).max() < 0.02:
                break
        return psi, R, T, said


def read(clip: Path, only: list[int] | None = None, log=print, to: Path = FILMS, **how) -> dict:
    second(clip, log)
    reader, t0 = Reader(clip, log), time.monotonic()
    r = reader.film.r
    frames = range(len(r["psi"])) if only is None else only
    out = {k: r[k].copy() for k in ("psi", "turn", "place")}
    said = []
    for i in frames:
        out["psi"][i], out["turn"][i], out["place"][i], q = reader.fit(i, (r["psi"][i], r["turn"][i], r["place"][i]), **how)
        said.append(q)
    mean = {k: np.mean([q[k] for q in said if k in q]) for k in dict.fromkeys(k for q in said for k in q)}
    log(f"[film] {clip.stem}: {len(said)} pictures in {time.monotonic() - t0:.0f}s; points {mean.get('points', 0):.2f} mm off, brows and lids {mean.get('second', 0):.2f} mm, edges of the lids {mean.get('lids', 0):.2f} mm, skin {mean.get('skin', 0):.1f} degrees, lips {mean.get('lips', 0):.2f} mm", flush=True)
    got = {**r, **out, "psi_points": r["psi"], "rest": reader.rest, "lids": reader.lids, "pupils": reader.pupils, "aside": reader.aside}
    if only is None:
        to.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(to / f"{clip.stem}_clean.npz", **got)
    return got | {"said": said}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("see", "read"))
    a.add_argument("clips", type=Path, nargs="+")
    a.add_argument("--out", type=Path, default=FILMS, help="read: another folder for the numbers")
    o = a.parse_args()
    for clip in o.clips:
        if o.what == "see":
            see(clip)
        else:
            read(clip, to=o.out)


if __name__ == "__main__":
    main()

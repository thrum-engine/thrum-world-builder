"""Put base underwear on a published sculpt and on the pictures beside it, so that no viewer shows a character bare:

    python -m thrum_pipeline.sculpt.joint.cover web/public/sculpt-inspector/<subject>

Normals, depth and the solver need the bare photographs, and those stay in the workspace. Sculpts get `basewear.dress`. In each
picture the underwear is drawn from the sculpt, standing as that photograph stands, and nothing under it is used or kept.
Works for any sculpt on the shared body model, whoever published it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from scripts.build_mara_gnm_multires_stage0 import export_clay_glb

from ..sparse_multires import CameraModel, compute_vertex_normals, rasterize_triangle_id_and_depth
from .basewear import covers, dress, pattern, style_of, tone
from .motion_check import Glb
from .texture import harmonics, to_linear, to_srgb

LEAST_MM = 12  # places that must never show have to lie this far inside the hems


def body_of(glb: Glb) -> dict:
    return next(m for m in glb.doc["meshes"] if m.get("name") == "Body")["primitives"][0]


def clothe(src: Path, out: Path, style: str) -> tuple[np.ndarray, float]:
    """Writes the sculpt with underwear in place of the skin beneath it. Returns its points, Z up, and how far inside the hems the places lie that must never show."""
    skin, fine, inside = pattern(style)
    glb = Glb(src)
    p = body_of(glb)
    v = glb.read(p["attributes"]["POSITION"]).astype(np.float64)
    x = np.asarray(fine.P @ v) if len(v) == len(skin.index) else v  # the solve starts from a coarser body
    kept = covers(x, style)
    if min(kept.values()) < LEAST_MM:
        raise RuntimeError(f"The underwear does not cover {src.name}: {kept}")
    x = dress(np.column_stack([x[:, 0], -x[:, 2], x[:, 1]]), style)
    if len(v) != len(x):
        export_clay_glb(x, fine.quads, out, adapter=skin.adapter, include_eyes=False)
        glb = Glb(out)
        p = body_of(glb)
    at = glb.doc["accessors"][p["attributes"]["POSITION"]]
    laid = np.column_stack([x[:, 0], x[:, 2], -x[:, 1]]).astype("<f4")
    at["min"], at["max"] = laid.min(0).tolist(), laid.max(0).tolist()
    start = glb.doc["bufferViews"][at["bufferView"]].get("byteOffset", 0) + at.get("byteOffset", 0)
    raw = bytearray(glb.bin[: glb.doc["buffers"][0]["byteLength"]])
    raw[start : start + laid.nbytes] = laid.tobytes()
    raw += b"\0" * (-len(raw) % 4)
    glb.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(raw), "byteLength": 4 * len(inside)})
    glb.doc["accessors"].append({"bufferView": len(glb.doc["bufferViews"]) - 1, "componentType": 5126, "count": len(inside), "type": "SCALAR"})
    p["attributes"]["_BASEWEAR"] = len(glb.doc["accessors"]) - 1
    raw += inside.astype("<f4").tobytes()
    glb.doc["buffers"][0]["byteLength"] = len(raw)
    head = json.dumps(glb.doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(raw)) + struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(raw), b"BIN\0") + raw)
    return x, min(kept.values())


class Drawn:
    """The dressed sculpt as one photograph's camera sees it: metres inside the nearest hem, normals and distance for each pixel."""

    def __init__(self, x: np.ndarray, style: str, camera: dict, mask: np.ndarray) -> None:
        _, fine, inside = pattern(style)
        h, w = mask.shape
        cam = CameraModel.from_orbit_dict(camera, width=w, height=h)
        tris = np.vstack([fine.quads[:, [0, 1, 2]], fine.quads[:, [0, 2, 3]]])
        t, z = rasterize_triangle_id_and_depth(x, tris, cam)
        self.hit = t >= 0
        rows, cols = np.nonzero(self.hit)
        tri = tris[t[rows, cols]]
        uv = cam.project(x)[0][tri]
        a, b, c = uv[:, 0], uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        d = np.column_stack([cols, rows]) - a
        area = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        area = np.where(np.abs(area) > 1e-9, area, 1)
        k1, k2 = np.clip((d[:, 0] * c[:, 1] - d[:, 1] * c[:, 0]) / area, 0, 1), np.clip((b[:, 0] * d[:, 1] - b[:, 1] * d[:, 0]) / area, 0, 1)
        k = np.column_stack([np.clip(1 - k1 - k2, 0, 1), k1, k2])
        k /= k.sum(1, keepdims=True)
        n = cam.world_normals_to_cam(compute_vertex_normals(x, tris))
        self.inside = np.full((h, w), -0.05, np.float32)
        self.inside[rows, cols] = (k * inside[tri]).sum(1)
        self.normal = np.zeros((h, w, 3), np.float32)
        self.normal[rows, cols] = np.einsum("nk,nkj->nj", k, n[tri])
        self.normal[..., 2] = np.maximum(self.normal[..., 2], 0.02)
        self.normal /= np.linalg.norm(self.normal, axis=2, keepdims=True).clip(1e-6)
        self.away = z
        self.mm = 1e3 * float(camera["ortho_scale_m"]) / w
        self.mask = mask
        # Where the person reaches past the sculpt, the nearest of the sculpt decides.
        far, (r, c) = distance_transform_edt(~self.hit, return_indices=True)
        for name in ("inside", "normal", "away"):
            setattr(self, name, getattr(self, name)[r, c])
        self.inside[far * self.mm > 60] = -0.05
        self.inside[~mask] = -0.05
        self.skin = self.hit & mask & (self.inside < -0.012)

    def off(self) -> float:
        """How far the person's outline runs from the sculpt's beside the underwear, 95th percentile in millimetres.

        Gaps narrower than 12 mm do not count: thighs that touch in one and just miss in the other are no error.
        """
        r = 6 / self.mm
        whole = lambda m: distance_transform_edt(distance_transform_edt(~m) <= r) > r
        edge = lambda m: m & (distance_transform_edt(m) < 1.5)
        near = distance_transform_edt(~(self.inside > -0.01)) * self.mm < 15
        a, b = edge(whole(self.mask)), edge(whole(self.hit))
        d = [distance_transform_edt(~there)[here & near] for here, there in ((a, b), (b, a))]
        d = np.concatenate(d)
        return float(np.percentile(d, 95) * self.mm) if len(d) else 0.0

    def widen(self, mm: float) -> None:
        self.inside = np.where(self.inside > -0.049, self.inside + 1e-3 * mm, self.inside)
        self.skin &= self.inside < -0.012

    def on(self) -> np.ndarray:
        return np.clip(1e3 * self.inside / self.mm + 0.5, 0, 1)[..., None]

    def photo(self, rgb: np.ndarray) -> np.ndarray:
        """Cloth in the photograph's own light, which is read off the skin around it."""
        lin = to_linear(rgb[..., :3].astype(np.float32))
        lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        at = np.flatnonzero(self.skin.ravel())
        at = np.random.default_rng(0).choice(at, min(60000, len(at)), replace=False)
        A, y, w = harmonics(self.normal.reshape(-1, 3)[at]), lum.ravel()[at], np.ones(len(at))
        for _ in range(6):  # lips, nails and marks say nothing about light
            c = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
            e = np.abs(A @ c - y)
            w = 1 / np.maximum(e, np.median(e)) ** 0.5
        light = (harmonics(self.normal.reshape(-1, 3)) @ c).reshape(lum.shape)
        light = np.clip(light / np.percentile(light[self.skin], 90), 0.12, 1.3)[..., None]
        cloth = tone(self.inside, np.zeros_like(lin), self.mm / 1e3)
        return self.kept(rgb, to_srgb(lin * (1 - self.on()) + cloth * light) * 255)

    def normals(self, rgb: np.ndarray) -> np.ndarray:
        """The sculpt's own surface, written the way this map is written: makers differ in the direction of its axes."""
        n = rgb[..., :3].astype(np.float32) / 127.5 - 1
        there = self.skin & (np.abs(n).max(2) > 0.05)
        signs = [(sx, sy, 1) for sx in (1, -1) for sy in (1, -1)]
        fit = [float((n[there] * (self.normal[there] * s)).sum(1).mean()) for s in signs]
        mixed = n * (1 - self.on()) + self.normal * signs[int(np.argmax(fit))] * self.on()
        mixed /= np.linalg.norm(mixed, axis=2, keepdims=True).clip(1e-6)
        return self.kept(rgb, 127.5 * (mixed + 1))

    def depth(self, grey: np.ndarray) -> np.ndarray:
        """The sculpt's distance in the greys of this picture."""
        g = (grey if grey.ndim == 2 else grey[..., 0]).astype(np.float64)
        near = self.skin & (g > 0)
        A = np.column_stack([self.away[near], np.ones(near.sum())])
        c = np.linalg.lstsq(A, g[near], rcond=None)[0]
        guess = c[0] * self.away + c[1]
        s = 60 / self.mm
        share = gaussian_filter(near.astype(np.float64), s)
        guess += gaussian_filter(np.where(near, g - guess, 0), s) / np.maximum(share, 1e-3)
        out = g * (1 - self.on()[..., 0]) + guess * self.on()[..., 0]
        return self.kept(grey, out if grey.ndim == 2 else np.repeat(out[..., None], 3, 2))

    def kept(self, old: np.ndarray, new: np.ndarray) -> np.ndarray:
        """Only pixels with cloth in them change."""
        out = old.copy()
        on = self.on()[..., 0] > 0
        (out if out.ndim == 2 else out[..., :3])[on] = np.clip(new[on] + 0.5, 0, 255).astype(np.uint8)
        return out


def cover(src: Path, out: Path, style: str | None = None, log=print) -> dict:
    """Copies a published folder with everybody in it dressed. `src` and `out` must differ."""
    manifest = json.loads((src / "manifest.json").read_text())
    if manifest.get("wears"):
        raise ValueError(f"{src.name} is dressed already")
    style = style or style_of(Path(__file__).resolve().parents[3] / "workspace" / "joint" / manifest["character_id"])
    (out / "steps").mkdir(parents=True, exist_ok=True)
    (out / "refs").mkdir(exist_ok=True)
    follows, last, stands, room = manifest.get("pose_follows_view"), manifest["stages"][-1]["glb"], {}, np.inf
    for s in manifest["stages"]:
        x, kept = clothe(src / s["glb"], out / s["glb"], style)
        room = min(room, kept)
        if s["glb"] == last:
            stands["last"] = x
        elif follows and s["key"] in {v["view_name"] for v in manifest["views"]}:
            stands[s["key"]] = x
    report = {}
    for v in manifest["views"]:
        name, ch = v["view_name"], v["channels"]
        mask = np.asarray(Image.open(src / ch["mask"]).convert("L"))
        shutil.copy2(src / ch["mask"], out / ch["mask"])
        drawn = {}
        for kind in ("photo", "normal", "depth"):
            if kind not in ch:
                continue
            with Image.open(src / ch[kind]) as im:
                a = np.asarray(im if im.mode in ("L", "RGB", "RGBA") else im.convert("RGB"))
            size = a.shape[1::-1]
            fresh = size not in drawn
            if fresh:
                m = np.asarray(Image.fromarray(mask).resize(size, Image.BILINEAR)) > 127
                drawn[size] = Drawn(stands.get(name, stands["last"]), style, v["camera"], m)
                drawn[size].gap = drawn[size].off()
            d = drawn[size]
            off = d.gap
            short = max(0.0, off - 0.9 * room)  # where the sculpt stands further off the person, the hems move out by as much
            if short > 30:
                del ch[kind]  # better no picture than a bare one
                report[f"{name} {kind}"] = f"left out, {off:.0f} mm off"
                continue
            report[name] = round(off, 1)
            if fresh:
                d.widen(short)
            Image.fromarray({"photo": d.photo, "normal": d.normals, "depth": d.depth}[kind](a)).save(out / ch[kind])
        if "photo" in ch:
            ch["photo_source"] = "photo, underwear painted on"
    manifest["wears"] = style
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"[cover] {src.name}: {style} on {len(manifest['stages'])} sculpts; outline beside it off the photographs, mm: {report}")
    return report


def in_place(folder: Path, keep: Path, log=print) -> None:
    """Dresses a published folder. Bare originals that exist nowhere else move to `keep` first."""
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".dressing-") as tmp:
        new = Path(tmp) / folder.name
        cover(folder, new, log=log)
        keep.parent.mkdir(parents=True, exist_ok=True)
        if keep.exists():
            raise FileExistsError(keep)
        folder.rename(keep)
        new.rename(folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="+")
    ap.add_argument("--keep", type=Path, default=Path("workspace/_checkpoints/bare_inspector"), help="where the bare originals go")
    a = ap.parse_args()
    for f in a.folder:
        in_place(f, a.keep / f.name)

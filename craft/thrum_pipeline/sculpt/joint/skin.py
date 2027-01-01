"""Skin colour from what is in the skin: melanin, blood and light, measured per character from their photographs.

    python -m thrum_pipeline.sculpt.joint.skin model                               # the colour of skin, from published optics
    python -m thrum_pipeline.sculpt.joint.skin check workspace/playground/cohort_x # is this set's skin colour believable?
    python -m thrum_pipeline.sculpt.joint.skin bake workspace/joint/x --tag v1 --as x

`model` needs no data of ours. It follows light through a thin layer holding melanin over a deep layer holding blood,
with absorption and scattering taken from published measurements, and nothing in it was adjusted to look right.
Everything else reads colour through it: `check` compares photographs with measured people, `bake` turns a
photographed colour map into maps of melanin and blood that any light, blush or tan can act on.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np

from . import film

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / "web/public/lab/skin"
TABLE = HOME / "model.npz"

# ---------------------------------------------------------------- light and pigment, 400 to 700 nm by 10
NM = np.arange(400, 701, 10)
# Molar extinction of oxygenated and plain haemoglobin, 1/cm per mol/l (Prahl, OMLC).
HBO2 = np.array([266232, 466840, 480360, 246072, 102580, 62816, 44480, 33209.2, 26629.2, 23684.4, 20932.8, 20035.2, 24202.4, 39956.8, 53236, 43016, 32613.2, 44496, 50104, 14400.8, 3200, 1506, 942, 610, 442, 368, 319.6, 294, 277.6, 276, 290])
HB = np.array([223296, 303956, 407560, 528600, 413280, 103292, 23388.8, 16156.4, 14550, 16684, 20862, 25773.6, 31589.6, 39036.4, 46592, 53412, 53788, 45072, 37020, 28324.4, 14677.2, 9443.6, 6509.6, 5148.8, 4345.2, 3750.12, 3226.56, 2795.12, 2407.92, 2051.96, 1794.28])
# CIE 1931 observer and D65.
_X = np.array([0.01431, 0.04351, 0.13438, 0.2839, 0.34828, 0.3362, 0.2908, 0.19536, 0.09564, 0.03201, 0.0049, 0.0093, 0.06327, 0.1655, 0.2904, 0.43345, 0.5945, 0.7621, 0.9163, 1.0263, 1.0622, 1.0026, 0.85445, 0.6424, 0.4479, 0.2835, 0.1649, 0.0874, 0.04677, 0.0227, 0.01136])
_Y = np.array([0.000396, 0.00121, 0.004, 0.0116, 0.023, 0.038, 0.06, 0.09098, 0.13902, 0.20802, 0.323, 0.503, 0.71, 0.862, 0.954, 0.99495, 0.995, 0.952, 0.87, 0.757, 0.631, 0.503, 0.381, 0.265, 0.175, 0.107, 0.061, 0.032, 0.017, 0.00821, 0.0041])
_Z = np.array([0.06785, 0.2074, 0.6456, 1.3856, 1.74706, 1.77211, 1.6692, 1.28764, 0.81295, 0.46518, 0.272, 0.1582, 0.07825, 0.04216, 0.0203, 0.00875, 0.0039, 0.0021, 0.00165, 0.0011, 0.0008, 0.00034, 0.00019, 0.00005, 0.00002, 0, 0, 0, 0, 0, 0])
D65 = np.array([82.7549, 91.486, 93.4318, 86.6823, 104.865, 117.008, 117.812, 114.861, 115.923, 108.811, 109.354, 107.802, 104.79, 107.689, 104.405, 104.046, 100, 96.3342, 95.788, 88.6856, 90.0062, 89.5991, 87.6987, 83.2886, 83.6992, 80.0268, 80.2146, 82.2778, 78.2842, 69.7213, 71.6091])
XYZ = np.stack([_X, _Y, _Z]) * D65
XYZ /= XYZ[1].sum()
WHITE = XYZ.sum(1)
TO_RGB = np.linalg.inv(np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]))
TO_RGB = TO_RGB / (TO_RGB @ WHITE)[:, None]  # white stays white to the last digit

INDEX, EPIDERMIS_MM, OXYGEN = 1.4, 0.07, 0.7
# A contact probe on 149 people (Weyrich 2006) saw light die away sideways 1.4 times more slowly than these constants say, seen through the
# same broad colour bands. Stretching every length alike leaves each colour as it is, so only distances carry this factor.
REACH = 1.4
GLOSS = ((INDEX - 1) / (INDEX + 1)) ** 2  # what the surface itself mirrors straight back: 2.8%
SCATTER = 4.6 * (NM / 500) ** -1.421  # 1/mm, average skin (Jacques 2013)
MELANIN = 6.6e10 * NM**-3.33  # 1/mm inside a melanosome (Jacques 1998)
PHEOMELANIN = 2.9e14 * NM**-4.75  # the same for the red and yellow kind (Sarna and Swartz 1988, as fitted by Donner and Jensen 2006)
BARE = 0.0244 + 8.53 * np.exp(-(NM - 154) / 66.2)  # 1/mm, skin with neither pigment nor blood (Jacques 1998)


def blood_absorption(oxygen: float = OXYGEN) -> np.ndarray:
    """1/mm for whole blood at 150 g of haemoglobin per litre."""
    return 5.356e-4 * (oxygen * HBO2 + (1 - oxygen) * HB)


def walk(photons: int = 160_000, steps: int = 700, seed: int = 1) -> dict[str, np.ndarray]:
    """Paths of light through skin with scattering only, in units of the scattering length.

    Absorption is applied afterwards along the recorded path, so one run serves every colour, every amount of pigment
    and every wavelength, and neighbouring colours share their noise.
    """
    import torch

    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(seed)
    tau = torch.tensor(EPIDERMIS_MM * SCATTER, dtype=torch.float32)  # depth of the melanin layer at each wavelength
    p, d = torch.zeros(photons, 3), torch.zeros(photons, 3)
    d[:, 2] = 1
    upper, total, out = torch.zeros(photons, len(tau)), torch.zeros(photons), []
    for _ in range(steps):
        n = len(p)
        if n == 0:
            break
        t = -torch.log(torch.rand(n, generator=g).clamp_min(1e-12))
        surface = torch.where(d[:, 2] < 0, -p[:, 2] / d[:, 2].clamp(max=-1e-9), torch.full((n,), 1e9))
        hit = surface < t
        t = torch.minimum(t, surface)
        z0, z1 = p[:, 2], p[:, 2] + t * d[:, 2]
        lo, hi = torch.minimum(z0, z1)[:, None], torch.maximum(z0, z1)[:, None]
        near = lo[:, 0] < tau.max()
        if near.any():
            a, b = lo[near], hi[near]
            share = torch.where(b - a > 1e-7, (torch.minimum(b, tau) - torch.minimum(a, tau)) / (b - a).clamp_min(1e-7), (a < tau).float())
            upper[near] += t[near, None] * share
        total += t
        p = p + t[:, None] * d
        keep = torch.ones(n, dtype=torch.bool)
        i = torch.nonzero(hit)[:, 0]
        if len(i):
            c = -d[i, 2]
            s2 = INDEX**2 * (1 - c * c)
            k = torch.sqrt((1 - s2).clamp_min(0))
            mirror = 0.5 * (((INDEX * c - k) / (INDEX * c + k)) ** 2 + ((INDEX * k - c) / (INDEX * k + c)) ** 2)
            mirror = torch.where(s2 >= 1, torch.ones_like(c), mirror)
            out_now = torch.rand(len(i), generator=g) > mirror
            e, r = i[out_now], i[~out_now]
            out.append(torch.cat([upper[e], total[e, None], torch.hypot(p[e, 0], p[e, 1])[:, None]], 1))
            keep[e] = False
            d[r, 2] *= -1
            p[r, 2] = 0
        j = torch.nonzero(~hit)[:, 0]
        c, a = 2 * torch.rand(len(j), generator=g) - 1, 2 * np.pi * torch.rand(len(j), generator=g)
        q = torch.sqrt(1 - c * c)
        d[j] = torch.stack([q * torch.cos(a), q * torch.sin(a), c], 1)
        p, d, upper, total = p[keep], d[keep], upper[keep], total[keep]
    o = torch.cat(out).numpy()
    return {"upper": o[:, :-2], "total": o[:, -2], "radius": o[:, -1], "photons": np.array(photons)}


def group(paths: dict) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Photons with like paths, put together: for each wavelength their number, path in the upper layer and path below."""
    out, n = [], 48 * 64 + 64
    e, f = np.r_[-1, np.geomspace(2e-3, 60, 47), 1e9], np.r_[-1, np.geomspace(1e-2, 900, 63), 1e9]
    for i in range(len(NM)):
        u, v = paths["upper"][:, i], paths["total"] - paths["upper"][:, i]
        k = (np.digitize(u, e) - 1) * 64 + np.digitize(v, f) - 1
        c = np.bincount(k, minlength=n)
        m = c > 0
        out.append((c[m] / float(paths["photons"]), np.bincount(k, u, n)[m] / c[m], np.bincount(k, v, n)[m] / c[m]))
    return out


def spectra(groups: list, melanin: np.ndarray, blood: np.ndarray, oxygen: float = OXYGEN, pheo: float = 0.0) -> np.ndarray:
    """Diffuse reflectance (without the surface mirror) for each pair of melanin and blood fractions, by wavelength. `pheo` is the red kind's share of the melanin."""
    melanin, blood = np.atleast_1d(melanin).astype(np.float64), np.atleast_1d(blood).astype(np.float64)
    ab, out = blood_absorption(oxygen), np.zeros((len(melanin), len(NM)))
    for i, (c, a, b) in enumerate(groups):
        ma = (melanin * ((1 - pheo) * MELANIN[i] + pheo * PHEOMELANIN[i]) + (1 - melanin) * BARE[i]) / SCATTER[i]
        mb = (blood * ab[i] + (1 - blood) * BARE[i]) / SCATTER[i]
        out[:, i] = np.exp(-(ma[:, None] * a + mb[:, None] * b)) @ c
    return out * (1 - GLOSS)


# ---------------------------------------------------------------- colour
def lab(xyz: np.ndarray) -> np.ndarray:
    t = np.asarray(xyz) / WHITE
    f = np.where(t > 216 / 24389, np.cbrt(np.maximum(t, 1e-9)), (24389 / 27 * t + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_of_rgb(rgb: np.ndarray) -> np.ndarray:
    return lab(np.asarray(rgb) @ np.linalg.inv(TO_RGB).T)


def hue(c: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(c[..., 2], c[..., 1]))


def strength(c: np.ndarray) -> np.ndarray:
    """Chroma freed from exposure: making a picture brighter scales chroma and (lightness + 16) alike."""
    return np.hypot(c[..., 1], c[..., 2]) / (c[..., 0] + 16)


# Spectrophotometer, shine included, D65. Forehead, cheek, back of hand, inner arm: mean and spread of L*, a*, b*. 960 people (Xiao 2017, CC BY).
PEOPLE = {
    "Caucasian": [(59.2, 11.6, 15.1), (59.6, 11.8, 14.6), (60.1, 7.4, 14.7), (63.0, 5.6, 14.0)],
    "Chinese": [(56.4, 11.7, 16.3), (58.9, 11.4, 14.2), (57.9, 9.3, 16.1), (60.9, 7.0, 15.0)],
    "Kurdish": [(56.1, 11.3, 16.4), (58.0, 11.7, 15.8), (57.3, 8.6, 16.5), (60.6, 6.5, 16.4)],
    "Thai": [(56.8, 11.6, 17.7), (60.7, 10.5, 17.2), (57.6, 9.4, 19.0), (61.9, 7.1, 17.4)],
}
SPREAD = np.array([(4.5, 2.4, 2.2), (4.5, 2.5, 2.1), (4.9, 1.9, 2.1), (4.4, 1.8, 2.3)])
SITES = ("forehead", "cheek", "back of hand", "inner arm")
# Averages over each person's face, lowest and highest found. 188 people (Wang, Leeds and Liverpool): L*, C*, hue.
FACES = {"Caucasian": ((55.8, 70.3), (15.6, 25.5), (43.3, 63.7)), "East Asian": ((53.2, 65.5), (20.1, 26.8), (52.4, 63.9)),
         "South Asian": ((49.1, 64.6), (21.7, 26.3), (53.6, 64.3)), "African": ((28.9, 49.0), (9.8, 24.4), (49.0, 57.5))}


class Table:
    """The colour of skin for any melanin and blood, and the way back.

    `pheo` is how much of a person's melanin is the red kind. It takes less from red and more from blue, which is one reason why the freckles of a
    red-haired person are orange. Average skin is best explained without any: over the 16 published averages the model errs by 1.5, 1.9, 2.6 and 4.2 (dE)
    at shares of 0, a quarter, a half and all. So it is 0 for everybody, and the colour of freckles is measured instead (`freckle_colour`).
    """

    def __init__(self, path: Path = TABLE, pheo: float = 0.0):
        z = np.load(path)
        self.m, self.b, self.rgb = z["melanin"], z["blood"], z["rgb"]  # log fractions, and linear colour [blood, melanin, 3]
        self.pheo = pheo
        if pheo:
            ends = np.cumsum(z["group_sizes"])
            groups = [tuple(z["groups"][:, a:b]) for a, b in zip(np.r_[0, ends[:-1]], ends)]
            self.rgb = colours(groups, self.m, self.b, pheo)
        self.widths, self.weights = z["widths"], z["weights"]
        self.depth, self.through = z["depth"], z["through"]

    def __call__(self, m: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Linear colour of skin without its shine, from log melanin and log blood."""
        from scipy.ndimage import map_coordinates

        m, b = np.broadcast_arrays(np.atleast_1d(m), np.atleast_1d(b))
        at = np.stack([(np.asarray(b) - self.b[0]) / (self.b[1] - self.b[0]), (np.asarray(m) - self.m[0]) / (self.m[1] - self.m[0])])
        return np.exp(np.stack([map_coordinates(np.log(self.rgb[..., c]), at, order=1, mode="nearest") for c in range(3)], -1))

    @cache
    def _back(self, shine: float):
        from scipy.interpolate import LinearNDInterpolator

        M, B = np.meshgrid(self.m, self.b)
        c = np.log(self.rgb + shine)
        q = np.stack([c[..., 0] - c[..., 1], c[..., 2] - c[..., 1]], -1).reshape(-1, 2)
        return LinearNDInterpolator(q, np.stack([M, B], -1).reshape(-1, 2))

    def solve(self, rgb: np.ndarray, shine: float = 0.0) -> np.ndarray:
        """Log melanin and log blood whose colour, not brightness, matches. NaN where no skin has that colour."""
        c = np.log(np.maximum(rgb, 1e-5))
        return self._back(shine)(np.stack([c[..., 0] - c[..., 1], c[..., 2] - c[..., 1]], -1))


def colours(groups: list, m: np.ndarray, b: np.ndarray, pheo: float = 0.0) -> np.ndarray:
    """Linear colour for every pair of log blood and log melanin."""
    M, B = np.meshgrid(m, b)
    return np.maximum(spectra(groups, np.exp(M).ravel(), np.exp(B).ravel(), pheo=pheo) @ XYZ.T @ TO_RGB.T, 1e-4).reshape(len(b), len(m), 3)


def write_table(rgb: np.ndarray, through: np.ndarray, path: Path) -> None:
    """The table as the shader reads it: colour in the first 48 rows, then light through 0 to 16 mm."""
    img = np.ones((49, 64, 4), np.float16)
    img[:48, :, :3], img[48, :, :3] = rgb, np.maximum(through, 0)
    img.tofile(path)


def build_table(log=print) -> dict:
    from scipy.optimize import least_squares, nnls

    t0 = time.monotonic()
    paths = walk()
    groups = group(paths)
    log(f"[skin] {int(paths['photons'])} photons, {len(paths['total']) / paths['photons']:.3f} came back, {time.monotonic() - t0:.0f}s")
    m, b = np.linspace(np.log(0.002), np.log(0.6), 64), np.linspace(np.log(0.0004), np.log(0.16), 48)
    rgb = colours(groups, m, b)
    # How far light of each colour travels sideways before it leaves, for skin of middling pigment, as a stack of blurs.
    widths = np.array([0.06, 0.12, 0.25, 0.5, 1.0, 2.0, 4.0])
    w = np.zeros((len(paths["total"]), 3))
    ab = blood_absorption()
    edges = np.r_[0, np.geomspace(0.02, 25, 60)]
    hist = np.zeros((60, 3))
    for i in range(len(NM)):
        u = paths["upper"][:, i]
        a = np.exp(-((0.03 * MELANIN[i] + 0.97 * BARE[i]) * u + (0.015 * ab[i] + 0.985 * BARE[i]) * (paths["total"] - u)) / SCATTER[i])
        c = TO_RGB @ XYZ[:, i]
        h = np.histogram(paths["radius"] / SCATTER[i], edges, weights=a)[0]
        hist += h[:, None] * c
    hist /= hist.sum(0)
    ring = np.exp(-edges[:-1, None] ** 2 / (2 * widths**2)) - np.exp(-edges[1:, None] ** 2 / (2 * widths**2))
    # Relative errors count, so the faint far reach that reddens a shadow's edge is not sacrificed to the bright middle.
    trust = 1 / np.sqrt(np.maximum(hist, 0) + 1e-4)
    weights = np.stack([nnls(ring * trust[:, c, None], np.maximum(hist[:, c], 0) * trust[:, c])[0] for c in range(3)], 1)
    weights /= weights.sum(0)
    # Light coming out of the far side of a thin part, ears above all (diffusion between two faces). This is the tissue alone:
    # the pigment it passes on the way in and again on the way out is the person's own, and is added where the light is worked out.
    depth = np.linspace(0, 16, 64)
    through = np.zeros((64, 3))
    for i in range(len(NM)):
        s, a = SCATTER[i] / REACH, (0.02 * ab[i] + 0.98 * BARE[i]) / REACH
        D, k = 1 / (3 * (a + s)), np.sqrt(3 * a * (a + s))
        ze = 2 * D * (1 + 0.493) / (1 - 0.493)
        t = np.sinh(k * (1 / s + ze)) * np.cosh(k * ze) / np.sinh(k * (depth + 2 * ze))
        through += np.clip(t, 0, 1)[:, None] * (TO_RGB @ XYZ[:, i])
    HOME.mkdir(parents=True, exist_ok=True)
    np.savez(TABLE, melanin=m, blood=b, rgb=rgb, widths=widths * REACH, weights=weights, depth=depth, through=np.maximum(through, 0),
             group_sizes=np.array([len(g[0]) for g in groups]), groups=np.concatenate([np.stack(g) for g in groups], 1).astype(np.float32))
    # Test: can two numbers explain what the instrument read at each published site?
    rows = []
    for people, sites in PEOPLE.items():
        for site, want in zip(SITES, sites):
            f = lambda q: (lab(spectra(groups, np.exp(q[0]), np.exp(q[1])) @ XYZ.T + GLOSS * WHITE)[0] - want)
            r = least_squares(f, [-4.0, -4.5], diff_step=1e-2)
            rows.append({"group": people, "site": site, "melanin_pct": round(100 * float(np.exp(r.x[0])), 2), "blood_pct": round(100 * float(np.exp(r.x[1])), 2), "dE": round(float(np.linalg.norm(r.fun)), 2)})
    mid = (edges[1:] + edges[:-1]) / 2
    far = (mid > 1) & (mid < 5)
    density = np.maximum(hist, 1e-9) / (np.diff(edges**2)[:, None])
    decay = [-np.polyfit(mid[far], np.log(density[far, c] * mid[far]), 1, w=np.sqrt(np.maximum(hist[far, c], 1e-9)))[0] for c in range(3)]
    rep = {"photons": int(paths["photons"]), "sideways_decay_per_mm_rgb": np.round(decay, 3).tolist(), "measured_on_149_people_rgb": [0.551, 0.979, 1.55], "mean_dE_to_published_sites": round(float(np.mean([r["dE"] for r in rows])), 2), "worst_dE": max(r["dE"] for r in rows),
           "sites": rows, "blur_mm": np.round(widths * REACH, 3).tolist(), "blur_weights_rgb": np.round(weights, 3).tolist(),
           "through_3mm_rgb": np.round([np.interp(3, depth, through[:, c]) for c in range(3)], 4).tolist(), "seconds": round(time.monotonic() - t0)}
    (HOME / "model.json").write_text(json.dumps(rep, indent=1))
    write_table(rgb, through, HOME / "model.bin")
    return rep


# ---------------------------------------------------------------- is this set's skin believable?
def to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


VIEWS = ("front", "front_east", "front_west", "east", "west", "back_east", "back_west", "back", "above", "below")
# Points of the 478-point face mesh in the middle of bare skin.
SPOTS = {"forehead": (9, 151, 108, 337, 107, 336), "right cheek": (50, 205, 187, 123, 147), "left cheek": (280, 425, 411, 352, 376), "chin": (199, 175, 152), "nose": (4, 5, 195)}


def pictures(path: Path) -> dict[str, Path]:
    """The set's ten pictures: from a playground project, a sculpt workspace, or a plain folder."""
    path = Path(path)
    if (path / "project.json").is_file():
        d = json.loads((path / "project.json").read_text())
        g = {x["id"]: x["image_relpath"] for x in d["generations"]}
        return {k: path / g[v] for k, v in d["turnaround_slots"].items() if v in g and (path / g[v]).is_file()}
    if (path / "views").is_dir():
        from .texture import photograph  # the corrected picture where there is one

        return {f.stem: photograph(path, f.stem) for f in sorted((path / "views").glob("*.png"))}
    return {f.stem: f for f in sorted(path.glob("*.png"))}


@cache
def _faces():
    import mediapipe as mp

    v = mp.tasks.vision
    opt = v.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / ".cache/face_landmarker.task")), num_faces=1, min_face_detection_confidence=0.2)
    return mp, v.FaceLandmarker.create_from_options(opt)


def figure(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The person's outline, a few pixels in from the edge, and the backdrop's colour."""
    import cv2

    rim = np.concatenate([rgb[:12].reshape(-1, 3), rgb[:, :12].reshape(-1, 3), rgb[:, -12:].reshape(-1, 3)])
    back = np.median(rim, 0)
    m = (np.abs(rgb.astype(np.int32) - back).sum(2) > 40).astype(np.uint8)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    m = (lab_ == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8) if n > 1 else m
    return cv2.erode(m, np.ones((13, 13), np.uint8)) > 0, back


def face(rgb: np.ndarray, body: np.ndarray):
    """Face landmarks in picture pixels, or None. Tries tighter and wider crops, because the finder wants a large face."""
    import cv2

    mp, finder = _faces()
    rows = np.flatnonzero(body.sum(1) > 6)
    if not len(rows):
        return None
    top, tall = rows[0], rows[-1] - rows[0]
    for share in (0.17, 0.13, 0.24, 0.34, 1.0):
        y1 = min(len(rgb), top + int(share * tall))
        cols = np.flatnonzero(body[top : top + max(8, int(0.75 * share * tall))].sum(0) > 3)
        if not len(cols):
            continue
        c, w = (cols[0] + cols[-1]) // 2, max(40, int(0.62 * (y1 - top)))
        x0, x1, y0 = max(0, c - w), min(rgb.shape[1], c + w), max(0, top - int(0.03 * tall))
        crop = rgb[y0:y1, x0:x1]
        k = 720 / max(crop.shape[:2])
        big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
        r = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(big)))
        if r.face_landmarks:
            return np.array([(l.x * big.shape[1] / k + x0, l.y * big.shape[0] / k + y0) for l in r.face_landmarks[0]])
    return None


def spot(lin: np.ndarray, p: np.ndarray, r: int) -> np.ndarray:
    """Middle colour of a small patch, without its glints and shadows."""
    x, y = np.rint(p).astype(int)
    q = lin[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1].reshape(-1, 3)
    if len(q) < 4:
        return np.full(3, np.nan)
    l = q.sum(1)
    return np.median(q[(l >= np.quantile(l, 0.2)) & (l <= np.quantile(l, 0.7))], 0)


TO_Y = np.linalg.inv(TO_RGB)[1]


class Camera:
    """What the picture maker does to colour, like the tone curve of a camera: contrast about middle grey, and how bright it exposes.

    Without undoing it, brown skin comes out in stronger colours than any person has. One setting serves a whole picture maker;
    `measure_camera` finds it from a handful of people of different skin, by asking which contrast puts all of them among real skin colours.
    """

    GREY = 0.18

    def __init__(self, contrast: float = 1.0, exposure: float = 1.0):
        self.contrast, self.exposure = contrast, exposure

    @classmethod
    def load(cls, path: Path | None = None) -> "Camera":
        path = path or HOME / "camera.json"
        return cls(**{k: v for k, v in json.loads(path.read_text()).items() if k in ("contrast", "exposure")}) if path.is_file() else cls()

    def develop(self, rgb: np.ndarray) -> np.ndarray:
        """Linear picture colour to what the scene sent, still scaled by the exposure."""
        if not film.OLD:
            return film.scene(rgb)
        return self.GREY * (np.maximum(rgb, 1e-6) / self.GREY) ** (1 / self.contrast)

    def slope(self, shown: np.ndarray) -> np.ndarray:
        """How much more a picture makes of a small difference in light, where it shows it as bright as this: numbers in each colour, linear."""
        return np.full(np.shape(shown), self.contrast) if film.OLD else film.slope(shown)


EVEN = 0.45  # how bright a picture made for its skin shows light skin, in even light: linear


def developed_again(one: dict, level: float) -> dict:
    """A flat map that was made while all pictures were developed with one contrast (wrap.py says so by leaving out `film`), read once more with the camera's own curve (film.py).
    level: how bright, in log light, the skin of this map stood in its pictures. In even light a map and a picture say the same, so the way back is known; and what little one picture was
    lighter or darker than that at some place changes the contrast there by a few hundredths."""
    if film.OLD or "film" in one:
        return one
    one, y = dict(one), TO_Y.astype(np.float32)
    good = np.nan_to_num(one["trust"].astype(np.float32)) > 0.6
    was = np.nan_to_num(one["colour"].astype(np.float32))
    light = level - float(np.median((was @ y)[good][::97]))
    again = lambda c: np.log(np.maximum(film.scene(0.18 * (np.exp(np.clip(c + light, -9, 0.4)) / 0.18) ** 1.35), 1e-6)).astype(np.float32)
    rows = lambda f, *a: np.concatenate([f(*[v[i : i + 256] for v in a]) for i in range(0, len(was), 256)])
    now = rows(again, was)
    if "fine" in one:
        one["fine"] = rows(lambda c, f: again(c + f), was, np.nan_to_num(one["fine"].astype(np.float32))) - now
    one["colour"] = now - (float(np.median((now @ y)[good][::97])) - level + light)
    return one


def lost_on_skin(one: dict, shown: np.ndarray | None = None) -> dict:
    """A flat map whose freckles count as light lost on the skin. wrap.py reads them from its pictures as those show them, in log units of blue, and how much a picture makes of a mark depends on
    how bright it shows the skin there: twice as much in the shade as in full light. shown: how bright that was in blue, where it is known (skin_truth.py); elsewhere even light is assumed."""
    import cv2

    c = np.nan_to_num(one["colour"].astype(np.float32))[..., 2]
    even = film.shown(np.exp(cv2.resize(c, (512, 512), interpolation=cv2.INTER_AREA))).astype(np.float32)
    if shown is not None:
        s = cv2.resize(shown.astype(np.float32), (512, 512), interpolation=cv2.INTER_LINEAR)
        even = np.where(s > 0, s, even)
    steep = cv2.resize(film.slope(np.clip(even, 0.02, 0.9)).astype(np.float32), c.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return one | {"lost": np.nan_to_num(one["lost"].astype(np.float32)) / steep}


class Person:
    """Finds the melanin and blood of a face, and the tint of the pictures, from one colour.

    Pink skin can mean much blood or a pink picture. Both are weighed: people differ in facial blood by a factor of about 1.5 either way
    (the spread of a* over 960 people), and a studio picture should be off by only a few hundredths per colour. Brightness helps to tell
    light skin from very dark skin, whose shine makes its colour as pale. How much of that shine a picture holds depends on its lamps, so it
    is weighed too: on light skin it hardly matters, on the darkest skin it is most of what one sees.
    """

    BLOOD, BLOOD_SD, TINT_SD, EXPOSURE_SD = 0.018, 0.45, 0.06, 0.2
    VEIL, VEIL_SD = np.geomspace(0.5, 3.0, 11), 0.4  # surface reflection in the picture, as a multiple of what even light gives
    # Melanosomes fill 1.3 to 6.3% of the epidermis in light skin and up to 43% in the darkest (Jacques 1998); weak, it only stops extremes.
    MELANIN, MELANIN_SD = 0.05, 1.0

    def __init__(self, table: Table):
        self.table = table
        self.m, self.b = np.linspace(np.log(0.004), np.log(0.6), 80), np.linspace(np.log(0.004), np.log(0.06), 30)
        M, B = np.meshgrid(self.m, self.b, indexing="ij")
        c = table(M.ravel(), B.ravel()).reshape(80, 30, 3)
        self.log, self.dry = np.log(c + GLOSS * self.VEIL[:, None, None, None]), np.log(c)[None]

    def fit(self, scene_rgb: np.ndarray, exposure: float, dry: bool = False) -> tuple[float, float, float, np.ndarray, float]:
        """Misfit, log melanin, log blood, tint per colour (log, to add), log exposure. dry: the colour has no shine in it, as an albedo."""
        d = (self.dry if dry else self.log) - np.log(np.maximum(scene_rgb, 1e-5))
        k = -d.mean(-1)
        d = d - d.mean(-1, keepdims=True)
        cost = (d**2).sum(-1) / self.TINT_SD**2 + ((self.b - np.log(self.BLOOD)) / self.BLOOD_SD) ** 2 + ((k - np.log(exposure)) / self.EXPOSURE_SD) ** 2 + ((self.m[:, None] - np.log(self.MELANIN)) / self.MELANIN_SD) ** 2
        cost = cost + (0 if dry else (np.log(self.VEIL) / self.VEIL_SD)[:, None, None] ** 2)
        v, i, j = np.unravel_index(np.argmin(cost), cost.shape)
        self.veil = 1.0 if dry else float(self.VEIL[v])
        return float(cost[v, i, j]), float(self.m[i]), float(self.b[j]), d[v, i, j], float(k[v, i, j])

    def own(self, tint: np.ndarray, m: float, b: float, dry: bool = False) -> tuple[np.ndarray, float]:
        """What sets a person's colour apart from what melanin and blood alone would give, as factors for red, green and blue, and how much of the tint that is.

        `fit` calls the whole difference a tint of the pictures. Some of it is the person, because nobody's skin is exactly what the model makes of it: even
        published averages lie up to 3.7 away. So as much is kept as real faces allow. The colour stays that near the model, inside the hues of the 188 measured
        faces by four degrees, as `verdict` wants it, and no stronger than they are. What is beyond that was the picture's.
        """
        diffuse = self.table(np.array([m]), np.array([b]))[0]
        plain, low, high = lab_of_rgb(diffuse + GLOSS), min(v[2][0] for v in FACES.values()) + 4, max(v[2][1] for v in FACES.values())
        for share in np.linspace(1, 0, 41):
            seen = diffuse * np.exp(-share * tint) + GLOSS if dry else (diffuse + GLOSS) * np.exp(-share * tint)
            c = lab_of_rgb(seen)
            if low <= hue(c) <= high and strength(c) <= 0.41 and np.linalg.norm(c - plain) <= 3.74:
                break
        return np.clip((seen - GLOSS) / diffuse, 0.7, 1.4), float(share)

    def lips(self, against_skin: np.ndarray, m: float, b: float) -> tuple[float, float, np.ndarray]:
        """Log melanin and log blood of the lips of a person with this much in their skin, from how lips and skin compare in one picture (log),
        and the tint of these lips that melanin and blood cannot make: the brightness has to be right, the colour as far as it goes."""
        seen = np.log(self.table(np.array([m]), np.array([b]))[0] + GLOSS) + against_skin
        M, B = np.linspace(np.log(0.003), np.log(0.5), 70), np.linspace(np.log(0.01), np.log(0.15), 40)
        model, odd = np.log(self.table(np.repeat(M, 40), np.tile(B, 70)).reshape(70, 40, 3) + GLOSS), np.zeros(3)
        for _ in range(3):
            d = model + odd - seen
            light = d.mean(-1)
            cost = (light / 0.06) ** 2 + ((d - light[..., None]) ** 2).sum(-1) / 0.12**2 + ((M[:, None] - m - np.log(0.6)) / 1.0) ** 2 + ((B - np.log(0.05)) / 0.5) ** 2
            i, j = np.unravel_index(np.argmin(cost), cost.shape)
            odd = seen - model[i, j]
            odd = odd - odd.max()
        return float(M[i]), float(B[j]), odd


def freckle_colour(index: Path, log=print) -> list[float]:
    """How much light a person's freckles take from red and green against blue on the skin itself, read from the sharp parts of their photograph. A picture's tint or exposure does not matter,
    because each freckle is compared with the skin right beside it; what the film makes of so much light, at the brightness where it shows that skin, is undone. People look at a face, so the
    face and the neck decide wherever they have enough of them."""
    import cv2
    from PIL import Image

    root, found = index.parents[3], {}
    for part, e in json.loads(index.read_text())["parts"].items():
        marks = root / e["file"].replace(".png", "_pigment.png")
        if not marks.exists() or not isinstance(e.get("freckles"), dict) or e["freckles"]["count"] < 100:
            continue
        with Image.open(root / e["file"]) as im:
            k = max(1.0, e["px_per_mm"] / 8)
            size, px = (round(im.width / k), round(im.height / k)), e["px_per_mm"] / k
            seen = np.log(np.maximum(to_linear(np.asarray(im.convert("RGB").resize(size, Image.BOX)).astype(np.float32)), 2e-3)).astype(np.float32)
        d = cv2.resize(cv2.imread(str(marks), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 1.2, size, interpolation=cv2.INTER_AREA)
        clear = (d < 0.01).astype(np.float32)
        near, wide = cv2.GaussianBlur(clear, (0, 0), 1.5 * px), lambda c: cv2.GaussianBlur(seen[..., c] * clear, (0, 0), 1.5 * px)
        beside = np.dstack([wide(c) for c in range(3)]) / np.maximum(near, 0.05)[..., None]
        lost = beside - seen
        there = (d > 0.08) & (near > 0.2) & (lost[..., 2] > 0.05)
        if there.sum() < 300:
            continue
        found[part] = (lost[there] / film.slope(np.exp(beside[there]))).sum(0) / px**2
        v = found[part] / found[part][2]
        log(f"[skin] {part}: {e['freckles']['count']} freckles take {v[0]:.2f} : {v[1]:.2f} : 1 from red, green and blue, on the skin")
    if not found:
        return list(FRECKLE)
    head = [v for k, v in found.items() if k.startswith(("face", "neck"))]
    takes = np.sum(head or list(found.values()), 0)
    log(f"[skin] {'those of face and neck' if head else 'all of them'} {takes[0] / takes[2]:.2f} : {takes[1] / takes[2]:.2f} : 1")
    return np.round(takes / takes[2], 3).tolist()


def on_the_skin(found: dict) -> list[float]:
    """The colour of somebody's freckles from the file that `freckles` writes; older files have it as the pictures show it, on light skin in even light."""
    if found.get("on_the_skin"):
        return found["takes"]
    v = np.asarray(found["takes"], float) / film.slope(np.array([0.61, 0.32, 0.25]))
    return (v / v[2]).round(3).tolist()


def image_size(p: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(p) as im:
        return im.size


def measure_camera(faces: dict[str, np.ndarray], table: Table) -> dict:
    """The contrast and exposure shared by all pictures of one maker, from the plain face colour of several people."""
    who, rows = Person(table), []
    for g in np.arange(1.0, 1.85, 0.05):
        for e in np.geomspace(0.7, 2.0, 12):
            rows.append((sum(who.fit(Camera(g, e).develop(v), e)[0] for v in faces.values()), g, e))
    plain, best = min(r for r in rows if r[1] == 1.0), min(rows)
    people = {}
    for k, v in faces.items():
        _, m, b, tint, _ = who.fit(Camera(best[1], best[2]).develop(v), best[2])
        people[k] = {"melanin_pct": round(100 * float(np.exp(m)), 2), "blood_pct": round(100 * float(np.exp(b)), 2), "L": round(float(lab_of_rgb(table(m, b)[0] + GLOSS)[0]), 1), "tint_left": np.round(np.exp(tint), 3).tolist(), "surface_reflection": round(who.veil, 2)}
    return {"contrast": round(float(best[1]), 3), "exposure": round(float(best[2]), 3), "misfit": round(float(best[0]), 1), "misfit_without_contrast": round(float(plain[0]), 1), "people": people}


LIPS = ((37, 82), (267, 312), (0, 13), (84, 87), (314, 317), (17, 14))  # pairs of face points, one on the outer and one on the inner edge of the red


def lips_and_grain(path: Path) -> tuple[np.ndarray, float] | None:
    """The colour of the lips in one picture, linear, and how much contrast the fine relief of forehead and cheeks makes."""
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB"))
    q = face(rgb, figure(rgb)[0])
    if q is None:
        return None
    lin, wide = to_linear(rgb), float(np.linalg.norm(q[33] - q[263]))
    lips = [spot(lin, (q[a] + q[b]) / 2, max(2, int(0.02 * wide))) for a, b in LIPS]
    mm = wide / 90  # the outer corners of the eyes are 90 mm apart, give or take 4
    light, out = np.log(np.maximum(lin @ TO_Y, 1e-3)).astype(np.float32), []
    for at, half in ((q[151] + 0.3 * (q[151] - q[9]), 11), (q[[50, 205]].mean(0), 9), (q[[280, 425]].mean(0), 9)):
        (cx, cy), h = np.rint(at).astype(int), int((half + 2) * mm)
        v = grain(light[max(0, cy - h) : cy + h, max(0, cx - h) : cx + h], 1 / mm)[int(2 * mm) : -int(2 * mm), int(2 * mm) : -int(2 * mm)]
        out.append(1.4826 * float(np.median(np.abs(v - np.median(v)))))
    return np.nanmedian(lips, 0), float(np.mean(out))


def grain_of(shots: list[dict]) -> float:
    """The contrast of the fine relief, averaged over the close-ups that show the face. Read from the pictures, because laying them on a sculpt smooths them."""
    got = [g[1] for s in shots if (g := lips_and_grain(Path(s["picture"]))) is not None]
    return float(np.mean(got)) if got else 0.0


def plain_colour(path: Path) -> np.ndarray | None:
    """The middle colour of forehead, cheeks and chin in one picture, linear, or nothing where no face is found."""
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB"))
    body, _ = figure(rgb)
    q = face(rgb, body)
    if q is None:
        print(f"{path}: no face found, left out")
        return None
    lin, r = to_linear(rgb), max(3, int(0.045 * np.linalg.norm(q[33] - q[263])))
    spots = {k: np.nanmedian(v, 0) for k, ids in SPOTS.items() if len(v := [spot(lin, q[i], r) for i in ids if 0 <= q[i, 0] < rgb.shape[1] and 0 <= q[i, 1] < rgb.shape[0] and body[int(q[i, 1]), int(q[i, 0])]]) >= 2}
    return np.exp(np.mean([np.log(np.maximum(v, 1e-4)) for k, v in spots.items() if k != "nose"], 0))


# Which joints carry each part of the body whose colour can be read from a picture of its own.
PARTS = {"neck": ("neck",), "chest": ("spine_3", "left_shoulder", "right_shoulder"), "upper arm": ("left_arm", "right_arm"), "forearm": ("left_elbow", "right_elbow"), "thigh": ("left_leg", "right_leg"),
         "shin": ("left_knee", "right_knee"), "foot": ("left_foot", "right_foot", "left_toe_base", "right_toe_base"), "back of hand": ()}


def part_colours(shots: list[dict], table: Table, cam: Camera) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """The colour of single parts of the body in pictures that show them well, in log light, and the correction for that picture's tint.

    An entry says what is to be seen and, if there is more than that, where: {"picture", "shows": "neck", "at": [[x, y, half a side], ...]}.
    The tint is read from the face in the same picture. Where there is none, it is left to whoever asks.
    """
    from PIL import Image

    out, seen = {}, {}
    for s in shots:
        path = s["picture"]
        if path not in seen:
            im = Image.open(path).convert("RGB")
            k = min(1.0, 2048 / max(im.size))
            rgb = np.asarray(im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS))
            q, tint = face(rgb, np.ones(rgb.shape[:2], bool)), None
            lin = to_linear(rgb)
            if q is not None:
                r = max(3, int(0.045 * np.linalg.norm(q[33] - q[263])))
                own = np.mean([np.log(np.nanmedian([spot(lin, q[i], r) for i in ids], 0)) for n, ids in SPOTS.items() if n != "nose"], 0)
                _, _, _, tint, _ = Person(table).fit(cam.develop(np.exp(own)), cam.exposure)
            seen[path] = (lin, figure(rgb)[0], k, tint)
        lin, body, k, tint = seen[path]
        where = np.ones(body.shape, bool) if "at" not in s else np.zeros(body.shape, bool)
        for x, y, half in s.get("at", ()):
            where[int((y - half) * k) : int((y + half) * k), int((x - half) * k) : int((x + half) * k)] = True
        v = lin[where & (body if "at" not in s else True)]
        c = lab_of_rgb(np.maximum(v, 1e-5))
        v = v[(strength(c) > 0.08) & (hue(c) > 0) & (hue(c) < 90)]
        y = v @ TO_Y  # glints and the darkest parts do not count
        out[s["shows"]] = np.log(np.maximum(cam.develop(np.median(v[(y > np.quantile(y, 0.35)) & (y < np.quantile(y, 0.85))], 0)), 1e-4)), tint
    return out


def measure(path: Path, log=print) -> dict:
    """Read every picture of a set. Nothing here knows whose set it is."""
    from PIL import Image

    out = {}
    for name, f in pictures(path).items():
        rgb = np.asarray(Image.open(f).convert("RGB"))
        body, back = figure(rgb)
        lin = to_linear(rgb)
        y = lin @ TO_Y
        q = lin[body]
        lum = y[body]
        keep = (lum > np.quantile(lum, 0.3)) & (lum < np.quantile(lum, 0.8))
        row = {"backdrop": np.round(back).astype(int).tolist(), "figure": np.median(q[keep], 0).tolist(), "blown_pct": round(100 * float((rgb[body].min(1) >= 250).mean()), 2)}
        p = face(rgb, body) if not name.startswith("back") else None
        if p is not None:
            r = max(3, int(0.045 * np.linalg.norm(p[33] - p[263])))
            row["face"] = {}
            for k, ids in SPOTS.items():
                v = [spot(lin, p[i], r) for i in ids if 0 <= p[i, 0] < rgb.shape[1] and 0 <= p[i, 1] < rgb.shape[0] and body[int(p[i, 1]), int(p[i, 0])]]
                if len(v) >= 2:
                    row["face"][k] = np.nanmedian(v, 0).tolist()
        out[name] = row
    return out


def face_colour(rows: dict) -> tuple[np.ndarray | None, dict]:
    """One colour for the face, from forehead, cheeks and chin of the pictures that show it from the front."""
    ahead = [v["face"] for k, v in rows.items() if k in ("front", "front_east", "front_west") and v.get("face")] or [v["face"] for v in rows.values() if v.get("face")]
    if not ahead:
        return None, {}
    where = {k: np.median([f[k] for f in ahead if k in f], 0) for k in SPOTS if any(k in f for f in ahead)}
    return np.exp(np.mean([np.log(np.maximum(v, 1e-4)) for k, v in where.items() if k != "nose"], 0)), where


def verdict(t: Table, rows: dict, cam: Camera) -> dict:
    """Compare a set with measured people. Lists every reason, and says what single correction would help."""
    describe = lambda c: dict(zip(("L", "strength", "hue"), np.round([lab_of_rgb(c)[0], strength(lab_of_rgb(c)), hue(lab_of_rgb(c))], 3).tolist()))
    skin, where = face_colour(rows)
    if skin is None:
        return {"verdict": "unknown", "why": ["no face was found in any picture"]}
    scene = cam.develop(skin)
    misfit, m, b, tint, k = Person(t).fit(scene, cam.exposure)
    real = t(m, b)[0] + GLOSS
    h, s = float(hue(lab_of_rgb(scene))), float(strength(lab_of_rgb(scene)))
    figures = {n: float(hue(lab_of_rgb(cam.develop(np.array(v["figure"]))))) for n, v in rows.items()}
    spread = max(figures.values()) - min(figures.values())
    off = float(np.linalg.norm(lab_of_rgb(real * ((scene @ TO_Y) / (real @ TO_Y)))[1:] - lab_of_rgb(scene)[1:]))
    rep: dict = {"why": [], "face_in_the_picture": describe(skin), "face": describe(scene), "person": {"melanin_pct": round(100 * float(np.exp(m)), 2), "blood_pct": round(100 * float(np.exp(b)), 2), "colour": describe(real)},
                 "tint_to_remove": np.round(np.exp(tint), 4).tolist(), "tint_dE": round(off, 1), "exposure": round(float(np.exp(k)), 2), "spots": {n: describe(cam.develop(v)) for n, v in where.items()},
                 "figure_hue_by_view": {n: round(v, 1) for n, v in figures.items()}, "views_disagree_by_deg": round(spread, 1)}
    low = min(v[2][0] for v in FACES.values())
    bad = warn = 0
    if h < low:
        bad += 1
        rep["why"].append(f"too pink: the face has hue {h:.1f} degrees; the lowest of 188 measured faces was {low:.1f}, and most lie between 50 and 60")
    elif h < low + 4:
        warn += 1
        rep["why"].append(f"on the pink side: the face has hue {h:.1f} degrees; the lowest of 188 measured faces was {low:.1f}")
    elif h > 70:
        bad += 1
        rep["why"].append(f"too yellow: the face has hue {h:.0f} degrees; the highest of 188 measured faces was 64")
    if s > 0.46:
        warn += 1
        rep["why"].append(f"too strong a colour ({s:.2f}; measured faces reach 0.41)")
    if off > 5:
        bad += 1
        rep["why"].append(f"the pictures are tinted: real skin nearest to this face is {off:.0f} away in colour (2 to 3 shows side by side)")
    elif off > 2.5:
        warn += 1
        rep["why"].append(f"slightly tinted: real skin nearest to this face is {off:.1f} away in colour")
    if spread > 14:
        bad += 1
        rep["why"].append(f"the pictures disagree on the skin's hue by {spread:.0f} degrees: " + ", ".join(f"{n} {v:.0f}" for n, v in sorted(figures.items(), key=lambda q: q[1])))
    elif spread > 8:
        warn += 1
        rep["why"].append(f"the skin's hue drifts by {spread:.0f} degrees between pictures: " + ", ".join(f"{n} {v:.0f}" for n, v in sorted(figures.items(), key=lambda q: q[1])))
    blown = {n: v["blown_pct"] for n, v in rows.items() if v["blown_pct"] > 1.5}
    if blown:
        warn += 1
        rep["why"].append("skin burnt out to white in " + ", ".join(f"{n} ({v:.0f}%)" for n, v in blown.items()))
    # One factor per colour can repair an even tint, not pictures that disagree.
    rep["verdict"] = "redo" if spread > 14 else "tinted" if bad else "usable" if warn else "good"
    rep["meaning"] = {"redo": "make the pictures again", "tinted": "the bake can take an even tint out, but better pictures give better skin", "usable": "build on it, knowing this", "good": "build on it"}[rep["verdict"]]
    return rep


def check(path: Path, out: Path | None = None) -> dict:
    rows = measure(path)
    rep = verdict(Table(), rows, Camera.load())
    rep["pictures"] = len(rows)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=1))
    return rep


# ---------------------------------------------------------------- the shared body: what is true of every character
# Shine by region, measured on 149 faces (Weyrich 2006, figure 15): how much, relative to a clean surface of index 1.4, and how rough.
SHINE = {"forehead": (0.271, 0.267), "nose": (0.305, 0.234), "cheek": (0.233, 0.273), "chin": (0.228, 0.288), "beard": (0.205, 0.281), "moustache": (0.247, 0.300), "eyelid": (0.290, 0.262), "brow": (0.300, 0.277), "lip": (0.285, 0.285)}
BODY_SHINE = (0.20, 0.30)  # not measured anywhere I know of; drier than a cheek
# Palms and soles stay pale on everybody: a palm holds this much melanin, in percent, times the owner's own to that power. Fitted to the back
# and the palm of four pictured people, 1 to 34% melanin (palms 1.2, 0.7, 2.4, 3.5%). Palms are known to have about a fifth of the pigment cells.
PALM = (0.89, 0.39)


def palm_shift(m: float) -> float:
    """What to add to a person's log melanin on palms and soles."""
    return float(np.log(PALM[0] / 100) + PALM[1] * (m + np.log(100)) - m)


class Body:
    """The body model with the fields that belong to its shape rather than to a person. Worked out once, valid for all."""

    def __init__(self):
        from .model import Skin

        self.skin = k = Skin()
        g = {n: np.asarray(v) > 0.5 for n, v in k.groups.items() if np.asarray(v).ndim == 1}
        self.x, n = k.v0.numpy().astype(np.float64), len(k.index)
        from ..sparse_multires import compute_vertex_normals

        self.n = compute_vertex_normals(self.x, k.tris)
        both = lambda name: g["left_" + name] | g["right_" + name]
        self.lip, self.brow, self.hidden = g["upper_lip"] | g["lower_lip"], both("brow_region"), np.asarray(k.cavity)
        self.face = {"forehead": g["forehead_region"], "cheek": both("cheek_region") | both("infraorbital_region") | both("zygomatic_region"), "nose": g["nose_region"], "chin": g["chin_region"], "eyelid": both("orbital_region"),
                     "moustache": g["upper_lip_region"] & ~self.lip, "beard": both("parotid_region") | (g["lower_lip_region"] & ~self.lip), "brow": self.brow | g["middle_brow_region"], "lip": self.lip}
        self.ears, self.socket = g["ears"], g["eye_sockets"]
        import scipy.sparse as sp

        e = np.vstack([k.quads[:, [i, (i + 1) % 4]] for i in range(4)])
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
        self.near = ((A + A.T) > 0).astype(np.float64).tocsr()
        self.near.setdiag(1)
        weight = lambda names: (k.lbs_w * sum((k.lbs_idx == k.joint[m]) for m in names)).sum(1).numpy()
        self.hand = weight([m for m in k.names if "_hand" in m])
        self.foot = weight([m for m in k.names if m.endswith(("_foot", "_toe_base"))])
        self.palms = self._palms()
        self._fields()

    def spread(self, f: np.ndarray, w: np.ndarray, rounds: int) -> np.ndarray:
        """Blur a field over the surface; places with no weight take their neighbours' value."""
        f = f.reshape(len(f), -1).astype(np.float64)
        a, b = f * w[:, None], w.astype(np.float64)[:, None].copy()
        for _ in range(rounds):
            a, b = self.near @ a, self.near @ b
            s = np.maximum(b, 1e-30)
            a, b = a / s * np.minimum(s, 1), np.minimum(s, 1)
        return (a / np.maximum(b, 1e-12)).squeeze()

    def nostrils(self, x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """The two pits in the nose: their points, and how deep each lies, 0 at the rim and 1 from 4 mm in."""
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        v, nose = np.flatnonzero(self.hidden), x[self.face["nose"]].mean(0)
        count, part = connected_components(self.near[v][:, v], directed=False)
        out = []
        for i in range(count):
            mine = v[part == i]
            if np.ptp(x[mine], 0).max() < 0.02 and np.linalg.norm(x[mine].mean(0) - nose) < 0.035:
                edge = np.flatnonzero(np.asarray(self.near[mine].sum(0)).ravel() * ~self.hidden)
                d = cKDTree(x[edge]).query(x[mine])[0] * 1000
                out.append((mine, np.clip(d / 4, 0, 1) ** 0.5))
        return out

    def _palms(self) -> np.ndarray:
        k, j = self.skin, self.skin.j0.numpy()
        out = np.zeros(len(self.x))
        for side in ("left", "right"):
            at = lambda f, i: j[k.joint[f"{side}_hand_{f}_{i}"]]
            wrist = j[k.joint[f"{side}_hand"]]
            up = np.cross(at("index", 1) - wrist, at("pinky", 1) - wrist)
            up /= np.linalg.norm(up)
            palm = np.sign((at("thumb", 4) - wrist) @ up) * up  # the thumb lies on the palm's side of the other fingers
            mine = (self.x[:, 0] > 0) == (wrist[0] > 0)
            out = np.maximum(out, np.where(mine, self.hand * np.clip((self.n @ palm + 0.05) / 0.45, 0, 1), 0))
        low = np.clip((0.028 - self.x[:, 1]) / 0.012, 0, 1) * np.clip((-self.n[:, 1] + 0.1) / 0.5, 0, 1)
        return self.spread(np.maximum(out, self.foot * low), np.ones(len(self.x)), 2)

    def _fields(self) -> None:
        n = len(self.x)
        rows = json.loads((HOME / "model.json").read_text())["sites"]
        site = lambda what: {s: float(np.mean([np.log(r[what] / 100) for r in rows if r["site"] == s])) for s in SITES}
        blood, mel = site("blood_pct"), site("melanin_pct")
        face = 0.5 * (mel["forehead"] + mel["cheek"])
        # What to expect of the body before its pictures are read: one skin with the face, halfway to the inner arm, which is the palest and has least blood.
        half = lambda f: 0.5 * f["inner arm"] + 0.25 * (f["forehead"] + f["cheek"])
        known, b, m = np.zeros(n), np.full(n, half(blood)), np.full(n, half(mel) - face)
        for name, s in (("forehead", "forehead"), ("cheek", "cheek"), ("nose", "cheek"), ("chin", "cheek")):
            f = self.face[name]
            known[f], b[f], m[f] = 1, blood[s], mel[s] - face
        for f in (self.hand > 0.6, self.foot > 0.6):
            known[f], b[f], m[f] = 1, 0.5 * (blood["back of hand"] + blood["cheek"]), mel["back of hand"] - face
        head = np.asarray(self.skin.groups["head"]) > 0.5
        rest = ~head & (self.hand < 0.05) & (self.foot < 0.05) & ~(np.asarray(self.skin.groups["left_forearm"]) > 0.5) & ~(np.asarray(self.skin.groups["right_forearm"]) > 0.5)
        known[rest] = 1
        q = self.spread(np.column_stack([b, m]), known, 60)
        self.blood, self.melanin = q[:, 0], q[:, 1]
        self.blood += self.palms * (blood["cheek"] - self.blood)
        # The pads of fingers and toes have the most blood of all skin: some five units redder (Lab) than the palm beside them in photographs of hands.
        k = self.skin
        ends = [j for j in k.names if ("_hand_" in j and j.rsplit("_", 1)[-1] in ("3", "4")) or "toe" in j]
        tip = (k.lbs_w * sum((k.lbs_idx == k.joint[j]) for j in ends)).sum(1).numpy() if ends else np.zeros(n)
        self.blood += 0.45 * self.spread(np.clip(tip, 0, 1) * np.clip(self.palms, 0, 1), np.ones(n), 1)
        shine, w = np.tile(BODY_SHINE, (n, 1)), np.zeros(n)
        for name, v in SHINE.items():
            shine[self.face[name]], w[self.face[name]] = v, 1
        w[rest] = 1
        self.shine = self.spread(self.spread(shine, w, 40), np.ones(n), 4)
        oily = self.spread((self.face["nose"] | self.face["forehead"]) * 1.0 + 0.75 * self.face["chin"] + 0.65 * self.face["cheek"] + 0.4 * self.face["eyelid"], np.ones(n), 5)
        self.pore = np.clip(oily, 0.25, 1) * (1 - self.palms) * (1 - self.spread(self.lip * 1.0, np.ones(n), 1))
        self.fuzz = np.clip(0.45 + 0.55 * self.spread((self.face["cheek"] | self.face["beard"] | self.ears) * 1.0, np.ones(n), 5), 0, 1) * (1 - self.palms) * (1 - self.spread(self.lip * 1.0, np.ones(n), 1))

    def paint(self, values: np.ndarray, size: int, fill: bool = True) -> np.ndarray:
        """Any per-point values as a picture in the shared texture layout, row 0 at the top."""
        rc, q, w = self.texels(size)
        v = values.reshape(len(values), -1)
        img = np.zeros((size, size, v.shape[1]), np.float32)
        img[rc[:, 0], rc[:, 1]] = np.einsum("nk,nkc->nc", w, v[self.skin.quads[q]])
        if fill:
            from .texture import fill as grow

            known = np.zeros((size, size), bool)
            known[rc[:, 0], rc[:, 1]] = True
            img = np.concatenate([grow(np.repeat(img[..., i : i + 1], 3, 2), known, size)[..., :1] for i in range(v.shape[1])], 2)
        return img

    @cache
    def texels(self, size: int):
        from .texture import atlas

        ad = self.skin.adapter
        uv = np.asarray(ad.quad_uvs_raw)[(ad.vertex_groups["skin"] > 0.5)[ad.quads].all(1)].astype(np.float64)
        self.uv = uv
        return atlas(self.skin.quads, uv, size)


def save_picture(img: np.ndarray, path: Path, exact: bool = False, alpha: int = 90) -> None:
    """WebP: a fortieth to a quarter of the size of a PNG. Not `exact` it keeps differences between the colours at half the resolution. Melanin and blood are such colours: of their pattern at a
    third of a millimetre that left a third and a half, at two thirds of one two thirds and four fifths (workspace/studies/skin/tools/saved.py), and everything after had to be made stronger."""
    from PIL import Image

    how = {"lossless": True, "quality": 100} if exact else {"quality": 95, "alpha_quality": alpha}
    new = path.with_name(f"{path.stem}.new{path.suffix}")  # somebody may be looking at the page meanwhile, and would be given half a file
    Image.fromarray(img).save(new, "WEBP", method=6, exact=True, **how)
    new.replace(path)


def write_shared(body: Body, size: int = 512) -> dict:
    """Shine, pores, fuzz, palms, lips and where a blush shows, in the shared layout: one small file for all characters."""
    n, k = len(body.x), body.skin
    # A blush fills the cheeks and ears first, then the rest of the face, and fades out over neck and upper chest.
    blush = 1.0 * (body.face["cheek"] | body.ears) + 0.55 * (body.face["nose"] | body.face["forehead"]) + 0.45 * (body.face["chin"] | body.face["beard"])
    neck = (k.lbs_w * (k.lbs_idx == k.joint["neck"])).sum(1).numpy()
    blush = body.spread(np.maximum(blush, 0.45 * neck), np.ones(n), 8) * (1 - body.palms)
    # Of the eye sockets only the rim of the lids is ever seen, and that is skin.
    lining, shine = (body.hidden & ~body.socket) * 1.0, body.shine[:, 0].copy()
    for v, deep in body.nostrils(body.x):
        lining[v] = 0  # skin like any other, only dark
        shine[v] *= 1 - 0.97 * deep  # no light gets in there to be mirrored
    f = np.column_stack([body.shine[:, 1] / 0.5, shine / 0.5, body.pore, body.palms, body.fuzz, body.spread(body.lip * 1.0, np.ones(n), 1), lining, np.clip(blush, 0, 1)])
    img = np.clip(body.paint(f, size) * 255 + 0.5, 0, 255).astype(np.uint8)
    save_picture(np.concatenate([img[..., :4], img[..., 4:]]), HOME / "shared.webp", exact=True)
    return {"file": "shared.webp", "size": size, "layers": 2, "palm_melanin": PALM, "channels": ["roughness / 0.5", "shine / 0.5", "pores", "palm or sole", "fuzz", "lip", "lining", "blush"]}


def write_micro(size: int = 128, period: float = 8.0, keep: Path | None = None) -> dict:
    """The finest relief of skin as a block that repeats in space, 8 mm to a side: any surface cut through it shows plates, lines and pores.

    Measured in millimetres on the resting body it needs no texture layout, so it has no seams and does not stretch where the layout does.
    Red: height of the plates between fine lines. Green: depth of pores. Blue and alpha: two soft noises for uneven colour.

    Only the scattered points it grows from are stored, 98 KB. web/lab/skin/micro.js grows the 8 MB from them on the graphics card with the
    arithmetic below, and what is said here about the block (its slopes, its range) is worked out on the same points.
    """
    rng = np.random.default_rng(11)
    store: list[np.ndarray] = []

    def seeds(*shape: int) -> tuple[int, np.ndarray]:
        """Random numbers of one byte each, and where in the file they start, counted in fours."""
        v = rng.integers(0, 256, shape, dtype=np.uint8)
        at = sum(len(a) for a in store) // 4
        store.append(np.pad(v.ravel(), (0, -v.size % 4)))
        return at, v.astype(np.float32) / 255

    g = (np.arange(size) + 0.5) / size
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    at = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)

    def noise(first: int, octaves: int, most: float = 1.0):
        """Soft uneven values, spread evenly about zero, that repeat with the block. Also what a shader needs for the same: start, cells, mean, weight."""
        parts, told, amp = [], [], 1.0
        for o in range(octaves):
            n = first * 2**o
            start, v = seeds(n, n, n)
            q = at * n
            i = np.floor(q).astype(np.int32)
            f = q - i
            f = f * f * (3 - 2 * f)
            s = np.zeros(len(at), np.float32)
            for dz in (0, 1):
                for dy in (0, 1):
                    for dx in (0, 1):
                        w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                        s += w * v[(i[:, 2] + dz) % n, (i[:, 1] + dy) % n, (i[:, 0] + dx) % n]
            told.append([start, n, float(s.mean()), float(amp / s.std())])
            parts.append((s - s.mean()) * amp / s.std())
            amp *= 0.6
        out = sum(parts)
        k = most / float(out.std())
        return out * k, [[a, n, round(m, 5), round(w * k, 5)] for a, n, m, w in told]

    # Nothing in skin is straight: every outline is bent by a few tenths of a millimetre.
    waves = [noise(5, 2, 0.11 / period) for _ in range(3)]
    bent = at + np.column_stack([w for w, _ in waves])

    def around(cells: int, v: np.ndarray, jitter: float):
        """The 27 scattered points near each place: how far, in cells, and the number that belongs to the point."""
        p = bent * cells
        i = np.floor(p).astype(np.int32)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    c = i + np.array([dx, dy, dz], np.int32)
                    s = v[c[:, 2] % cells, c[:, 1] % cells, c[:, 0] % cells]
                    yield np.sqrt((((c + 0.5 + (s[:, :3] - 0.5) * jitter) - p) ** 2).sum(1)), s[:, 3]

    def plates(cells: int, wide: float):
        """Low cushions with lines between them; some lines run deep, others all but vanish."""
        start, v = seeds(cells, cells, cells, 4)
        d1, d2 = np.full(len(at), 9.0, np.float32), np.full(len(at), 9.0, np.float32)
        r1, r2 = np.zeros(len(at), np.float32), np.zeros(len(at), np.float32)
        for d, s in around(cells, v, 0.95):
            a, b = d < d1, (d >= d1) & (d < d2)
            d2, r2 = np.where(a, d1, np.where(b, d, d2)), np.where(a, r1, np.where(b, s, r2))
            d1, r1 = np.where(a, d, d1), np.where(a, s, r1)
        deep = 0.08 + 0.92 * ((r1 + r2) / 2) ** 1.6 * 1.5
        line = np.exp(-(((d2 - d1) * period / cells / (wide * (0.7 + 0.6 * r2))) ** 1.25)) * np.clip(deep, 0, 1)
        return 1 - line - 0.30 * d1**2 - 0.10 * (r1 - 0.5), [start, cells, wide]

    (big, one), (small, two) = plates(10, 0.15), plates(23, 0.075)
    height = 0.62 * big + 0.38 * small
    pits, cells = np.zeros(len(at), np.float32), 9
    start, v = seeds(cells, cells, cells, 4)
    for d, s in around(cells, v, 0.9):
        d = d * period / cells / (0.12 + 0.23 * s**2)
        # A wide shallow dimple with the opening in its middle.
        pits = np.maximum(pits, (0.42 * np.exp(-0.55 * d**2) + 0.58 * np.exp(-3.2 * d**2)) * (0.45 + 0.55 * np.modf(s * 17)[0]))
    soft = [noise(3, 3, 0.17), noise(8, 3, 0.17)]

    lo, hi = np.quantile(height, [0.001, 0.999])
    img = np.clip(np.stack([(height - lo) / (hi - lo), pits, 0.5 + soft[0][0], 0.5 + soft[1][0]], -1), 0, 1)
    raw = np.concatenate(store)
    np.pad(raw, (0, -len(raw) % 1024)).tofile(HOME / "micro.bin")
    # Roughness this relief stands for once it is too small to see: mean square slope per unit of height in millimetres.
    slope = lambda v: float(sum((np.diff(v.reshape(size, size, size), axis=a) ** 2).mean() for a in range(3)) * (size / period) ** 2 * 2 / 3)
    if keep:  # to check the graphics card's against
        np.save(keep, (img * 255 + 0.5).astype(np.uint8).reshape(size, size, size, 4))
    return {
        "file": "micro.bin", "size": size, "period_mm": period, "slope2_lines_per_mm2": round(slope(img[..., 0]), 1), "slope2_pores_per_mm2": round(slope(img[..., 1]), 1), "pores_per_cm2_in_a_cut": round(100 * float(cells**3 / period**3 * 2 * (0.12 + 0.23 / 3)), 0),
        "waves": [w for _, w in waves], "plates": [one, two], "pits": [start, cells], "soft": [w for _, w in soft], "range": [round(float(lo), 5), round(float(hi), 5)],
    }


# ---------------------------------------------------------------- one person
def shade_colour(skin_rgb: np.ndarray) -> np.ndarray:
    """How strongly each colour falls off in a hollow, for skin of this colour.

    Light in a hollow has met skin more than once. What is hidden of the sky, a, is partly given back as light already coloured by skin,
    so red falls by a(1 - r) where blue falls by a(1 - b): shade on pale skin is itself brown, and on very dark skin it is grey.
    """
    q = 1 - np.clip(skin_rgb, 0, 0.9)
    return q / q.mean(-1, keepdims=True)


def shaded(more: np.ndarray) -> np.ndarray:
    """1 where a place is darker than its skin should be, so that shade is the thing to look for; 0 where it is lighter, which is a glint, and white."""
    return np.clip(0.5 - more / 0.16, 0, 1)


# How far the colours of the ten views can be trusted, in log light. The skin's hue drifts by 4 to 13 degrees between the pictures of a set, which on
# pale skin is one or two hundredths. Checked against other pictures that show face and arms in the same light: there arms are 1 to 6 degrees yellower
# than the cheeks and foreheads of these two people. At 0.04 the model's average person won, and arms came out 12 degrees yellower than the face.
VIEW_NOISE = 0.02


def solve_points(table: Table, seen: np.ndarray, trust: np.ndarray, m0: np.ndarray, b0: np.ndarray, k0, sd=(0.30, 0.30, 0.40), noise: float = 0.04, hollow=1.0, mirrored: float = 0.0, shine: float = 0.0) -> np.ndarray:
    """Melanin, blood and leftover light at every point, each weighed against what is known of that region.

    Light moves all three colours alike, shade by the colour of skin, melanin and blood each in their own way, so three colours tell them apart.
    The fourth column is the white light that the surface mirrors beyond the usual, see `mirrored`.
    `hollow` says where darkness can be such shade. On an arm that merely turns away from the lamp it is not: that darkness has no colour.
    `mirrored` is how much the share of white light the surface mirrors may differ from place to place, `shine` what is expected of it beyond the
    usual. It washes colour out without turning it.
    """
    q = np.column_stack([m0, b0, np.broadcast_to(k0, len(m0)), np.full(len(m0), shine)])
    trust = np.asarray(trust, float)  # one for each place, or one for each of its three colours
    prior, w = q.copy(), np.maximum(trust if trust.ndim > 1 else trust[:, None], 1e-4) / noise**2
    h, sd = 0.12, np.column_stack([np.broadcast_to(np.asarray(sd, float), (len(q), 3)), np.maximum(np.broadcast_to(np.asarray(mirrored, float), len(q)), 1e-6)])
    dark = (shaded((seen - np.log(table(m0, b0) + GLOSS)) @ TO_Y) * hollow)[:, None]

    def look(q):
        c = table(np.clip(q[:, 0], table.m[0], table.m[-1]), np.clip(q[:, 1], table.b[0], table.b[-1]))
        return c + GLOSS + q[:, 3:], 1 + dark * (shade_colour(c) - 1)

    for _ in range(10):
        f, axis = look(q)
        J = np.stack([(np.log(look(q + [h, 0, 0, 0])[0]) - np.log(look(q - [h, 0, 0, 0])[0])) / (2 * h), (np.log(look(q + [0, h, 0, 0])[0]) - np.log(look(q - [0, h, 0, 0])[0])) / (2 * h), axis, 1 / f], -1)
        A = np.einsum("nci,ncj->nij", J * w[..., None], J) + np.eye(4) / np.square(sd)[:, None, :]
        g = np.einsum("nci,nc->ni", J * w[..., None], seen - np.log(f) - axis * q[:, 2:3]) + (prior - q) / np.square(sd)
        q = q + np.clip(np.linalg.solve(A, g[..., None])[..., 0], -0.5, 0.5)
        q[:, 3] = np.maximum(q[:, 3], -0.5 * GLOSS)
    return q


def rays_at(x: np.ndarray, quads: np.ndarray):
    """A function that says where rays first meet this body: which quad (-1: none within `far`), and how far away. Blender's search tree, or Embree's where
    there is no Blender (pip install embreex)."""
    try:
        import bpy  # noqa: F401  (provides mathutils)
        from mathutils.bvhtree import BVHTree
    except ImportError:
        from embreex.mesh_construction import TriangleMesh
        from embreex.rtcore_scene import EmbreeScene

        scene = EmbreeScene()
        TriangleMesh(scene, x[np.stack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], 1).reshape(-1, 3)].astype(np.float32))

        def cast(at, way, far):
            got = scene.run(np.ascontiguousarray(at, np.float32), np.ascontiguousarray(way, np.float32), dists=np.full(len(at), far, np.float32), output=True)
            return np.where(got["primID"] >= 0, got["primID"] // 2, -1), got["tfar"].astype(np.float64)

        return cast
    tree = BVHTree.FromPolygons([tuple(v) for v in x.tolist()], quads.tolist())

    def cast(at, way, far):
        got = [tree.ray_cast(a, d, far) for a, d in zip(at.tolist(), way.tolist())]
        return np.array([-1 if h[2] is None else h[2] for h in got]), np.array([far if h[3] is None else h[3] for h in got])

    return cast


def open_sky(body: Body, x: np.ndarray, rays: int = 48, far: float = 0.25) -> np.ndarray:
    """How much of the sky the body itself leaves open at each point, counted the way light arrives: 1 on a forehead, a tenth deep in a fold."""
    from ..sparse_multires import compute_vertex_normals

    n, cast = compute_vertex_normals(x, body.skin.tris), rays_at(x, body.skin.quads)
    i = np.arange(rays) + 0.5
    r, a = np.sqrt(i / rays), i * 2.399963
    side = np.cross(n, np.where(np.abs(n[:, 1:2]) < 0.9, [[0.0, 1, 0]], [[1.0, 0, 0]]))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up, out = np.cross(n, side), np.zeros(len(x))
    for v in np.array_split(np.flatnonzero(~body.hidden), 40):
        t = a[None] + v[:, None] * 0.7  # turned a little from point to point, so that what the few rays miss does not line up
        d = side[v][:, None] * (r * np.cos(t))[..., None] + up[v][:, None] * (r * np.sin(t))[..., None] + n[v][:, None] * np.sqrt(1 - r**2)[None, :, None]
        met, _ = cast(np.repeat(x[v] + n[v] * 4e-4, rays, 0), d.reshape(-1, 3), far)
        out[v] = (met < 0).reshape(-1, rays).mean(1)
    return body.spread(out, (~body.hidden) + 1e-9, 1)


def hollow_shade(open_: np.ndarray, albedo: float) -> np.ndarray:
    """Log light lost where only this much of the sky is seen and the rest is skin that gives part of its light back."""
    a = np.clip(open_, 0.04, 1)
    return np.log(a / (1 - albedo * (1 - a)))


def shade_share(dark: np.ndarray, hollow: np.ndarray, w: np.ndarray) -> float:
    """How strongly hollows darken a person's own pictures: 1 under an even sky, less when light was aimed into them or already taken out."""
    A = np.column_stack([hollow, np.ones(len(hollow))]) * w[:, None]
    for _ in range(4):  # a few passes, so that brows, freckles and glints do not decide
        q = np.linalg.solve(A.T @ np.column_stack([hollow, np.ones(len(hollow))]), A.T @ dark)
        e = dark - hollow * q[0] - q[1]
        A = np.column_stack([hollow, np.ones(len(hollow))]) * (w / (1 + (e / 0.08) ** 2))[:, None]
    return float(np.clip(q[0], 0, 1.3))


EAR_SHELL = (2.1, 9.0, 0.55)  # mm of skin that let as much light through as the thin outer part of an ear; how far in from its free edge that part reaches; how fast it thickens then


def ear_shell(body: Body, x: np.ndarray, most: float = 16.0) -> np.ndarray:
    """How thick the ear is at each of its points. Anatomy, not a measurement of this person: sculpts made from pictures have ears without a back."""
    from scipy.spatial import ConvexHull, cKDTree

    out, rim = np.full(len(x), most), (body.near @ (~body.ears * 1.0) > 0) & body.ears
    for side in (-1, 1):
        v = np.flatnonzero(body.ears & ~body.hidden & (x[:, 0] * side > 0))
        p = x[v][:, 1:] * 1000  # up and forward, in mm
        hull = ConvexHull(p)
        free = hull.equations[hull.equations[:, 1] < 0.5]  # an ear hangs on by its front edge
        inside = -(p @ free[:, :2].T + free[:, 2]).max(1)
        # Where it grows out of the cheek it is as thick as the head.
        root = v[rim[v] & (x[v, 2] > x[v, 2].mean())]
        off = cKDTree(x[root]).query(x[v])[0] * 1000
        out[v] = np.minimum(most, EAR_SHELL[0] + EAR_SHELL[2] * np.maximum(inside - EAR_SHELL[1], 0) + 14 * np.clip(1 - off / 9, 0, 1) ** 1.5)
    return out


def layout_scale(body: Body, x: np.ndarray) -> np.ndarray:
    """How many millimetres of skin the whole width of the layout would cover, at each point of the mesh."""
    body.texels(256)  # it learns its layout there
    k, uv = body.skin, body.uv
    a3 = 0.5 * np.linalg.norm(np.cross(x[k.quads[:, 2]] - x[k.quads[:, 0]], x[k.quads[:, 3]] - x[k.quads[:, 1]]), axis=1)
    d1, d2 = uv[:, 2] - uv[:, 0], uv[:, 3] - uv[:, 1]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    scale = 1000 * np.sqrt(a3 / np.maximum(a2, 1e-12))
    total, share = np.bincount(k.quads.ravel(), np.repeat(np.log(np.maximum(scale, 1e-6)) * a3, 4), len(x)), np.bincount(k.quads.ravel(), np.repeat(a3, 4), len(x))
    return np.exp(body.spread(total / np.maximum(share, 1e-12), (share > 0) + 1e-9, 2))


def thin_parts(body: Body, x: np.ndarray, size: int = 512, most: float = 16.0) -> np.ndarray:
    """For each texel: where light that enters here comes out on the other side, how thick the body is between, and millimetres per texture unit."""
    from ..sparse_multires import compute_vertex_normals

    k = body.skin
    n, cast = compute_vertex_normals(x, k.tris), rays_at(x, k.quads)
    thick, i = np.full(len(x), most), np.flatnonzero(~body.hidden & (body.lip < 0.1))
    met, far = cast(x[i] - n[i] * 3e-4, -n[i], most / 1000)
    # Nothing on a body but an ear is thinner than two millimetres. A ray that comes out sooner has grazed a crease.
    good = (met >= 0) & (far > 1.7e-3) & (np.einsum("nc,nc->n", n[k.quads[met]].mean(1), n[i]) < 0.1)
    thick[i[good]] = far[good] * 1000 + 0.3
    slim = np.exp(body.spread(np.log(thick), np.ones(len(x)), 2))
    shell, slim = ear_shell(body, x), np.where(body.ears, most, slim)  # an ear's own depth in the sculpt says nothing
    slim = np.where(shell < most, shell, slim)
    rc, q, w = body.texels(size)
    corner = k.quads[q]
    t, of_ear = np.einsum("nk,nk->n", w, slim[corner]), (shell[corner] < most).any(1)
    P, N = np.einsum("nk,nkc->nc", w, x[corner]), np.einsum("nk,nkc->nc", w, n[corner])
    uv = body.uv
    # Texture scale: how many millimetres one whole texture width would cover here.
    scale = layout_scale(body, x)
    out = np.zeros((size, size, 4), np.float32)
    out[..., 2] = most
    at, ex, missed = np.flatnonzero(t < most * 0.9), np.zeros((len(q), 2)), np.zeros(len(q), bool)
    ear = of_ear[at]
    # What comes through an ear fell on its rear edge: look for that from behind. The rear edge itself is lit straight on, so there the light from within fades out.
    back = np.column_stack([0.35 * np.sign(P[at, 0]), np.zeros(len(at)), np.full(len(at), -0.94)])
    t[at] = np.where(ear, np.minimum(most, t[at] + 14 * np.clip((np.einsum("nc,nc->n", N[at], back) + 0.25) / 0.6, 0, 1) ** 2), t[at])
    start, way = np.where(ear[:, None], P[at] + back * 0.06, P[at] - N[at] * 5e-4), np.where(ear[:, None], -back, -N[at])
    met, far = np.full(len(at), -1), np.zeros(len(at))
    for on, reach in ((ear, 0.0605), (~ear, most / 1000)):
        if on.any():
            met[on], far[on] = cast(start[on], way[on], reach)
    missed[at] = (met < 0) & ear  # a ray that just slips past the rim: its neighbours know
    shut = ~missed[at] & ((met < 0) | body.hidden[k.quads[met]].any(1))  # no light waits in a closed mouth or behind the lids
    t[at[shut]] = most
    go = ~missed[at] & ~shut
    # Nearest corner blend is enough: what is read there is already blurred over millimetres.
    r = 1 / np.maximum(1e-6, np.linalg.norm(x[k.quads[met[go]]] - (start[go] + way[go] * far[go][:, None])[:, None], axis=2)) ** 2
    ex[at[go]] = np.einsum("nk,nkc->nc", r / r.sum(1, keepdims=True), uv[met[go]])
    out[rc[:, 0], rc[:, 1]] = np.column_stack([ex[:, 0], 1 - ex[:, 1], t, np.einsum("nk,nk->n", w, scale[corner])])
    from .texture import fill as grow

    # The map is read smoothly, so around every thin place the exit points carry on a little.
    slender = np.zeros((size, size), bool)
    slender[rc[at, 0], rc[at, 1]] = (t[at] < most * 0.9) & ~missed[at]
    from scipy.ndimage import binary_dilation

    out[..., :2] = grow(np.dstack([out[..., :2], out[..., :1]]), slender, size)[..., :2] * binary_dilation(slender, iterations=4)[..., None]
    known = np.zeros((size, size), bool)
    known[rc[:, 0], rc[:, 1]] = True
    out[..., 3] = grow(np.repeat(out[..., 3:], 3, 2), known, size)[..., 0]
    out[..., 2] = np.where(known, out[..., 2], most)
    # No finer than anybody could see, so that it packs well: a twentieth of a millimetre, and half a hundredth of the scale.
    return np.dstack([out[..., :2], np.round(out[..., 2] * 20) / 20, np.exp(np.round(np.log(out[..., 3]) * 200) / 200)])


# ---------------------------------------------------------------- close-ups of the face
FACE = (0.12, 0.09, 0.26)  # the part of the texture layout that holds the face: left, top, side. Its map is as large as the whole body's.


def light_reaching(x: np.ndarray, n: np.ndarray, tris: np.ndarray, middle: np.ndarray, wide: float, ways: np.ndarray, gives_back: float = 0.35) -> np.ndarray:
    """How much of the light from each direction reaches each point past everything that stands in its way (points x directions), and what
    the things in the way give back: skin, lit from the other side."""
    import cv2

    from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth

    A, px = np.maximum(n @ ways.T, 0) * (4 / len(ways)), 320
    back = (ways @ ways.T).argmin(1)
    out = np.zeros_like(A)
    for j, d in enumerate(ways):
        side = np.cross([0, 1, 0], d)
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-3 else np.array([1.0, 0, 0])
        c = CameraModel(cam_pos=middle + 2 * d, right=side, up=np.cross(d, side), fwd=-d, width=px, height=px, camera_mode="ortho", cx=px / 2, cy=px / 2, ortho_scale_m=wide)
        _, z = rasterize_triangle_id_and_depth(x, tris, c)
        q, far = c.project(x + 0.003 * n)
        z = np.where(np.isfinite(z) & (z > 0), z, 9.0).astype(np.float32)
        # The edge of a shadow from a source as wide as the step between directions: averaged over a few millimetres.
        free = np.mean([far < cv2.remap(z, (q[:, 0] + a).astype(np.float32)[None], (q[:, 1] + b).astype(np.float32)[None], cv2.INTER_NEAREST, borderValue=9.0)[0] + 0.004 for a, b in ((0, 0), (3, 1), (-1, 3), (-3, -1), (1, -3))], 0)
        out[:, j] += A[:, j] * free
        out[:, back[j]] += A[:, j] * (1 - free) * gives_back
    return out


def shading(picture_y: np.ndarray, skin_y: np.ndarray, sure: np.ndarray, reach: np.ndarray, ways: np.ndarray) -> tuple[np.ndarray, float]:
    """Light from each direction that makes skin of this lightness look as light as in the picture, found from many points. Smooth, never below nothing."""
    from scipy.optimize import lsq_linear
    from scipy.spatial import cKDTree

    near = cKDTree(ways).query(ways, k=7)[1][:, 1:]
    rows = np.repeat(np.arange(len(ways)), 6)
    S = np.zeros((len(rows), len(ways)))
    S[np.arange(len(rows)), rows], S[np.arange(len(rows)), near.ravel()] = 1, -1
    M, w = reach * skin_y[:, None], sure.copy()
    k = np.sqrt((M**2).sum(0).mean())
    for _ in range(6):
        Y = lsq_linear(np.vstack([M * w[:, None], 0.08 * k * S, 0.01 * k * np.eye(len(ways))]), np.concatenate([picture_y * w, np.zeros(len(S) + len(ways))]), bounds=(0, np.inf), max_iter=80).x
        rest = np.log(np.maximum(M @ Y, 1e-4) / np.maximum(picture_y, 1e-4))
        w = sure / (1 + (rest / 0.12) ** 2)
    return Y, float(np.median(np.abs(rest)))


def spread_ways(count: int) -> np.ndarray:
    """Directions spread evenly over the sphere."""
    y, a = 1 - 2 * (np.arange(count) + 0.5) / count, np.arange(count) * 2.399963
    return np.stack([np.sqrt(1 - y**2) * np.sin(a), y, np.sqrt(1 - y**2) * np.cos(a)], 1)


def light_in(picture: np.ndarray, known: np.ndarray, sure: np.ndarray, reach: np.ndarray, ways: np.ndarray, count: int = 4000) -> tuple[np.ndarray, str]:
    """Log light at every point of a picture, per colour, from the shape of the body and the lightness its skin has in the ten views.

    `picture` and `known` are scene light, `sure` says which points are plain skin that the picture shows. In shade skin is redder than its pigment,
    because light gets there through skin and off skin. How much, the picture itself says, and that is taken out as well.
    """
    lit = np.flatnonzero(sure > 0.3)
    lit = np.random.default_rng(0).choice(lit, min(count, len(lit)), replace=False)
    Y, off = shading(picture[lit] @ TO_Y, known[lit] @ TO_Y, sure[lit], reach[lit], ways)
    falls = np.log(np.maximum(reach @ Y, 1e-3))
    falls = np.clip(falls - np.median(falls[lit]), -1.6, 1.6)
    d = np.log(np.maximum(picture[lit], 1e-4)) - np.log(np.maximum(known[lit], 1e-4))
    d = d - (d @ TO_Y)[:, None]
    G, g = np.column_stack([np.ones(len(lit)), falls[lit]]), sure[lit].copy()
    for _ in range(8):
        tone = np.linalg.solve((G * g[:, None]).T @ G + np.diag([1e-6, 0.02 * g.sum()]), (G * g[:, None]).T @ d)
        g = sure[lit] / (1 + (np.linalg.norm(d - G @ tone, axis=1) / 0.05) ** 2)
    say = f"light found, {100 * off:.0f}% of the brightness unexplained, at half the light skin is {np.exp(-0.7 * (tone[1, 0] - tone[1, 1])):.2f} times as red against green"
    return falls[:, None] * (1 + tone[1:2]), say


def bare_face(rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Where a portrait shows skin rather than hair or cloth. The cheeks, forehead and nose say what this person's skin looks like."""
    import cv2

    s = min(1.0, 1024 / max(rgb.shape[:2]))
    small = cv2.GaussianBlur(cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype(np.float32) / 255
    lab_ = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    p, side = points * s, max(4, int(0.045 * np.ptp(points[:, 0]) * s))
    own = np.concatenate([lab_[int(y) - side : int(y) + side, int(x) - side : int(x) + side].reshape(-1, 3) for x, y in p[[50, 280, 151, 5]]])
    L0, a0, b0 = np.median(own, 0)
    chroma, turn = np.hypot(lab_[..., 1], lab_[..., 2]), np.degrees(np.arctan2(lab_[..., 2], lab_[..., 1]) - np.arctan2(b0, a0))
    like = (np.abs(turn) < 27) & (chroma > 0.4 * np.hypot(a0, b0)) & (chroma < 1.6 * np.hypot(a0, b0) + 4) & (lab_[..., 0] > 0.42 * L0)
    k, wide = max(3, side // 3 | 1), int(2.4 * side) | 1  # a parting is narrower than a forehead, so it goes
    like = cv2.morphologyEx(cv2.morphologyEx(like.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wide, wide)))
    _, which = cv2.connectedComponents(like)
    return cv2.resize((which == which[tuple(np.rint(p[5]).astype(int)[::-1])]).astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def close_ups(ws: Path, tag: str, pictures: list[dict], size: int = 2048, log=print) -> dict:
    """Large photographs of the head laid onto the sculpt.

    An entry names a picture and either the full-length view it was made from, with the square of it that it shows, {"picture", "view", "box": [left, top,
    side]}, or nothing more, {"picture", "portrait": true}: then its camera is found from the face, and hair and clothes are left out.
    The first entry says what colour the light was. Returns the face window of the layout as log light, already freed of differences between the pictures.
    """
    import cv2
    from PIL import Image

    from ..sparse_multires import compute_vertex_normals
    from .detail import Fine, _sample, pose_fine
    from .fit import State, _freeze, camera, through_lens
    from .model import Skin, load_views, raster
    from .texture import atlas, beside_eyes, cv2_sample, fine_uv

    cv2.setNumThreads(2)
    t0 = time.monotonic()
    mp, finder = _faces()

    def points(rgb):
        found = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).face_landmarks
        return np.array([[p.x * rgb.shape[1], p.y * rgb.shape[0]] for p in found[0]]) if found else None

    skin, st = Skin(), State.load(ws / tag / "surface.npz")
    fine, x = Fine(skin), np.load(ws / tag / "detail_rest.npy")
    uv = fine_uv(skin, fine)
    left, top, side = FACE
    at = np.stack([(uv[..., 0] - left) / side, 1 - ((1 - uv[..., 1]) - top) / side], -1)
    mine = ((at > -0.02) & (at < 1.02)).all((1, 2))
    quads = fine.quads[mine]
    rc, q, w = atlas(quads, at[mine], size)
    corner = quads[q]
    lerp = lambda a: np.einsum("nk,nk...->n...", w, a[corner])
    skin_only = lerp(beside_eyes(skin, x)) * (1 - np.clip(lerp(fine.P @ skin.cavity.astype(np.float64)), 0, 1))
    log(f"[skin] {len(rc) / size**2:.2f} of the face window is skin ({time.monotonic() - t0:.0f}s)")
    views = {v.name: (k, v) for k, v in enumerate(load_views(ws, 1248))}
    shots = []

    def portrait(e):
        """The same for a picture that was not made from one of the views."""
        from .portrait import face_points, solve

        big = np.asarray(Image.open(e["picture"]).convert("RGB"))
        if e.get("marks"):
            big = without_marks(big, marks_in(big, Path(e["marks"]), 1 / e["mm"])[0])
        if e.get("from"):
            big = as_in(big, np.asarray(Image.open(e["from"]).convert("RGB")), e["box"], e["mm"])
        H, W = big.shape[:2]
        idx, seen_at, sigma = face_points(big, skin)
        c = solve(x[idx], seen_at, sigma, (W, H))
        r, u, b = (np.array(c[k]) for k in ("right", "up", "back"))
        n, rel, f = compute_vertex_normals(x, fine.tris), x - np.array(c["position"]), H / 2 / np.tan(np.radians(c["fov_y_deg"]) / 2)
        far = -(rel @ b)
        spot_v = np.stack([W / 2 + f * (rel @ r) / far, H / 2 - f * (rel @ u) / far], 1) - 0.5
        Z0, h = float(np.median(far[idx])), 1248
        flat, k = np.stack([(rel @ r) * Z0 / far, (rel @ u) * Z0 / far, Z0 - far], 1), h / H
        cam, (_, z) = raster(flat, fine.tris, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), f / Z0 * k, W * k / 2, h / 2, round(W * k), h)
        px, zc = cam.project(flat)
        to = -rel / np.linalg.norm(rel, axis=1, keepdims=True)
        facing, zb = (n * to).sum(1), _sample(cv2.erode(z, np.ones((3, 3), np.uint8)), px)[:, 0]
        ok = (facing > 0.15) & (zc < zb + 0.003 + 0.004 * np.sqrt(1 - np.clip(facing, 0, 1) ** 2))
        step = _sample(cv2.GaussianBlur((cv2.dilate(z, np.ones((5, 5), np.uint8)) - cv2.erode(z, np.ones((5, 5), np.uint8)) > 0.014).astype(np.float32), (0, 0), 1.5), px)[:, 0]
        found = points(cv2.resize(big, (round(W * 1024 / H), 1024), interpolation=cv2.INTER_AREA)) * H / 1024
        mm = 1000 * Z0 / f
        rim = _sample(cv2.distanceTransform(bare_face(big, found).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32), spot_v)[:, 0] * mm
        # The head may be turned on the neck otherwise than in the sculpt, so only what moves with the head counts.
        stiff = fine.P @ (skin.lbs_w * sum((skin.lbs_idx == skin.joint[j]) for j in ("head", "jaw", "left_eye", "right_eye") if j in skin.joint)).sum(1).numpy().astype(np.float64)
        trust = np.where(ok, np.clip((facing - 0.15) / 0.6, 0, 1) * np.clip((rim - 3) / 8, 0, 1) * np.clip(1 - 2 * step, 0, 1) * np.clip(stiff * 1.5 - 0.4, 0, 1), 0)
        # What the stiff camera leaves over at the face points is followed smoothly.
        go, m = np.clip((seen_at - (spot_v[idx] + 0.5)) * mm, -3, 3), 1024
        dots, at_ = np.zeros((m, m, 3), np.float32), np.clip((spot_v[idx] * m / max(W, H)).astype(int), 0, m - 1)
        np.add.at(dots, (at_[:, 1], at_[:, 0]), np.column_stack([go, np.ones(len(go))]))
        g = 9 / (mm * max(W, H) / m)
        near = cv2.GaussianBlur(dots, (0, 0), g) * 2 * np.pi * g * g
        drift = near[..., :2] / (near[..., 2:] + 1.5)
        spot = lerp(spot_v)
        spot += cv2_sample(np.dstack([drift, drift[..., 0]]).astype(np.float32), spot * m / max(W, H))[:, :2] / mm
        over = np.linalg.norm(go - drift[at_[:, 1], at_[:, 0]], axis=1)
        log(f"[skin] {Path(e['picture']).name}: a portrait from {c['metres_away']:.1f} m, {mm:.3f} mm a pixel, face points {np.median(np.linalg.norm(go, axis=1)):.2f} mm off, {np.median(over):.2f} mm once followed ({time.monotonic() - t0:.0f}s)")
        inside = (spot > 4).all(1) & (spot[:, 0] < W - 5) & (spot[:, 1] < H - 5)
        # Finer than the layout can hold is averaged, not picked from.
        c = cv2_sample(cv2.GaussianBlur(big, (0, 0), max(0.7, 0.45 * side * 960 / size / mm)).astype(np.float32), spot)
        seen_log = np.log(np.maximum(to_linear(np.clip(c, 0, 255)), 1e-3)).astype(np.float32)
        # Such a picture has light from a side and shadows. Take them out.
        m0 = len(skin.index)
        head = np.asarray(skin.groups["head"]) > 0.5
        middle, part = x[:m0][head].mean(0), np.linalg.norm(x[:m0] - x[:m0][head].mean(0), axis=1) < 0.30
        ways = spread_ways(160)
        tri = skin.tris[part[skin.tris].all(1)]
        v = np.unique(tri)
        renum = np.zeros(m0, int)
        renum[v] = np.arange(len(v))
        reach = light_reaching(x[v], n[v], renum[tri], middle, 0.62, ways)
        cam_ = Camera.load()
        whole_known = np.asarray(Image.open(ws / tag / "actor/albedo.png").convert("RGB"))
        vert_uv = np.zeros((len(x), 2))
        vert_uv[fine.quads] = uv
        soft = cv2.GaussianBlur(whole_known.astype(np.float32), (0, 0), 3.0)
        at_v = lambda im, p_: cv2.remap(im, p_[None, :, 0].astype(np.float32), p_[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0]
        known_v = cam_.develop(to_linear(at_v(soft, np.stack([vert_uv[v, 0], 1 - vert_uv[v, 1]], 1) * soft.shape[0] - 0.5)))
        spot_d = spot_v[v] + at_v(np.dstack([drift, drift[..., 0]]).astype(np.float32), spot_v[v] * m / max(W, H))[:, :2] / mm
        pic_v = cam_.develop(to_linear(np.clip(at_v(cv2.GaussianBlur(big, (0, 0), 1.2 / mm).astype(np.float32), spot_d), 0, 255)))
        plain = trust[v] * (1 - np.clip(np.asarray(skin.groups["lips"] if "lips" in skin.groups else skin.groups["upper_lip"] + skin.groups["lower_lip"])[v], 0, 1)) * (np.asarray(skin.groups["left_orbital_region"] + skin.groups["right_orbital_region"])[v] < 0.5) * (np.asarray(skin.groups["left_brow_region"] + skin.groups["right_brow_region"])[v] < 0.5)
        fall, say = light_in(pic_v, known_v, plain, reach, ways)
        whole_fall = np.zeros((m0, 3))
        whole_fall[v] = fall
        log(f"[skin] {say} ({time.monotonic() - t0:.0f}s)")
        seen_log = seen_log - (float(cam_.slope(EVEN)) * lerp(fine.P @ whole_fall)).astype(np.float32)
        return {"log": seen_log, "w": (lerp(trust) * skin_only * inside).astype(np.float32), "n": lerp(n @ np.stack([r, u, b], 1)).astype(np.float32), "say": e.get("say", 1.0)}

    for e in pictures:
        if "view" not in e:
            shots.append(portrait(e))
            continue
        k, vw = views[e["view"]]
        r, u, t, ppm, cx, cy = _freeze(camera(st, vw, k))
        y = pose_fine(skin, fine, st, x, k)
        n = compute_vertex_normals(y, fine.tris)
        y = through_lens(y, (r, u, t, ppm, cx, cy), vw, float(st.lens))
        cam, (_, z) = raster(y, fine.tris, r, u, t, ppm, cx, cy, vw.width, vw.height)
        px, zc = cam.project(y)
        zb = _sample(cv2.erode(z, np.ones((3, 3), np.uint8)), px)[:, 0]
        facing = n @ t
        ok = (facing > 0.15) & (zc < zb + 0.003 + 0.004 * np.sqrt(1 - np.clip(facing, 0, 1) ** 2))
        # Beside a step in depth, a hair's breadth of misalignment paints one part onto another.
        step = _sample(cv2.GaussianBlur((cv2.dilate(z, np.ones((5, 5), np.uint8)) - cv2.erode(z, np.ones((5, 5), np.uint8)) > 0.014).astype(np.float32), (0, 0), 1.5), px)[:, 0]
        rim = _sample(vw.inside.astype(np.float32), px)[:, 0]
        trust = np.where(ok, np.clip((facing - 0.15) / 0.6, 0, 1) * np.clip((rim - 2) / 6, 0, 1) * np.clip(1 - 2 * step, 0, 1), 0)
        big = np.asarray(Image.open(e["picture"]).convert("RGB"))
        whole = cv2.imread(str(ws / "views" / f"{vw.name}.png"))
        full, (bx, by, bs) = whole.shape[0] / vw.height, e["box"]
        scale = big.shape[0] / bs
        spot = lerp(((px + 0.5) * full - 0.5 - [bx, by]) * scale)
        # The picture was drawn from this square of the view, but not to the pixel: follow the drift of the face points, smoothly.
        m = 1024
        a = cv2.warpAffine(whole, np.float32([[m / bs, 0, -bx * m / bs], [0, m / bs, -by * m / bs]]), (m, m), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))[..., ::-1]
        was, now = points(a), points(cv2.resize(big, (m, m), interpolation=cv2.INTER_AREA))
        mm = bs * 1000 / (ppm * full) / m
        if was is not None and now is not None:
            go, dots = np.clip(now - was, -3 / mm, 3 / mm), np.zeros((m, m, 3), np.float32)
            np.add.at(dots, (np.clip(was[:, 1], 0, m - 1).astype(int), np.clip(was[:, 0], 0, m - 1).astype(int)), np.column_stack([go, np.ones(len(go))]))
            g = 9 / mm
            near = cv2.GaussianBlur(dots, (0, 0), g) * 2 * np.pi * g * g
            drift = near[..., :2] / (near[..., 2:] + 1.5)  # fades out away from the face
            left_over = np.linalg.norm(go - drift[np.clip(was[:, 1], 0, m - 1).astype(int), np.clip(was[:, 0], 0, m - 1).astype(int)], axis=1) * mm
            say = f"drift {np.median(np.linalg.norm(go, axis=1)) * mm:.2f} mm, {np.median(left_over):.2f} mm once followed"
            spot += cv2_sample(np.dstack([drift, drift[..., 0]]).astype(np.float32), spot * m / big.shape[0])[:, :2] * big.shape[0] / m
        else:
            say = "no face points in a profile, laid on by its outline"
        c = cv2_sample(cv2.GaussianBlur(big, (0, 0), 0.7).astype(np.float32), spot)
        wk = lerp(trust) * skin_only * (np.abs(spot - big.shape[0] / 2) < big.shape[0] / 2 - 4).all(1)
        shots.append({"log": np.log(np.maximum(to_linear(np.clip(c, 0, 255)), 1e-3)).astype(np.float32), "w": wk.astype(np.float32), "n": lerp(n @ np.stack([r, u, t], 1)).astype(np.float32), "say": e.get("say", 1.0)})
        log(f"[skin] {Path(e['picture']).name}: {mm * m / big.shape[0]:.3f} mm a pixel, {say} ({time.monotonic() - t0:.0f}s)")
    del y, n
    # Take each picture's own light out: whatever smooth shading sets it apart from the ten-view colour map, whose light is already gone.
    from .texture import harmonics

    known = np.asarray(Image.open(ws / tag / "actor/albedo.png").convert("RGB"))
    big_side = known.shape[0]
    x0, y0, wide = round(left * big_side), round(top * big_side), round(side * big_side)
    known = cv2.GaussianBlur(known[y0 : y0 + wide, x0 : x0 + wide].astype(np.float32), (0, 0), 1.5)
    known = np.log(np.maximum(to_linear(cv2.resize(known, (size, size), interpolation=cv2.INTER_CUBIC)[rc[:, 0], rc[:, 1]]), 1e-3))
    pick = np.random.default_rng(0).choice(len(rc), min(len(rc), 150_000), replace=False)
    colour = None
    for s in shots:
        i = pick[s["w"][pick] > 0.1]
        H, e, g = harmonics(s["n"][i].astype(np.float64)), (s["log"][i] - known[i]).astype(np.float64), s["w"][i].astype(np.float64)
        coef = np.zeros((9, 3))
        for _ in range(8):
            res = e - H @ coef
            q1 = g / (1 + (np.linalg.norm(res, axis=1) / 0.15) ** 2)
            coef = np.linalg.solve((H * q1[:, None]).T @ H + np.diag([1e-3] + [0.01 * q1.sum()] * 8), (H * q1[:, None]).T @ e)
        front = harmonics(np.array([[0.0, 0.15, 0.989]])) @ coef
        colour = front if colour is None else colour  # the first picture says what colour the light was
        s["log"] = (s["log"] - harmonics(s["n"].astype(np.float64)) @ coef + colour).astype(np.float32)
        s["left"] = float(np.std((s["log"][i] - known[i] - colour).mean(1)))
        del s["n"]
    log(f"[skin] own light of each picture removed; what still differs from the ten views: {[round(s['left'], 3) for s in shots]} ({time.monotonic() - t0:.0f}s)")
    grid = lambda v: _on_grid(v, rc, size)
    blur = lambda im, sigma: cv2.GaussianBlur(im, (0, 0), sigma)
    px_mm = side * 960 / size
    # `say`: how much a picture counts against the others where both see a place well.
    score = np.stack([blur(cv2.resize(np.clip(grid(s["w"]) * s["say"], 0, max(1, s["say"])), (size // 4, size // 4), interpolation=cv2.INTER_AREA), 6) for s in shots])
    share = np.exp((score - score.max(0)) * 30)
    share /= share.sum(0)
    fine_part = np.zeros((size, size, 3), np.float32)
    cut = 2.6 / px_mm  # below this many texels (2.6 mm) detail comes from one picture; above, from all of them
    broad = []
    for s, h in zip(shots, share):
        g, l = grid(s["w"]), grid(s["log"])
        g1 = np.clip(g / 0.15, 0, 1)
        smooth = np.dstack([blur(l[..., c] * g1, cut) for c in range(3)]) / np.maximum(blur(g1, cut), 1e-3)[..., None]
        fine_part += (cv2.resize(h, (size, size), interpolation=cv2.INTER_LINEAR) * g1)[..., None] * (l - smooth)
        broad.append((smooth.astype(np.float32), blur(g**2, cut) * s["say"] ** 2))
    cover = np.clip(grid(sum(s["w"] for s in shots)) / 0.25, 0, 1)
    # Glints and cast shadows belong to one camera, colour to all of them. The middle picture, counted by how well each sees the place, has the say.
    small = lambda im: cv2.resize(im, (size // 4, size // 4), interpolation=cv2.INTER_AREA)
    light, say = np.stack([small(l @ TO_Y.astype(np.float32)) for l, _ in broad]), np.stack([small(g) for _, g in broad]) + 1e-9
    order = np.argsort(light, 0)
    half = np.cumsum(np.take_along_axis(say, order, 0), 0) / say.sum(0)
    middle = np.take_along_axis(light, np.take_along_axis(order, (half >= 0.5).argmax(0)[None], 0), 0)[0]
    low_a, low_w = np.zeros((size, size, 3), np.float32), np.zeros((size, size), np.float32)
    for (l, g), y in zip(broad, light):
        g = g * cv2.resize(cv2.GaussianBlur(np.exp(-(((y - middle) / 0.10) ** 2)), (0, 0), 1.5), (size, size), interpolation=cv2.INTER_LINEAR)
        low_a += g[..., None] * l
        low_w += g
    low = low_a / np.maximum(low_w, 1e-6)[..., None]
    g1 = np.clip(low_w / 0.02, 0, 1)
    low = np.dstack([blur(low[..., c] * g1, cut / 3) for c in range(3)]) / np.maximum(blur(g1, cut / 3), 1e-3)[..., None]
    log(f"[skin] close-ups laid on ({time.monotonic() - t0:.0f}s)")
    return {"low": low, "fine": fine_part, "cover": cover, "skin": grid(np.ones(len(rc), np.float32)), "px_mm": px_mm}


def _laid(pictures: Path, tag: str) -> Path:
    """Where close-ups already laid onto a sculpt are kept: beside their list."""
    return pictures.with_name(f"{pictures.stem}_{tag}.npz")


def _on_grid(v: np.ndarray, rc: np.ndarray, size: int) -> np.ndarray:
    img = np.zeros((size, size) + v.shape[1:], np.float32)
    img[rc[:, 0], rc[:, 1]] = v
    return img


def solve_texels(table: Table, seen: np.ndarray, trust: np.ndarray, start: np.ndarray, sd: tuple, noise: float = 0.03, rounds: int = 6, hollow=1.0) -> np.ndarray:
    """The same question as `solve_points`, asked of every texel of a map at once, starting from the smooth answer."""
    import cv2

    grid = np.log(table(np.tile(table.m, len(table.b)), np.repeat(table.b, len(table.m))) + GLOSS).reshape(len(table.b), len(table.m), 3).astype(np.float32)
    dm, db = table.m[1] - table.m[0], table.b[1] - table.b[0]
    gm, gb = np.gradient(grid, dm, axis=1).astype(np.float32), np.gradient(grid, db, axis=0).astype(np.float32)
    m, b, k = (start[..., i].astype(np.float32).copy() for i in range(3))
    dull = shade_colour(np.exp(grid) - GLOSS).astype(np.float32)
    look = lambda g: cv2.remap(g, ((m - table.m[0]) / dm).astype(np.float32), ((b - table.b[0]) / db).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w = (np.maximum(trust, 1e-4) / noise**2).astype(np.float32)
    # Freckles are darker than the skin around them; what is lighter is nearly always a glint of a pore.
    down = shaded((seen - look(grid)) @ TO_Y.astype(np.float32)).astype(np.float32)
    dark = (hollow * down)[..., None].astype(np.float32)
    pm, pb, pk = 1 / (sd[0] * (0.3 + 0.7 * down)) ** 2, 1 / sd[1] ** 2, 1 / (sd[2] * (2.5 - 1.5 * down)) ** 2
    for _ in range(rounds):
        J, B, S = look(gm), look(gb), 1 + dark * (look(dull) - 1)
        e = seen - look(grid) - k[..., None] * S
        a11, a22, a33 = w * (J * J).sum(-1) + pm, w * (B * B).sum(-1) + pb, w * (S * S).sum(-1) + pk
        a12, a13, a23 = w * (J * B).sum(-1), w * (J * S).sum(-1), w * (B * S).sum(-1)
        g1, g2, g3 = w * (J * e).sum(-1) + pm * (start[..., 0] - m), w * (B * e).sum(-1) + pb * (start[..., 1] - b), w * (S * e).sum(-1) + pk * (start[..., 2] - k)
        # Take the light out first, then solve the two pigments.
        a11, a22, a12, g1, g2 = a11 - a13 * a13 / a33, a22 - a23 * a23 / a33, a12 - a13 * a23 / a33, g1 - a13 * g3 / a33, g2 - a23 * g3 / a33
        det = a11 * a22 - a12 * a12
        x, y = (g1 * a22 - g2 * a12) / det, (g2 * a11 - g1 * a12) / det
        k = k + (g3 - a13 * x - a23 * y) / a33
        m = np.clip(m + np.clip(x, -0.8, 0.8), table.m[0], table.m[-1])
        b = np.clip(b + np.clip(y, -0.8, 0.8), table.b[0], table.b[-1])
    return np.dstack([m, b, k])


def grain(light: np.ndarray, px_mm: float) -> np.ndarray:
    """The part of a picture (log brightness) that pores and fine lines are to blame for: finer than half a millimetre, coarser than the picture's noise."""
    import cv2

    return cv2.GaussianBlur(light, (0, 0), 0.10 / px_mm) - cv2.GaussianBlur(light, (0, 0), 0.45 / px_mm)


# How much contrast pores and lines of ordinary depth make in soft light: this much by shading the skin, and this much times the share of the
# light that is mirrored rather than coloured by the skin. That share is a tenth on light skin and more than half on the darkest, which is why
# the same skin surface looks smooth on one person and leathery on another. Read from pictures of two young women, one light, one dark,
# who thereby count as ordinary.
GRAIN = (0.0059, 0.1071)


def relief_strength(contrast: float, colour: np.ndarray) -> float:
    """How deep this person's pores and lines are against ordinary ones, from the contrast they make and the colour of the skin under them."""
    y = float(colour @ TO_Y)
    return round(float(np.clip(contrast / (GRAIN[0] + GRAIN[1] * GLOSS / (y + GLOSS)), 0.6, 2.5)), 2)


def long_lines(light: np.ndarray, px_mm: float, q: int = 4) -> np.ndarray:
    """0 to 1, how surely a dark place is a fold rather than colour. Folds are long, freckles and blemishes are round.

    Dark lines are looked for in sixteen directions. A place counts only if the line goes on to both sides of it, holds a good part of all the
    darkness there, and is longer than 7 mm; a freckle does none of the three. Nothing here depends on the colour of the skin.
    """
    import cv2

    h, w = light.shape
    im, px = cv2.resize(light, (w // q, h // q), interpolation=cv2.INTER_AREA), px_mm * q
    best = np.zeros_like(im)
    for across, along in ((0.5, 2.6), (1.0, 4.5)):
        n = int(np.ceil(2.6 * along / px))
        v, u = np.mgrid[-n : n + 1, -n : n + 1] * px
        for a in np.arange(16) * np.pi / 16:
            c, d, both = u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a), []
            for side in (-1, 1):
                bell = np.exp(-(c**2) / (2 * across**2) - (d - side * 0.9 * along) ** 2 / (2 * (0.55 * along) ** 2))
                k = (1 - c**2 / across**2) * bell
                k -= bell * k.sum() / bell.sum()
                k /= -(k * np.exp(-(c**2) / (2 * across**2))).sum()  # a dark line one deep answers with one
                both.append(cv2.filter2D(im, -1, k.astype(np.float32), borderType=cv2.BORDER_REPLICATE))
            best = np.maximum(best, np.minimum(*both))
    dark = np.maximum(cv2.GaussianBlur(im, (0, 0), 4.0 / px) - cv2.GaussianBlur(im, (0, 0), 0.35 / px), 0)
    sure = _ease(best, 0.055, 0.11) * _ease(best / (dark + 0.02), 0.35, 0.60)
    _, part, box, _ = cv2.connectedComponentsWithStats((sure > 0.25).astype(np.uint8), connectivity=8)
    long = np.hypot(box[:, cv2.CC_STAT_WIDTH], box[:, cv2.CC_STAT_HEIGHT]) * px > 7
    long[0] = False
    sure = cv2.GaussianBlur(cv2.dilate((sure * long[part]).astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 0.4 / px)
    return cv2.resize(sure, (w, h), interpolation=cv2.INTER_LINEAR)


def _ease(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip((x - a) / (b - a), 0, 1)


def face_map(table: Table, body: Body, x: np.ndarray, near: dict, shift: np.ndarray, p: np.ndarray, m: float, sky: np.ndarray, spotless: bool = False, shine: float = 0.0, log=print) -> tuple[np.ndarray, dict]:
    """The face at an eighth of a millimetre: melanin, blood, brow hair, and the relief that melanin and blood do not explain."""
    import cv2

    from .texture import beside_eyes

    size, px_mm = near["low"].shape[0], near["px_mm"]
    left, top, side = FACE
    blur = lambda im, mm: cv2.GaussianBlur(im, (0, 0), mm / px_mm)
    # Fields that live on the coarse mesh, painted at a quarter of the size of the window.
    lids = beside_eyes(body.skin, x)
    f = np.column_stack([p[:, :2], body.spread(body.face["brow"] * 1.0, np.ones(len(x)), 2), body.lip * 1.0, lids, body.spread(body.face["eyelid"] * 1.0, np.ones(len(x)), 2), sky, under_jaw(body, x)])
    whole = body.paint(f, 2048)
    n = 2048
    a, c, d = round(left * n), round(top * n), round(side * n)
    f = cv2.resize(whole[c : c + d, a : a + d], (size, size), interpolation=cv2.INTER_CUBIC)
    brow, lip, lids, orbit, sky = np.clip(f[..., 2] * 1.6, 0, 1), np.clip(f[..., 3], 0, 1), np.clip(f[..., 4], 0, 1), np.clip(f[..., 5] * 1.5, 0, 1), np.clip(f[..., 6], 0, 1)
    fold = np.clip((0.72 - sky) / 0.4, 0, 1)  # 1 deep in a crease, where dark is almost surely shade
    round_ = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(mm / px_mm) | 1, int(mm / px_mm) | 1))
    seen, cover = near["low"] + near["fine"] + shift.astype(np.float32), near["cover"] * near["skin"] * np.clip(1 - 1.5 * f[..., 7], 0, 1)
    if spotless:  # freckles have a map of their own, so the pictures' go; brows, lashes and the edge of the lips stay as they are
        away = 1 - np.clip(1.5 * blur(cv2.dilate(np.maximum(np.maximum(brow, lip), orbit).astype(np.float32), round_(5)), 1.0), 0, 1)
        clean, spots = without_spots(seen, cover, 5.0, px_mm)
        seen = (seen * (1 - away[..., None]) + clean * away[..., None]).astype(np.float32)
        log(f"[skin] freckles of the pictures taken out: {100 * float((spots * away * cover > 0.5).sum() / max(1, (cover > 0.5).sum())):.1f}% of the face")
    light = seen @ TO_Y.astype(np.float32)
    # Folds that the sculpt does not have, or has too shallow, are shade as well. Brows and the lines of the lips are something else.
    line = long_lines(light, px_mm) * (1 - np.clip(blur(cv2.dilate(brow.astype(np.float32), round_(6)), 1.0), 0, 1)) * (1 - lip)
    # Lashes lie across the lids as thin dark strokes. Close every dark stroke thinner than a millimetre there, and take the lid's colour.
    k = int(1.1 / px_mm) | 1
    closed = np.dstack([cv2.morphologyEx(cv2.GaussianBlur(seen[..., i], (0, 0), 0.8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) for i in range(3)])
    strokes = np.clip((closed @ TO_Y.astype(np.float32) - light - 0.05) / 0.10, 0, 1) * orbit * (1 - brow) * (1 - line)
    # Brow hairs, wherever they grow in and above the brow: whatever is darker than the bare skin on both sides of it.
    near_brow = blur(cv2.dilate(brow.astype(np.float32), round_(16)), 1.5) * np.clip(1 - 1.6 * orbit * (1 - brow), 0, 1) * cover
    q = 4
    tiny = cv2.resize(blur(light, 0.35), (size // q, size // q), interpolation=cv2.INTER_AREA)
    bare = cv2.morphologyEx(tiny, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(13 / px_mm / q) | 1, int(13 / px_mm / q) | 1)))
    bare = cv2.resize(cv2.GaussianBlur(bare, (0, 0), 1.5 / px_mm / q), (size, size), interpolation=cv2.INTER_CUBIC)
    hairs = np.maximum(bare - light - 0.05, 0) * near_brow
    hairy = blur(cv2.dilate(np.clip(blur(hairs, 0.35) / 0.06, 0, 1).astype(np.float32), round_(1.2)), 0.4)
    strokes = cv2.dilate(strokes, np.ones((3, 3), np.uint8))[..., None]
    seen = seen * (1 - strokes) + closed * strokes
    # Broad colour first. Under the brows and beside the lids it comes from the skin around.
    # Deep creases are seen edge-on or not at all, so there too the rim is asked.
    skin_rgb = table(np.array([m]), np.array([np.log(0.03)]))[0]
    hollow = hollow_shade(sky, float(skin_rgb.mean())).astype(np.float32)
    clear = blur(cv2.erode(cover, round_(1.2)), 0.35) * (1 - fold) ** 3
    # A glint is lighter and whiter than the skin around it.
    warm = seen[..., 0] - seen[..., 2]
    glint = _ease(light - blur(light, 5), 0.05, 0.12) * _ease(blur(warm, 5) - warm, 0.03, 0.09) * (1 - lip)
    known, hollows = clear * lids * (1 - hairy), fold
    trust, fold = known * (1 - line) ** 2 * (1 - glint), np.maximum(fold, line)
    from .texture import fill as grow

    small = lambda im: cv2.resize(im, (size // q, size // q), interpolation=cv2.INTER_AREA)
    g = small(np.maximum(trust, 0).astype(np.float32))
    ring = lambda im: cv2.GaussianBlur(im, (0, 0), 1.6 / px_mm / q)
    broad = np.dstack([ring(small(im * trust)) for im in (*cv2.split(seen), hollow)]) / np.maximum(ring(g), 1e-4)[..., None]
    sure = np.clip(ring(g) / 0.35, 0, 1)
    grown = np.dstack([grow(broad[..., :3].astype(np.float32), sure > 0.6, size // q), grow(np.repeat(broad[..., 3:], 3, 2).astype(np.float32), sure > 0.6, size // q)[..., :1]])
    broad = broad * sure[..., None] + cv2.GaussianBlur(grown, (0, 0), 2.0) * (1 - sure[..., None])
    s, h4, f4 = broad[..., :3].reshape(-1, 3), broad[..., 3].reshape(-1), small(f).reshape(-1, f.shape[-1])
    t = np.maximum(ring(g), 0.5 * np.clip(ring(small(np.maximum(hairy, fold * cover))), 0, 1)).reshape(-1)  # what lies under the brow is known from its rim
    L = np.clip(f4[:, 3:4], 0, 1)
    prior = f4[:, :2] * (1 - L) + np.array([m + np.log(0.6), np.log(0.05)]) * L
    use = t * (1 - L[:, 0]) * (small(brow).reshape(-1) < 0.02) * (small(lids).reshape(-1) > 0.98)
    share = shade_share((s - np.log(table(prior[:, 0], prior[:, 1]) + GLOSS)) @ TO_Y, h4, np.maximum(use, 1e-6))
    log(f"[skin] hollows of the face are {share:.2f} as dark as under an even sky")
    sd = np.array([0.25, 0.40, 0.18]) * (1 - L) + np.array([0.5, 0.7, 0.35]) * L
    # A forehead mirrors more white light than a cheek, and in a photograph that light is part of its colour.
    base = solve_points(table, s, t, prior[:, 0], prior[:, 1], share * h4, sd, 0.02, np.clip((0.72 - f4[:, 6]) / 0.4, 0, 1) * (1 - L[:, 0]), GLOSS, shine).reshape(size // q, size // q, 4).astype(np.float32)
    base = cv2.resize(cv2.GaussianBlur(base, (0, 0), 1.0), (size, size), interpolation=cv2.INTER_CUBIC)
    seen = seen - np.log(1 + base[..., 3:] / (table(base[..., 0].ravel(), base[..., 1].ravel()).reshape(size, size, 3) + GLOSS)).astype(np.float32)
    log(f"[skin] white light mirrored beyond the usual: {100 * np.median(base[..., 3][cover > 0.5]):.1f}% in the middle, {100 * np.quantile(base[..., 3][cover > 0.5], 0.95):.1f}% where it is most")
    base = base[..., :3]
    log("[skin] broad colour of the face solved")
    base[..., 2] += share * (hollow - cv2.resize(broad[..., 3].astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC))
    out = solve_texels(table, seen, trust, base, (1.2 * (1 - 0.88 * fold), 0.40 * (1 - 0.6 * fold), 0.14 * (1 + 3 * fold)), hollow=fold * (1 - lip))
    # Dark, but not brown and not red: that is shade, so it is depth.
    grid = (np.log(table(np.tile(table.m, len(table.b)), np.repeat(table.b, len(table.m))) + GLOSS) @ TO_Y).reshape(len(table.b), len(table.m)).astype(np.float32)
    dm, db = table.m[1] - table.m[0], table.b[1] - table.b[0]
    tone = lambda mm, bb: cv2.remap(grid, ((mm - table.m[0]) / dm).astype(np.float32), ((bb - table.b[0]) / db).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    spare = (seen @ TO_Y.astype(np.float32) - tone(out[..., 0], base[..., 1])) - base[..., 2]
    firm = np.maximum(trust * (1 - strokes[..., 0]), 1e-5)
    deep = cv2.GaussianBlur(spare, (0, 0), 0.7) - blur(spare * firm, 0.9) / blur(firm, 0.9)
    known = np.maximum(known * (1 - strokes[..., 0]) * (1 - glint), 1e-5)
    wide = blur(spare, 0.3) - blur(spare * known, 2.5) / blur(known, 2.5)
    # A third of a millimetre for each e-fold of light lost. What the sculpt itself has as a hollow is not cut in twice.
    relief = 0.2 * np.tanh(0.35 / 0.2 * (deep * (1 - line) + np.minimum(wide, 0) * line)) * np.clip(known, 0, 1) * (1 - hollows)
    if "folded" in near:
        shut_ = np.clip(cv2.resize(near["folded"], (size, size), interpolation=cv2.INTER_LINEAR) * (1 - lip), 0, 1)
        out, relief = unfolded(out, trust, shut_, px_mm), relief * (1 - shut_)
        log(f"[skin] {100 * (shut_ > 0.5).mean():.1f}% of the face lies folded at rest and takes its colour from beside it")
    # The colour of the hairs: how much faster green and blue go than red.
    dark = np.log(table(base[..., 0].ravel(), base[..., 1].ravel()).reshape(size, size, 3) + GLOSS).astype(np.float32) + base[..., 2:3] - seen
    at = (hairs > max(0.12, float(np.quantile(hairs[near_brow > 0.5], 0.85)))) & (brow > 0.3)
    ratio = np.median(dark[at] / np.maximum(dark[at][:, :1], 0.05), 0) if at.sum() > 500 else np.array([1.0, 1.4, 1.85])
    strength = (dark @ (ratio / (ratio @ ratio)).astype(np.float32)) * hairy
    hairs = np.maximum(strength, 0)
    img = np.dstack([out[..., 0], out[..., 1], np.clip(hairs, 0, 1.5), relief])
    # Where no picture reaches, and towards the rim of the window, the whole body's own map takes over.
    rim = np.minimum.reduce(np.meshgrid(*[np.minimum(np.arange(size), np.arange(size)[::-1])] * 2)) / (size * 0.05)
    keep = np.clip(blur(cv2.erode(np.maximum(cover, blur(cv2.erode(cv2.dilate(cover, round_(4)), round_(4)), 0.4)), round_(1.5)), 0.7), 0, 1) * np.clip(rim, 0, 1)
    fine = {}
    for name, field in (("cheek", "cheek"), ("forehead", "forehead")):
        z = np.clip(cv2.resize(body.paint(body.face[field] * 1.0, 512)[round(top * 512) : round((top + side) * 512), round(left * 512) : round((left + side) * 512)].squeeze(), (size, size)), 0, 1) > 0.9
        v = grain(light, px_mm)[z & (cover > 0.9)]
        fine[name] = round(1.4826 * float(np.median(np.abs(v - np.median(v)))), 4)
    lips = (lip > 0.95) & (cover > 0.9)
    odd = seen[lips] - np.log(table(out[..., 0][lips], out[..., 1][lips]) + GLOSS) - out[..., 2][lips][:, None]
    # Lips carry blood closer to the surface than the skin model allows for. What it cannot reach stays as a tint of this person's lips.
    odd = np.median(odd, 0)
    odd = odd - odd.max()
    return np.dstack([img, keep]).astype(np.float32), {"shade_in_hollows": round(share, 2), "lip_tint": np.round(odd, 3).tolist(), "brow_colour": np.round(ratio / ratio[0], 3).tolist(), "fine_contrast": fine,
                                                                "relief": relief_strength(near.get("grain") or np.mean(list(fine.values())), table(np.array([m]), np.array([np.log(0.018)]))[0])}


def unfolded(out: np.ndarray, trust: np.ndarray, shut: np.ndarray, px_mm: float) -> np.ndarray:
    """Skin that lies folded in a calm face comes to light when it moves, and then its shade would be painted on it. It gets the melanin and blood of the
    open skin around, and so little is known about it that nothing finer than that is claimed."""
    import cv2

    from .texture import fill as grow

    size, q = out.shape[0], 4
    small = lambda im: cv2.resize(im.astype(np.float32), (size // q, size // q), interpolation=cv2.INTER_AREA)
    ring = lambda im: cv2.GaussianBlur(im, (0, 0), 1.6 / px_mm / q)
    g = small(np.maximum(trust, 1e-3) * (shut < 0.05))
    around = np.dstack([ring(small(im) * g) for im in cv2.split(out[..., :2].astype(np.float32))]) / np.maximum(ring(g), 1e-4)[..., None]
    around = grow(np.dstack([around, around[..., :1]]).astype(np.float32), ring(g) > 0.25, size // q)[..., :2]
    around = cv2.resize(cv2.GaussianBlur(around, (0, 0), 1.5), (size, size), interpolation=cv2.INTER_CUBIC)
    out = out.copy()
    out[..., :2] += (around - out[..., :2]) * shut[..., None]
    return out


def carried_on(body: Body, values: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Values at the points of the mesh, and at the hidden ones among them what lies most evenly between their neighbours in sight, like a soap film in its frame."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    out, u, k = values.astype(np.float64).copy(), np.flatnonzero(hidden), np.flatnonzero(~hidden)
    if not len(u):
        return out
    flat, middle = out.reshape(len(out), -1), np.median(out.reshape(len(out), -1)[k], 0)
    L = (sp.diags(np.asarray(body.near.sum(1)).ravel()) - body.near).tocsr()[u]
    flat[u] = splu((L[:, u] + 1e-7 * sp.eye(len(u))).tocsc()).solve(1e-7 * middle - L[:, k] @ flat[k])
    return out


def from_lids(body: Body, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far every point lies from the edges of the lids, in millimetres, and how far it is upper lid of which the open eye shows nothing (`LID_ROOM`)."""
    from scipy.spatial import cKDTree

    from .eyes import lid_edges

    skin, x0 = body.skin, x[: len(body.x)]
    pieces = skin.adapter.split_parts(np.zeros(len(skin.adapter.identity_names)))
    up, low = [], []
    for side in ("left", "right"):
        near = np.asarray(skin.groups[f"{side}_orbital_region"]) > 0.5
        model = pieces["Eye" + side.title()].vertices.mean(0) - skin.v0.numpy()[near].mean(0)
        a, b = lid_edges(skin, x0, x0[near].mean(0) + model, side)
        up.append(x0[a])
        low.append(x0[b])
    a, b = (cKDTree(np.vstack(v)).query(x)[0] * 1000 for v in (up, low))
    room = np.minimum(a, b)
    return room, (a < b) * np.clip((LID_ROOM[1] - room) / (LID_ROOM[1] - LID_ROOM[0]), 0, 1)


# A picture made with the eyes open has the lashes on the lid and the shade of its crease; both are gone when the lid comes down. Up to 3 mm from the edge nothing is read from it, from 5.5 mm
# on everything. What the lid is like by itself comes from pictures with the eyes shut: a little less red and a good deal bluer than the skin above it, because it is thin and has no fat under
# it. Ciara -.04 .00 +.07 in three pictures, Henrik -.04 .00 +.05 (log red, green, blue).
LID, LID_ROOM = (-0.03, 0.09), (3.0, 5.5)  # light of all colours, and of blue on top of it; millimetres


HEAD = 0.5  # side of the square at the layout's top left that a head's flat map covers (wrap.py)
# The part of it that the page sees at a tenth of a millimetre: all of a head's skin that hair and clothes leave open, both ears and the neck with it. (FACE is the oval in front, for people who
# have only close-ups of that.) Its colour is stored at two thirds of that, because light spreads in skin; its relief in full.
CLOSE, CLOSE_TEXELS = (0.06, 0.08, 0.38), 3072


def face_from_wrap(table: Table, body: Body, x: np.ndarray, wrap: dict, p: np.ndarray, m: float, log=print) -> tuple[np.ndarray, dict]:
    """The face at an eighth of a millimetre from the head's flat map. Neither light nor freckles are left in that colour, so all that differs in it from place
    to place is melanin and blood. Its relief comes as a height, or not at all. Returns the same as `face_map`."""
    import cv2

    size, n, (left, top, side) = CLOSE_TEXELS, wrap["colour"].shape[0], CLOSE
    r = side / HEAD * n / size
    at = np.float32([[r, 0, left / HEAD * n - 0.5 + r / 2], [0, r, top / HEAD * n - 0.5 + r / 2]])
    crop = lambda im, how=cv2.INTER_LINEAR: cv2.warpAffine(im.astype(np.float32), at, (size, size), flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    # Millimetres a texel, from the sculpt itself.
    u, v = body.uv[..., 0], 1 - body.uv[..., 1]
    inside = ((u > left) & (u < left + side) & (v > top) & (v < top + side)).all(1)
    q4, uv4 = body.skin.quads[inside], body.uv[inside]
    px_mm = float(np.median(np.linalg.norm(x[q4[:, 0]] - x[q4[:, 2]], axis=1) * 1000 / np.linalg.norm(uv4[:, 0] - uv4[:, 2], axis=1)) * side / size)
    blur = lambda im, mm: cv2.GaussianBlur(im, (0, 0), mm / px_mm)
    round_ = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(mm / px_mm) | 1, int(mm / px_mm) | 1))
    whole = body.paint(np.column_stack([p[:, :2], body.lip * 1.0, np.clip((from_lids(body, x)[0] - LID_ROOM[0]) / (LID_ROOM[1] - LID_ROOM[0]), 0, 1)]), 2048)
    a, c, d = round(left * 2048), round(top * 2048), round(side * 2048)
    f = cv2.resize(whole[c : c + d, a : a + d], (size, size), interpolation=cv2.INTER_CUBIC)
    lip, lids = np.clip(f[..., 2], 0, 1), np.clip(f[..., 3], 0, 1)
    seen, cover = crop(wrap["skin"]), np.clip(crop(wrap["trust"]), 0, 1)
    trust = blur(cv2.erode(cover, round_(0.6)), 0.25) * lids
    # The broad colour first, half a millimetre a texel, then every texel for itself.
    q = 4
    small = lambda im: cv2.resize(im, (size // q, size // q), interpolation=cv2.INTER_AREA)
    g = small(np.maximum(trust, 1e-4).astype(np.float32))
    ring = lambda im: cv2.GaussianBlur(im, (0, 0), 0.8 / px_mm / q)
    broad = np.dstack([ring(small(im * np.maximum(trust, 1e-4))) for im in cv2.split(seen)]) / np.maximum(ring(g), 1e-5)[..., None]
    f4 = small(f).reshape(-1, f.shape[-1])
    L = np.clip(f4[:, 2:3], 0, 1)
    prior = f4[:, :2] * (1 - L) + np.array([m + np.log(0.6), np.log(0.05)]) * L
    sd = np.array([0.35, 0.50, 0.25]) * (1 - L) + np.array([0.5, 0.8, 0.35]) * L  # the third is how light the skin is beyond its pigments, see `fairness`
    base = solve_points(table, broad.reshape(-1, 3), ring(g).reshape(-1), prior[:, 0], prior[:, 1], 0.0, sd, 0.02, 0.0)[:, :3].reshape(size // q, size // q, 3).astype(np.float32)
    base = cv2.resize(cv2.GaussianBlur(base, (0, 0), 0.8), (size, size), interpolation=cv2.INTER_CUBIC)
    out = solve_texels(table, seen, trust, base, (1.2, 0.60, 0.05), hollow=0.0)
    relief, has, by_light = np.zeros((size, size), np.float32), np.zeros((size, size), np.float32), []
    if "height" in wrap:
        has = blur(cv2.erode(np.clip(crop(np.nan_to_num(wrap["height_trust"].astype(np.float32))) if "height_trust" in wrap else cover, 0, 1), round_(0.6)), 0.5)
        relief = np.clip(crop(np.nan_to_num(wrap["height"].astype(np.float32))) * has, -0.2, 0.2)
        if "light" in wrap:  # how deep a place counts for light, beyond what skin may be deep (close/solve.py)
            by_light = [np.clip(crop(np.nan_to_num(wrap["light"].astype(np.float32))) * has, -0.2, 0.2)]
    if "folded" in wrap:
        k = len(wrap["folded"]) / FACE[2]  # a picture of the oval in front, from the expressions
        there = np.float32([[side / size * k, 0, (left + 0.5 * side / size - FACE[0]) * k - 0.5], [0, side / size * k, (top + 0.5 * side / size - FACE[1]) * k - 0.5]])
        shut = np.clip(cv2.warpAffine(wrap["folded"], there, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0) * (1 - lip), 0, 1)
        out, relief, has, by_light = unfolded(out, trust, shut, px_mm), *((relief, has, by_light) if "carried" in wrap else (relief * (1 - shut), has * (1 - shut), [v * (1 - shut) for v in by_light]))
        log(f"[skin] {100 * (shut > 0.5).mean():.1f}% of the face lies folded at rest and takes its colour from beside it")
    rim = np.clip(np.minimum.reduce(np.meshgrid(*[np.minimum(np.arange(size), np.arange(size)[::-1])] * 2)) * px_mm / 6.0, 0, 1)  # nobody sees where it ends
    keep = np.clip(blur(cv2.erode(cover, round_(1.0)), 0.5), 0, 1) * rim * rim * (3 - 2 * rim)
    lips = (lip > 0.95) & (cover > 0.9)
    odd = np.median(seen[lips] - np.log(table(out[..., 0][lips], out[..., 1][lips]) + GLOSS), 0) if lips.sum() > 100 else np.zeros(3)  # what `fairness` leaves, which is the same for all three
    log(f"[skin] the face as its flat map has it: {100 * (trust > 0.5).mean():.0f}% of the window, {px_mm:.3f} mm a texel")
    return np.dstack([out[..., 0], out[..., 1], has, relief, keep, *by_light]).astype(np.float32), {"lip_tint": np.round(odd - odd.mean(), 3).tolist(), "face_mm_per_texel": round(px_mm, 3)}


SHOWN = np.array([0.18, 0.36, 0.50], np.float32)  # how much of what a fine slope does to light a picture still shows in red, green and blue: the rest is washed out inside the skin


def height_of(fine: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Pores and lines in millimetres, from the light and shade of a photograph once its colours are taken out (`fine` of a head's flat map, natural log), and
    how far that can be believed. A pore or a line is dark and deep, a hair or a glint is thin and bright: so what is dark counts in full and what is bright a
    quarter, and where bright strokes lead, on temples and jaw, the photograph shows down hair and says nothing about the skin. Forms wider than about two
    millimetres are the sculpt's. The factors give a young cheek 35 thousandths of a millimetre from its usual level to its deeper pores."""
    import cv2

    blur = lambda im, r: cv2.GaussianBlur(im.astype(np.float32), (0, 0), r / mm)
    known = np.clip(blur(np.abs(fine).sum(-1) > 1e-3, 0.5) * 6 - 5, 0, 1)  # left at nothing where no picture says anything
    s = np.tanh((fine @ SHOWN) / float(SHOWN @ SHOWN) / 0.5) * 0.5
    mean = lambda im, r: blur(im * known, r) / np.maximum(blur(known, r), 0.05)
    out, last, first = np.zeros_like(s), s, None
    for r, deep in ((0.2, 0.65), (0.4, 0.45), (0.8, 0.20)):
        now = mean(s, r)
        d = last - now
        out += (np.minimum(d, 0) + 0.25 * np.maximum(d, 0)) * r * deep
        last, first = now, d if first is None else first + (d if r < 0.5 else 0)
    lean = mean(first**3, 1.5) / np.maximum(mean(first**2, 1.5), 1e-6) ** 1.5
    form = np.abs(mean(s, 1.6))  # beside lids, mouth, nostrils and jaw it is the shape that shades
    return out * known, known * (1 - np.clip(lean / 0.6, 0, 1)) * (1 - np.clip((form - 0.18) / 0.12, 0, 1))


GLOSS_RANGE = (0.5, 2.0, 0.25)  # what 255 stands for in face_gloss.webp: roughness (GGX alpha) below what the relief shows; shine, 1 being usual; millimetres a texel


def gloss_of(body: Body, x: np.ndarray, wrap: dict, relief: np.ndarray, share: np.ndarray, log=print) -> np.ndarray:
    """How rough the surface is below what the relief shows, how strongly it shines, and how large a texel of the face's map is. The measured roughness of a
    region holds for skin seen from afar, where pores and lines are too small to see and only spread the shine. The relief now does part of that itself."""
    import cv2

    size, (left, top, side) = relief.shape[0], CLOSE
    n = wrap["colour"].shape[0]
    r = side / HEAD * n / size
    at = np.float32([[r, 0, left / HEAD * n - 0.5 + r / 2], [0, r, top / HEAD * n - 0.5 + r / 2]])
    factor = lambda key: np.clip(cv2.warpAffine(np.nan_to_num(wrap[key].astype(np.float32), nan=1.0), at, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), 0.2, 2.0) if key in wrap else np.ones((size, size), np.float32)
    a, c, d = round(left * 2048), round(top * 2048), round(side * 2048)
    f = cv2.resize(body.paint(np.column_stack([body.shine[:, 1], layout_scale(body, x), body.lip * 1.0]), 2048)[c : c + d, a : a + d], (size, size), interpolation=cv2.INTER_CUBIC)
    usual, mm = f[..., 0], np.maximum(f[..., 1] * side / size, 0.03)
    u, v = cv2.Sobel(relief, cv2.CV_32F, 1, 0, ksize=1) / 2, cv2.Sobel(relief, cv2.CV_32F, 0, 1, ksize=1) / 2
    slopes = 0.5 * (u**2 + v**2) / mm**2
    wide = 6.0 / float(np.median(mm))
    region = cv2.GaussianBlur(slopes, (0, 0), wide) / np.maximum(cv2.GaussianBlur(share**2, (0, 0), wide), 0.05)
    below = np.sqrt(np.maximum(usual**2 - region, 0.25 * usual**2)) * factor("rough")
    sure = share > 0.8
    log(f"[skin] the face's own relief on {100 * sure.mean():.0f}% of its window: slopes of {np.sqrt(2 * np.median(region[sure])):.2f}, roughness below them {np.median(below[sure]):.2f} where all together are {np.median(usual[sure]):.2f}")
    much = factor("shine")
    if "shine_beside_portraits" in wrap:  # how much more or less of it the portraits show there than the page did (skin_page_colour.py)
        k = np.asarray(wrap["shine_beside_portraits"], np.float32)
        r_ = side / HEAD * len(k) / size
        at_ = np.float32([[r_, 0, left / HEAD * len(k) - 0.5 + r_ / 2], [0, r_, top / HEAD * len(k) - 0.5 + r_ / 2]])
        # Seven tenths of the way: all of it is right beside the portraits and looks like oil in even daylight. Lips have a film of their own.
        much = much * cv2.warpAffine(k, at_, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) ** (0.7 * (1 - np.clip(f[..., 2], 0, 1)))
        log(f"[skin] shine beside the portraits: times {np.median(much[sure]):.2f} of what is usual, a tenth of the face over {np.quantile(much[sure], 0.9):.2f}, {100 * float((much[sure] > GLOSS_RANGE[1]).mean()):.0f}% more than the file can hold")
    out = np.dstack([below / GLOSS_RANGE[0], much / GLOSS_RANGE[1], mm / GLOSS_RANGE[2]])
    return np.clip(np.rint(cv2.resize(out, (size // 2, size // 2), interpolation=cv2.INTER_AREA) * 255), 0, 255).astype(np.uint8)


ROSY = 0.4  # what the whole scale of its fourth colour stands for, to either side of its middle: natural log of blue light
FAIR = 1.0  # what the whole scale of the third colour of pigment.webp stands for, about its middle: natural log of light


MEET = {"seam_L": 1.0, "line_mm": 20.0, "height_mm": 0.02}  # what a map may leave to be seen: the two sides of a seam, one in twenty; the longest line where no photograph is; heights where a relief ends


def whole_skin(body: Body, light: np.ndarray, photo: np.ndarray, skip: np.ndarray, relief: np.ndarray | None = None, log=print) -> dict:
    """Whether the skin is of one piece: nobody may see where the layout is cut, where one photograph ends and the next begins, or where what is made up was put together.

    light: L of every texel. photo: 0 to 1, where a sharp photograph shows the skin. skip: points that do not count, lips, the inside of the mouth, what underwear covers. relief: heights in
    mm of the head's window. Says how far the two sides of the seams lie apart and how long the longest line is in places without a photograph, and what of that is too much (see MEET)."""
    import cv2
    from scipy.ndimage import map_coordinates

    size = len(light)
    texel, (rc, q, w) = 960 * 1.8 / size, body.texels(size)
    on = np.zeros((size, size), np.float32)
    on[rc[:, 0], rc[:, 1]] = 1
    soft = lambda im, mm: cv2.GaussianBlur(im * on, (0, 0), mm / texel) / np.maximum(cv2.GaussianBlur(on, (0, 0), mm / texel), 1e-3)
    uv, quads = body.uv.reshape(-1, 4, 2), body.skin.quads
    one, first, mine = np.unique(np.column_stack([quads.ravel(), np.rint(uv.reshape(-1, 2) * 1e5)]).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    mine, vertex, at, middle = mine.reshape(-1, 4), one[:, 0], uv.reshape(-1, 2)[first], np.zeros((len(one), 2))
    np.add.at(middle, mine.ravel(), np.repeat(uv.mean(1), 4, 0))
    way = middle / np.maximum(np.bincount(mine.ravel(), minlength=len(one)), 1)[:, None] - at
    inside = at + way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9) * 2.0 / size
    read = map_coordinates(soft(light, 2.0), [(1 - inside[:, 1]) * size - 0.5, inside[:, 0] * size - 0.5], order=1, mode="nearest")
    hi, lo, many = np.full(len(body.x), -np.inf), np.full(len(body.x), np.inf), np.bincount(vertex, minlength=len(body.x))
    # Mottling differs by an L from one millimetre to the next as it is. A seam is seen when one side is lighter than the other for a few centimetres: so each side is read along itself.
    a, b = np.concatenate([mine[:, i] for i in range(4)]), np.concatenate([mine[:, (i + 1) % 4] for i in range(4)])
    rim = (many[vertex[a]] > 1) & (many[vertex[b]] > 1)
    a, b = np.concatenate([a[rim], b[rim]]), np.concatenate([b[rim], a[rim]])
    step = np.minimum(3.0 / np.maximum(np.linalg.norm(body.x[vertex[a]] - body.x[vertex[b]], axis=1) * 1000, 0.1) ** 2, 0.3)
    for _ in range(24):  # as far as 12 mm to either side
        read = read + np.bincount(b, step * (read[a] - read[b]), len(one))
    np.maximum.at(hi, vertex, read)
    np.minimum.at(lo, vertex, read)
    seam = (many > 1) & (skip < 0.5)
    apart = (hi - lo)[seam]
    # Lines: what stands out against a centimetre round it, is thin, and goes on for longer than blotches do. Not on hands and feet: along every finger pale skin of the palm meets the back.
    quiet = (cv2.dilate(photo, np.ones((9, 9), np.uint8)) < 0.05) & (body.paint(np.maximum(skip, np.clip(body.hand + body.foot, 0, 1)), size)[..., 0] < 0.02) & (cv2.erode(on, np.ones((3, 3), np.uint8)) > 0)
    d = soft(light, 0.8) - soft(light, 4.0)
    level = 1.4826 * float(np.median(np.abs(d[quiet]))) if quiet.any() else 0.0
    longest, where = 0.0, None
    for sign in (1, -1):
        n, _, facts, mid = cv2.connectedComponentsWithStats(((sign * d > max(3.0 * level, 0.35)) & quiet).astype(np.uint8), connectivity=8)
        long = np.hypot(facts[1:, cv2.CC_STAT_WIDTH], facts[1:, cv2.CC_STAT_HEIGHT]) * texel
        thin = facts[1:, cv2.CC_STAT_AREA] * texel**2 / np.maximum(long, 1e-3) < 4.0
        if (long * thin).max(initial=0) > longest:
            i = int((long * thin).argmax())
            longest, where = float(long[i]), [round(float(v) / size, 3) for v in mid[i + 1]]
    out = {"seams_L": round(float(np.quantile(apart, 0.95)), 2) if seam.any() else 0.0, "seams_L_middle": round(float(np.median(apart)), 2) if seam.any() else 0.0, "longest_line_mm": round(longest, 1), "line_at": where}
    bad = [f"the two sides of the layout's seams are {out['seams_L']} L apart"] if out["seams_L"] > MEET["seam_L"] else []
    if longest > MEET["line_mm"]:
        bad.append(f"a line of {longest:.0f} mm at {where} where no photograph is")
    if relief is not None:
        edge = float(np.abs(np.concatenate([relief[:3].ravel(), relief[-3:].ravel(), relief[:, :3].ravel(), relief[:, -3:].ravel()])).max())
        out["relief_ends_at_mm"] = round(edge, 3)
        if edge > MEET["height_mm"]:
            bad.append(f"the head's relief ends with a step of {edge:.3f} mm")
    out["one_piece"] = not bad
    log(f"[skin] of one piece: the two sides of seams {out['seams_L_middle']} L apart, one in twenty more than {out['seams_L']}; the longest line where no photograph is {longest:.0f} mm" + (f"; relief ends with {out['relief_ends_at_mm']} mm" if relief is not None else "") + ("" if not bad else ". NOT GOOD: " + "; ".join(bad)))
    return out


def close_borders(body: Body, layers: np.ndarray, open_: np.ndarray, wide: float = 25.0, most: float = 0.15, log=print) -> np.ndarray:
    """What has to be added to a map so that the islands of the layout meet without a line. Whatever is smoothed in the layout sees other neighbours on each side of a border, and
    a few hundredths are left between the two: a thread down the thigh. On the border both sides get the middle of the two; the change dies out within `wide` millimetres.
    layers: any number of colours, in log light or log pigment; open_: 0 at points where the two sides may differ, lips and the inside of the mouth."""
    from scipy.ndimage import map_coordinates
    from scipy.sparse import coo_matrix

    size, k = layers.shape[0], body.skin
    rc, q, w = body.texels(size)
    uv, quads = body.uv.reshape(-1, 4, 2), k.quads
    # A point of the mesh that lies on a border has one place in the layout on each side of it.
    key = np.column_stack([quads.ravel(), np.rint(uv.reshape(-1, 2) * 1e5)]).astype(np.int64)
    one, first, mine = np.unique(key, axis=0, return_index=True, return_inverse=True)
    mine, vertex, at = mine.reshape(-1, 4), one[:, 0], uv.reshape(-1, 2)[first]
    border = (np.bincount(vertex, minlength=len(body.x)) > 1)[vertex]
    # Read a texel and a half inside, so that what lies beyond the border has no say.
    middle = np.zeros((len(one), 2))
    np.add.at(middle, mine.ravel(), np.repeat(uv.mean(1), 4, 0))
    way = middle / np.maximum(np.bincount(mine.ravel(), minlength=len(one)), 1)[:, None] - at
    inside = at + way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9) * 1.5 / size
    import cv2

    from .texture import fill as grow

    # Inward over the island, along the edges of the mesh, each step a little weaker.
    a, b = np.concatenate([mine[:, i] for i in range(4)]), np.concatenate([mine[:, (i + 1) % 4] for i in range(4)])
    long = np.linalg.norm(body.x[vertex[a]] - body.x[vertex[b]], axis=1) * 1000
    pairs = (np.concatenate([a, b]), np.concatenate([b, a]))
    A, reach = (coo_matrix((v, pairs), shape=(len(one),) * 2).tocsr() for v in (np.exp(-np.concatenate([long, long]) / wide), np.ones(2 * len(a))))
    many = np.maximum(np.asarray(reach.sum(1)).ravel(), 1)[:, None]
    known, total = np.zeros((size, size), bool), np.zeros((size, size, layers.size // size**2), np.float32)

    def close(im: np.ndarray) -> np.ndarray:
        """At every place on a border, how far its side is from the middle of both."""
        soft = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 0.8).reshape(size, size, -1)
        read = np.column_stack([map_coordinates(soft[..., c], [(1 - inside[:, 1]) * size - 0.5, inside[:, 0] * size - 0.5], order=1, mode="nearest") for c in range(soft.shape[2])])
        both = np.column_stack([np.bincount(vertex, read[:, c], len(body.x)) for c in range(read.shape[1])]) / np.maximum(np.bincount(vertex, minlength=len(body.x)), 1)[:, None]
        return np.where(border[:, None] & (np.abs(both[vertex] - read).max(1) < most)[:, None], both[vertex] - read, 0) * open_[vertex][:, None]

    known[rc[:, 0], rc[:, 1]] = True
    for turn in range(3):
        d, out = close(layers.reshape(total.shape) + total), np.zeros_like(total)
        if turn == 0:
            worst = np.abs(d[border]).max(1)
        f = d.copy()
        for _ in range(12):
            f = np.where(border[:, None], d, (A @ f) / many)
        out[rc[:, 0], rc[:, 1]] = np.einsum("nk,nkc->nc", w, f[mine[q]])
        # Outside the islands the last colour inside is carried on, so its change is as well.
        total += np.concatenate([grow(np.repeat(out[..., i : i + 1], 3, 2), known, size)[..., :1] for i in range(out.shape[2])], 2)
    log(f"[skin] borders of the layout: the two sides differed by {2 * np.median(worst):.3f}, one in twenty by more than {2 * np.quantile(worst, 0.95):.3f} log units; levelled out over {wide:.0f} mm")
    return total


def fairness(table: Table, seen: np.ndarray, layers: np.ndarray, sure: np.ndarray, mm: float) -> np.ndarray:
    """How much lighter or darker the skin is than its melanin and blood alone would make it, in log light. The two of them set the colour, but a cheek can be
    pink without being dark, and lips are far lighter than their blood says: there skin gives back more or less light than the average the table is made from.
    Only where the colour has no light in it any more (`sure`), and nothing finer than a millimetre, which would be the shade of pores."""
    import cv2

    c = table(layers[..., 0].ravel(), layers[..., 1].ravel()).reshape(*layers.shape[:2], 3)
    more = np.log(np.maximum(np.exp(seen) - GLOSS, 0.2 * c) / c).mean(-1).astype(np.float32)
    blur = lambda im, r: cv2.GaussianBlur(im.astype(np.float32), (0, 0), r / mm)
    near, wide = blur(sure, 0.7), blur(sure, 4.0)
    out = blur(more * sure, 0.7) / np.maximum(near, 1e-3)
    beside = blur(more * sure, 4.0) / np.maximum(wide, 1e-3)  # at lids, brows and other places without a photograph it carries on from beside
    k = np.clip(near / 0.5, 0, 1)
    return np.clip((out * k + beside * (1 - k)) * np.clip(wide / 0.2, 0, 1), -0.45 * FAIR, 0.45 * FAIR)


def across_seams(body: Body, wrap: dict, trust: np.ndarray, log=print) -> np.ndarray:
    """The flat map's colour without the narrow rims of false tint where two photographs meet: at the very edge of what a picture shows it sees the skin at a
    steep angle, and its light was never quite taken out there. Within three millimetres of such a seam colour changes no faster than over six millimetres.
    Not on lips, lids and nostrils, where skin itself changes that fast."""
    import cv2

    q, big = 4, wrap["colour"].shape[0]
    n = big // q
    mm = HEAD * float(np.median(layout_scale(body, body.x)[body.face["cheek"]])) / n
    small = lambda im: cv2.resize(im.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    blur = lambda im, r: cv2.GaussianBlur(im, (0, 0), r / mm)
    who = cv2.resize(wrap["owner"], (n, n), interpolation=cv2.INTER_NEAREST)
    who = cv2.medianBlur(who, 9)  # small islands are not worth a seam
    edge = cv2.morphologyEx(who, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    seam = np.exp(-((cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) * mm / 3.0) ** 2))
    keep = body.paint(np.column_stack([np.maximum.reduce([body.lip * 1.0, np.asarray(body.face["eyelid"]) * 1.0, body.hidden * 1.0, body.ears * 1.0])]), 2 * n)[:n, :n, 0]
    seam *= 1 - np.clip(blur(cv2.dilate(keep, np.ones((3, 3), np.uint8)), 2.0) * 2.5, 0, 1)
    seen = small(trust)  # where no picture shows skin, under a brow, the map's own colour counts, a little: without any the rim of such a place came out dark red
    c, w = np.dstack([np.where(seen > 0.05, small(im * trust) / np.maximum(seen, 0.05), small(im)) for im in cv2.split(np.nan_to_num(wrap["colour"].astype(np.float32)))]), np.maximum(seen, 0.02)
    low = lambda r: np.dstack([blur(im * w, r) for im in cv2.split(c)]) / blur(w, r)[..., None]
    fix = (low(6.0) - low(0.8)) * seam[..., None]
    log(f"[skin] rims of tint where photographs meet: up to {100 * np.quantile(np.abs(fix).max(-1)[seam > 0.5], 0.95):.0f}% taken out")
    return wrap["colour"].astype(np.float32) + cv2.resize(fix, (big, big), interpolation=cv2.INTER_LINEAR)


def red_edge(red: np.ndarray, lip: np.ndarray, sure: np.ndarray, mm: float, reach: float = 3.2) -> tuple[np.ndarray, np.ndarray]:
    """Where the red of the lips ends: a closed line that follows the outline of `lip` at a distance that changes slowly, and lies where redness drops most.
    Glints and chapped skin tear holes into a threshold, but not into a line. Returns how far each texel is lip, soft over half a millimetre, and how far the line lies outside
    the outline it started from, in millimetres, all round. mm: millimetres a texel."""
    import cv2

    rings, _ = cv2.findContours((lip > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ring = max(rings, key=cv2.contourArea)[:, 0].astype(np.float64)
    step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1))] * mm
    n = int(step[-1] / 0.25)
    ring = np.column_stack([np.interp(np.arange(n) * step[-1] / n, step, np.r_[ring[:, c], ring[0, c]]) for c in (0, 1)])
    round_about = lambda v, r: np.real(np.fft.ifft(np.fft.fft(v, axis=0) * np.exp(-0.5 * (2 * np.pi * np.fft.fftfreq(n, 0.25) * r) ** 2).reshape(-1, *[1] * (v.ndim - 1)), axis=0))
    ring = round_about(ring, 0.8)
    along = np.roll(ring, -1, 0) - np.roll(ring, 1, 0)
    out = np.column_stack([along[:, 1], -along[:, 0]]) / np.linalg.norm(along, axis=1, keepdims=True)
    if cv2.pointPolygonTest(ring.astype(np.float32)[:, None], tuple((ring[0] + 3 * out[0]).astype(float)), False) > 0:
        out = -out
    t = np.arange(-reach - 2.4, reach + 2.45, 0.1)
    at = ring[:, None] + out[:, None] * t[None, :, None] / mm
    look = lambda im: cv2.remap(im.astype(np.float32), at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r, w = look(red), np.clip(look(sure), 0, 1) + 1e-3
    r = round_about(r * w, 0.9) / np.maximum(round_about(w, 0.9), 1e-3)
    # The line between the lips and the corners of the mouth are far redder than any lip, for the shade in them. No more than a lip is counts, and no less than skin.
    inner, outer = (t > -3.0) & (t < -1.0), (t > 2.0) & (t < 5.0)
    r = np.clip(r, np.median(r[:, outer]) - 0.02, np.median(r[:, inner]))
    # Redness within, against redness outside, over two millimetres on either side.
    sums, k = np.cumsum(np.pad(r, ((0, 0), (1, 0))), 1), 20
    here = np.arange(24, len(t) - 24)
    gain = (sums[:, here] - sums[:, here - k]) / k - (sums[:, here + k] - sums[:, here]) / k
    gain = gain / max(float(np.median(gain.max(1))), 0.02) - 0.15 * t[here] ** 2 / reach**2 - 0.6 * out[:, :1] ** 4 * t[here] ** 2  # in the corners the sculpt knows better than a shade
    # The best line all round, changing by at most half its way along the edge.
    score, back = gain[0].copy(), []
    for row in np.vstack([gain[1:], gain]):  # twice, so that where it began does not matter
        moved = np.stack([np.roll(score, j) - 0.02 * abs(j) - (1e3 if j else 0) * 0 for j in (-1, 0, 1)])
        moved[0, -1], moved[2, 0] = -1e9, -1e9
        best = moved.argmax(0)
        back.append(best)
        score = moved.max(0) + row
    j, path = int(score.argmax()), []
    for best in back[::-1]:
        path.append(j)
        j = j - (int(best[j]) - 1)
    far = round_about(t[here][np.array(path[::-1][-n:])], 0.7)
    edge = ring + out * far[:, None] / mm
    big = np.zeros(lip.shape, np.uint8)
    cv2.fillPoly(big, [np.rint(edge * 16).astype(np.int32)], 1, shift=4)
    gone = cv2.distanceTransform(1 - big, cv2.DIST_L2, 5) - cv2.distanceTransform(big, cv2.DIST_L2, 5)
    s = np.clip(0.5 - gone * mm / 0.7, 0, 1)
    return (s * s * (3 - 2 * s)).astype(np.float32), far


def parted(colour: np.ndarray, lip: np.ndarray, sure: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The colour of a mouth and the skin around it, taken apart: how far each texel is lip (its own redness says where that ends, `lip` only where to look), and what lip
    and skin would look like there without the other. colour: log light; mm: millimetres a texel."""
    import cv2

    blur = lambda im, r: cv2.GaussianBlur(im.astype(np.float32), (0, 0), r / mm)
    y = (colour @ TO_Y).astype(np.float32)
    calm = blur(y * sure, 2.0) / np.maximum(blur(sure, 2.0), 1e-3)
    dull = (sure / (1 + np.exp(np.clip((y - calm - 0.06) / 0.03, -30, 30)))).astype(np.float32)  # a glint has the colour of the lamp
    usual = float(np.median(y[(lip > 0.5) & (sure > 0.8)])) if ((lip > 0.5) & (sure > 0.8)).any() else 0.0
    dull *= np.where(lip > 0.5, np.clip((y - usual + 0.32) / 0.15, 0, 1), 1).astype(np.float32)  # and the line between the lips, and their corners, that of shade
    share, _ = red_edge(blur(colour[..., 0] - colour[..., 1], 0.2), lip, dull, mm)

    def of(w: np.ndarray) -> np.ndarray:
        w = (w * dull).astype(np.float32)
        near = np.clip(blur(w, 2.0) / 0.15, 0, 1)[..., None]
        mean = lambda r: np.dstack([blur(c * w, r) / np.maximum(blur(w, r), 1e-4) for c in cv2.split(colour.astype(np.float32))])
        return mean(2.0) * near + mean(6.0) * (1 - near)

    return share, of(share > 0.97), of(share < 0.02)


def mouth_in_place(truth: dict, colour: np.ndarray, trust: np.ndarray, lip: np.ndarray, mm: float, log=print) -> np.ndarray:
    """The head's flat map (log colour) with the lips where the portraits have them, in the colour they have there. A picture that was laid on a millimetre or two too
    high takes the red of the lips with it onto the skin; there the skin around goes on. What is finer than that stays the map's own."""
    import cv2

    n = colour.shape[0]
    u0, v0, u1, v1 = (int(round(float(v) / HEAD * n)) for v in truth["mouth_at"])
    box, size = np.s_[v0:v1, u0:u1], (u1 - u0, v1 - v0)
    fit = lambda im: cv2.resize(np.nan_to_num(im.astype(np.float32)), size, interpolation=cv2.INTER_LINEAR)
    lips, share, sure = fit(truth["mouth"]), fit(truth["mouth_red"]), fit(truth["mouth_sure"])
    mine, good = colour[box].astype(np.float32), np.clip(trust[box].astype(np.float32), 0, 1)
    was, my_lips, my_skin = parted(mine, lip[box].astype(np.float32), good, mm)
    theirs = fit(truth["mouth_beside"])
    beside = (share < 0.02) & (was < 0.02) & (sure > 0.5) & (good > 0.8)
    if beside.sum() > 500:
        lips = lips - np.median((theirs - mine)[beside], 0)
    soft = lambda a, lo, hi: (lambda s: (s * s * (3 - 2 * s))[..., None])(np.clip((a - lo) / (hi - lo), 0, 1))
    around = cv2.GaussianBlur(cv2.dilate(was, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.4 / mm) | 1, int(2.4 / mm) | 1))), (0, 0), 0.4 / mm)  # the last of its red as well
    skin_ = mine * (1 - soft(around, 0.0, 0.6)) + my_skin * soft(around, 0.0, 0.6)
    fine = mine - my_lips
    fine = 0.12 * np.tanh((fine - cv2.GaussianBlur(fine, (0, 0), 1.2 / mm)) / 0.12) * soft(was, 0.75, 1.0) * good[..., None]
    out, w = colour.copy(), np.clip(sure, 0, 1)[..., None]
    out[box] = mine * (1 - w) + (skin_ * (1 - share[..., None]) + (lips + fine) * share[..., None]) * w
    edge = lambda s, i: np.array([np.flatnonzero(c > 0.5)[i] if (c > 0.5).any() else -1 for c in s.T])
    a, b, c, d = edge(was, 0), edge(share, 0), edge(was, -1), edge(share, -1)
    both = (a >= 0) & (b >= 0)
    if both.sum() > 100:
        up = np.quantile((b - a)[both] * mm, (0.1, 0.5, 0.9)), np.quantile((d - c)[both] * mm, (0.1, 0.5, 0.9))
        log(f"[skin] the lips' red moved to where the portraits have it: upper edge by {np.round(up[0], 1).tolist()} mm (down is plus; a tenth, the middle, nine tenths), lower edge by {np.round(up[1], 1).tolist()} mm")
    return out


# What of a change in colour is light (all colours alike), what brown and what blood: rows that a change in red, green and blue, natural log, is multiplied with.
KINDS = np.linalg.inv(np.stack([np.array(v) / np.linalg.norm(v) for v in ((1.0, 1.0, 1.0), (0.48, 0.70, 1.0), (0.40, 1.0, 0.76))], 1)).astype(np.float32)


def beside_portraits(found: dict, skin: np.ndarray, sure: np.ndarray, lip: np.ndarray, mm: float, log=print) -> np.ndarray:
    """What the head's flat map (`skin`, log colour) needs so that the page shows it as the portraits do, place by place (skin_page_colour.py): another tint, over some millimetres, and
    a pattern that is nowhere rougher than theirs. sure: where the map holds anything. Lips are set right on their own."""
    import cv2

    n, y = len(skin), TO_Y.astype(np.float32)
    up = lambda v: cv2.resize(np.asarray(v, np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
    w = np.clip(sure.astype(np.float32), 0, 1)
    soft = lambda s: np.dstack([cv2.GaussianBlur(c * w, (0, 0), s / 2.35 / mm) for c in cv2.split(skin)]) / np.maximum(cv2.GaussianBlur(w, (0, 0), s / 2.35 / mm), 1e-3)[..., None]
    more, finer = up(found["tint"]), skin
    back = np.linalg.inv(KINDS).astype(np.float32)
    for size, to in (("fine", 1.0), ("middle", 3.0), ("patch", 8.0)) if "middle" in found else (("fine", 2.0), ("patch", 8.0)):
        broader = soft(to)
        d = (finer - broader) * (w > 0.02)[..., None]
        if size in found and np.shape(found[size])[-1] == 3:
            more = more + ((d @ KINDS.T) * (up(found[size]) - 1)) @ back.T
        elif size in found:
            light, gain = (d @ y)[..., None], up(found[size])
            more = more + (gain[..., :1] - 1) * light + (gain[..., 1:] - 1) * (d - light)
        finer = broader
    log(f"[skin] set right beside the portraits: tint by {100 * float(np.sqrt(np.mean(np.square(np.asarray(found['tint'])[np.asarray(found['sure']) > 0.5].astype(np.float32)).sum(-1)))):.1f}%, pattern " + ("as the flat map has it" if "fine" not in found else "by factors"))
    return more.astype(np.float32) * (1 - np.clip(lip, 0, 1))[..., None]


def plain_neck(lost: np.ndarray, neck: np.ndarray, a_cm2: float, mm: float, log=print) -> np.ndarray:
    """A face may be full of freckles and the neck below it plain. The network that paints the flat map draws them on both. Below the jaw only so many a square centimetre stay as the sharpest
    portrait shows there, and those are the largest and darkest."""
    from .skin_origin import blobs, fainter

    lost = np.nan_to_num(lost.astype(np.float32))
    here = lost * (neck > 0.5)
    which, at, mass = blobs(here, mm)
    keep = max(1, int(round(a_cm2 * float((neck > 0.5).sum()) * mm * mm / 100)))
    if len(mass) - 1 <= keep:
        return lost
    least = np.sort(mass[1:])[-keep]
    out = fainter(here, which, at, np.where(mass >= least, 1.0, 0.08).astype(np.float32), 0.08)
    log(f"[skin] below the jaw {keep} marks of {len(mass) - 1} stay, {a_cm2:.2f} a square centimetre as in the sharpest portrait")
    return lost * (neck <= 0.5) + out


def as_rough(table: Table, body: Body, layers: np.ndarray, fair: np.ndarray, gains: dict, skin_px: np.ndarray, texel: float, log=print) -> tuple[np.ndarray, np.ndarray]:
    """Arms and legs with as much pattern as the photograph from head to foot shows on them, beside the page's picture of them (skin_tone.py). gains: for a limb, places along its bone and,
    for each, by how much light has to vary more between 1.5 and 6 mm, how much red, and how much red between 6 and 25 mm. Returns melanin and blood, and light."""
    import cv2

    from .skin_origin import PARTS as BODY_PARTS
    from .skin_origin import joint_shares

    size, names, share, by = len(layers), list(BODY_PARTS), joint_shares(body.skin), np.zeros((len(body.x), 3))
    for part, rows in gains.items():
        t = along_bone(body, part)
        each = np.log(np.asarray(rows["gain"], float))
        by += share[:, names.index(part)][:, None] * np.column_stack([np.interp(t, rows["at"], each[:, c]) for c in range(3)])
    by = np.exp(body.paint(body.spread(by, np.ones(len(by)), 6), size)).astype(np.float32)
    w = skin_px.astype(np.float32)
    band = lambda im, lo, hi: cv2.GaussianBlur(im * w, (0, 0), lo / texel) / np.maximum(cv2.GaussianBlur(w, (0, 0), lo / texel), 1e-3) - cv2.GaussianBlur(im * w, (0, 0), hi / texel) / np.maximum(cv2.GaussianBlur(w, (0, 0), hi / texel), 1e-3)
    out, y = layers.copy(), (np.log(table(layers[..., 0].ravel(), layers[..., 1].ravel()) @ TO_Y).reshape(size, size) + fair).astype(np.float32)
    # Patches of a centimetre and two are taken on the mesh, where no seam cuts them.
    rc, q, wq = body.texels(size)
    corner = body.skin.quads[q]
    cnt = sum(np.bincount(corner[:, j], wq[:, j], len(body.x)) for j in range(4))
    blood = sum(np.bincount(corner[:, j], wq[:, j] * layers[rc[:, 0], rc[:, 1], 1], len(body.x)) for j in range(4)) / np.maximum(cnt, 1e-9)
    patch = body.spread(blood[:, None], cnt + 1e-9, 2) - body.spread(blood[:, None], cnt + 1e-9, 14)
    out[..., 1] += (by[..., 2] - 1) * body.paint(patch.reshape(-1, 1), size)[..., 0]
    for c in (0, 1):
        out[..., c] += (by[..., 1] - 1) * band(layers[..., c].astype(np.float32), 1.5, 6.0)
    more = (by[..., 0] - by[..., 1]) * band(y, 1.5, 6.0)
    log("[skin] pattern of the limbs beside the photograph, light and red under 6 mm and red over it, times: " + "; ".join(f"{k} {np.round(v['gain'], 2).tolist()}" for k, v in gains.items()))
    return out, fair + more * (w > 0)


BROAD = (0.03, 0.05)  # how much the portraits may change the head's flat map, in log light: brightness and colour, over seven centimetres and more


def as_photographed(body: Body, x: np.ndarray, truth: dict, mine: np.ndarray, plain: np.ndarray, flat: np.ndarray, log=print) -> np.ndarray:
    """What has to be added to the head's flat map (log colour) so that its broad colours are those the photographs show in light that is known (skin_truth.py).
    mine: the flat map's colour at every point of the mesh; plain: skin whose colour is settled already.

    What is known of the light is never good enough to say more than that. A few hundredths of light too much on a temple, beside an ear or in the hollow of an eye came out as grey
    and green stains in the skin itself, and as a rim where the last photograph ended, while the flat map alone looked like the skin of a living person. So its own pattern stays as it is.
    The photographs change only what is as broad as half a face, and that by no more than BROAD. Lips are another matter: their edge and their red are what the network that takes the light
    out loses."""
    import cv2

    w = np.zeros(len(x))
    n = len(truth["weight"])
    w[:n] = np.clip(truth["weight"], 0, 1.5) / (1 + (truth["apart"] / 0.08) ** 2)
    d = np.zeros((len(x), 3))
    d[:n] = np.where(w[:n, None] > 0, truth["log"] - mine[:n], 0)
    sure = plain & (w > 0.3)
    d = np.clip(d - np.median(d[sure], 0), -0.45, 0.45)
    lip = np.asarray(body.lip) * 1.0
    lips = body.spread(d, w * (lip > 0.95) + 1e-12, 5)
    open_ = w * (1 - lip) * ~body.brow * ~body.face["eyelid"] * ~body.ears * plain
    there = np.clip(body.spread(np.clip(open_ * 2, 0, 1), np.ones(len(x)), 60) * 1.5, 0, 1)[:, None]  # where no photograph has a say nothing changes, and nobody sees where that begins
    broad = body.spread(d, open_ + 1e-9, 160)  # seven centimetres
    # A face is of the same colour left and right; what differs that broadly between the two is what is not known about the lamp.
    from scipy.spatial import cKDTree

    broad = broad / 2 + broad[cKDTree(body.x).query(body.x * [-1, 1, 1])[1]] / 2
    light = (broad @ TO_Y)[:, None]
    skin_ = (BROAD[0] * np.tanh(light / BROAD[0]) + BROAD[1] * np.tanh((broad - light) / BROAD[1])) * there
    near = body.spread(lip, np.ones(len(x)), 2)
    f = body.paint(np.column_stack([skin_, lips, near, lip]), 2 * len(flat))[: len(flat), : len(flat)]
    # Where lips end their own redness says, and not the mesh, which is up to a millimetre off.
    f = np.ascontiguousarray(f, np.float32)
    f[..., :3] = cv2.GaussianBlur(f[..., :3], (0, 0), 2.5 / (960 / (2 * len(flat))))  # the mesh's points must not show
    red = cv2.GaussianBlur((flat[..., 0] - flat[..., 1]).astype(np.float32), (0, 0), 0.8)
    inside, outside = np.median(red[f[..., 7] > 0.97]), np.median(red[(f[..., 6] < 0.05) & (f[..., 6] > 0.002)])
    of_lip = np.clip((red - outside) / max(inside - outside, 0.05) * 1.5 - 0.35, 0, 1) * np.clip(f[..., 6] * 4, 0, 1)
    say = lambda m: np.round(np.exp(np.median(d[m], 0)), 2).tolist()
    parts = {k: np.asarray(body.face[k]) > 0.8 for k in ("forehead", "cheek", "nose", "eyelid", "chin")} | {"lips": lip > 0.95}
    log("[skin] broad colour as the photographs have it in known light, times the flat map's: " + ", ".join(f"{k} {say(m & (w > 0.3))}" for k, m in parts.items() if (m & (w > 0.3)).sum() > 10))
    return f[..., :3] * (1 - of_lip[..., None]) + f[..., 3:6] * of_lip[..., None]


def shown(name: str, uv: np.ndarray) -> np.ndarray:
    """The colour of a finished character's skin in even white light, shine included and freckles left out, at these places of the layout (v up): linear red,
    green and blue, as the page shows it. For whoever has to know the skin to find out about the light."""
    from PIL import Image
    from scipy.ndimage import map_coordinates

    out, uv = HOME / name, np.asarray(uv, float)
    rep, table = json.loads((out / "skin.json").read_text()), Table()
    p = np.asarray(Image.open(out / rep["pigment"]).convert("RGBA")).astype(np.float32) / 255
    at = [(1 - uv[:, 1]) * p.shape[0] - 0.5, uv[:, 0] * p.shape[1] - 0.5]
    v = np.column_stack([map_coordinates(p[..., i], at, order=1, mode="nearest") for i in range(4)])
    (ml, mh), (bl, bh) = rep["melanin_log_range"], rep["blood_log_range"]
    light = np.exp((v[:, 2:3] - 128 / 255) * rep.get("fair_range", 0) + (v[:, 3:] * 255 - 128) / 127 * rep.get("rosy_range", 0) * [0, 0, 1])
    return table(ml + v[:, 0] * (mh - ml), bl + v[:, 1] * (bh - bl)) * np.array(rep.get("own_colour", (1, 1, 1))) * light + GLOSS


def marks_in(rgb: np.ndarray, marks: Path, px: float) -> tuple[np.ndarray, np.ndarray]:
    """The light that the freckles take from a picture, in log red, green and blue at every pixel. `marks` says where they are and how dense: 16 bits,
    full scale 1.2, read from the same picture (pictures/tools/pigment.py). How much light a unit of that takes is read from the picture itself, by
    comparing each freckle with the clear skin right beside it, because it differs from picture to picture and is not the same for faint ones and dark
    ones. Second result: that measure, rows of density and light lost. px: pixels to a millimetre."""
    import cv2

    d = cv2.imread(str(marks), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 1.2
    if d.shape != rgb.shape[:2]:
        d = cv2.resize(d, rgb.shape[1::-1], interpolation=cv2.INTER_AREA)
    k = max(1.0, px / 9)
    size = (round(d.shape[1] / k), round(d.shape[0] / k))
    small = cv2.resize(d, size, interpolation=cv2.INTER_AREA)
    lit = np.log(np.maximum(to_linear(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32)), 2e-3)).astype(np.float32)
    blur, clear = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5 * px / k), (small < 0.01).astype(np.float32)
    beside = blur(clear)
    lost = blur(lit * clear[..., None]) / np.maximum(beside, 0.05)[..., None] - lit
    rows = [np.zeros(4)]
    for lo, hi in ((0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.2)):
        on = (small > lo) & (small < hi) & (beside > 0.2)
        if on.sum() > 300:
            rows.append(np.r_[np.median(small[on]), np.median(lost[on], 0)])
    if len(rows) < 3:  # too few to judge by
        rows = [np.zeros(4), np.r_[0.055, 0.09, 0.2, 0.32], np.r_[0.3, 0.3, 0.69, 1.08]]
    rows = np.maximum.accumulate(np.array(rows), 0)
    rows = np.vstack([rows, rows[-1] + (1.3 - rows[-1, 0]) * (rows[-1] - rows[-2]) / max(rows[-1, 0] - rows[-2, 0], 1e-3)])
    return np.dstack([np.interp(d, rows[:, 0], rows[:, c]).astype(np.float32) for c in (1, 2, 3)]), rows


def without_marks(rgb: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """A picture without its freckles: `lost` is what they take from it, from marks_in. Pores, lines and blotches stay as they are."""
    lit = to_linear(rgb.astype(np.float32)).astype(np.float32) * np.exp(lost)
    return np.clip(np.rint(to_srgb(np.clip(lit, 0, 1)) * 255), 0, 255).astype(np.uint8)


def as_in(rgb: np.ndarray, source: np.ndarray, box: list[float], mm: float, wide: float = 4.0) -> np.ndarray:
    """A picture drawn a second time over a part of another one, for its detail, given back the colours of the first wherever they are more than a few
    millimetres wide: each drawing brings a tint of its own. box: left, top, right and bottom in the first; mm: the size of a pixel of the second."""
    import cv2

    l, t, r, b = (round(v) for v in box)
    size = (max(8, round(rgb.shape[1] * mm)), max(8, round(rgb.shape[0] * mm)))  # one pixel to a millimetre
    look = lambda im: np.log(np.maximum(to_linear(cv2.resize(im, size, interpolation=cv2.INTER_AREA).astype(np.float32)), 2e-3)).astype(np.float32)
    d = cv2.GaussianBlur(np.clip(look(source[t:b, l:r]) - look(rgb), -0.3, 0.3), (0, 0), wide)
    lit = to_linear(rgb.astype(np.float32)).astype(np.float32) * np.exp(cv2.resize(d, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR))
    return np.clip(np.rint(to_srgb(np.clip(lit, 0, 1)) * 255), 0, 255).astype(np.uint8)


def pictures_of(folder: Path) -> list[dict]:
    """The list that `close` asks for, from the pictures there are of a person: the sharp face of the photograph they start from, their head from the
    turnaround's cameras, and the back of a hand. Nothing in it is chosen by hand."""
    root, out = folder.parent, []
    if (f := folder / "master/second/index.json").exists() and (e := json.loads(f.read_text())["parts"].get("face")):
        marks = root / e["file"].replace(".png", "_pigment.png")
        out.append({"picture": str(root / e["file"]), "portrait": True, "say": 3, "from": str(root / e["from"]), "box": e["box"], "mm": round(1 / e["px_per_mm"], 5)} | ({"marks": str(marks)} if marks.exists() else {}))
    if (f := folder / "head/index.json").exists():
        bald = json.loads(f.read_text())["bald"]
        out += [{"picture": str(root / bald[v]["file"]), "view": v, "box": bald[v]["box"]} for v in ("front", "front_west", "front_east", "west", "east", "below") if v in bald]
    if (f := folder / f"{folder.name}_hand_back.png").exists():
        out.append({"picture": str(f), "shows": "back of hand"})
    if first := [f for f in (folder / "master" / n for n in ("head.png", "origin_full.png", "dressed_full.png")) if f.exists()]:
        out.append({"pictures": [str(f) for f in first], "is": "the person"})
    # How deep pores and lines are is read from the plainest portrait there is: in pictures that were asked for freckles and pores, those are what gets measured.
    if calm := [f for f in (folder / f"{folder.name}_neutral.png", folder / "master/head.png") if f.exists()]:
        out.append({"picture": str(calm[0]), "is": "the surface"})
    return out


def colour_of(pictures: list[dict], log=print) -> np.ndarray | None:
    """The plain colour of a person's face in the photograph they start from. Pictures made later drift: on Ciara by up to eleven degrees of hue. So this one says
    what colour somebody is, and the others only how places differ."""
    found = [c for e in pictures if e.get("is") == "the person" for p in e["pictures"] if (c := plain_colour(Path(p))) is not None]
    if not found:
        return None
    c = np.exp(np.mean(np.log(np.array(found)), 0))
    log(f"[skin] colour of the person from {len(found)} pictures they start from: hue {', '.join(f'{hue(lab_of_rgb(Camera.load().develop(q))):.0f}' for q in found)}")
    return c


def without_spots(im: np.ndarray, w: np.ndarray, mm: float, texel: float) -> tuple[np.ndarray, np.ndarray]:
    """Take out what is darker than its surroundings and smaller than `mm`: freckles and moles, which `marks.npz` holds, sharper than any picture does.
    Returns the picture without them and where they were. Places that are not known (w = 0) are not looked at."""
    import cv2

    blur = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
    k, w = int(mm / texel) | 1, np.clip(w, 0, 1).astype(np.float32)
    around = lambda a, m, s: np.dstack([blur(a[..., i] * m, s) for i in range(a.shape[2])]) / np.maximum(blur(m, s), 1e-4)[..., None]
    light = (im @ TO_Y).astype(np.float32)
    even = around(light[..., None], w, mm / texel)[..., 0]
    light = np.where(w > 0.2, light, even)
    ground = cv2.morphologyEx(blur(light, 0.35 / texel) if texel < 0.35 else light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    spot = np.clip((ground - light - 0.035) / 0.05, 0, 1)
    spot = np.clip(blur(cv2.dilate(spot, np.ones((3, 3), np.uint8)), 0.3 / texel if texel < 0.3 else 0.6) * 1.3, 0, 1)
    filled = around(im, w * (1 - spot) ** 2 + 1e-5, 0.35 * mm / texel)
    return im * (1 - spot[..., None]) + filled * spot[..., None], spot


def under_jaw(body: Body, x: np.ndarray) -> np.ndarray:
    """0 to 1: the underside of the jaw and the throat behind the chin, which every picture shows in shade."""
    from ..sparse_multires import compute_vertex_normals

    n = compute_vertex_normals(x, body.skin.tris)
    low = np.clip((x[body.lip, 1].min() - x[:, 1]) / 0.012, 0, 1) * np.clip((x[:, 1] - x[body.face["chin"], 1].mean() + 0.09) / 0.02, 0, 1)
    down = np.clip((-n[:, 1] - 0.25) / 0.3, 0, 1)
    return body.spread(low * down * (np.abs(x[:, 0]) < 0.1), np.ones(len(x)), 3)


def toes(body: Body) -> np.ndarray:
    k = body.skin
    return sum((k.lbs_w * (k.lbs_idx == k.joint[j])).sum(1).numpy() for j in ("left_toe_base", "right_toe_base"))


def with_origin(scene: np.ndarray, origin: dict, body: Body, bare: np.ndarray, log=print) -> tuple[np.ndarray, np.ndarray]:
    """The body's colours as the photograph shows them that a character starts from (skin_origin.py), and the ten views' where it shows nothing.

    From the photograph: how each part of the body differs in colour from the face, blotches of every size, reddened knuckles and knees. From the ten
    views: how light each part is, because one photograph cannot tell that from the light it stood in. Its freckles are left out.
    Muscles and hollows make patches as well, and those are shade. Red tells the two apart: blood and a little melanin hardly take any of it, shade does.
    Returns the colours and how much of each place comes from the photograph.
    """
    import cv2

    from .skin_origin import joint_shares

    size = scene.shape[0]
    texel = 960 * 1.8 / size
    blur = lambda a, mm: cv2.GaussianBlur(a.astype(np.float32), (0, 0), mm / texel)
    diff, w = origin["diff"].astype(np.float32), origin["trust"].astype(np.float32)
    if diff.shape[0] != size:
        diff, w = cv2.resize(diff, (size, size), interpolation=cv2.INTER_AREA), cv2.resize(w, (size, size), interpolation=cv2.INTER_AREA)
    here = np.clip(w / 0.3, 0, 1)
    parts = origin["parts"].astype(np.float64)
    parts = parts - (parts @ TO_Y)[:, None]
    ends = body.paint(np.maximum(body.hand, toes(body)), size)[..., 0]
    here = here * (1 - np.clip(ends * 4 - 0.4, 0, 1))  # fingers and toes never lie quite as in the photograph
    photo, _ = without_spots(scene + diff, here, 6.0, texel)
    colour = lambda a: a - (a @ TO_Y.astype(np.float32))[..., None]
    # Beyond the edge of what the photograph shows, its colours fade into the middle colour of that part of the body.
    rc, q, wq = body.texels(size)
    corner, share = body.skin.quads[q], joint_shares(body.skin) @ parts
    rest = (colour(photo - scene) * here[..., None])[rc[:, 0], rc[:, 1]]
    acc, cnt = np.zeros((len(share), 3)), np.zeros(len(share))
    for j in range(4):
        for c in range(3):
            acc[:, c] += np.bincount(corner[:, j], wq[:, j] * rest[:, c], len(share))
        cnt += np.bincount(corner[:, j], wq[:, j] * here[rc[:, 0], rc[:, 1]], len(share))
    v = np.where(cnt[:, None] > 0.5, acc / np.maximum(cnt, 1e-6)[:, None] - share, 0)
    trust = np.clip(cnt / 4, 0, 1) * bare
    reach = body.spread(trust, np.ones(len(share)), 14)
    v = body.spread(v, trust + 1e-6, 14) * np.clip(reach / 0.4, 0, 1)[:, None]
    far = body.paint(share + v, size).astype(np.float32)
    # Blotches up to three centimetres wide. What red loses from place to place is shade, and shade on skin has a colour of its own.
    on = np.clip(blur(here, 4) * 1.6 - 0.6, 0, 1) * np.clip(here * 2 - 0.4, 0, 1)
    q3 = shade_colour(np.exp(np.median(scene[(ends < 0.1) & (here > 0.5)], 0))).astype(np.float32)
    even = lambda a: a - blur(a * here, 12) / np.maximum(blur(here, 12), 1e-3)
    photo = photo - (even(photo[..., 0]) * here)[..., None] * q3 / q3[0]
    uneven = 0.2 * np.tanh(even((photo @ TO_Y).astype(np.float32)) / 0.2)
    base = scene + far
    ours = colour(photo) + ((scene @ TO_Y).astype(np.float32) + uneven)[..., None]
    log(f"[skin] {100 * on[rc[:, 0], rc[:, 1]].mean():.0f}% of the layout takes its colours from the origin photograph")
    return base * (1 - on[..., None]) + ours * on[..., None], on


def joints(body: Body) -> np.ndarray:
    """Knees, from the front, and elbows, from behind: 1 where blood shows through the thinnest skin."""
    k, out = body.skin, np.zeros(len(body.x))
    share = lambda name: (k.lbs_w * (k.lbs_idx == k.joint[name])).sum(1).numpy()
    for s in ("left", "right"):
        out += np.clip(4 * share(f"{s}_leg") * share(f"{s}_knee"), 0, 1) * np.clip(body.n[:, 2] * 1.5, 0, 1)
        out += np.clip(4 * share(f"{s}_arm") * share(f"{s}_elbow"), 0, 1) * np.clip(-body.n[:, 2] * 1.5, 0, 1)
    return body.spread(np.clip(out, 0, 1), np.ones(len(body.x)), 2)


def well_seen(ws: Path, body: Body, x: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """0 to 1: how far the ten pictures can be believed about the colour of each place. Not at all where none of them sees it, where the best one only sees it
    from the side, or where so little light gets in that they show shade: between the legs, in the armpits, inside the arms, between fingers and toes."""
    from ..sparse_multires import compute_vertex_normals

    n, cast, best = compute_vertex_normals(x, body.skin.tris), rays_at(x, body.skin.quads), np.zeros(len(x))
    for c in json.loads((ws / "cameras.json").read_text()).values():
        az, el = np.radians([c["camera"]["azimuth_deg"], c["camera"]["elevation_deg"]])
        way = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        face = n @ way
        ask = np.flatnonzero((face > np.maximum(best, 0.2)) & ~body.hidden)
        met, _ = cast(x[ask] + n[ask] * 4e-4, np.repeat(way[None], len(ask), 0), 3.0)
        best[ask] = np.where(met < 0, face[ask], best[ask])
    return np.clip((best - 0.40) / 0.25, 0, 1) * np.clip((sky - 0.45) / 0.20, 0, 1)


LIMITS = {"broad": (0.015, 0.025), "fine": (0.03, 0.025)}  # below the neck, log light: how far light and tint may go from what this part of the body has, over more than 10 cm, and under 1.4 cm


def own_detail(im: np.ndarray, w: np.ndarray, texel: float, mm: float = 6.0, who: np.ndarray | None = None) -> np.ndarray:
    """What is finer than about a centimetre and a half in a picture, measured against its own surroundings only. who: which of several pictures each texel is from; then each is measured
    within itself, or where two of them meet the step between their colours would stay as a pale line beside a dark one."""
    import cv2

    w, im, s = w.astype(np.float32), im.astype(np.float32), mm / texel
    if who is None:
        under = np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)
        return np.dstack([c - cv2.GaussianBlur(c * w, (0, 0), s) / under for c in cv2.split(im)]) * np.clip(w * 2, 0, 1)[..., None]
    out, room = np.zeros_like(im), int(3 * s)
    for i in np.unique(who[w > 0.05]):
        mine = who == i
        r, c = np.flatnonzero(mine.any(1)), np.flatnonzero(mine.any(0))
        box = np.s_[max(r[0] - room, 0) : r[-1] + room + 1, max(c[0] - room, 0) : c[-1] + room + 1]
        out[box] += own_detail(im[box], w[box] * mine[box], texel, mm)
    return out


def pieces(owner: np.ndarray, skin: np.ndarray, texel: float) -> tuple[np.ndarray, np.ndarray]:
    """A flat map is put together from many photographs. Which one each texel is from, and 0 to 1, how far away the next one is: within a few millimetres of where two meet nobody shall look
    at either. owner: 255 where there is none; skin: which texels of this part of the layout are any. Where the layout ends the skin goes on, so that is no such place."""
    import cv2
    from scipy.ndimage import distance_transform_edt

    who = cv2.medianBlur(cv2.resize(owner, skin.shape[::-1], interpolation=cv2.INTER_NEAREST), 5)
    who = who[tuple(distance_transform_edt(~skin, return_distances=False, return_indices=True))]
    edge = cv2.morphologyEx(who, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    return who, _ease(cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) * texel, 1.0, 6.0).astype(np.float32)


BONES = {"upper arm": ("shoulder", "arm", "elbow"), "forearm": ("arm", "elbow", "hand"), "thigh": ("hips", "leg", "knee"), "shin": ("leg", "knee", "foot")}  # a limb's bone between the one it hangs on and the one that follows


def along_bone(body: Body, part: str) -> np.ndarray:
    """How far down its bone each point of a limb lies: 0 at the joint it hangs on, 1 at the next one."""
    k, out, x = body.skin, np.zeros(len(body.x)), body.x
    share = lambda j: (k.lbs_w * (k.lbs_idx == k.joint[j])).sum(1).numpy()
    before, own, after = BONES[part]
    for s in ("left", "right"):
        name = lambda j: j if j in k.joint else f"{s}_{j}"
        a, b, c = share(name(before)), share(name(own)), share(name(after))
        side = (x[:, 0] > 0) == (x[b > 0.5, 0].mean() > 0)
        top, end = (np.average(x, axis=0, weights=np.clip(4 * u * b, 0, 1) ** 2 * side + 1e-12) for u in (a, c))
        t = np.clip((x - top) @ (end - top) / ((end - top) @ (end - top)), 0, 1)
        out = np.where(side, t, out)
    return out


def toward_legs(body: Body, over: float = 0.36) -> np.ndarray:
    """1 where the trunk ends in the legs, 0 at the lower ribs: belly, hips and back go over from the colour of the chest into that of the thighs. Within a hand and a half the waist, which is
    what sportswear leaves open, still had the chest's colour all alone, and she was of three colours."""
    k = body.skin
    share = lambda j: (k.lbs_w * (k.lbs_idx == k.joint[j])).sum(1).numpy()
    hip = np.average(body.x[:, 1], weights=np.clip(4 * share("hips") * (share("left_leg") + share("right_leg")), 0, 1) ** 2 + 1e-12)
    t = np.clip((hip + over - body.x[:, 1]) / over, 0, 1)
    return t * t * (3 - 2 * t)


def evened(body: Body, seen: np.ndarray, scene: np.ndarray, detail: tuple[np.ndarray, np.ndarray], photo: tuple[np.ndarray, np.ndarray], usual: np.ndarray, sure: np.ndarray, head: np.ndarray, face: np.ndarray, tones: np.ndarray | None = None, sharp: np.ndarray | None = None, along: dict | None = None, whole: np.ndarray | None = None, palm: np.ndarray | None = None, log=print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Colours below the neck without the steps and flushes that come from pictures in different light meeting there, and without the shade of places that no
    picture sees well (`sure`, see `well_seen`): their colour comes from the well seen skin around them, across the surface of the body.

    Ten views and a first photograph never agree about how red a thigh is, and where one ends and the next begins a step is left that no skin has. Over more
    than a hand's width skin of trunk and limbs hardly changes: so broad colour stays near what this part of this body has on the whole, and one part goes over
    into the next as softly as the bones do. Its tint is that of the first photograph, beside the face there (`tones`, for which `face` is the face's own colour);
    how light it is, no photograph can say, because light falls off along a body, so little of that goes in. Knees and elbows are a little pinker. What pictures show between a
    centimetre and a half and ten is not skin but light, or the difference between two of them: in a photograph from head to foot a leg is of one even tone with a fine pattern. So of that
    nothing goes in, and of what is broader than ten centimetres only a little. `sharp` says where a large, sharp picture
    was laid on the body: in the same part of the body nothing else is believed. `whole`: where the head's flat map stays as it is; its colour goes on
    into the body's from there. `detail`: what is finer than a centimetre and a half, at the
    texels and at the points, each picture's measured within itself, so that two that meet leave no step. `photo`: 0 to 1, how far a sharp photograph shows each texel and each point; only
    there its detail counts, everywhere else mottling and freckles are made up later (`mottled`, marks.py).
    Returns the points, the picture, and which points this was done for: there is no shade left in their colour."""
    ones = np.ones(len(seen))
    zone, ends = 1 - body.spread(np.clip(head, 0, 1), ones, 3), np.clip(body.hand + body.foot, 0, 1)
    # Red tells shade from skin: blood and a little melanin hardly take any of it. What is much darker in red than the same part of the body stands in shade.
    limb = zone * (1 - np.clip(body.palms, 0, 1))
    from .skin_origin import PARTS as BODY_PARTS
    from .skin_origin import joint_shares

    share, sharp = joint_shares(body.skin), np.zeros(len(seen)) if sharp is None else np.clip(sharp, 0, 1)
    covered = np.array([sharp[(share[:, i] > 0.6) & (zone > 0.5)].mean() if ((share[:, i] > 0.6) & (zone > 0.5)).any() else 0 for i in range(len(BODY_PARTS))]) > 0.25
    sure = np.maximum(sure * (1 - share @ covered), sharp)
    for _ in range(3):
        base = body.spread(seen[:, :1] - usual[:, :1], sure * (limb > 0.5) + 1e-9, 40)
        shade = (base + usual[:, 0] - seen[:, 0]) * (zone > 0.5)
        sure = np.minimum(sure, np.clip((0.18 - body.spread(shade, ones, 1)) / 0.10, 0, 1) * (1 - sharp) + sharp)  # the sharp ones are without their light already
    mid, slow = body.spread(seen, sure + 1e-6, 3), body.spread(seen, sure * (zone > 0.5) + 1e-9, 28)
    light = lambda d: (d @ TO_Y)[..., None]
    soft = lambda d, most: most[0] * np.tanh(light(d) / most[0]) + most[1] * np.tanh((d - light(d)) / most[1])
    d = slow - usual
    tint = lambda c: c - light(c)
    base, tone, there = np.zeros((len(BODY_PARTS), 3)), np.zeros((len(BODY_PARTS), 3)), np.zeros(len(BODY_PARTS), bool)
    for i in range(len(BODY_PARTS)):
        on = (share[:, i] > 0.6) & (sure > 0.5) & (zone > 0.5) & (body.palms < 0.1)
        there[i] = on.sum() > 20
        if there[i]:
            base[i] = tone[i] = np.median(d[on], 0)
            if tones is not None and np.isfinite(tones[i]).all():
                tone[i] = tint(face + tones[i]) - tint(np.median(usual[on], 0)) + light(base[i])
    for v in (base, tone):
        v[~there] = np.median(v[there], 0) if there.any() else 0
    calm = lambda v: np.clip(0.3 * light(v), -0.05, 0.05) + np.clip(tint(v), -0.3, 0.3)
    # A leg is not of one colour: pale at the hip, pink at the knee, pale again at the shin. Where the first photograph was read along the limbs, their tint goes with it.
    names, rows = list(BODY_PARTS), calm(tone)
    here = share @ rows
    for part, (t, tints) in (along or {}).items():
        i = names.index(part)
        on = (share[:, i] > 0.6) & (sure > 0.5) & (zone > 0.5) & (body.palms < 0.1)
        if on.sum() > 20:
            each = calm(tint(face + np.asarray(tints)) - tint(np.median(usual[on], 0)) + light(base[i]))
            at = along_bone(body, part)
            here += share[:, i : i + 1] * (np.column_stack([np.interp(at, t, each[:, c]) for c in range(3)]) - rows[i])
            if part == "thigh":
                here += (share[:, names.index("chest")] * toward_legs(body))[:, None] * (each[0] - rows[names.index("chest")])
    pinned = None
    if whole is not None and (whole > 0.9).any():
        pinned = body.spread(seen, whole + 1e-9, 4) - usual
        # What is left of the neck below the map is of the map's colour, and so is the trunk, down to where it goes over into the legs. A tone measured for them would be measured up on
        # the map, where it changes nothing, and grow from round to round: then a bib shows where the map ends.
        for part, goes in (("neck", np.ones(len(seen))), ("chest", 1 - toward_legs(body) if "thigh" in (along or {}) else np.ones(len(seen)))):
            i = names.index(part)
            on = (share[:, i] > 0.6) & (whole > 0.9)
            if on.sum() > 20:
                here += (share[:, i] * goes)[:, None] * (np.median(pinned[on], 0) - rows[i])
                log(f"[skin] {part}: goes on in the colour that the head's flat map ends with, red green blue {np.round(100 * np.median(pinned[on], 0)).astype(int).tolist()} in % against what is usual, not {np.round(100 * rows[i]).astype(int).tolist()}")
    tone = rows
    # Bones hand over within a few centimetres, skin does not: from a pale chest to a rosy upper arm it goes over the whole shoulder. What was seen is as broad as `slow` is.
    own, own_seen = here, body.spread(share @ base, ones, 28)
    each = np.asarray(body.near.sum(1)).ravel()[:, None]
    for _ in range(48 if not along else 40):
        own = body.near @ own / each
        if pinned is not None:
            own = own + (pinned - own) * whole[:, None]
    if palm is not None:  # palms and soles are of a warmer red than the backs of hands and feet, and that ends within a centimetre along their edge
        inner = np.clip(body.palms, 0, 1)
        on = (inner > 0.9) & (body.hand > 0.5)
        row = calm(tint(face + palm) - tint(np.median(usual[on], 0)))
        inner = body.spread(inner, ones, 2)[:, None]
        own = own * (1 - inner) + row * inner
        log(f"[skin] palms and soles: {np.round(100 * row).astype(int).tolist()} in % against what is usual, red green blue")
    # The fingers of a hand are of one colour; in small pictures each has the light of its own side.
    fingers = np.clip((body.skin.lbs_w * sum((body.skin.lbs_idx == body.skin.joint[j]) for j in body.skin.names if "_hand_" in j)).sum(1).numpy(), 0, 1)[:, None]
    both = fingers[:, 0] * sure * (zone > 0.5) > 0.5
    if both.sum() > 50 and sharp[both].mean() < 0.5:
        d = d * (1 - 0.8 * fingers) + np.median(d[both], 0) * 0.8 * fingers
    pink, more = np.array([0.03, -0.035, -0.02])[None] * (joints(body) * (1 - ends) * (1 - sharp))[:, None], sharp[:, None]
    limits = [v * (1 + 2 * more) for v in LIMITS["fine"]]
    new = usual + own + soft(body.spread(d - own_seen, sure * (zone > 0.5) + 1e-9, 140), LIMITS["broad"]) + pink  # 140 rounds are ten centimetres
    broad = body.paint(np.column_stack([(new - mid) * zone[:, None], new, zone, sharp]), scene.shape[0]).astype(np.float32)
    out, z = scene + broad[..., :3], broad[..., 6:7]
    fine, at_points_ = detail
    out = out * (1 - z) + (broad[..., 3:6] + soft(fine, [v * (1 + 2 * broad[..., 7:8]) for v in LIMITS["fine"]]).astype(np.float32) * photo[0][..., None]) * z
    v = lambda a, m: np.round(lab_of_rgb(np.exp(np.median(a[m], 0))), 1).tolist()
    leg = lambda s: (body.skin.lbs_w * (body.skin.lbs_idx == body.skin.joint[s])).sum(1).numpy()
    parts = {"thigh": leg("left_leg") + leg("right_leg") > 0.95, "knee": joints(body) * (body.x[:, 1] < 0.8) > 0.6, "shin and calf": leg("left_knee") + leg("right_knee") > 0.95, "forearm": (leg("left_elbow") + leg("right_elbow") > 0.95) & (body.hand < 0.05)}
    after = seen * (1 - zone[:, None]) + (new + soft(at_points_, limits) * photo[1][:, None]) * zone[:, None]
    parts["hidden"] = (sure < 0.2) & (zone > 0.95)
    log("[skin] below the neck, L a b before and after: " + "; ".join(f"{k} {v(seen, m)} {v(after, m)}" for k, m in parts.items() if m.sum() > 10) + "; tone of the parts against what is usual, red green blue in %: " + ", ".join(f"{k} {np.round(100 * t).astype(int).tolist()}" for k, t, h in zip(BODY_PARTS, tone, there) if h) + f"; {100 * parts['hidden'].sum() / max((zone > 0.95).sum(), 1):.0f}% of the points no picture sees well")
    return after, out, zone


# Blotches by their size in millimetres, from and to. For somebody of whom no sharp picture of an arm exists: how much log blood and log melanin differ
# from place to place at each size, and how far the two go together, on arms and legs and on neck and trunk. Read between the freckles of Ciara's sharp
# pictures (`unevenness`; all eight of them agree within a fifth). A sharp drawing has more of them than the photograph it was made from; the first photograph says
# how much of it each part of the body has (skin_origin.tones).
BLOTCHES = ((2, 4), (4, 8), (8, 16), (16, 32))
MOST = ((0.04, 0.04, 0.022, 0.006), (0.02, 0.02, 0.011, 0.003))  # log blood and log melanin that skin itself may differ by at each size
UNEVEN = {"limb": ((0.034, 0.041, 0.047, 0.025), (0.006, 0.010, 0.018, 0.012), 0.6), "trunk": ((0.029, 0.038, 0.054, 0.025), (0.008, 0.011, 0.020, 0.012), 0.6)}  # over 16 mm her legs from head to foot are all but even


def unevenness(index: Path, m: float, b: float, log=print) -> dict | None:
    """How much blood differs from place to place on this person's arms, legs and neck, by the size of the blotches, from the sharp pictures of them.

    Redness is what counts, green against red: neither shade nor a glint can make it. Freckles and a millimetre around them are left out, and the edge of
    the limb. For blotches of more than 16 mm a limb is too narrow; there the usual stands."""
    import cv2
    from PIL import Image

    root, table, cam, got = index.resolve().parents[3], Table(), Camera.load(), {"limb": [], "trunk": []}
    blood = np.log(table(np.array([m, m]), np.array([b - 0.1, b + 0.1])))
    slope = float((blood[1, 1] - blood[1, 0] - blood[0, 1] + blood[0, 0]) / 0.2)
    for part, e in json.loads(index.read_text())["parts"].items():
        f = root / e["file"]
        near = lambda what: f.with_name(f"{f.stem}_{what}.png")
        kind = "trunk" if part == "neck" else "limb" if part.startswith(("thigh", "leg", "upper_arm", "hand", "forearm")) else None
        if kind is None or "px_per_mm" not in e or not (near("half").is_file() and near("skin").is_file() and near("pigment").is_file()):
            continue
        im = np.asarray(Image.open(near("half")).convert("RGB"))
        (h, w), px = im.shape[:2], e["px_per_mm"] * im.shape[1] / Image.open(f).size[0]
        skin = cv2.resize(np.asarray(Image.open(near("skin")).convert("L")), (w, h), interpolation=cv2.INTER_AREA) > 230
        dots = cv2.resize(cv2.imread(str(near("pigment")), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535, (w, h), interpolation=cv2.INTER_AREA) > 0.008
        round_ = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * mm * px) | 1, int(2 * mm * px) | 1))
        clear = (cv2.erode(skin.astype(np.uint8), round_(8)) * (1 - cv2.dilate(dots.astype(np.uint8), round_(0.6)))).astype(np.float32)
        lit = np.log(np.maximum(cam.develop(to_linear(im)), 1e-4))
        red = ((lit[..., 1] - lit[..., 0]) / slope).astype(np.float32)
        blur = lambda mm: cv2.GaussianBlur(red * clear, (0, 0), mm / 2.35 * px) / np.maximum(cv2.GaussianBlur(clear, (0, 0), mm / 2.35 * px), 0.05)
        steps, ok = [blur(mm) for mm in (2, 4, 8, 16)], clear > 0.5
        if ok.sum() > 100 * px**2:
            got[kind].append([1.4826 * float(np.median(np.abs((p - q)[ok] - np.median((p - q)[ok])))) for p, q in zip(steps, steps[1:])])
    if not got["limb"]:
        return None
    out = {}
    for kind, (usual, brown, joined) in UNEVEN.items():
        rows = got[kind] or got["limb"]
        out[kind] = ((*np.clip(np.median(rows, 0), 0.01, 0.12).round(4).tolist(), usual[3]), brown, joined)
    log(f"[skin] blotches of {', '.join(f'{lo}-{hi}' for lo, hi in BLOTCHES)} mm in {sum(map(len, got.values()))} sharp pictures, log blood: " + "; ".join(f"{k} {v[0]}" for k, v in out.items()))
    return out


def by_part(usual: dict, first: np.ndarray | None, m: float, b: float) -> dict:
    """How uneven each part of the body is to be: as its kind is in the sharp pictures, but never more than the first photograph has it there."""
    from .skin_origin import PARTS as BODY_PARTS

    table, out = Table(), {}
    c = np.log(table(np.array([m, m]), np.array([b - 0.1, b + 0.1])))
    slope = abs(float((c[1, 1] - c[1, 0] - c[0, 1] + c[0, 0]) / 0.2))
    for i, part in enumerate(BODY_PARTS):
        blood, brown, joined = usual["trunk" if part in ("neck", "chest", "face") else "limb"]
        k = 1.0
        if first is not None and np.isfinite(first[i]).all():
            k = float(np.clip(np.median(first[i][1:] / slope / np.array(blood[1:3])), 0.4, 1.0))
        out[part] = (tuple(k * v for v in blood), tuple(k * v for v in brown), joined)
    return out


def mottled(layers: np.ndarray, own: np.ndarray | None, body: Body, x: np.ndarray, skip: np.ndarray, usual: dict, log=print) -> np.ndarray:
    """Skin is never of one colour: blood gathers in patches from a few millimetres to a few centimetres wide, and so does pigment. Where a photograph was read
    (`own`), they are in the map, and as many of each size are made up on the rest of the same limb. Where none was read, a hand is like its forearm, a foot like its shin and so on, and
    only somebody of whom there is no sharp picture at all gets `usual`. Patches of more than a centimetre and a half are light and not skin (see `evened`): of those there are few.

    The patches are laid out in space, so they cross the seams of the layout.
    """
    import cv2
    from scipy.optimize import nnls

    from .skin_origin import PARTS as LIMBS
    from .skin_origin import joint_shares

    size = layers.shape[0]
    texel = 960 * 1.8 / size
    rc, q, w = body.texels(size)
    r, c, corner = rc[:, 0], rc[:, 1], body.skin.quads[q]
    lerp = lambda v: np.einsum("nk,nk...->n...", w, np.asarray(v, np.float64)[corner]).astype(np.float32)
    shares = joint_shares(body.skin)
    good = 1 - np.clip(lerp(skip), 0, 1)
    own_ = np.zeros(len(rc), np.float32) if own is None else own[r, c]
    mask = np.zeros((size, size), np.float32)
    mask[r, c] = good
    blur = lambda a, mm: cv2.GaussianBlur(a, (0, 0), mm / 2.35 / texel)
    under = [np.maximum(blur(mask, mm), 1e-3) for mm in (BLOTCHES[0][0], *(b for _, b in BLOTCHES))]

    def sizes(v: np.ndarray) -> np.ndarray:
        """One row for each size of blotch: that part of a field, at every texel that is skin."""
        im = np.zeros((size, size), np.float32)
        im[r, c] = v * good
        steps = [blur(im, mm) / u for mm, u in zip((BLOTCHES[0][0], *(b for _, b in BLOTCHES)), under)]
        return np.stack([(a - b)[r, c] for a, b in zip(steps, steps[1:])])

    spread_ = lambda v, on: 1.4826 * np.median(np.abs(v[:, on] - np.median(v[:, on], 1, keepdims=True)), 1)
    m, b = sizes(layers[r, c, 0]), sizes(layers[r, c, 1])
    rng = np.random.default_rng(5)
    at = lerp(x) * 1000

    def patches(size_: tuple[float, float], waves: int = 56) -> np.ndarray:
        """Blotches of one size: waves of about their length through space, in every direction. Added up they have neither a grid nor lines, which is what random values joined on a grid
        and threads drawn round pale islands both had: from two metres away one saw a net of pale lines on back and legs."""
        way = rng.standard_normal((waves, 3))
        way *= (2 * np.pi / (size_[0] * np.exp(rng.uniform(np.log(2.0), np.log(3.9), waves))) / np.linalg.norm(way, axis=1))[:, None]
        phase, out = rng.uniform(0, 2 * np.pi, waves).astype(np.float32), np.zeros(len(at), np.float32)
        for a in range(0, len(at), 200_000):
            out[a : a + 200_000] = np.cos(at[a : a + 200_000] @ way.T.astype(np.float32) + phase).sum(1)
        return (out - out.mean()) / out.std()

    wide = BLOTCHES
    layer_b, layer_m = [patches(s) for s in wide], [patches(s) for s in wide]
    sample = rng.random(len(rc)) < 0.25
    brings = np.stack([spread_(sizes(v), sample & (good > 0.9)) for v in layer_b], 1) ** 2  # how much each layer gives to each size
    more_b, more_m = np.zeros(len(rc), np.float32), np.zeros(len(rc), np.float32)
    # Belly, hips and back lie between a chest that is nearly even and thighs that are not: up to three quarters of what the thighs have.
    names, low = list(LIMBS), toward_legs(body, 0.5)
    shares = np.column_stack([shares, shares[:, names.index("chest")] * low])
    shares[:, names.index("chest")] *= 1 - low
    seen_ = {}
    for i, part in enumerate(names):
        where = (lerp(shares[:, i]) > 0.8) & (good > 0.9) & (own_ > 0.95)
        if where.sum() > 20_000:  # some 140 square centimetres
            seen_[part] = tuple(np.minimum(spread_(v, where), top) for v, top in ((b, MOST[0]), (m, MOST[1])))
    if seen_:
        like = {"hand": ("forearm",), "foot": ("shin",), "forearm": ("upper arm",), "upper arm": ("forearm",), "thigh": ("shin",), "shin": ("thigh",)}
        for part in names:
            if part not in seen_ and (one := next((k for k in like.get(part, ()) if k in seen_), None)):
                seen_[part] = seen_[one]
        ratio = np.mean([np.sum(v[0]) / np.sum(usual[k][0]) for k, v in seen_.items() if k in usual])
        usual = {k: ((*seen_[k], v[2]) if k in seen_ else (np.minimum(ratio * np.asarray(v[0]), MOST[0]), np.minimum(ratio * np.asarray(v[1]), MOST[1]), v[2])) for k, v in usual.items()}
    usual = usual | {"belly": (*(0.75 * np.asarray(v) for v in usual["thigh"][:2]), usual["thigh"][2])}
    for i, part in enumerate([*names, "belly"]):
        on = lerp(shares[:, i])
        place = (on > 0.8) & (good > 0.9)
        if place.sum() < 3000:
            continue
        want_b, want_m, joined = (np.array(v) for v in usual[part])
        for word, where, share in (("photographed", place & (own_ > 0.95), own_), ("elsewhere", place & (own_ < 0.05), np.sqrt(np.clip(1 - own_**2, 0, 1)))):  # so that where one goes over into the other there is as much as on either side
            if where.sum() < 3000:
                where = place
            has_b, has_m = spread_(b, where), spread_(m, where)
            s_b, s_m = (np.sqrt(nnls(brings, np.maximum(w_**2 - h_**2, 0))[0]) for w_, h_ in ((want_b, has_b), (want_m, has_m)))
            if share[where].mean() > 0.2:
                log(f"[skin] {part}, {word}: log blood of blotches {np.round(has_b, 3)}, brought to {np.round(want_b, 3)}; log melanin {np.round(has_m, 3)}, to {np.round(want_m, 3)}")
            for k in range(len(wide)):
                more_b += on * share * s_b[k] * layer_b[k]
                more_m += on * share * s_m[k] * (joined * layer_b[k] + np.sqrt(1 - joined**2) * layer_m[k])
    out, here = layers.copy(), good
    for ch, more in ((0, more_m), (1, more_b)):
        im, on = np.zeros((size, size), np.float32), np.zeros((size, size), np.float32)
        im[r, c], on[r, c] = more * here, 1
        near = cv2.GaussianBlur(im, (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(on, (0, 0), 1.5), 1e-3)
        out[..., ch] += np.where(on > 0, im, near * (cv2.GaussianBlur(on, (0, 0), 1.5) > 0.02))
    return out


def with_marks(flat: dict) -> dict:
    """A turnaround may have been made without freckles, and says nothing about them. `marks`: where a flat map's picture is one that shows them. For maps that were written
    before they said so themselves: a picture without a single freckle in all of its place is one that shows none."""
    import cv2

    if "marks" in flat or "owner" not in flat:
        return flat
    owner, lost = flat["owner"], np.nan_to_num(flat["lost"].astype(np.float32))
    small = cv2.resize(lost, owner.shape[::-1], interpolation=cv2.INTER_AREA)
    has = [i for i in np.unique(owner) if i != 255 and small[owner == i].mean() > 2e-4]
    there = cv2.GaussianBlur(cv2.erode(np.isin(owner, has).astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 1.0)
    return flat | {"marks": cv2.resize(there, lost.shape[::-1], interpolation=cv2.INTER_LINEAR) * np.clip(np.nan_to_num(flat["trust"].astype(np.float32)), 0, 1)}


def traces(one: dict, most: float = 0.35) -> np.ndarray:
    """Small dark dots, scratches and the creases over a knee or a knuckle, as far as a flat map of a limb shows them and the body's own map is too coarse for them: how much darker than
    the skin right beside them, in log light. Only what stands out clearly; the rest of what is that fine is grain."""
    import cv2

    y = np.nan_to_num(one["colour"].astype(np.float32)) @ TO_Y.astype(np.float32)
    if "fine" in one:  # half of the shade in creases was taken for relief, which the page has none of its own for on limbs
        y = y + np.nan_to_num(one["fine"].astype(np.float32)) @ TO_Y.astype(np.float32)
    known = np.nan_to_num(one["trust"].astype(np.float32)) + (np.nan_to_num(one["drawn"].astype(np.float32)) if "drawn" in one else 0)
    t, mm = (known > 0.97).astype(np.float32), float(one["window"][2]) * 960 * 1.8 / len(y)
    if "calm" in one:  # where two photographs meet there is an edge, and an edge is no crease
        t *= cv2.resize(one["calm"], t.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.25
    beside = cv2.GaussianBlur(y * t, (0, 0), 0.9 / mm) / np.maximum(cv2.GaussianBlur(t, (0, 0), 0.9 / mm), 0.05)
    dark = np.maximum(beside - y, 0) * (cv2.erode(t, np.ones((9, 9), np.uint8)) > 0)
    count, which = cv2.connectedComponents((dark > 0.035).astype(np.uint8), connectivity=8)
    peak, at = np.zeros(count, np.float32), np.flatnonzero(which)
    np.maximum.at(peak, which.ravel()[at], dark.ravel()[at])
    return np.clip(dark - 0.02, 0, most) * (np.clip((peak - 0.07) / 0.03, 0, 1) * (np.arange(count) > 0))[which]


def paler(lost: np.ndarray, mm: float, share: float, small: float = 1.0) -> np.ndarray:
    """All the freckles of a sharp picture, together only `share` times as strong. The small faint ones, of which there are hundreds, stay as they are (`small` times as strong); the few
    large ones, which hold most of the light that is lost, give nearly all of it."""
    from .skin_origin import blobs, fainter

    which, at, mass = blobs(lost, mm)
    if len(mass) < 10 or share >= small:
        return lost * share
    lo, hi = -9.0, 4.0
    for _ in range(40):
        mid = (lo + hi) / 2
        gain = small * np.minimum(1, (np.exp(mid) / np.maximum(mass, 1e-4)) ** 0.3)
        lo, hi = (mid, hi) if (gain * mass)[1:].sum() < share * mass[1:].sum() else (lo, mid)
    return fainter(lost, which, at, np.maximum(gain, 0.25), 0.8)


def laid_down(one: dict, origin: dict | None, fine: int, say=lambda t: None) -> tuple:
    """The freckles of a flat map as the page gets them: where in a layout of `fine` texels a side they lie, how surely each place is from a picture that has any, and how much light they take there."""
    import cv2

    if "laid" in one:
        return one["laid"]
    # Every freckle where the sharp pictures have it, the small faint ones above all, which the first photograph is too coarse to show. A sharp
    # drawing turns them all up; together they get the strength they have in the first photograph.
    left, top, side = (float(v) for v in one["window"]) if "window" in one else (0.0, 0.0, HEAD)
    n_, r0, c0 = round(side * fine), round(top * fine), round(left * fine)
    box = np.s_[r0 : r0 + n_, c0 : c0 + n_]
    # A turnaround may have been made without freckles: `marks` says where the picture is one that has them.
    on_ = np.clip(cv2.resize(np.nan_to_num(one["marks" if "marks" in one else "trust"].astype(np.float32)), (n_, n_), interpolation=cv2.INTER_LINEAR) / 0.3, 0, 1)
    lost = cv2.resize(np.nan_to_num(one["lost"].astype(np.float32)), (n_, n_), interpolation=cv2.INTER_LINEAR)
    share = 0.6
    if origin is not None and "freckles" in origin:
        both = (origin["freckles_seen"][box] > 180) & (on_ > 0.9)
        if both.sum() > 1e5:
            share = float(np.clip(origin["freckles"][box][both].astype(np.float32).mean() / 255 * LOST / origin["steep"] / max(float(lost[both].mean()), 1e-6), 0.3, 1))
    head_ = left + side <= HEAD and top + side <= HEAD
    # Of a face there is a portrait as sharp as skin is seen; there the freckles are as it has them, but for a quarter of the light in the largest. On the page the smallest come out at three
    # quarters of what the map holds, because the picture they are read from is as fine as they are.
    share, small = (max(share, 0.9), 1.35) if head_ else (share, 1.0)
    if one.get("marks_as_seen"):
        share = small = 1.0
    one["laid"] = box, on_, paler(lost, 960 * 1.8 / fine / (1.8 if head_ else 1), share, small)
    say(f"freckles of the window {left} {top} {side} as its sharp pictures have them, all together times {share:.2f}")
    return one["laid"]


def grown(im: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """A picture that goes on evenly where nobody is sure of it, from what is round it."""
    import cv2

    a, w = im.astype(np.float32), sure.astype(np.float32)
    layers = [(a * w[..., None], w)]
    while min(layers[-1][1].shape) > 8:
        layers.append(tuple(cv2.resize(v, (v.shape[1] // 2, v.shape[0] // 2), interpolation=cv2.INTER_AREA) for v in layers[-1]))
    out = layers[-1][0] / np.maximum(layers[-1][1], 1e-6)[..., None]
    for c, k in layers[-2::-1]:
        out, t = cv2.GaussianBlur(cv2.resize(out, k.shape[::-1], interpolation=cv2.INTER_LINEAR), (0, 0), 1.0), np.clip(k * 4, 0, 1)[..., None]
        out = out * (1 - t) + c / np.maximum(k, 1e-6)[..., None] * t
    return a * w[..., None] + out * (1 - w[..., None])


TOES = (0.52, 1.75, 0.95)  # the bottom of a fold between toes: so much more melanin and blood, both in log, and light that a mark takes from blue (creases.between_toes)


def strewn(full: np.ndarray, cover: np.ndarray, skin: np.ndarray, texel: float, say) -> None:
    """Freckles for skin under cloth, where no picture says anything and marks.py draws none: those from beside the cloth, strewn by chance, as many as there at the hem and fewer the further
    in, because the sun does not get there. Written into `full`; cover and skin (which texels are any) may be coarser."""
    import cv2

    k = len(full) // len(cover)
    gap = cv2.distanceTransform((cover & skin).astype(np.uint8), cv2.DIST_L2, 5) * texel * k  # millimetres in from the hem, or from where an island of the layout ends
    r, c = np.nonzero(cover & skin)
    if not len(r):
        return
    room = round(60 / texel / k)
    r0, r1, c0, c1 = max(r.min() - room, 0), min(r.max() + room, len(cover)), max(c.min() - room, 0), min(c.max() + room, len(cover))
    part = full[r0 * k : r1 * k, c0 * k : c1 * k]
    far = cv2.distanceTransform((~(cover & skin)).astype(np.uint8), cv2.DIST_L2, 5) * texel * k
    beside = (skin & ~cover & (far < 60))[r0:r1, c0:c1]
    n, name, facts, _ = cv2.connectedComponentsWithStats((part * cv2.resize(beside.astype(np.uint8), part.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0.05).astype(np.uint8))
    use = [i for i in range(1, n) if 2 < facts[i, cv2.CC_STAT_AREA] and max(facts[i, cv2.CC_STAT_WIDTH], facts[i, cv2.CC_STAT_HEIGHT]) < 5 / texel]
    if not use:
        return
    rng, share = np.random.default_rng(3), len(use) / beside.sum()  # freckles to a coarse texel
    put = np.flatnonzero(rng.random(len(r)) < share * np.exp(-gap[r, c] / 30))
    for j, i in zip(put, rng.choice(use, len(put))):
        x, y, w, h = facts[i, :4]
        one = np.where(name[y : y + h, x : x + w] == i, part[y : y + h, x : x + w], 0)
        one = one[:: rng.choice((1, -1)), :: rng.choice((1, -1))]
        a, b = r[j] * k - h // 2, c[j] * k - w // 2
        if a >= 0 and b >= 0 and a + h <= len(full) and b + w <= len(full):
            full[a : a + h, b : b + w] = np.maximum(full[a : a + h, b : b + w], one)
    say(f"{len(put)} freckles strewn where cloth covers the skin, like the {len(use)} beside it")


def write_freckles(drawn: dict | None, origin: dict | None, wraps: list[dict], freckle: "Freckles", steep: float, cover: np.ndarray, skin: np.ndarray, ends: np.ndarray, toes: tuple | None, out: Path, size: int, say) -> dict:
    """Everybody's freckles and moles, in files of their own. Those that a photograph shows are laid down as it has them, the others are drawn (marks.py).
    Twice: four times as fine as the body's map, 0.2 mm a texel and 0.12 on the head, and twice as fine for small machines.
    steep: how much of a mark the first photograph makes, which is also what marks.py goes by. ends: hands and feet, which have their creases as relief (creases.py). toes: see `bake`."""
    import cv2

    fine, skin_share = 4 * size, float(skin.mean())
    texel, half = 960 * 1.8 / fine, fine // 2
    full = np.zeros((fine, fine), np.float32)

    by = origin.get("freckles_by_size") if origin is not None else None

    def usual(lost: np.ndarray, mm: float, where: int) -> np.ndarray:
        """Freckles from a sharp picture whose first photograph does not show the place: as strong as those of their size are where it does."""
        from .skin_origin import blobs, by_size, fainter

        if by is None or by.shape[1] < 2:
            return lost
        which, at, mass = blobs(lost, mm)
        return fainter(lost, which, at, by_size(mass, by[where], True), float(by[where][0, 1]))

    laid = [laid_down(one, origin, fine, say) for one in wraps]
    if drawn is not None:
        d = np.nan_to_num(drawn["body"].astype(np.float32))
        full = freckle.of_marks(d if len(d) == fine else cv2.resize(d, (fine, fine), interpolation=cv2.INTER_AREA))
        full = usual(full, texel, 1)
        if "face" in drawn:  # the face's own are sharper
            left, top, side = (float(v) for v in drawn.get("face_window", FACE))
            f = freckle.of_marks(np.nan_to_num(drawn["face"].astype(np.float32)))
            n, a, c = round(side * fine), round(left * fine), round(top * fine)
            full[c : c + n, a : a + n] = cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA if len(f) >= n else cv2.INTER_LINEAR)
        full /= steep
        del d
    for box, on_, lost in laid:
        full[box] = full[box] * (1 - on_) + lost * on_
    for one in wraps:
        left, top, side = (float(v) for v in one["window"]) if "window" in one else (0.0, 0.0, HEAD)
        if left + side <= HEAD and top + side <= HEAD:
            continue  # the head has relief of its own
        n_, r0, c0 = round(side * fine), round(top * fine), round(left * fine)
        more = cv2.resize(traces(one), (n_, n_), interpolation=cv2.INTER_AREA) / float(freckle.way @ TO_Y)
        k_ = fine // size
        more *= 1 - cv2.resize(ends[r0 // k_ : (r0 + n_) // k_, c0 // k_ : (c0 + n_) // k_], (n_, n_), interpolation=cv2.INTER_LINEAR)
        full[r0 : r0 + n_, c0 : c0 + n_] += more
        say(f"dots and creases of the window {left} {top} {side}: on {100 * (more > 0.03).mean() / max(float((np.nan_to_num(one['trust'].astype(np.float32)) > 0.5).mean()), 1e-3):.1f}% of its skin")
    if origin is not None and "freckles" in origin:
        t = np.clip((origin["freckles_seen"].astype(np.float32) / 255 - 0.4) / 0.2, 0, 1)  # where the skin turns away, the picture shows them drawn out to streaks
        t[cv2.resize(cover.astype(np.uint8), (fine, fine), interpolation=cv2.INTER_NEAREST) > 0] = 0
        for box, on_, _ in laid:
            t[box] *= 1 - on_
        full = full * (1 - t) + origin["freckles"].astype(np.float32) / 255 * LOST / steep * t
        say(f"freckles of {100 * (t > 0.5).mean() / skin_share:.0f}% of the skin as the photograph has them")
        del t
    strewn(full, cover, skin, texel, say)
    if not (full > 0.08).any():
        return {}
    head = freckle.under(full[:half, :half], texel / 1.8)  # its island is drawn larger
    full = freckle.under(full, texel)
    full[:half, :half] = head
    for one in wraps:
        if "spots" in one and not one.get("marks_as_seen"):  # what is finer than 3 mm: half from the sharp portraits, half from the map of all views
            from .close.head import freckles as finest

            louder = float(origin["louder"][2]) if origin is not None and origin.get("louder") else 1.0
            full[:half, :half] = finest(full[:half, :half], one, float(freckle.takes[2]) * louder)
    if toes is not None:
        hidden, dark = (cv2.resize(v, (half, half), interpolation=cv2.INTER_LINEAR) for v in toes)
        full[half:, half:] = full[half:, half:] * (1 - hidden) + TOES[2] / float(freckle.takes[2]) * dark
    there = full > 0.08
    most = max(0.5, float(np.quantile(full[there], 0.9995)))
    # Most freckles are hardly larger than two texels of the coarser file, and averaging makes them pale. What it takes is given back.
    small = cv2.resize(full, (2 * size, 2 * size), interpolation=cv2.INTER_AREA)
    kept = float((cv2.resize(small, (fine, fine), interpolation=cv2.INTER_LINEAR)[there] * full[there]).sum() / (full[there] ** 2).sum())
    code = lambda v: (np.rint(np.clip(v / most, 0, 1) * 85) * 3).astype(np.uint8)  # packed without loss, because the colours have nothing to do with each other
    for v, file in ((code(small / max(kept, 0.6)), "marks.webp"), (code(full), "marks_fine.webp")):
        k = len(v) // size
        tiles = [v[i // k * size :, i % k * size :][:size, :size] for i in range(k * k)]  # one square of the layout in each colour of each layer
        save_picture(np.vstack([np.dstack(tiles[i : i + 4]) for i in range(0, k * k, 4)]), out / file, exact=True)
    share, steps = float(there.mean()) / skin_share, np.linspace(0, most, 9)
    say(f"freckles cover {100 * share:.1f}% of the skin; the coarser file keeps {100 * kept:.0f}% of their strength, made up for")
    # Whoever has many freckles has skin that is uneven between them too.
    return {"marks": "marks.webp", "marks_fine": "marks_fine.webp", "marks_range": round(most / HAIR_RANGE, 5), "freckle_takes": np.round(freckle.takes, 3).tolist(),
            "marks_as_melanin": [np.round(steps, 3).tolist(), np.round(freckle.as_melanin(steps), 3).tolist()], "marks_pct_of_skin": round(100 * share, 2), "fine_pigment": round(0.3 + 0.7 * min(1.0, share / 0.02), 2)}


FRECKLE = (0.48, 0.75, 1.0)  # light that freckles take from red, green and blue, on the skin: for somebody whose own nobody has read
HAIR_RANGE = 1.5  # what the third colour of a map calls 255: light lost, before the colour of what loses it
LOST = 3.0  # what a freckle map read from the first photograph calls 255: light lost in blue, in log units of the picture


class Freckles:
    """How dark a freckle must be in the map so that it looks on the page as it does in its photograph.

    What a film makes of so much light is undone before (`lost_on_skin`), and the page puts it back. Between the two light spreads: what comes out right where it went in passes the mark twice,
    what wandered passes it once. So a small mark is paler, and more orange, than the pigment in it; the photograph shows it after that, the map needs it before. The unit is the light that the
    skin loses in blue.
    """

    def __init__(self, table: Table, m: float, b: float, takes=FRECKLE) -> None:
        from .marks import Pigment

        near, way, seen = table.weights[:3].sum(0), np.array(takes, float), np.asarray(Pigment.SEEN, float)
        self.way = way
        pale = near + (1 - near) / 2  # what is left of a small mark
        skin = table(m, b)[0]
        self.far = float(((1 - near) / 2 / pale) @ seen / seen.sum())
        self.takes = way / pale * (1 + GLOSS / skin)  # light mirrored off the surface passes no freckle
        self.seen, self.eye, self.steps = float(way @ seen), seen, np.linspace(0, table.m[-1] - m, 160)
        self.plain = np.maximum.accumulate(-(np.log(table(m + self.steps, np.full(160, b)) + GLOSS) - np.log(skin + GLOSS)) @ seen)

    def under(self, lost: np.ndarray, texel: float) -> np.ndarray:
        """From what a photograph loses to what the map must hold. texel: millimetres."""
        import cv2

        lost = lost.astype(np.float32)
        t = lost
        for _ in range(3):  # what spreads comes from about a millimetre around, so the middle of a large mark needs less
            t = np.maximum(lost - self.far * cv2.GaussianBlur(t, (0, 0), 1.2 / texel), 0)
        return t

    def of_marks(self, v: np.ndarray) -> np.ndarray:
        """What marks.py draws, log melanin that looks as dark as the picture, as light that a photograph loses."""
        return (np.interp(v, self.steps, self.plain) / self.seen).astype(np.float32)

    def as_melanin(self, t: np.ndarray) -> np.ndarray:
        """The other way round, for those who ask how much melanin a mark in the map stands for."""
        return np.interp(np.asarray(t) * self.seen, self.plain, self.steps).astype(np.float32)


def bake(ws: Path, tag: str, name: str, *, size: int = 2048, near: dict | None = None, origin: dict | None = None, wrap: dict | None = None, takes: list | None = None, person: np.ndarray | None = None, drawn: dict | None = None, truth: dict | None = None, uneven: dict | None = None, limbs: list[dict] | None = None, toes: tuple | None = None, log=print) -> dict:
    """Turn a character's photographed colour map into maps of melanin and blood. Run again whenever the pictures or the sculpt change.

    Under the base underwear (basewear.py) skin only carries on from what lies beside it, in tone, blood and blotches, and lets no light through: nothing seen there goes in.

    With close-ups (`near`, from `close_ups`) the person's colour is read from them, and the face gets a map of its own at eight times the detail.
    With the head's flat map (`wrap`, from wrap.py) all of the head comes from there, and no close-ups are needed. `limbs`: the same for other parts of the layout, each
    with its own `window`. `drawn`: freckles and moles from marks.py.
    `toes`: where the photographs cannot be believed between the toes, and how deep in a fold a place is there, over the layout's last quarter (creases.between_toes).
    `takes`: the colour of their freckles, see `freckle_colour`. `person`: the colour of their face, see `colour_of`. `uneven`: see `unevenness`.
    """
    import cv2
    from PIL import Image

    from . import basewear
    from .texture import beside_eyes

    t0 = time.monotonic()
    Image.MAX_IMAGE_PIXELS = None
    table, cam, body = Table(), Camera.load(), Body()
    x = np.load(ws / tag / "detail_rest.npy")[: len(body.x)].astype(np.float64)
    out = HOME / name
    out.mkdir(parents=True, exist_ok=True)
    photo = np.asarray(Image.open(ws / tag / "actor/albedo.png").convert("RGB"))
    small = cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA)
    rc, q, w = body.texels(size)
    scene = np.log(np.maximum(cam.develop(to_linear(small)), 1e-4)).astype(np.float32)
    # Metres inside the nearest hem. The colour map has cloth painted on there, so a centimetre beside it is not read either.
    worn = basewear.pattern(basewear.style_of(ws))[2][: len(x)].astype(np.float64)
    bare = worn < -0.010
    from_photo = None
    if origin is not None:
        scene, from_photo = with_origin(scene, origin, body, bare, log)
    # Colour around each point of the coarse mesh, without glints or hairs: the middle of the texels it touches.
    corner = body.skin.quads[q]
    cnt = sum(np.bincount(corner[:, j], w[:, j], len(x)) for j in range(4))

    def at_points(im: np.ndarray) -> np.ndarray:
        im = cv2.GaussianBlur(im, (0, 0), 3.0 * size / 2048)[rc[:, 0], rc[:, 1]]
        return np.column_stack([sum(np.bincount(corner[:, j], w[:, j] * im[:, c], len(x)) for j in range(4)) for c in range(3)]) / np.maximum(cnt, 1e-9)[:, None]

    seen = at_points(scene)
    texel_ = 960 * 1.8 / size
    skin_px = np.zeros((size, size), np.float32)
    skin_px[rc[:, 0], rc[:, 1]] = 1
    # Fine pattern comes from sharp photographs only. The ten pictures of the turnaround are too small for it, and where two of them meet there is an edge.
    detail = own_detail(scene, skin_px * (body.paint(bare * 1.0, size)[..., 0] > 0.5) * (0 if from_photo is None else from_photo), texel_)
    room, lid = from_lids(body, x)
    open_skin = (~body.hidden & ~body.face["brow"]).astype(np.float64) * np.clip((room - LID_ROOM[0]) / (LID_ROOM[1] - LID_ROOM[0]), 0, 1) * (cnt > 0) * bare
    # The person: middle colour of forehead, cheeks and chin.
    middle = lambda v, ok: np.mean([np.median(v[body.face[f] & ok], 0) for f in ("forehead", "cheek", "chin")], 0)
    face_log, who = middle(seen, open_skin > 0.9), Person(table)
    known = None if person is None else np.log(np.maximum(cam.develop(np.asarray(person, float)), 1e-4))
    # How much a picture makes of a freckle depends on how brightly it shows the skin under it. This is what the pictures they start from make of one in blue.
    makes = float(cam.slope(np.asarray(person, float) if person is not None else film.shown(np.exp(face_log)))[2])
    if origin is not None:
        origin = dict(origin) | {"steep": makes}
    if near is not None and "low" in near:
        near = dict(near)
        for key in ("low", "fine", "cover", "skin"):
            near[key] = near[key].astype(np.float32)
        # Develop the close-ups the way the camera model says pictures are made: contrast about grey, then exposure.
        near["fine"] = (near["fine"] / cam.slope(np.exp(near["low"]))).astype(np.float32)
        near["low"] = np.log(np.maximum(cam.develop(np.exp(near["low"])), 1e-4)).astype(np.float32)
        left, top, side = FACE
        place = np.zeros((len(x), 2))
        place[body.skin.quads.ravel()] = body.uv.reshape(-1, 2)
        spot = np.stack([(place[:, 0] - left) / side, ((1 - place[:, 1]) - top) / side], -1) * near["low"].shape[0] - 0.5
        ok = ((spot > 1) & (spot < near["low"].shape[0] - 2)).all(1)
        sample = lambda im: cv2.remap(im, spot[None, :, 0].astype(np.float32), spot[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0]
        close_log = middle(sample(near["low"]), ok & (sample(near["cover"]) > 0.9) & (open_skin > 0.9))
        misfit, m, b, tint, k = who.fit(np.exp(close_log if known is None else known), cam.exposure)
        shift_near = tint - k + (0 if known is None else known - close_log)  # the pictures are exp(k) times as bright as the skin itself
        shift = close_log + shift_near - face_log  # the ten views take their tint from the close-ups
    elif wrap is None:
        misfit, m, b, tint, k = who.fit(np.exp(face_log if known is None else known), cam.exposure)
        shift = tint - k + (0 if known is None else known - face_log)
    if takes is None and origin is not None and np.sum(origin.get("freckle_takes", 0)) > 0:
        takes = [float(v) for v in origin["freckle_takes"]]  # from the sharp pictures where there are any: in a small one the skin around has run into every freckle
    # What white.py found: the colour that the lamps of all portraits had in common is not the lamps', it is this person's. It holds for this person, so it goes from bake to bake.
    of_lamps = np.asarray(origin["white"], float) if origin is not None and origin.get("white") is not None else np.ones(3)
    free, below, sharp, whole = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x)), None  # where the colour has no light in it any more
    if wrap is not None:
        even = float(np.log(0.18 * (EVEN / 0.18) ** (1 / 1.35)))
        bright = None
        if truth is not None and "shown" in truth:
            v = np.zeros((len(x), 1))
            v[: len(truth["shown"])] = np.nan_to_num(truth["shown"][:, 2:3])
            known_ = np.isfinite(np.pad(truth["shown"][:, 2].astype(np.float64), (0, len(x) - len(truth["shown"])), constant_values=np.nan)) * 1.0
            bright = body.paint(np.where(body.spread(known_, np.ones(len(x)), 6)[:, None] > 0.02, body.spread(v, known_ + 1e-9, 6).reshape(-1, 1), 0), size)[: size // 2, : size // 2, 0]
        read_softly = wrap.pop("soft", None)
        wrap, limbs = lost_on_skin(developed_again(dict(wrap), even), bright), [lost_on_skin(developed_again(one, even)) for one in limbs or []]
        if read_softly is not None:  # each mark as deep and as soft as the portraits show it, see skin_marks.py
            from .skin_marks import lay

            wrap = lay(wrap, read_softly, takes or FRECKLE)
        elif "with_marks" in wrap:  # its colour holds the freckles, and the map of freckles brings them again
            way = np.float32(takes or FRECKLE)
            wrap["colour"] = np.nan_to_num(wrap["colour"].astype(np.float32)) + np.nan_to_num(wrap["lost"].astype(np.float32))[..., None] * way / way[2]
            log(f"[skin] {name}: marks of the head read from the portraits themselves on {100 * float((read_softly['sure'] > 0.5).mean()):.0f}% of its map")
        if "drawn" in wrap:  # skin that no photograph shows, drawn by the picture model on the flat map itself: as good as seen
            wrap["trust"] = np.clip(wrap["trust"].astype(np.float32) + wrap["drawn"].astype(np.float32), 0, 1)  # one fades where the other begins
        half, big = size // 2, wrap["colour"].shape[0]
        if "fine" in wrap:  # relief from the photograph's own light and shade, wherever nothing better has been worked out
            deep, sure = height_of(np.nan_to_num(wrap["fine"].astype(np.float32)), HEAD * float(np.median(layout_scale(body, x)[body.face["cheek"]])) / big)
            sure = sure * np.clip(wrap["trust"].astype(np.float32) * 2 - 1, 0, 1)
            if "height" not in wrap:
                wrap["height"], wrap["height_trust"] = deep, sure
            else:
                better, h = np.clip(np.nan_to_num(wrap["height_trust"].astype(np.float32)), 0, 1), np.nan_to_num(wrap["height"].astype(np.float32))
                both = (better > 0.8) & (sure > 0.8)
                steep = lambda im: float(np.sqrt(np.mean(np.diff(im, axis=1)[both[:, 1:]] ** 2)))
                even = float(np.clip(steep(h * better) / max(steep(deep), 1e-6), 0.3, 1.5)) if both.sum() > 1e4 else 1.0  # as deep as where both are known
                left_ = np.clip(1 - better / 0.8, 0, 1) * sure
                wrap["height"] = (h * better + deep * even * left_) / np.maximum(better + left_, 0.05)
                wrap["height_trust"] = np.clip(better + left_, 0, 1)
                log(f"[skin] relief from its own file on {100 * (better > 0.5).mean():.0f}% of the head's map, from light and shade on {100 * (left_ > 0.5).mean():.0f}% more, there times {even:.2f}")
        t = np.clip(wrap["trust"].astype(np.float32), 0, 1)
        down = lambda im: cv2.resize(im, (half, half), interpolation=cv2.INTER_AREA)
        t2 = down(t)
        if "owner" in wrap:
            wrap["colour"] = across_seams(body, wrap, t, log)
        # No picture shows skin under a brow. There the flat map carries on from beside it (wrap.py), without a pattern: that is the colour to take, but nothing to read a pattern from. The ten
        # views have hair there, and what they were cleaned to has another tone than the close pictures: a pale patch above each brow.
        brows = np.clip(20 * sum(np.asarray(body.skin.groups[k], float) for k in ("left_brow_region", "right_brow_region")), 0, 1)
        known_colour = np.maximum(t, cv2.resize(body.paint(brows, size)[:half, :half, 0], (big, big), interpolation=cv2.INTER_LINEAR).astype(np.float32))
        t2c = down(known_colour)
        flat = np.dstack([down(im * known_colour) for im in cv2.split(np.nan_to_num(wrap["colour"].astype(np.float32)))]) / np.maximum(t2c, 1e-4)[..., None]
        t2, t2c = (np.clip(im * 1.5 - 0.5, 0, 1) for im in (t2, t2c))
        place = np.zeros((len(x), 2))
        place[body.skin.quads.ravel()] = body.uv.reshape(-1, 2)
        spot = (np.stack([place[:, 0], 1 - place[:, 1]], -1) * size - 0.5).astype(np.float32)
        in_head = (spot < half - 1).all(1)
        ask = lambda im: cv2.remap(im, spot[None, :, 0], spot[None, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        free = ask(cv2.GaussianBlur(t2c, (0, 0), 1.0)) * in_head
        clear_face = in_head & (free > 0.9) & (open_skin > 0.9)
        close_log = middle(ask(cv2.GaussianBlur(flat, (0, 0), 1.5)), clear_face)
        dry = bool(wrap.get("dry", any(key in wrap for key in ("shade", "fine", "drawn"))))  # an albedo has no shine in it; everything below expects skin with its shine
        misfit, m, b, tint, k = who.fit(np.exp(close_log if known is None else known), cam.exposure, dry and known is None)
        by = tint - k
        if known is not None:
            by = (np.log(np.maximum(np.exp(known + tint - k) - GLOSS, 1e-4)) if dry else known + tint - k) - close_log
        if origin is not None and origin.get("head"):  # one tint for all of the head: what the page's portraits still lacked beside the photographs, from skin_tone.py
            by = by + np.asarray(origin["head"], float)
        as_skin = (lambda c: np.log(np.exp(c + by.astype(np.float32)) + np.float32(GLOSS))) if dry else (lambda c: c + by.astype(np.float32))
        flat, wrap["skin"] = as_skin(flat), as_skin(wrap["colour"].astype(np.float32))
        if truth is not None:
            more = as_photographed(body, x, truth, ask(cv2.GaussianBlur(flat, (0, 0), 1.0)), clear_face, flat, log).astype(np.float32)
            flat, wrap["skin"] = flat + more, wrap["skin"] + cv2.resize(more, (big, big), interpolation=cv2.INTER_LINEAR)
            if "mouth" in truth:
                lip_ = cv2.resize(body.paint(body.lip * 1.0, size)[:half, :half, 0], (big, big), interpolation=cv2.INTER_LINEAR)
                wrap["skin"] = mouth_in_place(truth, wrap["skin"], wrap["trust"], lip_, HEAD * float(np.median(layout_scale(body, x)[body.face["cheek"]])) / big, log)
                u0, v0, u1, v1 = (int(np.floor(float(v) / HEAD * half)) for v in truth["mouth_at"])
                flat[v0:v1, u0:u1] = down(wrap["skin"])[v0:v1, u0:u1]
        beside_ = origin.get("places") if origin is not None else None
        if beside_ is not None:
            mm_ = HEAD * float(np.median(layout_scale(body, x)[body.face["cheek"]])) / big
            lip_ = cv2.GaussianBlur(cv2.resize(body.paint(body.lip * 1.0, size)[:half, :half, 0], (big, big), interpolation=cv2.INTER_LINEAR), (0, 0), 0.4 / mm_)
            more = beside_portraits(beside_, wrap["skin"].astype(np.float32), t, np.clip(lip_ * 1.6, 0, 1), mm_, log)
            wrap["skin"] = wrap["skin"] + more
            flat = flat + down(more)
            if "shine" in beside_:
                wrap["shine_beside_portraits"] = beside_["shine"]
            if "moles" in beside_:
                from .skin_origin import PARTS as BODY_PARTS
                from .skin_origin import joint_shares

                below_jaw = joint_shares(body.skin)[:, [list(BODY_PARTS).index(k) for k in ("neck", "chest")]].sum(1)
                wrap["lost"] = plain_neck(wrap["lost"], cv2.resize(body.paint(below_jaw, size)[:half, :half, 0], (big, big), interpolation=cv2.INTER_LINEAR), float(beside_["moles"]), mm_, log)
        # From a step away hundreds of small freckles are not seen as such any more: they are part of the colour of the skin. The pictures that the colour is from were taken from there and have
        # it in them, so what the freckles take away on the whole is given back to the skin between them. Counted twice it is a brown haze on both cheeks.
        fine_ = Freckles(table, m, b, takes or FRECKLE)
        _, on_, lost_ = laid_down(wrap, origin, 4 * size, lambda t: log(f"[skin] {name}: {t}"))
        taken = fine_.under(lost_ * on_, 960 / (4 * size)) * (0.0 if "with_marks" in wrap else 1.0)  # there it is given back already, see skin_marks.lay
        taken = cv2.GaussianBlur(down(taken), (0, 0), 3.0 / (960 / size))[..., None] * np.asarray(fine_.takes, np.float32)
        flat, wrap["skin"] = flat + taken, wrap["skin"] + cv2.resize(taken, (big, big), interpolation=cv2.INTER_LINEAR)
        log(f"[skin] {name}: freckles take {np.round(100 * np.median(ask(taken)[body.face['cheek'] & clear_face], 0), 1).tolist()}% of red, green and blue on the cheeks all in all; the skin between them is that much lighter")
        # All of it stays of one piece, down to where the map ends below the collar bones: there the body begins, over a hand's width.
        whole = np.clip(body.spread((free > 0.9) * 1.0, np.ones(len(x)), 5) * 2 - 1, 0, 1)
        shift = middle(ask(cv2.GaussianBlur(flat, (0, 0), 1.5)), clear_face) - face_log  # the rest of the body takes its tint from there
        # From here on the flat map is what was seen of the head.
        ramp, ramp_colour = (cv2.GaussianBlur(cv2.erode(im, np.ones((3, 3), np.uint8)), (0, 0), 2.0)[..., None] for im in (t2, t2c))
        scene[:half, :half] = scene[:half, :half] * (1 - ramp_colour) + (flat - shift.astype(np.float32)) * ramp_colour
        head_texel = HEAD * float(np.median(layout_scale(body, x)[body.face["cheek"]])) / half
        detail[:half, :half] = detail[:half, :half] * (1 - ramp) + own_detail(flat, t2, head_texel) * ramp
        from_photo = np.zeros((size, size), np.float32) if from_photo is None else from_photo.copy()
        from_photo[:half, :half] = np.maximum(from_photo[:half, :half], ramp[..., 0])
        sharp = np.maximum(sharp, free)
        for one in limbs or []:
            left, top, side = (float(v) for v in one["window"])
            n_, r0, c0 = round(side * size), round(top * size), round(left * size)
            t = np.clip(np.nan_to_num(one["trust"].astype(np.float32)) + (np.nan_to_num(one["drawn"].astype(np.float32)) if "drawn" in one else 0), 0, 1)
            down_ = lambda im: cv2.resize(im, (n_, n_), interpolation=cv2.INTER_AREA)
            w_ = down_(t)
            colour = np.dstack([down_(np.nan_to_num(im) * t) for im in cv2.split(one["colour"].astype(np.float32))]) / np.maximum(w_, 1e-4)[..., None]
            w_ = np.clip(w_ * 1.5 - 0.5, 0, 1)
            on_ = cv2.GaussianBlur(cv2.erode(w_, np.ones((3, 3), np.uint8)), (0, 0), 2.0)[..., None]
            box = np.s_[r0 : r0 + n_, c0 : c0 + n_]
            colour = as_skin(colour)
            who_, one["calm"] = pieces(one["owner"], skin_px[box] > 0, texel_) if "owner" in one else (None, np.ones((n_, n_), np.float32))
            scene[box] = scene[box] * (1 - on_) + (colour - shift.astype(np.float32)) * on_
            detail[box] = detail[box] * (1 - on_) + own_detail(colour, w_, texel_, who=who_) * on_
            from_photo[box] = from_photo[box] * (1 - on_[..., 0]) + on_[..., 0] * one["calm"]
            there = ((spot >= [c0, r0]) & (spot < [c0 + n_ - 1, r0 + n_ - 1])).all(1)
            sharp = np.maximum(sharp, there * cv2.remap(cv2.GaussianBlur(w_, (0, 0), 1.0), spot[None, :, 0] - c0, spot[None, :, 1] - r0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0])
            log(f"[skin] a flat map of {100 * on_.mean() * side**2 / (len(rc) / size**2):.0f}% of the skin, window {left} {top} {side}")
        seen = at_points(scene)
        log(f"[skin] {100 * ramp.mean() * 0.25 / (len(rc) / size**2):.0f}% of the skin comes from the head's flat map")
    own, own_share = who.own(tint, m, b, wrap is not None and dry and known is None)
    log(f"[skin] {name}: melanin {100 * np.exp(m):.2f}%, blood {100 * np.exp(b):.2f}%, tint {np.round(np.exp(tint), 3)}, of which {100 * own_share:.0f}% are the person's own colour, exposure {np.exp(k):.2f}, misfit {misfit:.1f} ({time.monotonic() - t0:.0f}s)")
    if near is not None and near.get("parts"):
        # The colour of limbs is where the pictures of a set differ most, and most from the face. Other pictures that show face and limb in the same
        # light say which colour is right. How light the parts are, and all that differs within one, stays as the ten views have it.
        off, sum_w = np.zeros((len(x), 3)), np.zeros(len(x))
        for part, (colour, cast) in near["parts"].items():
            w_part = body.hand * (1 - body.palms) if part == "back of hand" else sum((body.skin.lbs_w * (body.skin.lbs_idx == body.skin.joint[j])).sum(1).numpy() for j in PARTS[part])
            there = (w_part > 0.7) & (open_skin > 0.5) & ((body.n[:, 2] > 0.2) | (part == "back of hand"))
            d = colour + (tint if cast is None else cast) - np.median(seen[there] + shift, 0)
            off, sum_w = off + w_part[:, None] * (d - d.mean()), sum_w + w_part
            log(f"[skin] {name}: {part}, colour from its own picture, factors {np.round(np.exp(d - d.mean()), 3)}")
        seen = seen + off / np.maximum(sum_w, 1)[:, None]
    seen = body.spread(seen + shift, np.maximum(open_skin, 1e-6), 2)
    mean_blood = 0.5 * (np.median(body.blood[body.face["forehead"]]) + np.median(body.blood[body.face["cheek"]]))
    m0, b0 = m + body.melanin * (1 - body.palms) + body.palms * palm_shift(m), body.blood + (b - mean_blood)
    sky = open_sky(body, x)
    if origin is not None or wrap is not None:
        from .skin_origin import joint_shares

        near_head = np.clip(joint_shares(body.skin)[:, 0] * 1.6 - 0.3, 0, 1)  # the neck goes with the body, so that no picture of it ends across the chest, unless the head's flat map goes on down there
        near_head = near_head if whole is None else np.maximum(near_head, whole)
        well = np.maximum(well_seen(ws, body, x, sky), sharp)
        tones_ = np.asarray(origin["tones"], float) if origin is not None and "tones" in origin else None
        # Where the photographs end, their pattern goes over into the one that is made up, over a centimetre and a half on the surface of the body: a seam of the layout is no such end.
        shown_ = np.zeros((size, size), np.float32) if from_photo is None else from_photo
        inner = np.clip(body.spread(sum(np.bincount(corner[:, j], w[:, j] * (shown_ > 0.02)[rc[:, 0], rc[:, 1]], len(x)) for j in range(4)) / np.maximum(cnt, 1e-9) * bare, np.ones(len(x)), 4) * 2.4 - 1.4, 0, 1)
        shown_ = shown_ * np.clip(body.paint(inner, size)[..., 0], 0, 1)
        if from_photo is not None:
            from_photo = shown_ if whole is None else np.maximum(shown_, from_photo * np.clip(body.paint(whole, size)[..., 0], 0, 1))
        seen, scene, below = evened(body, seen, scene + shift.astype(np.float32), (detail, at_points(detail)), (shown_, inner), np.log(table(m0, b0) + GLOSS), open_skin * bare * well, near_head, middle(seen, open_skin > 0.9), tones_, sharp * open_skin * bare, origin.get("along") if origin is not None else None, whole, origin.get("palm") if origin is not None else None, log)
        scene = scene - shift.astype(np.float32)
        free = np.maximum(free, below)
        if from_photo is not None:
            from_photo = from_photo * (1 - body.paint(below * (1 - np.clip(well * 2, 0, 1)), size)[..., 0])
    fold, head = np.clip((0.72 - sky) / 0.4, 0, 1), body.spread((np.asarray(body.skin.groups["head"]) > 0.5) * 1.0, np.ones(len(x)), 6)
    hollow = hollow_shade(sky, float(table(np.array([m]), np.array([b])).mean()))
    # Under the chin and in folds the pictures show shade more than skin. There the colour of the skin around counts, a few centimetres far.
    jaw = under_jaw(body, x)
    clear = np.maximum(head * (sky > 0.62), np.clip((sky - 0.55) / 0.2, 0, 1)) * open_skin * (1 - jaw) ** 2
    clear = np.maximum(clear, free * (sky > 0.3))
    around, reach = body.spread(seen, clear + 1e-9, 24), np.clip(body.spread(clear, np.ones(len(x)), 24) / 0.15, 0, 1)
    away = ((1 - np.clip(clear, 0, 1)) * reach * (1 - np.clip(body.hand + body.foot + body.palms, 0, 1)) * ~body.lip * (1 - body.spread(body.ears * 1.0, np.ones(len(x)), 2)) * np.maximum(np.maximum(1 - head, x[:, 1] < x[body.face["chin"], 1].mean()), jaw))[:, None]
    seen = seen * (1 - away) + around * away
    share = shade_share((seen - np.log(table(m0, b0) + GLOSS)) @ TO_Y, hollow, np.maximum(open_skin * (1 - body.palms) * ~body.lip * (1 - free), 1e-6))
    log(f"[skin] {name}: hollows are {share:.2f} as dark as under an even sky ({time.monotonic() - t0:.0f}s)")
    lit_ = (1 - free)[:, None]  # where the light is out already, all that is left is melanin and blood
    sd = np.array([0.45, 0.60, 0.22]) * (1 + (fold * (1 - free))[:, None] * (np.array([0.3, 0.5, 1.5]) - 1)) * np.hstack([np.ones((len(x), 2)), (lit_ + 1.15 * (1 - lit_)) * (1 - 0.75 * below[:, None])])  # there it is how light this skin is beyond its pigments, see `fairness`
    p = solve_points(table, seen, (open_skin * (1 - body.palms * (1 - below)))[:, None] * (1 - below[:, None] * [0, 0, 0.9]), m0, b0, share * hollow * (1 - free) * (1 - away[:, 0]), sd, VIEW_NOISE, np.maximum(head * fold, np.clip((0.55 - sky) / 0.3, 0, 1)) * (1 - free), GLOSS * (1 - free), (who.veil - 1) * GLOSS)
    # Lips have thin, clear skin over much blood; their own picture decides how much.
    lip = np.flatnonzero(body.lip)
    p, white = p[:, :3].copy(), p[:, 3]
    p[lip] = solve_points(table, seen[lip], np.ones(len(lip)), np.full(len(lip), m + np.log(0.6)), np.full(len(lip), np.log(0.05)), 0.0, (0.5, 0.7, 0.2), hollow=0.0)[:, :3]  # red skin is darker than the rest: that is not shade
    p[body.hidden, 0], p[body.hidden, 1], p[body.hidden, 2] = np.minimum(m, np.log(0.01)), np.log(0.07), 0
    p[body.socket, 0] = m + np.log(0.7)  # the rim of the lids is rosier than the skin around it, but as dark or light as its owner
    # The sculpt closes the nostrils after some millimetres. The real ones go on, and what little light comes back out has met their lining several times, which takes
    # all but the red out of it: from the rim inwards skin goes over into a dark reddish brown.
    pits, inward = np.zeros(len(x), bool), np.zeros(len(x))
    for v, deep in body.nostrils(x):
        pits[v], inward[v] = True, 0.4 + 0.6 * deep
    if pits.any():
        from scipy.spatial import cKDTree

        near_pit = np.clip((0.006 - cKDTree(x[pits]).query(x)[0]) / 0.003, 0, 1) * ~pits * ~np.asarray(body.lip)
        inward = np.maximum(inward, near_pit * np.clip((0.5 - sky) / 0.35, 0, 1) * 0.45)
        inward = body.spread(inward, np.ones(len(x)), 1)
        p[:, 0] += inward * (np.log(0.25) - p[:, 0])
        p[:, 1] += np.clip(2 * inward, 0, 1) * (np.log(0.22) - p[:, 1])
    keep = 1.0 - (body.lip | body.hidden | (inward > 0.05))
    for c in range(3):
        p[:, c] = np.where(keep > 0, body.spread(p[:, c], keep + 1e-9, 2), p[:, c])
    log(f"[skin] {name}: points solved, lips seen as {np.round(lab_of_rgb(np.exp(np.median(seen[lip], 0))), 1)}, solved as {np.round(lab_of_rgb(np.median(table(p[lip, 0], p[lip, 1]), 0) + GLOSS), 1)} with light {np.median(p[lip, 2]):.2f} ({time.monotonic() - t0:.0f}s)")
    # From a centimetre beside the hems on nothing was read. There skin carries on from what lies round it, and nobody can tell where cloth was.
    p = carried_on(body, p, ~bare)
    # Pictures have limbs of a cooler pink than melanin and blood can make. What is left between the two in blue goes into a colour of its own.
    rosy = LID[1] * lid + below * np.clip(carried_on(body, body.spread((seen - np.log(table(p[:, 0], p[:, 1]) + GLOSS) - p[:, 2:3])[:, 2], open_skin * bare + 1e-6, 4), ~bare), -ROSY, ROSY)
    maps = body.paint(np.column_stack([p, body.spread(body.face["brow"] * 1.0, np.ones(len(x)), 2), open_skin, body.lip * 1.0, fold, worn, rosy]), size)
    scene[..., 2] -= maps[..., 8]
    cover, near_cloth = maps[..., 7] > 0.004, np.clip((maps[..., 7] + 0.014) / 0.004, 0, 1).astype(np.float32)
    from_photo = None if from_photo is None else from_photo * (1 - near_cloth)
    # What the smooth skin does not explain: hairs of the brow, and true marks such as freckles and moles.
    model = np.log(table(maps[..., 0].ravel(), maps[..., 1].ravel()).reshape(size, size, 3) + GLOSS) + maps[..., 2:3]
    left_over = ((scene + shift) @ TO_Y - (model @ TO_Y)).astype(np.float32)
    px = size / 2048
    brow = np.clip(maps[..., 3] * 1.6, 0, 1)
    # Hairs are dark against the bare skin right beside them, not against the whole face, whose light may still be uneven.
    calm = cv2.GaussianBlur(left_over, (0, 0), 1.2 * px)
    beside = cv2.GaussianBlur(cv2.dilate(calm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(41 * px) | 1, int(41 * px) | 1))), (0, 0), 14 * px)
    hair = np.clip(beside - left_over - 0.10, 0, 1.5) * brow
    high = left_over - cv2.GaussianBlur(left_over, (0, 0), 5.0 * px)
    plain = high[rc[:, 0], rc[:, 1]][maps[rc[:, 0], rc[:, 1], 7] < -0.010]
    level = 1.4826 * np.median(np.abs(plain - np.median(plain)))
    # A freckle or mole is dark in every direction; a crease only across. Creases belong to the shape, which shades itself.
    g = cv2.GaussianBlur(high, (0, 0), 1.5 * px)
    xx, yy, xy = cv2.Sobel(g, cv2.CV_32F, 2, 0), cv2.Sobel(g, cv2.CV_32F, 0, 2), cv2.Sobel(g, cv2.CV_32F, 1, 1)
    mid, gap = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy**2)
    dot = np.clip(((mid - gap) / np.maximum(mid + gap, 1e-6) - 0.35) / 0.25, 0, 1) * (mid > 0)
    dot = cv2.GaussianBlur(cv2.dilate(dot.astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), 1.2 * px)
    trusted = cv2.erode(np.clip(maps[..., 4], 0, 1).astype(np.float32), np.ones((int(9 * px) | 1, int(9 * px) | 1), np.uint8))
    rim = cv2.dilate(np.clip(maps[..., 5] * 2, 0, 1).astype(np.float32), np.ones((int(11 * px) | 1, int(11 * px) | 1), np.uint8))
    limbs_end = np.clip(body.paint(np.maximum(body.hand, body.foot), size)[..., 0] * 3, 0, 1)  # between fingers and toes dark spots are shade
    mark = (1 - limbs_end) * np.maximum(-high - 2.0 * level, 0) * np.clip(dot, 0, 1) * (1 - brow) * trusted**2 * (1 - rim) * (1 - np.clip(maps[..., 6], 0, 1))
    grid = np.log(table(np.tile(table.m, 48), np.repeat(table.b, 64)) @ TO_Y).reshape(48, 64)
    # Melanin that would darken this very skin by as much as the mark does.
    from scipy.ndimage import map_coordinates

    yx = np.stack([(maps[..., 1] - table.b[0]) / (table.b[1] - table.b[0]), (maps[..., 0] - table.m[0]) / (table.m[1] - table.m[0])])
    at = np.flatnonzero(mark.ravel() > 0.01)
    row, col, want = yx[0].ravel()[at], yx[1].ravel()[at], mark.ravel()[at]
    y0, col2 = map_coordinates(grid, [row, col], order=1, mode="nearest"), col.copy()
    for step in (16, 8, 4, 2, 1, 0.5, 0.25):
        go = np.minimum(col2 + step, 63)
        col2 = np.where(y0 - map_coordinates(grid, [row, go], order=1, mode="nearest") < want, go, col2)
    add = np.zeros(size * size)
    add[at] = (col2 - col) * (table.m[1] - table.m[0])
    marks = add.reshape(size, size)
    layers = np.dstack([maps[..., 0] + marks * (drawn is None), maps[..., 1], hair]).astype(np.float32)
    if from_photo is not None:
        # The photograph shows more than one colour to a point of the mesh: blotches down to some millimetres.
        # The white that the surface mirrors was found for each point of the mesh; without taking it off here too, skin would come out paler than it was solved.
        plain_ = table(maps[..., 0].ravel(), maps[..., 1].ravel()).reshape(size, size, 3) + GLOSS
        veil = np.log(1 + body.paint(body.spread(white, open_skin + 1e-6, 2), size) / plain_)
        got = solve_texels(table, (scene + shift - veil).astype(np.float32), from_photo, maps[..., :3].astype(np.float32), (0.35, 0.6, 0.12), 0.03, 5, 0.0)
        layers[..., :2] += (got[..., :2] - maps[..., :2]) * from_photo[..., None]
    still = np.clip(np.maximum.reduce([body.lip * 1.0, body.hidden * 1.0, body.face["brow"] * 1.0, body.socket * 1.0]), 0, 1)
    still = np.maximum(still, 1 - body.spread(below, np.ones(len(x)), 2)) if wrap is not None else still  # the face has its own from the flat map
    calm_layers = layers.copy()
    level = close_borders(body, layers[..., :2], np.clip(1 - body.spread(np.maximum(body.lip * 1.0, body.hidden * 1.0), np.ones(len(x)), 1) * 4, 0, 1), log=log) if wrap is not None else None
    if level is not None:
        layers[..., :2] += level
        calm_layers[..., :2] += level
    layers = mottled(layers, from_photo, body, x, still, by_part(uneven or UNEVEN, np.asarray(origin["uneven"], float) if origin is not None and "uneven" in origin else None, m, b), log)
    log(f"[skin] {name}: blotches where no photograph shows any ({time.monotonic() - t0:.0f}s)")
    enc = lambda v, lo, hi: np.clip((v - lo) / (hi - lo), 0, 1)
    noise = np.random.default_rng(0)
    code = lambda im: np.clip(np.rint(np.dstack([enc(im[..., 0], table.m[0], table.m[-1]) * 255 + noise.random(im.shape[:2]) - 0.5, enc(im[..., 1], table.b[0], table.b[-1]) * 255 + noise.random(im.shape[:2]) - 0.5, np.clip(im[..., 2] / HAIR_RANGE, 0, 1) * 255]
                                     + ([128 + np.clip(im[..., 3] / 0.2, -1, 1) * 127] if im.shape[2] > 3 else []))), 0, 255).astype(np.uint8)
    extra, freckle = {}, Freckles(table, m, b, takes or FRECKLE) if drawn is not None or wrap is not None or origin is not None and "freckles" in origin else None
    if freckle is not None:
        layers[..., 2] = 0  # freckles have the place of painted brows
    if wrap is not None:
        face, extra = face_from_wrap(table, body, x, wrap | ({"folded": near["folded"]} if near is not None and "folded" in near else {}), p, m, log)
        rim = None
        if origin is not None and "rims" in (origin.get("places") or {}):  # the darker, redder skin round the eyes, which lies among the lashes (skin_page_colour.py): as pigment, blood and light
            r, d = np.nan_to_num(np.asarray(origin["places"]["rims"], np.float32)), 0.1
            here = np.log(table(np.array([m]), np.array([b]))[0])
            ways = np.stack([np.ones(3), (np.log(table(np.array([m + d]), np.array([b]))[0]) - here) / d, (np.log(table(np.array([m]), np.array([b + d]))[0]) - here) / d])
            rim = r @ np.linalg.inv(ways).astype(np.float32)  # of light, melanin and blood
            rim[..., 1:] = np.clip(rim[..., 1:], -1.0, 1.0)
            rim[..., 0] = ((r - rim[..., 1:] @ ways[1:].astype(np.float32)) @ TO_Y.astype(np.float32))
            n_, k_ = face.shape[0], len(r)
            at_ = np.float32([[CLOSE[2] / HEAD * k_ / n_, 0, CLOSE[0] / HEAD * k_ - 0.5], [0, CLOSE[2] / HEAD * k_ / n_, CLOSE[1] / HEAD * k_ - 0.5]])
            fine_rim = cv2.warpAffine(rim, at_, (n_, n_), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
            face[..., :2] += fine_rim[..., 1:]
            log(f"[skin] round the eyes: up to {np.quantile(np.abs(rim[..., 2]), 0.999):.2f} more blood, {np.quantile(np.abs(rim[..., 1]), 0.999):.2f} melanin (natural log) and {np.quantile(np.abs(rim[..., 0]), 0.999):.2f} less light")
        extra |= {"relief": relief_strength(near["grain"], table(np.array([m]), np.array([np.log(0.018)]))[0])} if near is not None and near.get("grain") else {}
        if near is not None and "low" in near and "height" not in wrap:  # until the flat map brings its own, the close-ups say how deep pores and creases are
            face[..., 3] = face_map(table, body, x, near, shift_near, p, m, sky, True, (who.veil - 1) * GLOSS, log)[0][..., 3]
    elif near is not None:
        face, extra = face_map(table, body, x, near, shift_near, p, m, sky, freckle is not None and not near.get("clean"), (who.veil - 1) * GLOSS, log)
    if wrap is not None or near is not None:
        n, window = face.shape[0], CLOSE if wrap is not None else FACE
        a, c, d = (round(v * size) for v in window)
        spots = np.float32([[window[2] * size / n, 0, window[0] * size - 0.5 + window[2] * size / n / 2], [0, window[2] * size / n, window[1] * size - 0.5 + window[2] * size / n / 2]])
        under = cv2.warpAffine(layers, spots, (n, n), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        keep, by_light = face[..., 4:5], face[..., 5] * face[..., 4] if face.shape[2] > 5 else None
        face = np.dstack([under * (1 - keep) + face[..., :3] * keep, face[..., 3] * keep[..., 0]])
        deep = wrap is not None and "height" in wrap
        if deep:
            gloss = gloss_of(body, x, wrap, face[..., 3], face[..., 2], log)
            save_picture(gloss, out / "face_gloss.webp", exact=True)
        # The whole body's map holds the same face, smaller, so nothing jumps where one hands over to the other.
        inner = cv2.resize(cv2.GaussianBlur(face[..., :3], (0, 0), 0.5 * n / d), (d, d), interpolation=cv2.INTER_AREA)
        if deep:  # where the picture of the face says how far its relief is its own, the body's holds freckles, and those come later
            inner[..., 2] = 0
            face[..., 2] *= HAIR_RANGE
        layers[c : c + d, a : a + d] = inner
        if deep:  # the relief in full, the colour in the size that all layers of the page's texture have
            level = lambda v: np.clip(np.rint(128 + np.clip(v / 0.2, -1, 1) * 127), 0, 255).astype(np.uint8)
            more, panes = np.zeros((2, 0, n), np.float32), {}
            if by_light is not None:
                from .close.head import strip  # eyes and mouth once more and finer, below the rest

                more, panes = strip(wrap, window, np.clip(face[..., 2] / HAIR_RANGE, 0, 1) * keep[..., 0])
            save_picture(level(face[..., 3]) if by_light is None else np.dstack([np.vstack([level(face[..., 3]), level(more[0])]), np.vstack([level(by_light), level(more[1])]), np.full((n + more.shape[1], n), 128, np.uint8)]), out / "relief.webp", exact=True)
            if "rest" in wrap:
                save_picture(wrap["rest"], out / "rest.webp", exact=True)
                panes |= {"rest": "rest.webp"}
        picture = code(face if n == size else cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA))
        if deep and by_light is not None:  # web/lab/skin.js and skin/shader.js go by "face_light": then the fourth colour is how strongly the skin shines
            picture[..., 3] = cv2.resize(gloss[..., 1], (size, size), interpolation=cv2.INTER_LINEAR)
        save_picture(picture, out / "face.webp", exact=True)
        extra = ({"face_gloss": "face_gloss.webp", "face_gloss_range": list(GLOSS_RANGE), "face_relief": "relief.webp", "face_relief_size": n, "face_light": by_light is not None} | panes if deep else {}) | {"face": "face.webp", "face_window": list(window), "face_mm_per_texel": round(near["px_mm"], 3) if near is not None and "px_mm" in near else None, "relief_range_mm": 0.2} | extra
        log(f"[skin] {name}: face written ({time.monotonic() - t0:.0f}s)")
    if wrap is not None and freckle is not None:  # freckles are in files of their own, so the third colour is free
        on_body = np.clip(body.paint(below * open_skin * bare, size)[..., 0], 0, 1).astype(np.float32)
        calm_layers[:half, :half] = np.where(ramp > 0.5, layers[:half, :half], calm_layers[:half, :half])
        fair = fairness(table, scene + shift.astype(np.float32), calm_layers, on_body, 960 * 1.8 / size)
        # Beside a hem no picture is read for a centimetre. The skin there and under the cloth is as light as the skin round it, or a pink band runs along the hem.
        smooth = body.spread(at_points(np.dstack([fair] * 3))[:, 0], (worn < -0.013) * (open_skin > 0.5) + 1e-9, 2)
        fair = fair * (1 - near_cloth) + body.paint(carried_on(body, smooth, worn > -0.013), size)[..., 0].astype(np.float32) * near_cloth
        lids_ = body.paint(np.column_stack([np.clip((room - LID_ROOM[0]) / (LID_ROOM[1] - LID_ROOM[0]), 0, 1), lid]), size)[:half, :half].astype(np.float32)
        head_ = (scene + shift)[:half, :half]
        if wrap is not None and rim is not None:
            small_ = cv2.resize(rim, (half, half), interpolation=cv2.INTER_AREA)
            head_ = head_ + cv2.resize(np.nan_to_num(np.asarray(origin["places"]["rims"], np.float32)), (half, half), interpolation=cv2.INTER_AREA)
        fair[:half, :half] = fairness(table, head_, calm_layers[:half, :half], np.maximum(ramp[..., 0], on_body[:half, :half]) * np.clip(lids_[..., 0], 0, 1), HEAD * float(np.median(layout_scale(body, x)[body.face["cheek"]])) / half) + LID[0] * np.clip(lids_[..., 1], 0, 1)
        if wrap is not None and rim is not None:
            fair[:half, :half] += small_[..., 0] * (1 - np.clip(lids_[..., 0], 0, 1))
        fair += close_borders(body, fair[..., None], np.clip(1 - body.spread(np.maximum(body.lip * 1.0, body.hidden * 1.0), np.ones(len(x)), 1) * 4, 0, 1), log=log)[..., 0]
        if origin is not None and origin.get("pattern"):
            layers[..., :2], fair = as_rough(table, body, layers[..., :2], fair, origin["pattern"], skin_px, texel_, log)
            extra["pattern_beside_photograph"] = origin["pattern"]
        layers[..., 2] = HAIR_RANGE * (128 / 255 + fair / FAIR)
        layers = np.dstack([layers, maps[..., 8] / ROSY * 0.2])
        extra |= {"fair_range": FAIR, "rosy_range": ROSY}
        if tones_ is not None:
            from .skin_origin import PARTS as BODY_PARTS

            if origin.get("head"):
                extra["head_beside_portraits"] = np.round(np.asarray(origin["head"], float), 4).tolist()
            if whole is not None:  # these parts have the colour of the head's flat map, and no tone of their own
                extra["head_covers"] = [n for i, n in enumerate(BODY_PARTS) if n in ("neck", "chest") and ((joint_shares(body.skin)[:, i] > 0.6) & (whole > 0.9)).sum() > 20]
            extra["parts_beside_face"] = {n: np.round(t, 4).tolist() for n, t in zip(BODY_PARTS, tones_) if np.isfinite(t).all()}
            if origin.get("along"):
                extra["along_limbs"] = {n: [np.round(v, 4).tolist() for v in rows_] for n, rows_ in origin["along"].items()}
        lips = (maps[:half, :half, 5] > 0.95) & (ramp[..., 0] > 0.9)
        if lips.sum() > 100:  # what is still between the lips and the colour the page gives them
            rest = np.log(np.maximum(np.exp((scene + shift)[:half, :half][lips]) - GLOSS, 1e-3)) - np.log(table(layers[:half, :half, 0][lips], layers[:half, :half, 1][lips]) * own) - fair[:half, :half][lips][:, None]
            more = np.asarray(origin["lips"], float) if origin is not None and origin.get("lips") else np.zeros(3)  # what the page's lips lacked beside the portraits', from skin_tone.py
            extra["lip_tint"] = np.round(np.median(rest, 0) + more, 3).tolist()
            if more.any():
                extra["lips_beside_portraits"] = np.round(more, 4).tolist()
        say_ = {k: float(np.median(fair[body.paint(v * 1.0, size)[..., 0] > 0.6])) for k, v in {**{k: body.face[k] for k in ("forehead", "cheek", "nose", "eyelid", "chin")}, "lips": np.asarray(body.lip) > 0.5}.items()}
        log(f"[skin] {name}: lighter than melanin and blood alone would have it, in %: " + ", ".join(f"{k} {100 * v:+.0f}" for k, v in say_.items()))
    if freckle is not None:
        extra |= write_freckles(drawn, origin, [w_ for w_ in (wrap, *(limbs or [])) if w_ is not None], freckle, makes, cover, skin_px > 0, np.clip(body.paint(np.maximum(body.hand, body.foot), size)[..., 0] * 3 - 1, 0, 1), toes, out, size, lambda t: log(f"[skin] {name}: {t} ({time.monotonic() - t0:.0f}s)"))
        if origin is not None and origin.get("louder") and "freckle_takes" in extra:  # what the page's freckles lacked beside the portrait's, from skin_tone.py
            extra["freckle_takes"] = np.round(np.asarray(extra["freckle_takes"]) * origin["louder"], 3).tolist()
            extra["freckles_beside_portrait"] = np.round(origin["louder"], 3).tolist()
    if wrap is not None and freckle is not None:
        lit_ = np.zeros((size, size), np.float32)
        k_ = rc[:, 0], rc[:, 1]
        lit_[k_] = lab_of_rgb(table(layers[..., 0][k_], layers[..., 1][k_]) * np.exp(fair[k_])[:, None] + GLOSS)[..., 0]
        extra |= whole_skin(body, lit_, from_photo, np.clip(np.asarray(body.lip) * 1.0 + body.hidden + body.socket + (worn > -0.010) + body.face["brow"], 0, 1), face[..., 3] if deep else None, log)
    if toes is not None:  # the photographs show the toes' edges beside where they are, and no light comes back from between them
        box, (hidden, dark) = np.s_[size // 2 :, size // 2 :], toes
        layers[box] = layers[box] * (1 - hidden[..., None]) + grown(layers[box], (1 - hidden) * (skin_px[box] > 0)) * hidden[..., None]
        layers[box][..., 0] += TOES[0] * dark
        layers[box][..., 1] += TOES[1] * dark
    save_picture(code(layers), out / "pigment.webp", exact=True)
    lips = [round(100 * float(np.exp(np.median(layers[..., i][maps[..., 5] > 0.95]))), 2) for i in (0, 1)]
    log(f"[skin] {name}: pigment written ({time.monotonic() - t0:.0f}s)")
    thin = thin_parts(body, x)
    thin[body.paint(worn, len(thin))[..., 0] > 0, :3] = (0, 0, 16)
    # Where lips touch, and inside, no light gets in as long as the mouth is shut. The shadows of the page cannot see that, because nothing stands
    # between two surfaces that touch. It is told by a thickness beyond the greatest: 17 is quite shut.
    shut = body.spread(np.maximum((body.hidden & ~body.socket & ~pits) * 1.0, body.lip * np.clip((0.26 - sky) / 0.14, 0, 1)), np.ones(len(x)), 1)
    thin[..., 2] = np.where(thin[..., 2] >= 15.95, 16 + np.round(np.clip(body.paint(shut, len(thin))[..., 0], 0, 1) * 20) / 20, thin[..., 2])
    # Two points of the lips that face each other in the middle of the mouth say whether it is.
    mid = body.lip & (np.abs(x[:, 0] - x[body.lip, 0].mean()) < 0.004) & (sky < 0.3)
    above, below = mid & (np.asarray(body.skin.groups["upper_lip"]) > 0.5), mid & (np.asarray(body.skin.groups["lower_lip"]) > 0.5)
    lips_meet = [int(np.flatnonzero(above)[x[above, 1].argmin()]), int(np.flatnonzero(below)[x[below, 1].argmax()])] if above.any() and below.any() else None
    (out / "thin.bin.gz").write_bytes(gzip.compress(thin.astype(np.float16).tobytes(), 9, mtime=0))
    lit = p[:, 2]
    seen_skin = open_skin > 0.5
    sites = {n: dict(zip(("L", "a", "b"), np.round(lab_of_rgb(np.median(table(p[f, 0], p[f, 1]), 0) * own + GLOSS), 1).tolist())) for n, f in
             {"forehead": body.face["forehead"], "cheek": body.face["cheek"], "back of hand": (body.hand > 0.8) & (body.palms < 0.1), "upper arm": (np.abs(body.x[:, 0]) > 0.24) & (np.abs(body.x[:, 0]) < 0.36) & (body.hand < 0.05), "palm": (body.hand > 0.8) & (body.palms > 0.8), "lip": body.lip}.items()}
    rep = {"name": name, "source": f"{ws.name}/{tag}", "melanin_pct": round(100 * float(np.exp(m)), 2), "blood_pct": round(100 * float(np.exp(b)), 2), "lip_melanin_pct": lips[0], "lip_blood_pct": lips[1], "views_tint_removed": np.round(np.exp(shift - shift.mean()), 3).tolist(), "tint_removed": np.round(np.exp(tint), 4).tolist(), "own_colour": np.round(own * of_lamps, 4).tolist(), "own_share_of_tint": round(own_share, 2), "exposure": round(float(np.exp(k)), 3), "misfit": round(misfit, 2), "shade_in_hollows_body": round(share, 2),
           "colour_with_shine_D65": sites, "light_taken_out_log_sd": round(float(lit[seen_skin].std()), 3), "marks_pct_of_skin": round(100 * float((marks[rc[:, 0], rc[:, 1]] > 0.3).mean()), 2),
           "thin_share_pct": round(100 * float((thin[rc[:, 0] * len(thin) // size, rc[:, 1] * len(thin) // size, 2] < 8).mean()), 2), "melanin_log_range": [float(table.m[0]), float(table.m[-1])], "blood_log_range": [float(table.b[0]), float(table.b[-1])],
           "size": size, "pigment": "pigment.webp", "thin": "thin.bin.gz", "thin_size": len(thin), "lips_meet": lips_meet, "hair_range": HAIR_RANGE, "base_underwear": basewear.style_of(ws), "covered_pct_of_layout": round(100 * float(cover[rc[:, 0], rc[:, 1]].mean()), 1)} | extra | {"seconds": round(time.monotonic() - t0)}
    if (of_lamps != 1).any():
        rep["white"] = np.round(of_lamps, 4).tolist()
    (out / "skin.json").write_text(json.dumps(rep, indent=1))
    rep |= steepest(name, body, x, worn, log)
    (out / "skin.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps(rep))
    return rep


# How much the colour of skin may change, in log light: its tint and its brightness. Over a centimetre, looked at over 5 mm: in Ciara's own sharp photographs the tint
# changes by up to 0.12 on legs and 0.20 to 0.28 on arms at 99 of 100 places, blotches included. Over 5 cm, looked at over 2 cm: a soft step that goes across a chest
# like a tan line is far below the first limit and still the first thing one sees; between knee and thigh, the strongest that is real, tint changes by 0.1.
# The seams this was made for were 0.36 to 0.40 over a centimetre, the step on the chest 0.17 over five.
STEEP = {"body": (0.13, 0.25), "hands, feet and joints": (0.25, 0.40), "head": (0.30, 0.55)}
SLOW = {"body": (0.08, 0.10), "hands, feet and joints": (0.20, 0.30)}


def places(body: Body, n: np.ndarray) -> np.ndarray:
    """What to call every point of the body: which part, which side, and which way it faces."""
    k = body.skin
    limb = {"neck": ("neck",), "chest and back": ("spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder"), "hips and belly": ("hips",), "upper arm": ("left_arm", "right_arm"), "forearm": ("left_elbow", "right_elbow"),
            "thigh": ("left_leg", "right_leg"), "lower leg": ("left_knee", "right_knee"), "foot": ("left_foot", "right_foot"), "toes": ("left_toe_base", "right_toe_base")}
    names = [*limb, "hand", "fingers"]
    of = lambda js: (k.lbs_w * sum((k.lbs_idx == k.joint[j]) for j in js if j in k.joint)).sum(1).numpy()
    share = np.column_stack([*(of(js) for js in limb.values()), of(("left_hand", "right_hand")), of([j for j in k.names if "_hand_" in j])])
    out = np.array(names, dtype=object)[share.argmax(1)]
    both = [np.minimum(share[:, names.index(a)], share[:, names.index(b)]) > 0.2 for a, b in (("thigh", "lower leg"), ("upper arm", "forearm"))]
    out[both[0]], out[both[1]] = "knee", "elbow"
    head = np.asarray(k.groups["head"]) > 0.5
    out[head] = "head"
    for name in ("forehead", "cheek", "nose", "chin", "eyelid", "moustache", "beard"):
        out[np.asarray(body.face[name]) > 0.5] = {"moustache": "above the lip", "beard": "jaw"}.get(name, name)
    out[body.ears] = "ear"
    left = body.x[:, 0] > 0
    outward = n[:, 0] * np.where(left, 1, -1)
    way = np.select([n[:, 2] > 0.75, n[:, 2] < -0.75, n[:, 1] > 0.75, n[:, 1] < -0.75, outward > 0], ["front", "behind", "above", "below", "outside"], "inside")
    return np.array([f"{'left' if l else 'right'} {o}, {w}" for l, o, w in zip(left, out, way)])


def steepest(name: str, body: Body, x: np.ndarray, worn: np.ndarray, log=print) -> dict:
    """Does the colour of the finished maps change anywhere faster than skin does? Colour over 5 mm, compared between points of the body a centimetre apart,
    across the seams of the layout as well, and below the head colour over 2 cm between points 5 cm apart. Lips, brows, lids, nostrils and what underwear covers are left out; hands, feet, knees and elbows, and the head, may
    change faster than the rest. Says the ten worst places by name."""
    import cv2
    from PIL import Image
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree

    from ..sparse_multires import compute_vertex_normals

    out = HOME / name
    rep, table = json.loads((out / "skin.json").read_text()), Table()
    im = np.asarray(Image.open(out / rep["pigment"]).convert("RGBA")).astype(np.float32) / 255
    size = im.shape[0]
    (m0, m1), (b0, b1) = rep["melanin_log_range"], rep["blood_log_range"]
    rc, q, _ = body.texels(size)
    colour, on = np.zeros((size, size, 3), np.float32), np.zeros((size, size), np.float32)
    t = im[rc[:, 0], rc[:, 1]]
    colour[rc[:, 0], rc[:, 1]] = np.log(table(t[:, 0] * (m1 - m0) + m0, t[:, 1] * (b1 - b0) + b0)) + (t[:, 2:3] - 128 / 255) * rep.get("fair_range", 0) + (t[:, 3:] * 255 - 128) / 127 * rep.get("rosy_range", 0) * [0, 0, 1]
    on[rc[:, 0], rc[:, 1]] = 1
    corners = body.skin.quads.ravel()
    uv = body.uv.reshape(-1, 2).astype(np.float32)
    got, sure = np.zeros((len(x), 3)), np.zeros(len(x))
    for head in (False, True):  # the head is drawn 1.8 times as large
        s = 5 / 2.35 / (960 * 1.8 / size) * (1.8 if head else 1)
        soft = np.dstack([cv2.GaussianBlur(colour[..., c] * on, (0, 0), s) for c in range(3)] + [cv2.GaussianBlur(on, (0, 0), s)])
        here = (uv[:, 0] < HEAD) & (1 - uv[:, 1] < HEAD) if head else ~((uv[:, 0] < HEAD) & (1 - uv[:, 1] < HEAD))
        at = [(1 - uv[here, 1]) * size - 0.5, uv[here, 0] * size - 0.5]
        v = np.column_stack([map_coordinates(soft[..., c], at, order=1, mode="nearest") for c in range(4)])
        for c in range(3):
            got[:, c] += np.bincount(corners[here], v[:, c], len(x))
        sure += np.bincount(corners[here], v[:, 3], len(x))
    got /= np.maximum(sure, 1e-6)[:, None]
    n = compute_vertex_normals(x, body.skin.tris)
    ones = np.ones(len(x))
    own = body.lip | body.hidden | body.socket | body.face["brow"] | np.asarray(body.brow)  # these end where they end
    no = (cKDTree(x[own]).query(x)[0] < 0.006) | (worn > -0.012)
    ok = np.flatnonzero(~no & (sure > 0))
    pair = cKDTree(x[ok]).query_pairs(0.0125, output_type="ndarray")
    a, b = ok[pair[:, 0]], ok[pair[:, 1]]
    far = np.linalg.norm(x[a] - x[b], axis=1) * 100  # cm
    keep = (far > 0.75) & ((n[a] * n[b]).sum(1) > 0.5)
    a, b, far = a[keep], b[keep], far[keep]
    head = body.spread((np.asarray(body.skin.groups["head"]) > 0.5) * 1.0, ones, 2) > 0.5
    ends = np.maximum.reduce([body.hand, body.foot, joints(body), body.spread(np.clip(body.palms, 0, 1), ones, 2)]) > 0.1
    kind = np.where(head, "head", np.where(ends, "hands, feet and joints", "body"))

    def most(c: np.ndarray, a: np.ndarray, b: np.ndarray, per: np.ndarray) -> np.ndarray:
        """The greatest change of tint and of brightness at each point."""
        y = c @ TO_Y
        t, out_ = c - y[:, None], np.zeros((len(x), 2))
        for i, r in enumerate((np.abs(t[a] - t[b]).max(1) / per, np.abs(y[a] - y[b]) / per)):
            np.maximum.at(out_[:, i], a, r)
            np.maximum.at(out_[:, i], b, r)
        return out_

    fast = most(got, a, b, far)
    calm, low = body.spread(got, ~no * (sure > 0) + 1e-9, 4), np.flatnonzero(~no & (sure > 0) & ~head)
    p5 = cKDTree(x[low]).query_pairs(0.055, output_type="ndarray")
    c5, d5 = low[p5[:, 0]], low[p5[:, 1]]
    apart = np.linalg.norm(x[c5] - x[d5], axis=1)
    k5 = (apart > 0.045) & ((n[c5] * n[d5]).sum(1) > 0.6)
    slow = most(calm, c5[k5], d5[k5], apart[k5] / 0.05)
    over_fast, over_slow = fast / np.array([STEEP[k] for k in kind]), slow / np.array([SLOW.get(k, (9, 9)) for k in kind])
    worst, limit = np.maximum(over_fast.max(1), over_slow.max(1)), ones
    called = places(body, n)
    which = np.array(["tint over 1 cm", "brightness over 1 cm", "tint over 5 cm", "brightness over 5 cm"])[np.column_stack([over_fast, over_slow]).argmax(1)]
    amount = np.column_stack([fast, slow])[np.arange(len(x)), np.column_stack([over_fast, over_slow]).argmax(1)]
    over = {}
    for v in np.flatnonzero(worst > 0):
        over.setdefault(called[v], []).append((worst[v], amount[v], which[v]))
    rows = sorted(((*max(v), k, sum(o[0] > 1 for o in v)) for k, v in over.items()), reverse=True)[:10]
    share = float((worst[ok] > limit[ok]).mean())
    at99 = lambda v, m: [round(float(q), 3) for q in np.quantile(v[ok][m[ok]], 0.99, axis=0)]
    middle = {k: {"over_1_cm": at99(fast, kind == k), "over_5_cm": at99(slow, kind == k) if k in SLOW else None} for k in STEEP if (kind == k)[ok].any()}
    log(f"[skin] {name}: colour changes by at most (99 of 100 places; tint and brightness) " + "; ".join(f"{k}: over 1 cm {v['over_1_cm']} of {STEEP[k]}" + (f", over 5 cm {v['over_5_cm']} of {SLOW[k]}" if k in SLOW else "") for k, v in middle.items()) + f"; too much at {100 * share:.2f}% of the points. The worst:")
    for o, r, how, k, count in rows:
        log(f"[skin]   {k:34s} {how} {r:.3f}, {o:.1f} times what is allowed" + (f", {count} points" if count else ""))
    return {"steepest": [{"place": k, "what": str(how), "log_light": round(float(r), 3), "times_allowed": round(float(o), 2), "points_over": int(c)} for o, r, how, k, c in rows], "steep_99pct": middle, "too_steep_pct": round(100 * share, 2)}


def melanin_of(name: str) -> np.ndarray:
    """Log melanin all over a finished character as the page shows it, freckles and moles included: they lie in a file of their own, twice as fine."""
    import cv2
    from PIL import Image

    out = HOME / name
    rep = json.loads((out / "skin.json").read_text())
    lo, hi = rep["melanin_log_range"]
    m = np.asarray(Image.open(out / rep["pigment"]).convert("RGB"))[..., 0].astype(np.float32) / 255 * (hi - lo) + lo
    if "marks" not in rep:
        return m
    n, v = m.shape[0], np.asarray(Image.open(out / rep["marks"]).convert("RGBA")).astype(np.float32) / 255
    v = np.interp(v * rep["marks_range"] * HAIR_RANGE, *rep["marks_as_melanin"]).astype(np.float32) if "marks_as_melanin" in rep else v * rep["marks_range"] * (hi - lo)
    big = np.block([[v[..., 0], v[..., 1]], [v[..., 2], v[..., 3]]])
    return cv2.resize(m, (2 * n, 2 * n), interpolation=cv2.INTER_LINEAR) + big


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    sub.add_parser("model", help="work out the colour of skin from published optics")
    c = sub.add_parser("camera", help="measure what a picture maker does to colour, from pictures of several people with different skin")
    c.add_argument("pictures", type=Path, nargs="+")
    c = sub.add_parser("tones", help="the melanin and blood of people who have no sculpt yet, to try their skin on somebody else")
    c.add_argument("pictures", nargs="+", metavar="name=picture")
    c = sub.add_parser("check", help="is a set's skin colour believable? Needs only the pictures")
    c.add_argument("sets", type=Path, nargs="+")
    c.add_argument("--out", type=Path, help="folder for one JSON report per set")
    sub.add_parser("shared", help="write the fields every character shares")
    c = sub.add_parser("bake", help="maps of melanin and blood for one finished sculpt")
    c.add_argument("workspace", type=Path)
    c.add_argument("--tag", required=True)
    c.add_argument("--as", dest="name", required=True, help="the character's id in the viewer")
    c.add_argument("--close", type=Path, help="a list of close-ups of the head: what `close` was given")
    c.add_argument("--origin", type=Path, help="the origin photograph laid onto the body, from skin_origin")
    c.add_argument("--wrap", type=Path, help="the head's flat map, from wrap.py")
    c.add_argument("--freckles", type=Path, help="the colour of this person's freckles, from `freckles`")
    c.add_argument("--limbs", type=Path, nargs="*", default=[], help="flat maps of other parts of the body, from wrap.py")
    c.add_argument("--second", type=Path, help="index.json of the sharp pictures of arms, legs and neck, for how blotchy their skin is")
    c.add_argument("--truth", type=Path, help="the face's colour as the photographs have it in known light, from skin_truth")
    c.add_argument("--places", type=Path, help="tint and pattern of the head, place by place, set right on the page by skin_page_colour")
    c.add_argument("--parts", type=Path, help="the tint of each part of the body beside the face, set right on the page by skin_tone; in place of the origin's own")
    c.add_argument("--also", help="an earlier tag of the same body, for marks.npz and folded.png while this one has none: the layout stays the same")
    c = sub.add_parser("steps", help="does the colour of a finished skin change anywhere faster than skin does?")
    c.add_argument("workspace", type=Path)
    c.add_argument("--tag", required=True)
    c.add_argument("--as", dest="name", required=True)
    c = sub.add_parser("freckles", help="the colour of a person's freckles, from the sharp parts of their photograph")
    c.add_argument("index", type=Path, help="master/second/index.json")
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("pictures", help="write the list of a person's close-ups that `close` asks for")
    c.add_argument("folder", type=Path, help="workspace/studies/pictures/<person>")
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("close", help="lay close-up photographs of the head onto the sculpt; `bake --close` then uses them")
    c.add_argument("workspace", type=Path)
    c.add_argument("--tag", required=True)
    c.add_argument("--pictures", type=Path, required=True, help='JSON list of {"picture", "view", "box"} for the head, and {"picture", "shows", "at"} for the colour of other parts, see PARTS')
    a = ap.parse_args()
    if a.do == "model":
        rep = build_table()
        for r in rep.pop("sites"):
            print(f"{r['group']:10s} {r['site']:13s} melanin {r['melanin_pct']:5.2f}%  blood {r['blood_pct']:5.2f}%  dE {r['dE']}")
        print(json.dumps(rep))
        return 0
    if a.do == "shared":
        rep = {"fields": write_shared(Body()), "relief": write_micro()}
        (HOME / "shared.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep))
        return 0
    if a.do == "pictures":
        a.out.write_text(json.dumps(got := pictures_of(a.folder), indent=1))
        print(f"[skin] {len(got)} pictures: " + ", ".join(Path(p).name for e in got for p in e.get("pictures", [e.get("picture")])))
        return 0
    if a.do == "steps":
        from . import basewear

        body = Body()
        body.texels(256)
        x = np.load(a.workspace / a.tag / "detail_rest.npy")[: len(body.x)].astype(np.float64)
        got = steepest(a.name, body, x, basewear.pattern(basewear.style_of(a.workspace))[2][: len(x)].astype(np.float64))
        return 3 if got["steepest"][0]["times_allowed"] > 1 else 0
    if a.do == "close":
        shots = [s for s in json.loads(a.pictures.read_text()) if "view" in s or "portrait" in s]
        near = close_ups(a.workspace, a.tag, shots) | {"grain": grain_of(shots)}
        np.savez(_laid(a.pictures, a.tag), **{k: v.astype(np.float16) if isinstance(v, np.ndarray) else v for k, v in near.items()})
        return 0
    if a.do == "bake":
        from .creases import between_toes

        near = None
        origin = None
        beside = lambda name: next((f for t in (a.tag, a.also) if t and (f := a.workspace / t / name).is_file()), None)
        if a.origin:
            with np.load(a.origin) as z:
                origin = {k: z[k] for k in z.files}
            if a.parts and a.parts.is_file() and "tones" in origin:
                from .skin_origin import PARTS as BODY_PARTS

                origin["tones"] = origin["tones"].astype(np.float64)
                for part, tint in json.loads(a.parts.read_text())["parts"].items():
                    origin["tones"][list(BODY_PARTS).index(part)] = tint
                origin["lips"], origin["head"], origin["white"], origin["louder"] = (json.loads(a.parts.read_text()).get(k) for k in ("lips", "head", "white", "freckles"))
                origin["along"] = {n: (np.asarray(t, float), np.asarray(v, float)) for n, (t, v) in json.loads(a.parts.read_text()).get("along", {}).items()}
                origin["pattern"] = json.loads(a.parts.read_text()).get("pattern")
                origin["palm"] = None if (hand := json.loads(a.parts.read_text()).get("palm")) is None else np.asarray(hand, float)
            if a.places and a.places.is_file():
                with np.load(a.places) as z:
                    origin["places"] = {k: z[k] for k in z.files}
        if a.close:
            near = {}
            if not a.wrap:
                with np.load(_laid(a.close, a.tag)) as z:
                    near = {k: z[k] if z[k].ndim else float(z[k]) for k in z.files}
            if (f := beside("folded.png")) is not None:  # which skin a calm face hides in its folds, from the expressions
                from PIL import Image

                near["folded"] = np.asarray(Image.open(f).convert("L")).astype(np.float32) / 255
            shots = json.loads(a.close.read_text())
            near["clean"] = any(s.get("marks") for s in shots)  # its freckles were taken out one by one, by a map of them
            if calm := [s for s in shots if s.get("is") == "the surface"]:
                near["grain"] = grain_of(calm)
            near["parts"] = part_colours([s for s in json.loads(a.close.read_text()) if "shows" in s], Table(), Camera.load())
        wrap = None
        if a.wrap:
            with np.load(a.wrap) as z:
                wrap = {k: z[k] if z[k].ndim else z[k].item() for k in z.files}
            if (f := beside("close/relief.npz")) is not None:  # pores and lines in mm, worked out on the finished page in the light of the portraits: python -m thrum_pipeline.sculpt.joint.close
                with np.load(f) as z:
                    wrap |= {"height": z["height"], "height_trust": z["trust"], "mm": float(z["mm"])} | {k: z[k] for k in ("rough", "shine", "light", "spots", "spots_more", "carried", "fine_height", "fine_light", "fine_window") if k in z.files}
            if (f := beside("close/soft_marks.npz")) is not None:
                with np.load(f) as z:
                    wrap["soft"] = {k: z[k] for k in z.files}
            if (f := beside("close/broad.npz")) is not None:  # smile lines, soft valleys, the overhang of the lids: python -m thrum_pipeline.sculpt.joint.resting
                from .close.head import resting

                wrap["rest"] = resting(a.workspace, a.tag, f)
        person = colour_of(json.loads(a.close.read_text())) if a.close else None
        drawn = dict(np.load(f, allow_pickle=False)) if (f := beside("marks.npz")) is not None else None
        rep = bake(a.workspace, a.tag, a.name, near=near, origin=origin, wrap=wrap, person=person, drawn=drawn, takes=on_the_skin(json.loads(a.freckles.read_text())) if a.freckles else None, truth={k: v for k, v in np.load(a.truth).items() if v.dtype.kind == "f"} if a.truth else None, uneven=unevenness(a.second, np.log(0.02), np.log(0.018)) if a.second else None,
                   limbs=[with_marks({k: v for k, v in np.load(f).items() if k in ("colour", "lost", "fine", "trust", "drawn", "marks", "owner", "window")}) for f in a.limbs], toes=between_toes(a.workspace / a.tag, 1024))
        if rep.get("one_piece") is False:
            print(f"[skin] FAILED: {a.name}'s skin is not of one piece, see above.")
            return 3
        if rep["steepest"] and rep["steepest"][0]["times_allowed"] > 1:
            print(f"[skin] FAILED: the colour of {a.name}'s skin changes faster than skin does, worst at the {rep['steepest'][0]['place']}. Look there before anybody builds on it.")
            return 3
        return 0
    if a.do == "freckles":
        a.out.write_text(json.dumps({"takes": freckle_colour(a.index), "on_the_skin": True, "from": str(a.index)}, indent=1))
        return 0
    if a.do == "camera":
        found = {str(p): c for p in a.pictures if (c := plain_colour(p)) is not None}
        rep = measure_camera(found, Table())
        (HOME / "camera.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return 0
    if a.do == "tones":
        t, cam, out = Table(), Camera.load(), {}
        who = Person(t)
        for name, path in (q.split("=", 1) for q in a.pictures):
            if (c := plain_colour(Path(path))) is None:
                continue
            _, m, b, tint, _ = who.fit(cam.develop(c), cam.exposure)
            own, _ = who.own(tint, m, b)
            q = lab_of_rgb(t(np.array([m]), np.array([b]))[0] * own + GLOSS)
            out[name] = {"melanin_pct": round(100 * float(np.exp(m)), 2), "blood_pct": round(100 * float(np.exp(b)), 2), "colour": dict(zip("Lab", np.round(q, 1).tolist())), "hue": round(float(hue(q)), 1), "own_colour": np.round(own, 4).tolist(), "surface_reflection": round(who.veil, 2)}
            if (more := lips_and_grain(Path(path))) is not None:
                lm, lb, odd = who.lips(np.log(np.maximum(cam.develop(more[0]), 1e-5) / cam.develop(c)), m, b)
                out[name] |= {"lip_melanin_pct": round(100 * float(np.exp(lm)), 2), "lip_blood_pct": round(100 * float(np.exp(lb)), 2), "lip_tint": np.round(odd, 3).tolist(), "fine_contrast": round(more[1], 4), "relief": relief_strength(more[1], t(np.array([m]), np.array([b]))[0])}
        (HOME / "tones.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return 0
    worst = 0
    for p in a.sets:
        r = check(p, a.out / f"{p.resolve().name}.json" if a.out else None)
        print(f"{p.resolve().name}: {r['verdict'].upper()} ({r.get('meaning', '')})")
        for w in r["why"]:
            print(f"  - {w}")
        if "face" in r:
            f, k = r["face"], r["person"]
            print(f"  face hue {f['hue']:.0f}, strength {f['strength']:.2f}; tint {r['tint_dE']} away, factors {r['tint_to_remove']}; skin: melanin {k['melanin_pct']}%, blood {k['blood_pct']}%, L {k['colour']['L']:.0f}, hue {k['colour']['hue']:.0f}; " + (f"views within {r['views_disagree_by_deg']} degrees" if r["pictures"] > 1 else "only one picture, so nothing to compare between views"))
        worst = max(worst, {"good": 0, "usable": 0, "tinted": 1, "redo": 2, "unknown": 2}[r["verdict"]])
    return worst


if __name__ == "__main__":
    sys.exit(main())

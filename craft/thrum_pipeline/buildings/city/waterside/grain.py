"""Metered timber finishes inferred from one diffuse source swatch.

The estimator is private and independent of release eligibility. A catalogue
build supplies its own approved stock and binds its digest at the call site.
"""
from dataclasses import dataclass
from io import BytesIO
from math import atan2, cos, isfinite, pi, sin
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ....receipts import sha256_bytes


def smooth(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def remap(a, x, y):
    return cv2.remap(a, np.float32(x), np.float32(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def noise(rng, shape, step, cross=None):
    """Continuous variation. Distances are in texels."""
    h, w = shape
    src = rng.standard_normal((max(2, round(h / (cross or step))), max(2, round(w / step))), dtype=np.float32)
    return cv2.resize(src, (w, h), interpolation=cv2.INTER_CUBIC)


@dataclass(frozen=True)
class Grain:
    field: np.ndarray
    axis: tuple[float, float]
    coherence: float
    pixels_per_m: float
    digest: str
    median_rgb: tuple[int, int, int]

    @classmethod
    def read(cls, path, width_m):
        from ....asset.concepts.sources import protected
        path = Path(path)
        protected(path)
        protected(path.resolve())
        if not isfinite(width_m) or not .1 <= width_m <= 6:
            raise ValueError("Measure the swatch width in metres, between 0.1 and 6")
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 48 * 1024**2:
            raise ValueError("Use a local swatch of up to 48 MiB")
        # Bind the pixels actually measured, even when an artist replaces
        # a swatch on disk during the fit.
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as src:
            if min(src.size) < 96 or src.width * src.height > 32_000_000:
                raise ValueError("Use a tightly cropped 96 px to 32 megapixel timber sample")
            im = ImageOps.exif_transpose(src)
            im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            rgb = tuple(map(int, np.median(np.asarray(im.convert("RGB")), axis=(0, 1))))
            v = np.log(12 + np.asarray(im.convert("L"), dtype=np.float32))
        # Estimate fibre direction by the minor eigenvector of the structure
        # tensor. A bright strip or a cast shadow must not become a deep split.
        x, y = [cv2.Sobel(v, cv2.CV_32F, dx, dy) for dx, dy in ((1, 0), (0, 1))]
        cap = float(np.quantile(np.hypot(x, y), .92))
        x, y = np.clip(x, -cap, cap), np.clip(y, -cap, cap)
        xx, yy, xy = float((x*x).mean()), float((y*y).mean()), float((x*y).mean())
        coherence = ((xx - yy) ** 2 + 4 * xy ** 2) ** .5 / max(1e-8, xx + yy)
        if coherence < .085 or xx + yy < .00004:
            raise ValueError("The swatch needs visible, consistently oriented wood fibres")
        theta = .5 * atan2(2 * xy, xx - yy) + pi / 2
        residual = v - smooth(v, min(v.shape) / 42)
        limits = np.quantile(residual, [.009, .991])
        field = np.clip(residual, *limits).astype("f")
        field /= max(.001, float(np.std(field)))
        return cls(field, (cos(theta), sin(theta)), coherence, im.width / width_m, sha256_bytes(data), rgb)

    def measures(self):
        return dict(sha256=self.digest, size_px=list(self.field.shape[::-1]), median_srgb=list(self.median_rgb),
                    grain_axis=[round(v, 5) for v in self.axis],
                    coherence=round(self.coherence, 5), sample_width_m=round(self.field.shape[1] / self.pixels_per_m, 5))

    def fibres(self, x, y, rng):
        """Map along the measured grain, with a different cut and orientation per board."""
        a, b = self.axis
        left, top = rng.uniform([0, 0], self.field.shape[::-1])
        scale = self.pixels_per_m * rng.uniform(.86, 1.16)
        u = x * scale * rng.choice((-1, 1))
        v = y * scale
        return remap(self.field, left + a * u - b * v, top + b * u + a * v)


def knots(x, y, length, width, rng):
    """Bend grain around tapered knots at physical scale."""
    warp = np.zeros_like(y)
    heart = np.zeros_like(y)
    for _ in range(int(rng.uniform(.09, 1.08) + length * .56)):
        cx, cy = rng.uniform(.08, .92) * length, rng.uniform(.08, .92) * width
        radius = rng.uniform(.006, .023)
        dx, dy = (x - cx) / (radius * rng.uniform(1.48, 2.45)), (y - cy) / radius
        radius_map = np.sqrt(dx ** 2 + dy ** 2)
        warp += radius * .64 * dy * np.exp(-.421 * radius_map)
        heart += np.exp(-2 * radius_map) * 1.7 + .31 * np.cos(radius_map * 10) * np.exp(-.73 * radius_map)
    return warp, heart


def fastening(x, y, dx, dy):
    r = np.hypot(x - dx, y - dy)
    drips = np.exp(-abs(x - dx) * 200 - abs(y - dy) * 21) * (y < dy)
    return np.exp(-r * 69) * .67 + drips * .88, r


def channels(height, rough, size_m, metallic=0.):
    """Derive tangent normal and glTF ORM. Preserve the angle of chips across scales."""
    h, w = height.shape
    length, across = size_m
    gy, gx = np.gradient(height, across / h, length / w)
    normal = np.stack((-gx, gy, np.ones_like(gx)), axis=2)
    finish = np.stack((np.ones_like(rough), rough, np.full_like(rough, metallic)), axis=2)
    return normal, finish


def board(grain, seed, size_m, shape, pigment, *, age, shelter, painted=False, nails=False, contact=()):
    """Return diffuse sRGB, height in metres and roughness. No shadow or AO."""
    length, width = size_m
    rng = np.random.default_rng(seed)
    h, w = shape
    ppm = w / length
    y, x = np.indices(shape, dtype="f")
    x, y = (x + .5) * length / w, (y + .5) * width / h
    edge = np.minimum(np.minimum(x, length - x), np.minimum(y, width - y))
    warp, heart = knots(x, y, length, width, rng)
    fibres = grain.fibres(x, y - warp, rng)
    latewood = noise(rng, shape, .14 * ppm, .006 * ppm)
    fine = noise(rng, shape, .046 * ppm, .002 * ppm)
    loose = noise(rng, shape, .033 * ppm)
    broad = noise(rng, shape, .29 * ppm, .067 * ppm)
    salt = rng.standard_normal(shape, dtype="f")
    season = np.clip(age / 17, 0, 1.7) * (1 - .63 * shelter)
    rub = np.zeros(shape, "f")
    for pos, transverse, radius in contact:
        rub += np.exp(-((x - pos) ** 2 + (y - transverse) ** 2) / radius ** 2)
    boundary = np.exp(-edge * 159)
    damage = np.maximum(0, -fibres * .32 + latewood * .32 + fine * .24 + loose * .29 + salt * .16)
    damage += boundary * (1.63 + broad * .21) + rub * 1.22
    fleck = np.clip((damage * season - 1.14) * 2.95, 0, 1)
    split = np.clip(-fibres * .46 - .35 * fine - .41 * latewood - .84, 0, 1)
    severity = .52 if painted else 1.
    texture = fibres * 10 + fine * 5 + latewood * 6 + broad * 4 - 31 * heart + salt * 2.8
    colour = np.array(pigment, "f") + (texture * severity)[..., None]
    colour += ((broad + loose * .4) * 4.1 + season * 6.4)[..., None]
    if painted:
        primer = np.array([185, 164, 119], "f") + texture[..., None] * .74
        bare = np.array([111, 80, 57], "f") + texture[..., None] * 1.24
        colour += (primer - colour) * fleck[..., None]
        colour += (bare - colour) * np.clip((damage * season - 1.434) * 2.9, 0, 1)[..., None]
    else:
        # Sun lifts the soft grain first. The lower lip of a lap holds
        # moisture and collects dirt blown under it from the exposed face.
        silver = np.clip(season * (.38 + .17 * broad + .12 * loose + .075 * fibres), 0, .8)
        grey = np.mean(colour, axis=2, keepdims=True) + np.array([14, 11, 6], "f")
        colour += (grey - colour) * silver[..., None]
        if nails:
            damp = np.exp(-y * 51) * np.clip(.74 + loose * .29 + latewood * .26, 0, 1.2)
            colour *= (1 - season * .264 * damp)[..., None]
    colour *= (1 - split * .318 - .145 * boundary)[..., None]
    height = (texture * .000023 - split * .0014) * severity - fleck * .00043 - boundary * .00167
    rough = .76 - .17 * painted + fibres * .042 + broad * .051 + fleck * .18 - rub * .15
    if nails:
        step = rng.uniform(.521, .571)
        for k in np.arange(.118, length - .037, step):
            stain, r = fastening(x, y, k, width * .73)
            colour *= (1 - np.clip(season * .34 * stain, 0, .71))[..., None]
            colour += np.array([17, 1, -8], "f") * (stain * season)[..., None]
            colour[r < .0065] = [72, 64, 51]
            colour[r < .0049] = np.array([138, 139, 131]) - np.array([23, 41, 55]) * season
            height += np.where(r < .005, .00095, np.where(r < .008, -.0017, 0))
            rough[r < .006] = .45
    return (colour.clip(0, 248).astype("uint8"), height.astype("f"), rough.clip(.25, .97).astype("f"))

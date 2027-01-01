"""Build glTF metallic/roughness materials with matching normals, masks and wear."""

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image


def scatter(n, seed, sizes=(8, 24, 64, 256)):
    """A repeatable, tileable signed height field. Each octave wraps independently."""
    rng = np.random.default_rng(seed)
    pixels = np.arange(n, dtype=np.float32) / n
    result = np.zeros((n, n), dtype=np.float32)
    for i, size in enumerate(sizes):
        coordinates = np.meshgrid(pixels * size, pixels * size)
        noise = rng.normal(size=(size, size)).astype(np.float32)
        result += (
            cv2.remap(noise, *coordinates, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
            * 0.73**i
        )
    return result / max(float(result.std()), 1e-8)


def relief(height, strength=1.0):
    """Tangent-space RGB normal map from a periodic scalar height map, V down."""
    h = np.asarray(height, dtype=np.float32)
    x = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * (0.5 * strength)
    y = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * (0.5 * strength)
    normal = np.stack((x, y, np.ones_like(x)), axis=-1)
    return 127.5 + 127.5 * normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def encode(image):
    if image is None or isinstance(image, bytes):
        return image
    buf = BytesIO()
    pixels = np.clip(np.asarray(image), 0, 255).astype(np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError("a texture needs RGB or RGBA sample data")
    Image.fromarray(pixels).save(buf, "PNG", compress_level=3)
    return buf.getvalue()


@dataclass(frozen=True)
class Finish:
    """RGB swatches are sRGB bytes. Textures multiply the swatches and scalar factors."""

    name: str
    rgb: tuple = (255, 255, 255)
    roughness: float = 0.55
    metal: float = 0.0
    glow: tuple = (0.0, 0.0, 0.0)
    diffuse: bytes | None = None
    normal: bytes | None = None
    orm: bytes | None = None
    emission: bytes | None = None
    mask: float | None = None
    two_sided: bool = False
    opacity: float = 1.0

    def __post_init__(self):
        if (
            not self.name
            or len(self.rgb) != 3
            or any(not 0 <= t <= 255 for t in self.rgb)
        ):
            raise ValueError("finish needs a name and a valid sRGB swatch")
        object.__setattr__(self, "rgb", tuple(self.rgb))
        object.__setattr__(self, "glow", tuple(self.glow))
        if not 0 <= self.opacity <= 1 or (self.opacity < 1 and self.mask is not None):
            raise ValueError("use a 0..1 surface opacity or an alpha cutoff, not both")
        if self.mask is not None and not 0 <= self.mask <= 1:
            raise ValueError("alpha cutoff must be in the unit interval")
        if len(self.glow) != 3 or not all(
            0 <= n <= 1 for n in (self.roughness, self.metal, *self.glow)
        ):
            raise ValueError("glTF material factors must fit the unit interval")
        for field in ("diffuse", "normal", "orm", "emission"):
            object.__setattr__(self, field, encode(getattr(self, field)))

    def gltf(self, put):
        def linear(x):
            v = x / 255
            return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

        pbr = {
            "baseColorFactor": [*map(linear, self.rgb), self.opacity],
            "roughnessFactor": self.roughness,
            "metallicFactor": self.metal,
        }
        mat = {
            "name": self.name,
            "pbrMetallicRoughness": pbr,
            "doubleSided": self.two_sided,
            "emissiveFactor": list(self.glow),
        }
        if self.opacity < 1:
            mat["alphaMode"] = "BLEND"
        if self.mask is not None:
            mat.update(alphaMode="MASK", alphaCutoff=self.mask)
        if self.diffuse:
            pbr["baseColorTexture"] = put(self.diffuse)
        if self.normal:
            mat["normalTexture"] = put(self.normal)
        if self.orm:
            mat["occlusionTexture"] = pbr["metallicRoughnessTexture"] = put(self.orm)
        if self.emission:
            mat["emissiveTexture"] = put(self.emission)
        return mat

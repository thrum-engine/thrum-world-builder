"""Calibrated material defaults, a conservative light estimate, and portable maps."""
from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

# Roughness, metalness and fine surface slope. These are explicit appearance
# choices, never measurements of roughness or conductivity from RGB.
FINISHES = {
    "glaze": (.34, 0, .029), "clay": (.75, 0, .109), "stone": (.81, 0, .146),
    "wood": (.655, 0, .102), "brass": (.34, .87, .044), "steel": (.42, .94, .048),
    "paint": (.51, 0, .041),
}


def srgb(a):
    return np.where(a <= .0031308, 12.92*a, 1.055*np.maximum(a, 0)**(1/2.4)-.055)


def linear(a):
    return np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)


def blur(values, pixels):
    return cv2.GaussianBlur(values, (0, 0), sigmaX=float(pixels))


def luma(rgb):
    return rgb[..., 0]*.2126 + rgb[..., 1]*.7152 + rgb[..., 2]*.0722


def bytes_rgb(image):
    return np.uint8(np.round(np.clip(image, 0, 1) * 255))


def encode(a, size, compression):
    image = Image.fromarray(bytes_rgb(a))
    if size != image.size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=compression, subsampling=0, optimize=True)
    return buffer.getvalue()


def maps(color, finish, seed, relief):
    """Infer fine detail only. Coarse motifs are pigment, not embossed ridges."""
    h, w = color.shape[:2]
    strength = max(.5, h / 768)
    rough, metallic, slope = [np.broadcast_to(v, (h, w)) for v in np.moveaxis(finish, -1, 0)]
    value = np.log(np.maximum(.024, luma(linear(color))))
    # The saturating derivative prevents a near-black ink edge becoming a cliff.
    fine = value - blur(value, 2.4 * strength)
    rng = np.random.default_rng(seed)
    grain = rng.standard_normal((h, w), dtype="f")
    chalk = np.tanh(.94 * fine + .074 * grain)
    bump = (np.tanh(fine*4.25) + .20 * grain + blur(grain, 2.35*strength)*.80) * slope * relief
    du = (np.roll(bump,-1,axis=1) - np.roll(bump,1,axis=1))*.5
    dv = np.gradient(bump, axis=0)
    normal = np.stack([-du, dv, np.ones_like(du)], axis=2)
    normal *= .5 / np.linalg.norm(normal, axis=-1, keepdims=True)
    # Keep visibility out of base colour. Only high-frequency creases get occlusion.
    occ = 1 - np.maximum(0, -blur(chalk, strength))*.21
    rough = np.clip(rough - chalk*.125 + blur(grain, strength*5)*.23, .065, .98)
    orm = np.stack((occ, rough, metallic), axis=2)
    return (np.clip(color, 0, 1), normal + .5, orm)


def material(buffer, name, images, size):
    """One opaque PBR draw. Share the occlusion and metallic/roughness texture."""
    views = []
    for image, scale, quality in zip(images, (1, 1, .5), (95, 96, 93)):
        w, h = [max(4, round(n*scale/4)*4) for n in size]
        views.append(dict(bufferView=buffer.push(encode(image, (w,h), quality)), mimeType="image/jpeg"))
    buffer.doc.update(
        images=views, textures=[dict(source=i) for i in range(len(views))],
        materials=[dict(name=name, normalTexture={"index":1}, occlusionTexture={"index":2},
                        pbrMetallicRoughness={"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":2}})])

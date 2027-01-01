"""A metric strip atlas for narrow stock. Each cut owns a finish and a physical sampling scale."""
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
from PIL import Image

from ...surfaces import MATERIALS
from .grain import board, channels, noise


def compact_stock(folder):
    """Keep the original texel density of shared, non-hero stock in the packed master."""
    import bpy
    stats = {}
    for stock in ("wood", "stone", "chart"):
        for channel in ("color", "normal"):
            path = folder / f"{stock}_{channel}.png"
            original = bpy.data.images.load(str(path), check_existing=True)
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype="f")
            if channel == "color":
                dest = folder / f"{stock}-albedo.jpg"
                Image.fromarray(rgb.astype("uint8")).save(dest, quality=92, subsampling=0)
            else:
                # Quantize directions, then renormalize. Preserve fine normal detail
                # and avoid ringing and channel crosstalk from a lossy codec.
                steps = 40 if stock == "chart" else 21
                v = np.rint((rgb / 127.5 - 1) * steps) / steps
                v /= np.maximum(.0001, np.linalg.norm(v, axis=2, keepdims=True))
                dest = folder / f"{stock}-normal.png"
                Image.fromarray(((v + 1) * 127.5).round().astype("uint8")).save(dest)
            with Image.open(dest) as im:
                mse = np.mean((np.asarray(im.convert("RGB"), dtype="f") - rgb) ** 2)
            db = round(float(10 * np.log10(255 ** 2 / max(mse, 1e-8))), 2)
            if db < (35 if channel == "color" else 44) or dest.stat().st_size >= path.stat().st_size:
                continue
            packed = bpy.data.images.load(str(dest))
            packed.colorspace_settings.name = original.colorspace_settings.name
            original.user_remap(packed)
            stats[dest.name] = {"psnr_db": db, "saved_bytes": path.stat().st_size - dest.stat().st_size}
    return stats


@dataclass(frozen=True)
class Strip:
    left: int
    top: int
    width: int
    height: int
    length_m: float
    across_m: float


def metal(seed, shape, brass):
    rng = np.random.default_rng(seed)
    patina = noise(rng, shape, 18)
    scars = noise(rng, shape, 5, 1.5)
    grit = rng.standard_normal(shape, dtype="f")
    dark = .48 + .26 * (patina + scars * .3)
    oxide = np.clip(dark ** 3, 0, 1)
    colour = np.array([185, 133, 57] if brass else [55, 53, 47], "f")
    stain = np.array([79, 111, 95] if brass else [136, 74, 34], "f")
    paint = colour + (stain - colour) * oxide[..., None] + (scars * 9 + grit * 11)[..., None]
    height = grit * .00017 - oxide * .00043 + scars * .00022
    rough = (0.32 if brass else .48) + grit * .058 + oxide * .37
    return paint.clip(0, 255).astype("uint8"), height, rough.clip(.18, .93)


class Book:
    """One draw for the hung leaf, one common material for exposed architectural cuts."""
    gutter = 6

    def __init__(self, source, plan, width):
        self.source = source
        self.width = width
        self.plan = plan
        self.rows = []
        history = (plan.water_history or {}).get("history", {})
        self.age = history.get("age_years", 11)
        self.shelter = history.get("shelter", .33)
        self.cursor = 0

    def cut(self, size, ppm, name, *, contact=(), nails=False, shelter=0):
        """Wire the same coating profile to another stock length or assembly."""
        gutter = self.gutter
        length, across = size
        rate = min(ppm, (self.width - 2 * gutter) / length)
        w, h = max(8, round(rate * length)), max(10, round(rate * across))
        seed = (self.plan.seed + 641 * len(self.rows)) % 2**32
        is_metal = name in {"Brass", "Iron"}
        if is_metal:
            colour, height, rough = metal(seed, (h, w), name == "Brass")
        else:
            rgb = tuple(bytes.fromhex(MATERIALS[name][0]))
            exposed = {"Cedar": (169, 132, 97), "Fir": (146, 111, 82), "Plank": (184, 145, 109),
                       "Cream": (215, 193, 159), "Pitch": (99, 72, 49)}
            colour, height, rough = board(
                self.source, seed, size, (h, w), exposed.get(name, rgb), age=self.age,
                shelter=min(.97, self.shelter + shelter), painted=name in {"Cream", self.plan.paint},
                nails=nails, contact=contact)
        normal, finish = channels(height, rough, size, .76 if is_metal else 0.)
        strip = Strip(gutter, self.cursor + gutter, w, h, length, across)
        self.rows.append((strip, colour, normal, finish))
        self.cursor += h + 2 * gutter
        return strip

    @property
    def height(self):
        return 16 * ceil(self.cursor / 16)

    def save(self, folder, name):
        h, w = self.height, self.width
        if max(h, w) > 2048:
            raise ValueError(f"{name} exceeds the 2K atlas budget")
        colour = np.zeros((h, w, 3), "uint8")
        normal = np.zeros((h, w, 3), "f")
        normal[:, :, 2] = 1
        finish = np.ones((h, w, 3), "f")
        finish[:, :, 2] = 0
        g = self.gutter
        for strip, diffuse, n, pbr in self.rows:
            start = strip.top - g
            for plane, tile in zip((colour, normal, finish), (diffuse, n, pbr)):
                # Bleed into the unused right edge rather than a black mip seam.
                plane[start:start + strip.height + g * 2] = np.pad(
                    tile, ((g, g), (g, w - strip.width - g), (0, 0)), "edge")
        n = cv2.resize(normal, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        n = np.rint(n * 35) / 35
        n /= np.maximum(.0001, np.linalg.norm(n, axis=2, keepdims=True))
        finish = cv2.resize(finish, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        names = [name + suffix for suffix in ("-colour.jpg", "-normal.png", "-finish.png")]
        quality = dict(quality=90, subsampling=0) if name == "CutDoor" else dict(quality=84, subsampling=2)
        Image.fromarray(colour).save(folder / names[0], **quality)
        Image.fromarray(((n + 1) * 127.5).round().astype("uint8")).save(folder / names[1])
        Image.fromarray((finish * 255).round().astype("uint8")).save(folder / names[2])
        return [folder / k for k in names]

    def bind(self, folder, name):
        import bpy
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        tree = material.node_tree
        bs = tree.nodes["Principled BSDF"]
        connect = tree.links.new
        for index, file in enumerate(self.save(folder, name)):
            node = tree.nodes.new("ShaderNodeTexImage")
            node.location = (-850, 300 - index * 352)
            node.image = bpy.data.images.load(str(file.resolve()))
            if index:
                node.image.colorspace_settings.name = "Non-Color"
            if index == 0:
                connect(node.outputs[0], bs.inputs["Base Color"])
            elif index == 1:
                norm = tree.nodes.new("ShaderNodeNormalMap")
                norm.location = (-500, -120)
                connect(node.outputs[0], norm.inputs["Color"])
                connect(norm.outputs[0], bs.inputs["Normal"])
            else:
                channels = tree.nodes.new("ShaderNodeSeparateColor")
                channels.location = (-500, -397)
                connect(node.outputs[0], channels.inputs[0])
                connect(channels.outputs[1], bs.inputs["Roughness"])
                connect(channels.outputs[2], bs.inputs["Metallic"])
        return material

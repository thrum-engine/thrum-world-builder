"""Rebuild diffuse wall colour from the visible surfaces, excluding glass, hardware and cast shade."""
from io import BytesIO
import math

import cv2
import numpy as np
from PIL import Image
from ....buildings.city.waterside.patina import chart, limewash
from .returns import SIDES, sash, strip


TONES = {
    "Stone": (195, 183, 162), "Trim": (227, 216, 189), "Iron": (46, 41, 37),
    "Lead": (68, 72, 79), "Plaster": (210, 201, 181), "Boards": (143, 102, 68),
    "Teal": (49, 104, 89), "Green": (72, 129, 106), "Glass": (40, 54, 59),
    "Linen": (154, 144, 130), "Reveal": (46, 32, 23), "Brass": (200, 145, 71),
    "Petal": (186, 47, 76), "Leaf": (62, 94, 38), "Tile": (149, 77, 48),
    "Pitch": (107, 70, 45), "Plank": (143, 98, 61), "Paper": (218, 210, 182),
    "Opal": (239, 209, 146), "Patina": (60, 98, 81), "Oxide": (150, 67, 45),
    "Chart": (172, 168, 141), "Ochre": (207, 165, 104), "Walnut": (100, 67, 46),
    "Brick": (153, 77, 56), "Print": (89, 106, 99), "Sign": (53, 105, 88),
    "Front": (199, 186, 161), "Street": (199, 186, 161), "Slope": (74, 88, 106),
}


def decode(name):
    if name.startswith("#"):
        return tuple(bytes.fromhex(name[1:]))
    return TONES[name]


def remove_light(rgb, scale):
    value = rgb.astype(np.float32)
    light = cv2.cvtColor(value, cv2.COLOR_RGB2GRAY)
    r = round(.27 * scale) | 1
    wide = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((r, r), "uint8"))
    soft = cv2.GaussianBlur(wide, (0, 0), max(1.2, .064 * scale))
    # Correct broad shadows, then suppress hot specular marks on pale trim.
    gain = np.clip((soft + 24) / (cv2.GaussianBlur(light, (0, 0), 2.2) + 24), 1, 1.43)
    return np.minimum(value * (gain ** .59)[..., None], 224)


def masonry(colour, shape, step, rng):
    h, w = shape
    v, u = np.indices(shape)
    brick = colour[0] - colour[1] > 45
    pitch = max(4., step * (.106 if brick else .318))
    course = (v / pitch).astype(int)
    length = pitch * (2.34 if brick else 2.6)
    px = u / length + .5 * (course % 2)
    block = rng.normal(0, 8 if brick else 3.8, (course.max() + 1, int(px.max()) + 1))
    base = colour + (block[course, px.astype(int)] + rng.normal(0, 3, shape))[..., None]
    joints = ((v % pitch) < 1.07) | ((px % 1) * length < .82)
    if brick:
        base[joints] = base[joints] * .64 + np.array([161, 130, 110]) * .36
    else:
        base[joints] *= .83
    return base


def slate(tone, shape, ppm, rng):
    """Rebuild the slate field continuously across projected chimney shadows."""
    h, w = shape
    y, x = np.indices(shape)
    rise = max(3.2, ppm * .112)
    run = max(5.1, ppm * .179)
    course = (y / rise).astype(int)
    joint = x / run + .5 * (course % 2)
    tiles = rng.normal(0, 7.8, (course.max() + 1, int(joint.max()) + 1))
    dark = ((y % rise) < .96) | ((joint % 1) * run < .83)
    texture = tiles[course, joint.astype(int)] + rng.normal(0, 3.4, (h, w)) - dark * 19
    return tone + texture[..., None]


def walls(rgb, o):
    l, roof, r, base = o["bounds_px"]
    ppm = 1 / o["metres_per_px"][0]
    cleaned = remove_light(rgb, ppm)
    wall = cleaned.copy()
    rng = np.random.default_rng(12811)
    hidden = np.zeros(rgb.shape[:2], dtype=bool)
    for row in o["openings"]:
        a, t, b, u = row["px"]
        margin = round(.23 * ppm)
        if row["fan"]:
            t -= round((b - a) * .68)
            margin *= 2
        hidden[max(0, t - margin):u + round(1.48 * margin), max(0, a - margin):b + margin] = True
        if o["arcade"] and row["floor"]:
            hidden[max(0, t - 2 * margin):u + margin * 2, max(0, a - margin * 2):b + margin * 2] = True
    for y, stop in ((o.get("balcony_px"), o["ground_head_px"]), (o.get("rail_px"), base)):
        if y:
            hidden[y - round(.21 * ppm):stop + round(.28 * ppm)] = True
    for a, t, b, _ in o["stacks_px"]:
        margin = round(.91 * ppm)
        hidden[roof:o["eave_px"], max(0, a - margin):b + margin] = True
    hues = []
    bounds = [l, *o["partitions_px"], r]
    for top, end in ((roof, o["eave_px"]), (o["eave_px"], o["ground_head_px"]), (o["ground_head_px"], base)):
        if end <= top:
            continue
        for a, b in zip(bounds, bounds[1:]):
            zone = np.s_[top:end, a:b]
            visible = ~hidden[zone]
            pixels = cleaned[zone]
            sample = pixels[visible]
            tone = np.median(sample, axis=0) if len(sample) else np.median(pixels, axis=(0, 1))
            if top == o["eave_px"]:
                hues.append(tone)
            # Keep the captured masonry frequency and paint variation where
            # trustworthy. Synthesize only voids, shadows and the hidden wings.
            deviation = np.max(abs(pixels - tone), axis=2)
            valid = visible * np.clip((66 - deviation) / 24, 0, 1)
            if top == roof:
                valid[:] = 0
                replacement = slate(tone, pixels.shape[:2], ppm, rng)
            else:
                replacement = masonry(tone, pixels.shape[:2], ppm, rng)
                if o["arcade"]:
                    # The piers, awnings and their shadows now exist in 3D.
                    # Preserve a measured dado rather than reprojecting them.
                    pattern = max(0, len(valid) - round(.62 * ppm))
                    valid[:pattern if end == base else len(valid)] = 0
            wall[zone] = pixels * valid[..., None] + replacement * (1 - valid[..., None])
    front = wall[roof:base, l:r].clip(0, 255).astype("uint8")
    return front, hues


def tile(name, edge, rng, tone, sign):
    if name in SIDES:
        return np.full((edge, edge, 3), TONES["Stone"], dtype="uint8")
    if name in {"Sash", "Frost", "LinenSash", "Vent"}:
        return sash(name, edge)
    if name in {"Chart", "Print"}:
        return cv2.resize(chart()[0], (edge, edge), interpolation=cv2.INTER_AREA)
    if name == "Plaster":
        wash = cv2.resize(limewash()[0].astype("f"), (edge, edge), interpolation=cv2.INTER_AREA)
        return wash * [.909, .861, .758]
    if name in {"Bindings", "Volumes"}:
        palette = ["Walnut", "Oxide", "Teal", "Ochre", "Lead", "Patina"]
        row = np.full((edge, edge, 3), TONES["Reveal"], "uint8")
        x = 0
        while x < edge:
            w, h = [max(2, round(edge * rng.uniform(a, b))) for a, b in ((.035, .082), (.61, .98))]
            colour = TONES[rng.choice(palette)]
            row[-h:, x:x + w] = colour
            row[-h:, x] = TONES["Reveal"]
            for f in (.876, .817, .172):
                top = round(f * h)
                row[edge - top:edge - top + max(1, edge // 62), x + 1:x + w] = TONES["Brass"]
            x += w
        return row
    if name == "Rug":
        y, x = np.indices((edge, edge)) / edge
        ring = abs(x - .5) + abs(y - .5)
        edge_distance = np.minimum(.5 - abs(x - .5), .5 - abs(y - .5))
        gold = (ring % .158 < .019) | (abs(edge_distance - .063) < .015)
        c = np.where((edge_distance < .119)[..., None], TONES["Teal"], TONES["Oxide"])
        return np.where(gold[..., None], TONES["Ochre"], c) + rng.normal(0, 7, (edge, edge, 1))
    if name == "Sign" and sign is not None:
        return cv2.resize(sign, (edge, edge), interpolation=cv2.INTER_CUBIC)
    if name == "Brick":
        return masonry(np.array(TONES["Brick"]), (edge, edge), edge / 1.3, rng)
    colour = np.array(decode(name))
    noise = rng.normal(0, 4, (edge, edge))
    if name in {"Boards", "Pitch", "Plank", "Walnut"} or name.startswith("#"):
        noise += cv2.resize(rng.normal(0, 7, (7, edge)), (edge, edge))
        if name == "Boards":
            noise[:, ::max(1, edge // 11)] -= 31
    if name == "Glass":
        noise = np.linspace(13, -9, edge)[:, None] + cv2.resize(rng.normal(0, 6, (5, 6)), (edge, edge))
    return colour + noise[..., None]


def encode(im, jpeg=False):
    image = Image.fromarray(im)
    stream = BytesIO()
    if jpeg:
        image.save(stream, format="JPEG", quality=89, subsampling=0)
    else:
        image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


class Book:
    """A private diffuse atlas and spatial PBR channels shared by all material regions."""
    def __init__(self, names, front, tone, sign, width, plan):
        names = sorted(set(names))
        stride = max(32, min(128, width // 8))
        columns = width // stride
        top = 0 if front is None else math.ceil((width * front.shape[0] / front.shape[1] + 8) / 16) * 16
        top = min(top, width * 2)
        self.strips = {}
        shelf = stride * math.ceil(len(names) / columns)
        if front is not None:
            service, self.strips = strip(plan, tone, width, np.random.default_rng(1280), masonry)
            space = math.ceil(service.shape[0] / 16) * 16
            available = 2048 - shelf
            if top + space > available:
                # Keep the runtime atlas within 2K even on a narrow portrait crop.
                new_space = max(16, 16 * round(space * available / (top + space) / 16))
                top, space = available - new_space, new_space
                service = cv2.resize(service, (width, new_space), interpolation=cv2.INTER_AREA)
                self.strips = {k: (x, w, new_space - 9) for k, (x, w, _) in self.strips.items()}
        else:
            space = 0
        self.strip_start = top
        top += space
        height = top + shelf
        self.size = np.array([width, height])
        self.extent = np.array([width - 9, self.strip_start - 9])
        pixels = np.zeros((height, width, 3), "uint8")
        finish = np.full((height // 4, width // 4, 3), [255, 201, 0], "uint8")
        if top:
            image = cv2.resize(front, (width - 8, self.strip_start - 8), interpolation=cv2.INTER_AREA)
            pixels[:self.strip_start] = np.pad(image, ((4, 4), (4, 4), (0, 0)), "edge")
            pixels[self.strip_start:self.strip_start + len(service)] = service
        self.swatches = {}
        rng = np.random.default_rng(196)
        for i, name in enumerate(names):
            x, y = stride * (i % columns), top + stride * (i // columns)
            base, span = np.array([x + 4.5, y + 4.5]), stride - 9
            self.swatches[name] = (base, span)
            patch = tile(name, stride - 8, rng, tone, sign)
            pixels[y:y + stride, x:x + stride] = np.pad(
                patch.clip(0, 255).astype("uint8"), ((4, 4), (4, 4), (0, 0)), "edge")
            rough, metal = {"Glass": (61, 43), "Brass": (77, 219), "Lead": (122, 175),
                            "Iron": (141, 181), "Opal": (104, 0)}.get(name, (143, 0) if name.startswith("#") else (202, 0))
            finish[y // 4:(y + stride) // 4, x // 4:(x + stride) // 4, 1:] = [rough, metal]
        heightfield = cv2.cvtColor(cv2.resize(pixels, (width // 2, height // 2),
                                               interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype("f")
        y, x = np.gradient(heightfield)
        # Quantize tiny variations below the normal map's useful contrast.
        # Re-normalize before encoding and keep high-contrast mortar lines.
        n = np.stack((-np.rint(x / 4) * 4, np.rint(y / 4) * 4, np.full_like(x, 101)), axis=2)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        self.images = [encode(pixels, True), encode(((n + 1) * 127.5).round().astype("uint8")), encode(finish)]
        if "Opal" in self.swatches:
            mask = np.zeros((4 * math.ceil(height / 64), 4 * math.ceil(width / 64), 3), "uint8")
            base, span = self.swatches["Opal"]
            x, y = np.ceil(base * mask.shape[1::-1] / self.size).astype(int)
            r, b = np.floor((base + span) * mask.shape[1::-1] / self.size).astype(int)
            mask[y:max(y + 1, b), x:max(x + 1, r)] = [255, 227, 181]
            self.images.append(encode(mask))

    def uv(self, names, vertices, normals, plan, first, face):
        """One planar chart per polygon, or the rectified front on street-facing masonry."""
        axis = np.argmax(abs(normals), axis=1)
        uv_axes = np.array([(1, 2), (0, 2), (0, 1)])[axis][face]
        raw = np.take_along_axis(vertices, uv_axes, axis=1) * [1, -1]
        low = np.minimum.reduceat(raw, first)
        size = np.maximum.reduceat(raw, first) - low
        rel = (raw - low[face]) / np.maximum(.00001, size[face])
        outer = np.isin(names, ["Front", "Street"])
        project = (outer & (normals[:, 1] < -.025)) | ((names == "Slope") & (abs(normals[:, 1]) > .025))
        interior = outer & (normals[:, 1] > .9)
        for key, (ax, sign) in SIDES.items():
            interior |= (names == key) & (normals[:, ax] * sign < -.91)
        finish = np.where(interior, "Plaster", names)
        base, span = zip(*(self.swatches[n] for n in finish))
        coord = np.array(base)[face] + np.array(span)[face, None] * rel
        if project.any():
            v = vertices[project[face]]
            q = np.column_stack((v[:, 0] / plan["width"] + .5, 1 - v[:, 2] / plan["ridge"]))
            coord[project[face]] = np.clip(q, 0, 1) * self.extent + 4.5
        for key, (left, span, height) in self.strips.items():
            ax, sign = SIDES[key]
            use = ((names == key) | (names == "Slope")) & (normals[:, ax] * sign > .97)
            v = vertices[use[face]]
            rel = (v[:, 1 - ax] * sign * (1 if ax == 0 else -1)) / plan["returns"][key]["length"] + .5
            q = np.column_stack((rel, 1 - v[:, 2] / plan["ridge"]))
            coord[use[face]] = np.clip(q, 0, 1) * [span, height] + [left, self.strip_start + 4.5]
        return coord / self.size

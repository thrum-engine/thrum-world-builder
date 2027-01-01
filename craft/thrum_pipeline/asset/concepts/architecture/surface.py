"""One draw per LOD. Retain the elevation and sample the unseen faces separately."""
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..frontage.appearance import encode
from ..geometry.finish import bytes_rgb, maps


def tile(patch, width, height, count):
    # Reflect the sampled masonry to preserve edges without a contrasting seam.
    pattern = np.vstack([patch, patch[::-1]])
    pattern = np.hstack([pattern, pattern[:, ::-1]])
    a = np.tile(pattern, (count, count, 1))
    return cv2.resize(a, (width, height), interpolation=cv2.INTER_AREA)


def swatch(rgb, valid):
    """Largest square without an opening, reveal, skyline or surrounding sky."""
    dist = cv2.distanceTransform(np.pad(valid.astype("uint8"), 1), cv2.DIST_C, 3)[1:-1, 1:-1]
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    k = int(dist[y, x]) - 1
    if k < 3:
        raise ValueError("No unobstructed wall patch. Supply a clearer surface or tighter opening bounds.")
    return rgb[y-k:y+k, x-k:x+k], [int(x-k), int(y-k), int(x+k), int(y+k)]


def samples(folder, o):
    rgb = np.asarray(Image.open(folder / "front.png").convert("RGB"))
    mask = np.asarray(Image.open(folder / "silhouette.png")) > 0
    # Bleed edge pigment into unused texels so downsampling cannot import sky.
    near = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    front = rgb[tuple(near)].astype("f")
    soft = cv2.blur(front.mean(2), (max(9, rgb.shape[1]//5), max(9, rgb.shape[0]//5)))
    gain = np.clip((np.median(soft[mask]) + 12)/(soft + 12), .69, 1.65)**.48
    front = (front * gain[..., None]).clip(4, 246).astype("uint8")
    h, w = mask.shape
    clear = mask.copy()
    clear[:o["eave_px"]+round(.06*h)] = False
    pad = max(3, round(.044*min(h, w)))
    for row in o["openings"]:
        x, y, u, v = row["px"]
        clear[max(0, y-pad):v+pad, max(0, x-pad):u+pad] = False
    if q := o["portal"]:
        x, y, u, v = q["px"]
        clear[max(0, y-pad*2):, max(0, x-pad*2):u+pad*2] = False
    wall, box = swatch(front, clear)
    # The roof slope is visible on a hip. A gable only supplies the verge.
    e = o["eave_px"]
    roof = front[round(.14*e):round(.91*e), round(.31*w):round(.69*w)] if o["roof"] == "hip" else None
    return front, wall, roof, box


def wood(rng, w, h, color):
    grain = rng.normal(0, 1, (max(3, h//18), w)).astype("f")
    grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_CUBIC)
    level = 1 + .132*grain + .06*rng.normal(size=grain.shape)
    level[:, ::max(4, w//12)] *= .6
    return np.uint8(np.clip(level[..., None] * color, 0, 255))


def shingles(rng, w, h, tone):
    a = wood(rng, w, h, tone)
    stride = max(4, h//12)
    for i, y in enumerate(range(0, h, stride)):
        row = a[y:y+stride]
        row[0] //= 2
        for x in range((i%2)*stride, w, stride*2):
            row[:, x] //= 2
            q = row[:, x+1:x+stride*2]
            q[:] = np.clip(q * rng.uniform(.87, 1.13), 0, 255)
    return a


class Atlas:
    """A rectified front, a masonry field, roofing, timber, iron and dark panes."""

    def __init__(self, source, plan, edge, door=False):
        front, wall, roof, _ = source
        if plan["mirror"]:
            front = front[:, ::-1]
        rng = np.random.default_rng(plan["seed"])
        self.size = np.array([edge, edge])
        a = edge // 8
        self.regions = {}
        image = np.zeros((edge, edge, 3), "uint8")
        finish = np.zeros((edge, edge, 3), "f")
        finish[:] = [.82, 0., .19]

        def fill(key, x, y, w, h, patch, material=None):
            x, y, w, h = [n*a for n in (x, y, w, h)]
            border = max(2, edge//256)
            rect = (x+border, y+border, x+w-border, y+h-border)
            self.regions[key] = rect
            raw = cv2.resize(patch, (w-2*border, h-2*border), interpolation=cv2.INTER_AREA)
            image[y:y+h, x:x+w] = np.pad(raw, ((border,border),(border,border),(0,0)), mode="edge")
            if material:
                finish[y:y+h, x:x+w] = material

        tint = np.percentile(front, 23, axis=(0, 1))
        oak = np.clip(.54*tint + [35, 21, 12], 32, 113)
        if door:
            x, y, u, v = door["px"]
            front = front[y:v, x:u]
        fill("Front", 0, 0, 5, 8, front)
        repeats = min(6, max(1, round(plan["width"]/(2*len(wall)*plan["sx"]))))
        fill("Wall", 5, 0, 3, 3, tile(wall, 3*a, 3*a, repeats))
        if roof is None:
            roof = shingles(rng, 3*a, 2*a, np.clip(tint*.76, 35, 84))
        else:
            roof = np.hstack([roof, roof[:, ::-1]])
        fill("Roof", 5, 3, 3, 2, roof)
        fill("Oak", 5, 5, 2, 3, wood(rng, a*2, a*3, oak), (.66, 0, .13))
        fill("Iron", 7, 5, 1, 1, wood(rng, a, a, [52, 48, 44]), (.52, .78, .08))
        fill("Pane", 7, 6, 1, 1, np.uint8([[[19, 18, 19]]]), (.49, 0, .008))
        fill("Stone", 7, 7, 1, 1, wall)
        self.door = door
        # Fewer pixels in secondary channels. Quantise fine slopes to avoid PNG noise.
        normal, orm = maps(cv2.resize(image, (edge//2, edge//2), interpolation=cv2.INTER_AREA)/np.float32(255),
                           finish[::2, ::2], plan["seed"], 1.)[1:]
        n = bytes_rgb(normal)
        n[..., :2] = n[..., :2] // 4 * 4
        orm = cv2.resize(bytes_rgb(orm), (edge//4, edge//4), interpolation=cv2.INTER_AREA)
        self.images = [encode(image, True), encode(n), encode(orm)]

    def uv(self, names, v, normal, p, first, face):
        # Project the measured details only onto matching front-facing surfaces.
        # All reverse, interior, reveals, through passages and roof sides have their own UVs.
        key = names.copy().astype("<U12")
        measured = (key == "Front") & (normal[:, 1] < -.025)
        key[(key == "Front") & ~measured] = "Wall" if not self.door else "Oak"
        major = np.abs(normal).argmax(1)[face]
        u = np.where(major == 0, v[:, 1], v[:, 0])
        t = np.where(major == 2, v[:, 1], -v[:, 2])
        uv = np.column_stack((u, t))
        lo = np.minimum.reduceat(uv, first, axis=0)
        hi = np.maximum.reduceat(uv, first, axis=0)
        spans = hi-lo
        # Preserve physical scale on small surfaces. A full return wall consumes one field.
        extent = np.minimum([p["width"], p["height"]], [9., 8.])
        size = np.maximum(spans, extent)
        trim = np.isin(key, ["Oak", "Iron", "Stone", "Pane"])
        size[trim] = np.maximum(spans[trim], [.7, 1.6])
        size[key == "Roof"] = spans[key == "Roof"]
        uv = (uv - lo[face])/np.maximum(size[face], 1e-6)
        project = measured[face]
        if self.door:
            uv[project] = v[project][:, [0,2]] * [1/self.door["width"], -1/self.door["top"]] + [.5, 1.]
        else:
            uv[project] = v[project][:, [0,2]] * [1/p["projection"], -1/p["height"]] + [p["centre"], 1.]
        # Raised trim may extend a few pixels outside the source. Keep a nonzero derivative.
        uv = np.where(uv < 0, uv*.004, np.where(uv > 1, 1+(uv-1)*.004, uv))
        rects = np.array([self.regions[k] for k in key], float)[face]
        return (rects[:, :2] + .5 + uv*(rects[:, 2:]-rects[:, :2]-1))/self.size

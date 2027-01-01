"""Share one strip per unique water column and degree of shelter."""
from io import BytesIO

import numpy as np
from PIL import Image

from .field import paint


class Atlas:
    width = 512
    pad = 4

    def __init__(self, base, ppm):
        if not 96 <= ppm <= 496:
            raise ValueError("Choose 96–496 pixels per metre")
        self.ppm = ppm
        self.jobs = {}
        self.base = base
        self.x, self.y = 0, (128 if base is not None else 0)
        self.bottom = self.y

    def add(self, strip, history, sampling, seed):
        cuts, metric = sampling
        lower = cuts[0]
        key = strip.name, history, lower
        if key in self.jobs:
            return self.jobs[key]
        # A deeply sheltered support can share the unused half-row with
        # the camera-facing post instead of forcing an extra texture sheet.
        density = self.ppm * (.49 if history.shelter >= .85 else 1)
        w = min(504, max(12, round(density * strip.length)))
        h = max(12, round(density * metric[-1]))
        if self.x + w + self.pad * 2 > self.width:
            self.x, self.y = 0, self.bottom
        origin = np.array([self.x + self.pad, self.y + self.pad])
        self.bottom = max(self.bottom, self.y + h + self.pad * 2)
        if self.bottom > 4080:
            raise ValueError("Surface atlas exceeds the height budget. Reduce the density or split the selection.")
        patch = strip.colonies(history, seed)
        extent = (strip.length, lower, strip.top, strip.corners)
        rows = np.interp(np.linspace(metric[-1], 0, h), metric, cuts)
        data = paint(history, strip.spec, extent, (h, w), seed, patch, rows)
        self.jobs[key] = origin, np.array([w - 1, h - 1]), data, patch
        self.x += w + self.pad * 2
        return self.jobs[key]

    def finish(self):
        extra = 16 if any(job[-1] for job in self.jobs.values()) else 0
        self.size = np.array([self.width, 2 ** (self.bottom + extra - 1).bit_length()])
        maps = [np.full((*self.size[::-1], 3), c, dtype="uint8")
                for c in ([0, 0, 0], [128, 128, 255], [255, 207, 0])]
        if self.base is not None:
            maps[0][:128] = self.base[:128]
        for origin, size, data, _ in self.jobs.values():
            x, y = origin - self.pad
            w, h = size + self.pad * 2 + 1
            for dest, array in zip(maps, data, strict=True):
                dest[y:y + h, x:x + w] = np.pad(
                    array, ((self.pad, self.pad), (self.pad, self.pad), (0, 0)), "edge")
        self.cells = []
        if extra:
            for i, c in enumerate(([42, 30, 25], [97, 79, 56], [136, 122, 91], [172, 161, 130])):
                maps[0][-16:, i * 16:(i + 1) * 16] = c
                self.cells.append([i * 16 + 8, self.size[1] - 8])
        self.maps = maps

    def install(self, buf):
        doc = buf.doc
        textures = []
        for i, array in enumerate(self.maps):
            image = Image.fromarray(array)
            if i:
                # Preserve broad relief and wear. Keep these two linear maps small.
                image = image.resize(self.size // (2 if i == 1 else 4), Image.Resampling.BOX)
                image = Image.fromarray((np.asarray(image) // 4 * 4).clip(0, 252))
            else:
                image = image.quantize(colors=256, dither=Image.Dither.NONE)
            stream = BytesIO()
            image.save(stream, format="PNG", optimize=True)
            textures.append(dict(index=len(doc["textures"])))
            doc["textures"].append(dict(source=len(doc["images"])))
            doc["images"].append(dict(bufferView=buf.push(stream.getvalue()), mimeType="image/png"))
        doc["materials"].append(dict(name="WaterHistory", normalTexture=textures[1],
            pbrMetallicRoughness=dict(baseColorTexture=textures[0], metallicRoughnessTexture=textures[2])))
        return len(doc["materials"]) - 1

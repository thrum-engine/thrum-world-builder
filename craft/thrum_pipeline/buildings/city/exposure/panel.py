"""Select existing vertical facets and unwrap them by distance around the support."""
from dataclasses import dataclass
from math import hypot, pi, tau
from random import Random

import numpy as np


@dataclass(frozen=True)
class Strip:
    name: str
    size: tuple
    bottom: float
    top: float
    tile: int | None
    slots: tuple
    spec: dict

    @classmethod
    def read(cls, spec):
        size = tuple(spec["size_m"])
        low, high = spec["y_m"]
        if not (len(size) in (1, 2) and all(0 < n <= 50 for n in size)
                and -10000 < low < high < 10000 and high - low <= 80):
            raise ValueError("Supply a diameter or XZ rectangle and an ordered height range")
        if rub := spec.get("rub"):
            if not (0 <= rub["centre_turn"] <= 1 and 0 < rub["span_turn"] <= 1
                    and low <= rub["at_m"] <= high and 0 < rub["width_m"] <= high - low):
                raise ValueError("Contact wear needs a valid arc and local contact height")
        tile = spec.get("tile")
        if (tile is not None) == bool(spec.get("slots")) or (
                tile is not None and (type(tile) is not int or not 0 <= tile < 16)):
            raise ValueError("Select material names or a compact colour tile")
        return cls(spec["name"], size, low, high, tile, tuple(spec.get("slots", [])), spec)

    @property
    def round(self):
        return len(self.size) == 1

    @property
    def length(self):
        return pi * self.size[0] if self.round else 2 * sum(self.size)

    @property
    def corners(self):
        if self.round:
            return ()
        a, b = self.size
        return (0, a, a + b, a * 2 + b, self.length)

    def select(self, name, attrs, faces, centre):
        """Only select upright surfaces on the authored envelope, excluding caps and braces."""
        p = attrs["POSITION"][faces]
        xz = p[:, :, (0, 2)] - centre
        eps = .00008
        keep = (p[:, :, 1].min(1) >= self.bottom - eps) & (p[:, :, 1].max(1) <= self.top + eps)
        keep &= np.ptp(p[:, :, 1], axis=1) > eps
        if self.tile is not None:
            uv = np.floor(attrs["TEXCOORD_0"][faces] * 4)
            keep &= np.all(uv[:, :, 0] + 4 * uv[:, :, 1] == self.tile, axis=1)
        elif name not in self.slots:
            return np.zeros(len(faces), dtype=bool)
        if self.round:
            diameter = 2 * np.linalg.norm(xz, axis=2)
            taper = self.spec.get("taper_m", 0)
            if not 0 <= taper < self.size[0] / 2:
                raise ValueError("Invalid post taper")
            return keep & (np.abs(diameter - self.size[0]) <= taper + eps).all(1)
        return keep & (np.abs(np.abs(xz) - np.array(self.size) * .5) < eps).all((1, 2))

    def unwrap(self, points, centre, phase):
        x, z = (points[:, :, (0, 2)] - centre).transpose(2, 0, 1)
        if self.round:
            # Seam at +X on the lathed stock, advancing towards -Z.
            turn = np.arctan2(-z, x) / tau
        else:
            a, b = self.size
            u = np.where(z.mean(1)[:, None] > 0, x + a / 2, a + b + a / 2 - x)
            lateral = np.where(x.mean(1)[:, None] > 0, a + b / 2 - z, self.length - b / 2 + z)
            turn = np.where(np.ptp(x, axis=1)[:, None] < .00008, lateral, u) / self.length
        turn = (turn + phase + .00001) % 1 - .00001
        spans = np.ptp(turn, axis=1) > .5
        turn[spans] += turn[spans] < .5
        if turn.min() < -.0001 or turn.max() > 1.0001:
            raise ValueError("Move the texture seam to a support edge")
        return turn.clip(0, 1)

    def basis(self, distance, height):
        """Local position and tangent for small shells on a rectangular piling."""
        a, b = self.size
        v = distance % self.length
        if v < a:
            x, z, s, t = v - a / 2, b / 2, 1, 0
        elif v < a + b:
            x, z, s, t = a / 2, b / 2 + a - v, 0, -1
        elif v < a * 2 + b:
            x, z, s, t = a * 1.5 + b - v, -b / 2, -1, 0
        else:
            x, z, s, t = -a / 2, b / 2 + v - self.length, 0, 1
        return np.array([x, height, z]), np.array([s, 0, t]), np.array([-t, 0, s])

    def sampling(self, history, lower):
        """Allocate rows to visible timber, favouring the regular high-water fringe."""
        if not self.spec.get("focus"):
            return np.array([lower, self.top]), np.array([0, self.top - lower])
        if self.round:
            raise ValueError("A focussed strip needs a rectangular post")
        base = max(self.bottom, history.bed_m - .024)
        if base >= self.top - .04:
            base = self.bottom
        cuts = [base, self.top]
        if base < history.high_m < self.top:
            cuts.extend(x for x in (history.high_m - .13, history.high_m + .11)
                        if base + .01 < x < self.top - .01)
        cuts = np.array(sorted(cuts))
        centre = (cuts[1:] + cuts[:-1]) * .5
        weights = np.where(abs(centre - history.high_m) <= .13, 1.94, .68)
        if base > self.bottom:
            cuts = np.r_[self.bottom, cuts]
            weights = np.r_[min(.096, .18 / (base - self.bottom)), weights]
        return cuts, np.r_[0, np.cumsum(np.diff(cuts) * weights)]

    def rings(self, source, centre, cuts):
        """Retessellate full faces on the same planes. Reject bevels and missing faces."""
        n = np.cross(source[:, 1] - source[:, 0], source[:, 2] - source[:, 0])
        area = np.linalg.norm(n, axis=1).sum() * .5
        if (not np.isclose(area, self.length * (self.top - self.bottom), rtol=.00001)
                or np.any(abs(n[:, 1]) > .00001) or np.any(np.min(abs(n[:, (0, 2)]), axis=1) > .00001)):
            raise ValueError("Only solid upright rectangular sides can use focussed sampling")
        points, normals = [], []
        stops = [self.bottom, *cuts] if cuts[0] > self.bottom else cuts
        for start, end in zip(self.corners, self.corners[1:]):
            _, _, normal = self.basis((start + end) / 2, 0)
            for low, high in zip(stops, stops[1:]):
                a, b = self.basis(start, low)[0], self.basis(end, low)[0]
                c, d = self.basis(start, high)[0], self.basis(end, high)[0]
                points.extend([[a, b, d], [a, d, c]])
                normals.extend([[normal] * 3, [normal] * 3])
        return np.array(points) + [centre[0], 0, centre[1]], np.array(normals)

    def colonies(self, history, seed):
        band = history.growth_band(self.bottom, self.top)
        if not band or self.round or not self.spec.get("shells"):
            return []
        lo, hi = band
        rng = Random(seed)
        colonies = []
        for start, end in zip(self.corners, self.corners[1:]):
            x = start + (end - start) * rng.uniform(.26, .74)
            y = rng.uniform(lo + .018, hi - .018)
            count = max(1, round((rng.uniform(1.7, 4.7) - history.shelter) * history.maturity))
            for _ in range(count):
                for _ in range(24):
                    r = rng.uniform(.005, .0165)
                    u, v = x + rng.gauss(0, .027), y + rng.gauss(0, .019)
                    if start + r < u < end - r and lo + r < v < hi - r and all(
                            hypot(u - a, v - b) >= (r + c) * .92 for a, b, c in colonies):
                        colonies.append((u, v, r))
                        break
        return colonies


def shells(strip, centre, phase, cells, patch, seed):
    """Five calcareous plates around an inset mouth. The base penetrates by 0.6 mm."""
    rng = Random(seed)
    points, normals, uv = [], [], []
    for distance, height, r in patch:
        start, horizontal, out = strip.basis(distance - phase * strip.length, height)
        start += [centre[0], 0, centre[1]]
        foot, lip, sides, colours = [], [], [], []
        turn = rng.random()
        crown = r * rng.uniform(.54, .82)
        for j in range(5):
            a = (turn + j / 5) * tau
            radial = horizontal * np.cos(a) + [0, np.sin(a), 0]
            foot.append(start + radial * r * rng.uniform(.86, 1.) - out * .0006)
            lip.append(start + radial * r * rng.uniform(.48, .63) + out * crown)
            sides.append(radial * .8 + out * .6)
            colours.append(cells[rng.randrange(1, 3)])
        for j in range(5):
            a, b = foot[j - 1], foot[j]
            c, d = lip[j - 1], lip[j]
            points.extend(((a, b, d), (a, d, c), (c, d, start + out * (crown - r * .11))))
            l, m = sides[j - 1], sides[j]
            normals.extend(((l, m, m), (l, m, l), (out, out, out)))
            uv.extend(((colours[j - 1], colours[j], cells[3]), (colours[j - 1], cells[3], cells[3]),
                       (cells[0], cells[0], cells[0])))
    return np.array(points), np.array(normals), np.array(uv)

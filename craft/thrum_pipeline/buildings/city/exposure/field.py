"""Bake a continuous strip around a support. All wavelengths and offsets are metres."""
from math import ceil, tau

import numpy as np


def smooth(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def mix(surface, hue, weight):
    return surface + (np.asarray(hue) - surface) * np.clip(weight, 0, 1)[..., None]


class Grain:
    """Seamless around the perimeter, anisotropic along the length."""
    def __init__(self, x, y, length, seed):
        self.x, self.y, self.length = x, y, length
        self.rng = np.random.default_rng(seed)

    def __call__(self, width, height=None):
        nx = max(1, round(self.length / width))
        vx = self.x * (nx / self.length)
        vy = self.y / (height or width)
        vy -= np.floor(vy.min())
        grid = self.rng.uniform(-1, 1, (ceil(vy.max()) + 2, nx))
        i, j = np.floor(vx).astype(int), vy.astype(int)
        a, b = smooth(vx - i), smooth(vy - j)
        row = lambda k: (1 - a) * grid[k, i % nx] + a * grid[k, (i + 1) % nx]
        return (1 - b) * row(j) + b * row(j + 1)


def cortex(surface, grain, u, v, noise, edge):
    """Substrate in diffuse sRGB, roughness, metallic and microrelief in mm."""
    pitch = surface["material"]
    mottle = grain(.022) + grain(.074) * .75
    if pitch == "timber":
        warp = grain(.081, .338) * .006 + grain(.017, .195) * .0017
        fibre = Grain(u + warp, v, grain.length, grain.rng.integers(1 << 31))
        ray = fibre(.006, .16) + .47 * fibre(.003, .064)
        check = smooth((-fibre(.008, .29) - .56) / .31) * smooth(grain(.09, .26) + .38)
        band = np.cos(tau * (u + warp) * round(grain.length / .032) / grain.length)
        detail = ray * 14 + fibre(.028, .71) * 13 + band * 5 + noise * 9 + mottle * 5
        base = np.array([114, 75, 49]) + detail[..., None]
        return mix(base, [41, 28, 19], check), .76 - .06 * ray, 0., ray * .27 - check * .94
    if pitch == "iron":
        pitted = smooth((mottle + noise * .6 - .43) / .72)
        base = np.array([59, 64, 62]) + (mottle * 12 + noise * 11)[..., None]
        return mix(base, [124, 132, 125], edge * .47), .53 + pitted * .18, .8, -.37 * pitted
    if pitch == "masonry":
        chip = smooth((grain(.008) + grain(.042) + noise * .7 - .19) * 1.2)
        base = np.array([154, 145, 128]) + (mottle * 14 + noise * 17)[..., None]
        return mix(base, [97, 88, 75], chip * .62), .84 + .05 * noise, 0., chip * -.96
    raise ValueError("Choose timber, iron or masonry")


def paint(history, surface, extent, shape, seed, shells=(), rows=None):
    length, bottom, top, corners = extent
    height, width = shape
    if rows is None:
        rows = np.linspace(top, bottom, height)
    u, v = np.meshgrid(np.linspace(0, length, width), rows)
    grain = Grain(u, v, length, seed)
    noise = grain.rng.uniform(-1, 1, u.shape)
    noise[:, -1] = noise[:, 0]
    distance = np.minimum(top - v, v - bottom)
    for corner in corners:
        distance = np.minimum(distance, np.abs(u - corner))
    edge = 1 - smooth(distance / .013)
    base, rough, metallic, relief = cortex(surface, grain, u, v, noise, edge)
    metallic = np.full_like(u, metallic)
    years = history.maturity
    stage, crest = history.high_m, history.surge_m
    fresh = history.kind == "river"
    # Capillary uptake and splash soften each mark differently. A disconnected
    # bank receives no stain at the same elevation as an exposed support.
    ripple = .018 * grain(.083) + .011 * grain(.027) + .006 * grain(.012) + noise * .003
    pores = grain(.013, .054) + .5 * grain(.012) + .4 * noise
    patches = grain(.094) + .6 * grain(.041) + pores * .26
    veil = .2 + .8 * (1 - history.shelter)
    high = float(history.reaches(stage))
    surge = float(history.reaches(crest))
    wash = high * (1 - smooth((v - stage - ripple + .049) / .113))
    spray = high * (1 - smooth((v - history.spray_line - patches * .042 + .13) / .18))
    flood = surge * (1 - smooth((v - crest - ripple * 1.9 + .034) / .075))
    old = years * (.32 * flood + .51 * wash + .17 * spray)
    # Short-lived storm staining fades in irregular vertical runs. Exposed
    # arrises are lighter where the soft grain and dark coating have worn.
    runs = grain(.014, .21) + grain(.007, .071) * .62
    weather = years * (.31 + .21 * edge + .14 * patches) * (.66 + .34 * veil)
    base = mix(base, [168, 146, 104], weather * (.64 if surface["material"] == "timber" else .18))
    base *= (1 - old * (.62 + .14 * runs))[..., None]
    rough = rough * (1 - old * .53)
    wet = wash + .4 * flood + .2 * spray
    if surface["material"] == "iron":
        oxide = years * smooth((patches + noise * .3 + wet + .84 * edge - .15) * 1.1)
        rust = mix(np.full_like(base, [71, 37, 22]), [150, 73, 31], .39 + .47 * pores)
        base = mix(base, rust, oxide)
        metallic *= 1 - oxide
        rough += oxide * .23
        relief += oxide * (pores * .31 + .18)
    else:
        for origin in surface.get("bleed_m", []):
            drop = origin - v
            drip = smooth(2.4 * (runs - .13)) * smooth((.19 + .18 * patches - drop) * 7) * (drop > 0)
            base = mix(base, [75, 38, 19], drip * years * (.24 + wet * .57))
        film = smooth((v - history.bed_m + .01) / .021)
        moss = years * film * wash * smooth(.59 + .54 * patches + .43 * pores) * (.83 + history.shelter * .17)
        weed = mix(np.full_like(base, [43, 58, 38]), [104, 119, 57], .36 + .51 * pores)
        base = mix(base, weed, moss)
        relief += moss * (pores * .31 + .68)
        base = mix(base, [51, 42, 33], (1 - film) * years * wash * .7)
    # Persistent mineral fringes form at high water. The isolated surge line
    # breaks up across grain, fixing holes and exposed shoulders.
    deposit = [196, 146, 89] if fresh else [222, 209, 166]
    for level, connected, strength, spread in ((stage, high, .72, .027), (crest, surge, .6, .018)):
        delta = v - level - ripple
        rim = 1 - smooth(abs(delta - .009) / spread)
        chalk = smooth(.44 + pores * .6 + patches * .27) * rim * connected * strength * years
        base = mix(base, deposit, chalk)
        rough += .27 * chalk
        relief += chalk * .55
    if rub := surface.get("rub"):
        across = abs((u / length - rub["centre_turn"] + .5) % 1 - .5)
        lateral = 1 - smooth(across * 2 / rub["span_turn"])
        radial = abs(v - rub["at_m"] + grain(.19) * .022)
        belt = 1 - smooth(radial * 2 / rub["width_m"])
        scratch = grain(.19, .005) + .47 * grain(.032, .004)
        scour = years * belt * lateral * smooth(.89 + scratch * .63 + pores * .21)
        base = mix(base, [201, 145, 82], scour)
        base = mix(base, [58, 40, 31], scour * smooth(-scratch + .16))
        rough *= 1 - .41 * scour
        relief -= scour * (.63 - scratch * .47)
    for x, y, r in shells:
        radius = np.hypot(u - x, v - y)
        # A soft foot around each shell grounds it in the filmed surface.
        base *= (1 - .61 * (1 - smooth((radius / r - .76) / .89)))[..., None]
        # Faint empty attachment rings and irregular mineral fragments linger
        # beyond the occupied centres even after the colony has thinned.
        chip = smooth((noise + .44 * pores - .37) * 2.4) * smooth(1 - radius / (.049 + r))
        base = mix(base, [172, 164, 118], chip * .72)
        relief += chip * .47
    # In tangent space +V points down. glTF uses a positive green normal.
    dy, dx = np.gradient(relief * .001, -rows, length / (width - 1))
    normal = np.stack((-dx, -dy, np.ones_like(dx)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    finish = np.stack((np.ones_like(rough), rough, metallic), axis=2)
    return tuple(np.rint(q).clip(0, 255).astype("uint8") for q in (
        base, (normal + 1) * 127.5, finish * 255))

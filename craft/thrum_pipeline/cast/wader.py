"""Metric wading birds with a folding cervical chain, articulated wings and trailing feet."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from ..export.skinned import Actor, Rig
from .form import Forms, Swatch, smooth
from .motion import SIDES, axis, frames, pack
from .wings import flying_wings, vane, wing_mesh, wing_rig

NECK = ("Neck1", "Neck2", "Neck3", "Neck4", "Neck5", "Neck6", "Head")


def _skeleton(recipe):
    bones = {"Pelvis": ("", [0, .56, 0]), "Breast": ("Pelvis", [0, .56, .01])}
    for side, sign in SIDES:
        z = -.024 if sign > 0 else .024
        bones[side + "Thigh"] = ("Pelvis", [.033 * sign, .56, z])
        bones[side + "Hock"] = (side + "Thigh", [.042 * sign, .258, z - .057])
        bones[side + "Foot"] = (side + "Hock", [.049 * sign, .018, z + .009])
    parent = "Breast"
    coords = np.array([[.604, .115], [.682, .183], [.775, .171], [.839, .101],
                       [.911, .082], [.963, .128], [.979, .201]])
    coords[1:] = coords[0] + (coords[1:] - coords[0]) * recipe["neck_length"]
    for name, (y, z) in zip(NECK, coords):
        bones[name] = (parent, [0, y, z])
        parent = name
    bones["Mandible"] = ("Head", [0, coords[-1, 0] - .005, coords[-1, 1] + .029])
    fans = wing_rig(bones)
    names = tuple(bones)
    parents = np.array([names.index(p) if p else -1 for p, _ in bones.values()])
    rig = Rig("wader_78", names, parents, np.array([v for p, v in bones.values()]))
    return rig, fans


def _neck(forms):
    path = np.array([forms.rig.at(name) for name in NECK])
    t = np.linspace(0, len(NECK) - 1, 31)
    guide = CubicSpline(np.arange(len(NECK)), path)(t)
    width = np.interp(t, np.arange(len(NECK)), [.084, .074, .049, .041, .037, .033, .027])
    basis = np.stack([forms.rig.rigid(name, 1)[0] for name in NECK])
    idx = np.clip(np.floor(t - .5).astype(int), 0, len(NECK) - 2)
    blend = smooth(t - .5 - idx)[:, None]
    weights = basis[idx] * (1 - blend) + basis[idx + 1] * blend
    forms.loft("neck", guide, width, weights, width * 1.05, sides=18)
    forwards = np.cross([1, 0, 0], np.gradient(guide, axis=0))
    forwards /= np.linalg.norm(forwards, axis=1, keepdims=True)
    for side, sign in SIDES:
        for i in range(3):
            strip = guide + forwards * width[:, None] * (1.01 - i * .045)
            strip[:, 0] += sign * width * (.13 + i * .13)
            color = "bib" if i != 2 else "stripe"
            taper = (.165 - i * .05) * (.79 + .18 * np.sin(t * (6 + i)))
            forms.loft(color, strip, width * taper, weights, width * .055, sides=6)
    # Pendant scapular and chest plumes silhouette the water-facing edge.
    rng = np.random.default_rng(882)
    for i, a in enumerate(np.linspace(-1.26, 1.26, 34)):
        s, c = np.sin(a), np.cos(a)
        start = guide[5] + [.072 * s, .011 * rng.random(), .071 * c]
        length = rng.uniform(.066, .185) * (.67 + .33 * c)
        direction = np.array([.032 * s, -length, .036 * c - .43 * length])
        vane(forms, "bib" if i % 4 else "neck", start, direction,
             [s, 0, c], rng.uniform(.002, .005), "Neck1", curve=.069)


def _head(forms, recipe):
    head = forms.rig.at("Head")
    forms.oval("head", head, (.038, .038, .069), "Head", sides=19, rows=13)
    forms.oval("bib", head + [0, -.018, .013], (.029, .028, .047), "Head",
               sides=14, tilt=-.2)
    # Two opposed mandibles, a darker tomium and a tapered yawing tip.
    length = recipe["bill_length"]
    for joint, shade, depths in (
        ("Head", "culmen", [.012, .015, .012, .007, .0006]),
        ("Mandible", "bill", [.008, .007, .006, .004, .00045]),
    ):
        # Shared cutting edge, arched upper ridge and flatter lower edge.
        a = np.linspace(0, 2 * np.pi, 17)
        x = np.sin(a) * np.array([.021, .016, .012, .006, .0005])[:, None]
        y = np.cos(a) * np.array(depths)[:, None]
        edge = np.array([-.006, -.005, -.006, -.009, -.0115])[:, None]
        y = edge + (np.maximum(y, 0) if joint == "Head" else np.minimum(y, 0))
        y += .0005 * np.cos(a)
        z = np.broadcast_to(np.array([.023, .054, .081, length * .79, length])[:, None], x.shape)
        forms.grid(shade, np.stack((x, y, z), -1) + head, joint, seamless=True, flip=True)
    for side, sign in SIDES:
        a = head + [sign * .035, .004, .021]
        for c, offset, r in (("dark", 0., .011), ("eye", .0013, .0089), ("dark", .003, .0043)):
            forms.oval(c, a + [sign * offset, 0, .001], (.004, r, r), "Head", sides=12, rows=8)
        line = head + np.array([[sign * x, y, z] for x, y, z in
                         [(.024, .012, .045), (.031, .021, .021), (.028, .023, -.011),
                          (.022, .02, -.041), (.012, .006, -.063)]])
        forms.loft("crown", line, [.003, .007, .012, .011, .005], "Head",
                   [.005, .006, .014, .012, .006], sides=10)
        if recipe["crest"]:
            for i in range(3):
                start = line[-2] + [sign * .001 * i, 0, 0]
                vane(forms, "crown", start, np.array([sign * (.006 - .005 * i),
                     -.044 - .005 * i, -.137 + .016 * i]), [sign, 0, 0],
                     .0038 - .0006 * i, "Head", sweep=-.012 * sign)
        nostril = head + [sign * .014, .007, .065]
        forms.oval("stripe", nostril, (.001, .0015, .012), "Head", rows=5, sides=7)


def _legs(forms):
    for side, sign in SIDES:
        upper, hock, foot = (side + element for element in ("Thigh", "Hock", "Foot"))
        hip, knee, toe = (forms.rig.at(name) for name in (upper, hock, foot))
        for a, b, joint, width in ((hip, knee, upper, .012), (knee, toe, hock, .009)):
            centers = a + np.array([0, .14, .55, .91, 1.])[:, None] * (b - a)
            forms.loft("leg", centers, width * np.array([1.13, 1.03, .81, .78, 1.11]),
                       joint, sides=10)
        forms.oval("leg", knee, (.0125, .019, .013), hock, sides=10)
        forms.oval("leg", toe, (.012, .0115, .021), foot, sides=10)
        forms.loft("thigh", hip + np.array([0, .22, .39, .48])[:, None] * (knee - hip),
                   [.043, .048, .026, .011], upper, sides=14)
        for angle, length in ((-36, .088), (0, .116), (33, .093), (173, .061)):
            direction = axis("y", sign * angle).apply([0, 0, length])
            line = toe + np.array([0, .23, .6, .83, 1.])[:, None] * direction
            line[:, 1] = [.018, .009, .006, .005, .003]
            forms.loft("leg", line, [.007, .006, .005, .004, .0028], foot, sides=7)
            forms.loft("dark", [line[-1], line[-1] + .077 * direction + [0, -.002, 0]],
                       [.0029, .0003], foot, sides=6)


def _plumage(forms, fans, recipe):
    forms.oval("mantle", [0, .554, .005], [.10, .125, .258], "Breast",
               rows=17, sides=23, tilt=-.32)
    forms.oval("belly", [0, .51, .041], [.088, .09, .191], "Breast",
               rows=13, sides=16, tilt=-.28)
    for t in np.linspace(-1, 1, 10):
        vane(forms, "secondary", np.array([.054 * t, .545, -.134]),
             np.array([.023 * t, -.086, -.176 + .021 * abs(t)]), [0, 1, 0],
             .026, "Breast", sweep=.003 * t)
    # Scapular layers slope diagonally down over the bases of the remiges.
    for _, sign in SIDES:
        for i, t in enumerate(np.linspace(0, 1, 21)):
            start = np.array([sign * (.049 + .052 * np.sin(t * 2.4)),
                              .658 - .055 * t, .095 - .212 * t])
            direction = np.array([sign * (.065 - .083 * t), -.097 + .014 * np.cos(i * 3.2),
                                  -.144 - .016 * np.cos(i * 5)])
            vane(forms, "coverts" if i % 3 else "mantle", start, direction,
                 [sign, .16, 0], .012 + .003 * np.sin(i * 4.), "Breast", curve=.022)
    wing_mesh(forms, fans)
    _legs(forms)
    _neck(forms)
    _head(forms, recipe)


def _take(rig, fans, name):
    fly = name == "Fly"
    seconds = {"Watch": 5., "Fish": 3.5, "Fly": .6}[name]
    t = frames(seconds)
    phase = 2 * np.pi * t
    root = np.broadcast_to(rig.at("Pelvis"), (len(t), 3)).copy()
    dip = smooth((t - .36) / .094) * smooth((.75 - t) / .245) if name == "Fish" else t * 0
    ready = smooth(t / .34) * smooth((.90 - t) / .2) if name == "Fish" else t * 0
    throat = .85 * np.sin(phase)
    lean = 21 * dip + 6 * ready + throat
    yaw = 14 * np.sin(phase) - 10 * np.sin(phase * 2)
    if fly:
        root[:, 1] += .027 * np.sin(phase - .3)
        lean = 13 + 1.3 * np.sin(phase)
        yaw *= .08
    turns = {"Breast": axis("x", lean)}
    if fly:
        turns.update(flying_wings(rig, fans, phase))
        for side, sign in SIDES:
            turns[side + "Thigh"] = axis("x", 71 + np.cos(phase) * 2)
            turns[side + "Hock"] = axis("x", 101 + np.cos(phase - .4) * 2)
            turns[side + "Foot"] = axis("x", 173 + np.cos(phase - .8) * 2)
    segments = np.diff(np.array([rig.at(name) for name in NECK]), axis=0)
    bind = np.degrees(np.arctan2(segments[:, 2], segments[:, 1]))
    for i, bone in enumerate(NECK[:-1]):
        if fly:
            target = [138, 121, 5, -59, -21, 94][i]
            pitch = target - bind[i] + throat
        else:
            target = [79, 123, 146, 153, 150, 142][i]
            base = [16, 8, 1, 6, 19, 17][i] * ready + throat * np.cos(i)
            pitch = base * (1 - dip) + (target - bind[i]) * dip
        turns[bone] = axis("y", yaw * (.12 * i) * (1 - ready)) * axis("x", pitch)
    pitch = 3 + 3.7 * np.sin(2 * phase) + 10 * ready + 50 * dip
    if fly:
        pitch = 3 + throat
    turns["Head"] = axis("y", yaw * (1 - ready)) * axis("x", pitch)
    turns["Mandible"] = turns["Head"] * axis("x", 6 * dip)
    return pack(rig, name, seconds, root, turns)


def build_wader(recipe):
    rig, fans = _skeleton(recipe)
    colors = {k: Swatch(v, "feather") for k, v in recipe["plumage"].items()}
    colors.update(dark=Swatch("151719", "smooth", .22), eye=Swatch("f4c238", "smooth", .2),
                  leg=Swatch(recipe["leg"], "scale", .61), culmen=Swatch(recipe["culmen"], rough=.46),
                  bill=Swatch(recipe["bill"], rough=.49))
    forms = Forms(rig, "Plumage", colors)
    _plumage(forms, fans, recipe)
    actor = Actor(rig, [forms.surface()], [forms.mesh(recipe["id"])],
                  [_take(rig, fans, clip) for clip in ("Watch", "Fish", "Fly")])
    gain = recipe["scale"]
    actor.rig.pivot *= gain
    actor.parts[0].v *= gain
    for clip in actor.clips:
        clip.root *= gain
    return actor

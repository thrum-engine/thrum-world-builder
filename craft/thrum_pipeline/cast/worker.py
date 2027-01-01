"""One human rig family, independent pigment, hair, headwear and equipment choices."""

from __future__ import annotations

import numpy as np

from ..body.mpfb_space import BODY_VERTEX_COUNT
from ..export.skinned import Actor
from .form import Forms, Swatch
from .hm08 import adult, exposed_skin, fitted_garment
from .motion import human_motion, SIDES


def _hat(forms, eye, style, radius):
    angle = np.linspace(0, 2 * np.pi, 57)[None, :]
    c, s = np.cos(angle), np.sin(angle)
    small = style == "watchcap"
    if small:
        # A double fold over the ears and the eased crown seams.
        profile = [(1.00, -.008), (1.09, -.009), (1.13, -.003), (1.15, .026),
                   (1.13, .035), (1.06, .038), (1.03, .043), (1.00, .061),
                   (.92, .076), (.76, .091), (.51, .103), (.23, .107), (.001, .111)]
        color = "cap"
    else:
        # Turned brim. The extra drop at the nape sheds rain beyond the collar.
        profile = [(1.04, .018), (1.25, .011), (1.55, .001), (1.63, -.003),
                   (1.65, .001), (1.61, .004), (1.3, .021), (1.04, .029),
                   (1.02, .071), (.96, .098), (.76, .11), (.35, .114), (.001, .113)]
        color = "hat"
    rr, dy = np.array(profile).T[:, :, None]
    dx = s * rr * radius
    y = dy + .014 + .026 * c * rr + .0035 * np.sin(angle * 3) * rr
    z = (.109 if small else .113) * rr * c - .076
    if small:
        # Slight uneven ribbing. Keep the top cap closed at the pole.
        y += .002 * np.cos(7 * angle) * rr
        z -= np.maximum(dy - .045, 0) * .5
    else:
        y -= np.maximum(-c, 0) * np.maximum(rr - 1, 0) * .05
    if style == "sunhat":
        # Larger and flatter than the oiled storm bonnet.
        dx *= 1 + .21 * np.maximum(rr - 1., 0)
        z += .031 * c * np.maximum(rr - 1., 0)
        y -= .012 * np.minimum(0, c) * np.maximum(rr - 1., 0)
    forms.grid(color, np.stack((dx, y, z), axis=-1) + eye, "Head", seamless=True)
    if not small:
        ring = [(1.06, .028), (1.05, .042), (1.046, .048)]
        rr, dy = np.array(ring).T[:, :, None]
        points = np.stack((s * rr * radius,
                           dy + .014 + .026 * c * rr + .0035 * np.sin(angle * 3) * rr,
                           .113 * rr * c - .076), -1)
        forms.grid("band", points + eye, "Head", seamless=True)


def _eyes(forms, skin):
    for side, sign in SIDES:
        joint = "Eye" + side
        eye = forms.rig.at(joint)
        forms.oval("sclera", eye, (.0154, .0148, .016), joint, sides=18, rows=12)
        forms.oval("iris", eye + (0, -.0015, .015), (.0062, .006, .0016), joint, sides=16, rows=8)
        forms.oval("pupil", eye + (0, -.0015, .01625), (.0031, .0031, .00075), joint, sides=12, rows=6)
        # Lay brows over the fitted brow ridge rather than over empty space.
        points = []
        for off, y in ((-.019, .015), (-.015, .016), (-.006, .017),
                       (.003, .019), (.011, .0185), (.018, .016), (.023, .013)):
            x = eye[0] + sign * off
            y += eye[1]
            close = (np.abs(skin[:, 0] - x) < .006) & (np.abs(skin[:, 1] - y) < .006)
            z = skin[close, 2].max() if close.any() else eye[2] + .02
            points.append((x, y, z - .0014))
        forms.loft("hair", points, [.001, .0028, .0031, .003, .0026, .0018, .0001],
                   "Head", sides=7, across=(0., 1., 0.))


def _hair(forms, eyes, groom, radius):
    # Centreline at the nape, the ends hug the temples.
    a = np.linspace(1.10, 2 * np.pi - 1.10, 32)[None, :]
    rr = np.array([.68, .87, .94, .94, .95, .82])[:, None]
    rise = np.array([-.103, -.092, -.069, -.035, .003, .047])[:, None]
    c, s = np.cos(a), np.sin(a)
    drop = .049 * (c + 1.) * np.clip(.2 - rise * 7., 0, 1)
    points = np.stack((radius * rr * s, rise + drop + .002 * np.cos(13 * a),
                       -.076 + .113 * rr * c), axis=-1)
    forms.grid("hair", points + eyes, "Head")
    rng = np.random.default_rng(945)
    for t in np.linspace(1.26, 2 * np.pi - 1.26, 34):
        s, c = np.sin(t), np.cos(t)
        start = eyes + [radius * s * .972, .015, -.076 + .103 * c]
        depth = (.11 - .038 * (1 + c)) * rng.uniform(.87, 1.08)
        end = start + [.002 * s, -depth, -.013]
        mid = (start + end) / 2 + [.005 * s, .004, .008 * c]
        forms.loft("hair", [start, mid, end], [.005, .006, .0002], "Head", sides=5)
    if groom == "braid":
        for i in range(10):
            t = i / 9
            p = eyes + [.012 * (-1) ** i, -.055 - .177 * t, -.181 - .023 * t]
            forms.oval("hair", p, (.026 - .01 * t, .026, .019 - .003 * t), "Head", rows=7, sides=10)
        forms.oval("band", eyes + [0, -.22, -.2], (.023, .011, .02), "Head", rows=7)
    if groom == "beard":
        forms.oval("hair", eyes + [0, -.11, .016], (.031, .021, .02), "Head", sides=12, rows=8)
        for side, sign in SIDES:
            # Taper the whiskers alongside the chin, leaving the lips visible.
            track = [[sign * x, y, z] for x, y, z in
                     [(.064, -.009, -.026), (.061, -.036, -.021), (.056, -.064, -.008),
                      (.051, -.081, .001), (.039, -.102, .008), (.018, -.112, .016),
                      (.0001, -.114, .017)]]
            forms.loft("hair", np.array(track) + eyes,
                       [.008, .01, .012, .015, .017, .018, .017], "Head",
                       [.012, .016, .025, .026, .022, .02, .019], across=(0., 0., 1.))
            forms.loft("hair", eyes + np.array([[sign * x, y, z] for x, y, z in
                      [(0, -.051, .033), (.009, -.052, .033), (.02, -.056, .03),
                       (.025, -.061, .027), (.031, -.068, .02)]]),
                       [.003, .004, .005, .004, .001], "Head", sides=8, across=(0., 1., 0.))


def _scarf(forms, neck):
    a = np.linspace(-np.pi, np.pi, 43)[None, :]
    for i, y in enumerate((-.053, -.027, -.006)):
        r = .114 - .01 * i
        angle = a + .2 * i
        c, s = np.cos(angle), np.sin(angle)
        rr = np.array([.86, 1., 1.02, .93, .78])[:, None]
        dy = np.array([-.032, -.021, .002, .015, .023])[:, None]
        y_coords = y + dy - .021 * c + (.012 - .01 * i) * s + .004 * np.sin(5 * angle + i)
        # Leave space for the standing back of the collar.
        depth = (r + .009 + .056 * np.minimum(c, 0)) * c * rr + .031
        pts = np.stack([r * s * rr, y_coords + .009, depth], axis=-1)
        forms.grid("knit", pts + neck, "Neck", seamless=True)


def _waders(forms, scale):
    for side, _ in SIDES:
        ankle, knee = forms.rig.at(side + "Foot"), forms.rig.at(side + "Leg")
        d = knee - ankle
        for color, shape in (("rubber", [(-.115, .043), (-.034, .053), (.05, .061), (.26, .067),
                                          (.42, .075), (.6, .081), (.684, .078)]),
                             ("leather", [(.622, .082), (.645, .083), (.69, .0825), (.70, .074), (.69, .062), (.63, .046), (.61, .037)])):
            t, radius = np.array(shape).T
            line = ankle + d * t[:, None]
            line[:, 2] += .003 + np.maximum(0, .12 - t) * .085
            blend = np.clip(t * 2.8, 0, 1)[:, None]
            w = ((1 - blend) * forms.rig.rigid(side + "Foot", len(t)) +
                 blend * forms.rig.rigid(side + "Leg", len(t)))
            forms.loft(color, line, radius * scale, w, (radius + .012) * scale, sides=18, axis=d)


def _optics(forms, neck, scale):
    # A neck strap and paired field glasses, fitted to the upper torso.
    middle = neck + [0, -.249 * scale, .212]
    strap_end = middle + [0, .02, 0]
    for side, sign in SIDES:
        pts = neck + np.array([[sign * x, y * scale, z] for x, y, z in
                             [(.07, -.057, -.061), (.108, -.004, -.028),
                              (.111, .006, .044), (.106, -.023, .102),
                              (.085, -.096, .156), (.068, -.181, .197)]])
        line = np.vstack([pts, strap_end + [sign * .073, 0, 0]])
        forms.loft("leather", line, .009, "Spine2", .0028, sides=8)
        at = middle + [sign * .038, 0, 0]
        for shade, shape in (("rubber", [(-.075, .029), (-.066, .035), (-.03, .035),
                                          (.018, .029), (.024, .023), (.045, .021), (.05, .018)]),
                             ("brass", [(-.06, .036), (-.056, .036)]),
                             ("pupil", [(.049, .022), (.059, .022), (.06, .001)])):
            points = [at + [0., y, -.12 * y] for y, _ in shape]
            forms.loft(shade, points, [r for _, r in shape], "Spine2", sides=16)
    forms.oval("rubber", middle + [0, .009, 0], (.041, .023, .021), "Spine2")
    forms.oval("brass", middle + [0, .015, .018], (.009, .019, .009), "Spine2")


def _cuffs(forms):
    for side, _ in SIDES:
        shoulder = forms.rig.at(side + "Arm")
        elbow = forms.rig.at(side + "ForeArm")
        t = np.array([.643, .66, .694, .74, .762, .775, .768])
        line = shoulder + t[:, None] * (elbow - shoulder)
        scale = np.linalg.norm(elbow - shoulder) / .252
        r = scale * np.array([.061, .07, .074, .074, .072, .065, .04])
        forms.loft("shell", line, r, side + "Arm", sides=21, across=(0., 0., 1.),
                   axis=elbow - shoulder)


def build_worker(recipe):
    body = adult(**recipe["body"])
    actor = Actor(body.rig)
    shirt = recipe["wardrobe"]["top"] == "field-shirt"
    tall_boots = recipe["wardrobe"]["footwear"] == "waders"
    for surface, mesh in [
        fitted_garment(body, "male_casualsuit05", recipe["dyes"], shirt=shirt, tall_boots=tall_boots),
        fitted_garment(body, "shoes04", {}),
        exposed_skin(body, recipe["tone"], recipe["overlay"], shirt=shirt),
    ]:
        actor.parts.append(mesh)
        actor.surfaces.append(surface)
    swatches = dict(
        sclera=Swatch("c4b8ac", "smooth", .32), iris=Swatch("54341e", "smooth", .26),
        pupil=Swatch("161712", "smooth", .24), hair=Swatch(recipe["hair"], "hair", .65),
        shell=Swatch(recipe["dyes"]["shell"], "canvas", .5),
        cap=Swatch(recipe["hat_color"], "wool"), band=Swatch("363738", "canvas"),
        hat=Swatch(recipe["hat_color"], "canvas", .56),
        knit=Swatch(recipe["scarf"], "wool"), rubber=Swatch("272d29", "plain", .43),
        leather=Swatch("503b2e", "plain", .58), brass=Swatch("bdaa6f", "plain", .35, .73),
    )
    forms = Forms(body.rig, "Workwear", swatches)
    eyes = .5 * (body.rig.at("EyeLeft") + body.rig.at("EyeRight"))
    neck = body.rig.at("Neck")
    radius = .084 * recipe["body"]["height"] / 1.72
    _eyes(forms, body.vertices[:BODY_VERTEX_COUNT])
    _hair(forms, eyes, recipe["groom"], radius)
    _hat(forms, eyes, recipe["headwear"], radius)
    scale = recipe["body"]["height"] / 1.72
    if recipe["wardrobe"]["scarf"]:
        _scarf(forms, neck)
    if tall_boots:
        _waders(forms, scale)
    if shirt:
        _cuffs(forms)
    if "glasses" in recipe["equipment"]:
        _optics(forms, neck, scale)
    actor.surfaces.append(forms.surface())
    actor.parts.append(forms.mesh("Hair, eyes and gear"))
    actor.clips = [human_motion(actor.rig, take, stride=recipe["stride"]) for take in ("Idle", "Walk", "Wave")]
    return actor

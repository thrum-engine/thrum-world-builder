"""Casting for the character sheets: the words that give a picture they can be drawn from, and the check that says whether a roll is one.

A sheet takes its light from the locked picture, whatever its own words say, and it takes the build, the skin and the clothing from there too. So all of that is settled when the
character is cast: the same light on both sides, a plain white ground, the small grey two-piece that every sheet shows, the whole figure from the front. Such a picture goes into the
sheets as it is. Nothing is evened, repaired or drawn a second time on the way, and no other picture has to be shown to the model.

The words were found by trying (31 December 2026, two people, fifty rolls). A window gives a lamp from one side, 36 points of 100 between the halves of the face. "Evenly from all sides" alone
still gives one in every third roll, 12 to 15 points. The round white tent was even in all ten rolls, at most 4 points; its seams may show faintly in the background, which harms nothing, because
the sheets draw a white ground of their own. Nothing is said about the skin: words about its sheen brought a lamp back. The sampler stays LCM: Euler made the skin rough, with a grid on the forehead.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

PRESET = "sheets"  # the visual style in models.STYLE_PRESETS that asks for all this
TIER = "sheets"  # and the size it is drawn in: whole, not halved
WEAR = "a plain, opaque, matte mid-grey seamless two-piece as it is worn for body scans: a small bra top with thin straps and low-cut briefs"
WEAR_HE = "plain, opaque, matte mid-grey seamless low-cut briefs as they are worn for body scans"  # both are the words of the sheets, see sheets/sheets.py
LIGHT = "{They} {verb} inside a round white tent that glows evenly from all sides, like under a white overcast sky: the left and the right half of {their} {what} are equally bright."
GROUND = "Plain white background without anything in it, no lettering."
WHO = {"female": ("She", "her"), "male": ("He", "his")}


def wear(frame: str) -> str:
    """What is worn, as a sentence of its own."""
    return f"Wearing {WEAR_HE if frame == 'male' else WEAR}, bare feet."


def light(frame: str, framing: str = "full_body") -> str:
    """Camera, light and ground."""
    if framing == "portrait":
        return f"Shot on a medium-format camera at eye height with a 105 mm portrait lens at f/8, sharp focus from the nose to the ears. {glow(frame, 'portrait')} {GROUND}"
    return ("Shot on a medium-format camera at waist height several metres away with an 85 mm lens, sharp focus from crown to bare feet with clean margins all around. "
            f"{glow(frame)} {GROUND}")


def glow(frame: str, view_id: str = "front") -> str:
    """The light alone, for any side of the figure and for a portrait."""
    they, their = WHO.get(frame, ("They", "their"))
    what = {"portrait": "face", "back": "body", "back_west": "body", "back_east": "body"}.get(view_id, "face and body")
    return LIGHT.format(They=they, verb=("sit" if view_id == "portrait" else "stand") + "s" * (they != "They"), their=their, what=what)


def style_of(rec: Any) -> str:
    """The visual style a roll was made in. Rolls from before it was written down are known by their words."""
    said = rec.compiled_prompt or ""
    return rec.style_preset or ("cinematic_photo" if "Candid unretouched" in said else "photoreal")


def look_for(rec: Any, proj: Any) -> str:
    """The look of a picture that follows from a roll is the roll's own. Only the window is not handed on, or its lamp would stand in every picture after it: there the character's look counts."""
    own = style_of(rec)
    return proj.style_preset if own == "photoreal" else own


# ---------- is a roll one that the sheets can be drawn from? ----------

LIMITS = {"margin": .012, "arms": .30, "turn": 12.0, "lean": 5.0, "ground": 20.0, "head_px": 480}  # shares of the picture and of the shoulders, degrees, lightness, pixels
_reading = threading.Lock()  # the readers of pose and face are not made for two at a time


def read(picture: str | Path, *, full_body: bool = True) -> dict[str, Any]:
    """Every point a sheet depends on, with a sentence each. About a second on the Mac, no card. `short` is what a small badge says."""
    import numpy as np

    from .sheets import checks, light as lamp

    items: list[dict[str, Any]] = []

    def say(id_: str, title: str, ok: bool, meaning: str, short: str) -> None:
        items.append({"id": id_, "title": title, "ok": bool(ok), "meaning": meaning, "short": short})

    with _reading:
        rgb = checks.load(picture)
        shone = lamp.reading(rgb)
        if shone["left_right"] is None:
            say("light", "Even light", False, shone["meaning"], "No face from the front")
            return done(items, shone, None)
        side = "left" if shone["left_right"] < 0 else "right"
        lamps = abs(shone["left_right"]) > lamp.LIMIT["left_right"]
        say("light", "Even light", shone["ok"], shone["meaning"], f"Lamp from the {side}" if lamps else "Uneven from top to bottom" if not shone["ok"] else "Even light")
        x, y, size = checks.head_box(rgb)
        face = checks.face(rgb[y:y + size, x:x + size])
        head = round(1.35 * float(np.ptp(face["points"][:, 1])))  # from the chin to the top of the skull
        if full_body:
            stands(rgb, face["yaw"], lamp, say)
    return done(items, shone, head)


def stands(rgb: Any, yaw: float, lamp: Any, say: Any) -> None:
    """The whole figure from the front, arms away from the body, on a plain ground."""
    import cv2
    import numpy as np

    k = 1024 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    h, w = small.shape[:2]
    mp, find = lamp.pose_tool()
    got = find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    if not got.pose_landmarks:
        say("whole", "The whole figure", False, "No standing figure is found in the picture.", "No whole figure")
        return
    p = np.array([[a.x * w, a.y * h] for a in got.pose_landmarks[0]])
    m = np.array([[a.x, a.z] for a in got.pose_world_landmarks[0]])  # metres, seen from above
    ends = p[[0, 7, 8, 15, 16, 17, 18, 19, 20, 27, 28, 29, 30, 31, 32]]  # face, ears, hands, ankles, heels, toes
    room = float(min(ends[:, 0].min() / w, 1 - ends[:, 0].max() / w, ends[:, 1].min() / h, 1 - ends[:, 1].max() / h))
    say("whole", "The whole figure", room > LIMITS["margin"], "From the top of the head to the soles and both hands everything is in the picture." if room > LIMITS["margin"]
        else "A hand, the head or the feet touch the edge of the picture. The sheets read the proportions from the whole figure.", "Whole figure" if room > LIMITS["margin"] else "Cut off")
    shoulders = max(1.0, float(np.hypot(*(p[11] - p[12]))))
    off = min(float(p[15, 0] - p[23, 0]), float(p[24, 0] - p[16, 0])) / shoulders
    level = float(np.degrees(np.arctan2(p[11, 1] - p[12, 1], p[11, 0] - p[12, 0])))
    turn = max(abs(yaw), *(abs(float(np.degrees(np.arctan2(*(m[a] - m[b])[::-1])))) for a, b in ((11, 12), (23, 24))))
    ok = off > LIMITS["arms"] and turn < LIMITS["turn"] and abs(level) < LIMITS["lean"]
    say("stance", "The stance", ok, "Straight from the front with both arms away from the body." if ok else
        "The arms lie at the body. The sheets need to see where the body ends and the arms begin." if off <= LIMITS["arms"] else "The figure is turned or leans to one side. The sheets start from the exact front.",
        "Good stance" if ok else "Arms at the body" if off <= LIMITS["arms"] else "Not straight from the front")
    rim = max(6, w // 50)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    edge = np.concatenate([lab[:rim].reshape(-1, 3), lab[:, :rim].reshape(-1, 3), lab[:, -rim:].reshape(-1, 3)])  # not the floor, which has its shadow
    spread = float(np.percentile(edge[:, 0], 98) - np.percentile(edge[:, 0], 2))
    say("ground", "A plain ground", spread < LIMITS["ground"], "Behind the figure is nothing but plain paper." if spread < LIMITS["ground"]
        else "Something else is in the picture, or one side of the background is much darker. The outline is read against the background.", "Plain ground" if spread < LIMITS["ground"] else "Background not plain")


def done(items: list[dict[str, Any]], shone: dict[str, Any], head: int | None) -> dict[str, Any]:
    bad = [i for i in items if not i["ok"]]
    return {"ok": not bad, "short": bad[0]["short"] if bad else "Ready for the sheets", "items": items, "light": {k: shone[k] for k in ("left_right", "top_down", "blown")},
            "head_px": head, "large": bool(head and head >= LIMITS["head_px"])}

"""Is the skin on the page this person's own colour, or their colour under some lamp?

    python -m thrum_pipeline.sculpt.joint.white <id> [--masters head,dressed_full] [--look]

The light of every portrait is found from the skin (skin_light.py), so a skin that is a little too red makes every lamp a little too blue, and the portraits still look
right: only a white shirt, the white of an eye or a white room gives it away, where she then looks tanned. The photographs know better. Their walls and shirts are
white or grey, so their light is white, and whatever colour all the lamps have in common belongs to the skin. Here it goes back there: into `own_colour` of the skin,
and out of the lamps of targets.json and controls.json. What a single portrait has beyond that stays in its lamp: pictures of one person differ among themselves.
Run it after portrait.py. Run twice, it finds nothing left to do.

`skin_light_page` already leaves the lamps white and only notes what tint the skin wants in every portrait alike. With --noted that goes into the skin as well. It is for pictures whose walls are known
to be white, as those of a character sheet are (their edges, where they are not blown out, are read here first). Where there is a book of the large heads (close_ups.json), only these are asked: the skin
was taken from that sheet, and another sheet, such as the one with her hair, has a light of its own. What a portrait wants beyond the skin then goes into its lamp.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .portrait import TO_Y

ACTORS, SKINS = Path("web/public/actors"), Path("web/public/lab/skin")
PAINT = 0.08  # a backdrop whose red, green and blue lie further apart than this is painted, and cannot say what is white


def falls(lamp: dict, way: np.ndarray) -> np.ndarray:
    """Red, green and blue of the light on a white card that faces `way`, shadows left out."""
    d, k, gain = lamp["dome"], lamp["key"], lamp.get("gain") or [1, 1]
    w, h = d["width"], d["height"]
    sky = np.frombuffer(base64.b64decode(d["half"]), np.float16).reshape(h, w, 3).astype(float)
    el, az = np.radians((np.arange(h) + 0.5) / h * 180 - 90), np.radians((np.arange(w) + 0.5) / w * 360 - 180)
    az, el = np.meshgrid(az, el)
    D = np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], -1)
    room = (sky * (np.maximum(D @ way, 0) * np.cos(el))[..., None]).sum((0, 1)) * (np.pi / h) * (2 * np.pi / w) * gain[1]
    a, e = np.radians(k["az"]), np.radians(k["el"])
    return room + np.array(k["colour"], float) * k["E"] * gain[0] * max(float(np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]) @ way), 0)


def without(lamp: dict, colour: np.ndarray) -> dict:
    """The same lamp with this colour taken out."""
    d = lamp["dome"]
    sky = np.frombuffer(base64.b64decode(d["half"]), np.float16).reshape(d["height"], d["width"], 3) / colour
    return lamp | {"key": lamp["key"] | {"colour": np.round(np.array(lamp["key"]["colour"], float) / colour, 4).tolist()},
                   "dome": d | {"half": base64.b64encode(sky.astype(np.float16).tobytes()).decode()}}


def shared(books: list[dict], masters: list[str], say=print) -> np.ndarray:
    """The colour that the light of all portraits has in common, as factors that keep skin as light as it is."""
    logs, weight = [], []
    for book in books:
        for name, e in book.items():
            lamp = e.get("lamp") if isinstance(e, dict) else None
            if not lamp:
                continue
            wall = np.array(lamp.get("backdrop") or [1, 1, 1], float)
            wall /= wall @ TO_Y
            if np.ptp(wall) > PAINT:
                say(f"[white] {name}: its backdrop is painted ({np.round(wall, 2).tolist()}), so it cannot say what is white")
                continue
            c = falls(lamp, np.array(e["camera"]["back"], float)) / wall
            c /= c @ TO_Y
            say(f"[white] {name}: light on a white card {np.round(c, 3).tolist()}")
            logs.append(np.log(c))
            weight.append(2.0 if name in masters else 1.0)
    if not logs:
        return np.ones(3)
    return np.exp(np.average(logs, 0, weight))


def noted(books: list[dict]) -> tuple[np.ndarray, int]:
    """What the skin wants in all portraits alike, as skin_light_page.py wrote it down: factors that keep it as light as it is, and from how many portraits."""
    asked = [e["lamp"]["skin_tint"] for book in books for e in book.values() if isinstance(e, dict) and (e.get("lamp") or {}).get("skin_tint") is not None]
    if len(asked) < 3:
        return np.ones(3), len(asked)
    c = np.exp(np.mean(asked, 0))
    return c / (c @ TO_Y), len(asked)


def tinted(lamp: dict, colour: np.ndarray) -> dict:
    """The same lamp with this colour put on it, its wall left as it is."""
    return without(lamp, 1 / colour)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("--masters", default="head,dressed_full", help="the pictures somebody was made after; they count twice")
    a.add_argument("--noted", action="store_true", help="the tint that skin_light_page.py noted for all portraits alike goes into the skin too")
    a.add_argument("--look", action="store_true", help="say it, change nothing")
    o = a.parse_args()
    files = [p for p in (ACTORS / o.id / "targets.json", ACTORS / o.id / "controls.json") if p.is_file()]
    books = [json.loads(p.read_text()) for p in files]
    near = ACTORS / o.id / "close_ups.json"
    heads = json.loads(near.read_text()) if o.noted and near.is_file() else {}
    also, many = noted([heads]) if heads else (np.ones(3), 0)
    by_heads = many > 2
    common = shared([heads] if by_heads else books, o.masters.split(","))
    skin = SKINS / o.id / "skin.json"
    rep = json.loads(skin.read_text())
    if o.noted and not by_heads:
        also, many = noted(books)
    if o.noted:
        print(f"[white] noted for the skin in {many} {'large heads' if by_heads else 'portraits'} {np.round(also, 3).tolist()}")
    own = np.array(rep.get("own_colour", (1, 1, 1)), float) * common * also
    print(f"[white] in common {np.round(common, 3).tolist()}: the skin takes it on, own colour {rep.get('own_colour')} -> {np.round(own, 4).tolist()}, and every lamp loses it")
    if o.look:
        return 0
    skin.write_text(json.dumps(rep | {"own_colour": np.round(own, 4).tolist(), "white": np.round(np.array(rep.get("white", (1, 1, 1))) * common * also, 4).tolist()}, ensure_ascii=False))
    if o.noted and many > 2:
        for book in books + [heads]:
            for name, e in book.items():
                if isinstance(e, dict) and (e.get("lamp") or {}).get("skin_tint") is not None:
                    if by_heads and book is not heads:
                        own_light = np.exp(np.array(e["lamp"]["skin_tint"])) / also
                        e["lamp"] = tinted(e["lamp"], own_light / (own_light @ TO_Y))
                        print(f"[white] {name}: its own light {np.round(own_light, 3).tolist()}")
                    e["lamp"]["skin_tint"] = [0.0, 0.0, 0.0]
        if heads:
            near.write_text(json.dumps({k: (e | {"lamp": without(e["lamp"], common)} if isinstance(e, dict) and e.get("lamp") else e) for k, e in heads.items()}))
    for p, book in zip(files, books):
        p.write_text(json.dumps({k: (e | {"lamp": without(e["lamp"], common)} if isinstance(e, dict) and e.get("lamp") else e) for k, e in book.items()}, indent=1))
    (ACTORS / o.id / "white.json").write_text(json.dumps({"in common": np.round(common, 4).tolist(), "own_colour": np.round(own, 4).tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

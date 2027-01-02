"""The studio with a made-up card, to try a whole run of sheets without a GPU, without RunPod and without a real character.

    .venv/bin/python -m thrum_pipeline.playground.trial              open http://127.0.0.1:5218 and press "Make everything": a run takes about two minutes
    .venv/bin/python -m thrum_pipeline.playground.trial --check out  play it through in a headless browser, save a picture of every state in `out` and say what is wrong

What is real: the pages, the routes, the queue, the order of work, the way a picture is asked for, waited for and fetched, the rules for the machines, and the watchdog, which
runs here as it does on a rented machine. What is made up: the card (`Card` answers like ComfyUI and paints grey figures), the programs that measure a picture (`Programs`
write the files the real ones write), the machines (`Machine`, a folder that looks like one) and the person, whose casting sheet is painted. In the sheet with the hair her two portraits are held:
they are laid out, sent, kept by the card and laid back in by the real code.

THRUM_OFFLINE stays on, so nothing here can reach RunPod, a rented machine or a paid service. Everything lies in a folder of its own.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import signal
import stat
import subprocess as sp
import sys
import tempfile
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from . import casting_sheet, watchdog
from .models import GenerationRecord
from .sheet_studio import Sheets, seconds
from .sheets import hold
from .sheets.sheets import ROUND
from .storage import PlaygroundStore
from .telling import tell

# What goes wrong in a run: which tries of a sheet fail, and when this Mac has no room. ("body", "final"): [1] is the first try of sheet 1 in full size.
STORIES: dict[str, dict[str, Any]] = {
    "smooth": {},
    "rough": {"bad": {("body", "final"): [1], ("body", "grey"): [1], ("expressions", "draft"): [1, 2, 3], ("skin", "final"): [3]}, "no_room": [("body", "draft")]},
    "lost": {"gone": ("hands_feet", "draft")},  # the card stops answering there
}


# ---------- the card ----------


GROUND, FACE, HAIR, LIPS, BODY, CLOTH = (238, 238, 236), (188, 176, 168), (92, 82, 76), (150, 112, 106), (170, 166, 162), (150, 153, 158)
CASTING, PORTRAIT = (1728, 864), 1.1  # pixels: a casting sheet, and a millimetre on its two portraits


def figure(d: ImageDraw.ImageDraw, x: float, y: float, w: float, h: float) -> None:
    cx, r = x + w / 2, min(w, h) * 0.11
    d.rectangle((cx - 0.4 * r, y + h * 0.05 + 2 * r, cx + 0.4 * r, y + h * 0.05 + 3 * r), fill=BODY)
    d.ellipse((cx - r, y + h * 0.05, cx + r, y + h * 0.05 + 2.4 * r), fill=BODY)
    for s in (-1, 1):
        d.rounded_rectangle((cx + s * r - 0.7 * r, y + h * 0.5, cx + s * r + 0.7 * r, y + h * 0.95), 0.6 * r, fill=BODY)
    d.rounded_rectangle((cx - 1.7 * r, y + h * 0.05 + 2.6 * r, cx + 1.7 * r, y + h * 0.55), r, fill=(150, 150, 152))


def mouth(yaw: float) -> tuple[float, float]:
    """Where the lips of a painted head lie, in millimetres to the right of and below its middle."""
    return -92 * math.sin(math.radians(yaw)), 69.0


def head(size: tuple[int, int], cx: float, cy: float, k: float, yaw: float, wears: tuple[int, int, int], ground: tuple[int, int, int]) -> Image.Image:
    """A head with hair down to the shoulders, `k` pixels a millimetre, its middle at cx, cy; turned to the left edge of the picture by `yaw` degrees."""
    im = Image.new("RGB", size, ground)
    d, side, ahead = ImageDraw.Draw(im), math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    at = lambda *mm: [v * k + (cx, cy)[i % 2] for i, v in enumerate(mm)]
    neck = lambda: d.rectangle(at(-45, 60, 45, 172), fill=FACE)
    locks = lambda: d.rounded_rectangle(at(-96 + 25 * side, -128, 96 + 25 * side, 190), 80 * k, fill=HAIR)
    d.rounded_rectangle(at(-110 - 80 * abs(ahead), 150, 110 + 80 * abs(ahead), 600), 50 * k, fill=wears)
    if ahead < -0.3:  # from behind
        neck(), locks()
        return im
    locks(), neck()
    d.ellipse(at(-45 * side - 66, -94, -45 * side + 66, 112), fill=FACE)
    (x, y), half = mouth(yaw), 24 * max(ahead, 0.4)
    d.ellipse(at(x - half, y - 7, x + half, y + 7), fill=LIPS)
    return im


def casting() -> Image.Image:
    """A made-up casting sheet: three whole figures, and two portraits with bare shoulders, from the front and from her left."""
    w, h = CASTING
    im = Image.new("RGB", CASTING, GROUND)
    for n in range(3):
        figure(ImageDraw.Draw(im), 0.2 * w * n, 0, 0.2 * w, h)
    for y, yaw in ((0.03, 0), (0.53, 90)):
        im.paste(head((round(420 * PORTRAIT), round(0.45 * h)), 210 * PORTRAIT, 130 * PORTRAIT, PORTRAIT, yaw, BODY, GROUND), (round(0.7 * w), round(y * h)))
    return im


def shrunk(fields: list[dict[str, Any]], k: float) -> list[dict[str, Any]]:
    return [{**f, **{n: f[n] / k for n in ("x", "y", "w", "h", "cx", "cy") if n in f}, "mm_per_px": f["mm_per_px"] * k} for f in fields]


def paint(size: tuple[int, int], fields: list[dict[str, Any]], scale: int = 1) -> Image.Image:
    """Grey figures where the order has its views. Painted small and enlarged, because only the size has to be true."""
    im = Image.new("RGB", tuple(max(1, n // scale) for n in size), GROUND)
    d = ImageDraw.Draw(im)
    for f in fields:
        x, y, fw, fh = (f[k] / scale for k in "xywh")
        if f["id"].startswith("body"):
            figure(d, x, y, fw, fh)
        elif "yaw" in f:
            im.paste(head((math.ceil(fw), math.ceil(fh)), f["cx"] / scale - x, f["cy"] / scale - y, 1 / f["mm_per_px"] / scale, 180 if f["pitch"] else f["yaw"], CLOTH, (255, 255, 255)), (round(x), round(y)))
        else:
            d.ellipse((x + fw * 0.2, y + fh * 0.1, x + fw * 0.8, y + fh * 0.85), fill=(172, 168, 164))
        d.text((x + fw * 0.04, y + fh * 0.02), f["id"], fill=(90, 90, 90), font=ImageFont.load_default(max(9, fw * 0.07)))
    return im if scale == 1 else im.resize(size, Image.NEAREST)


class _Answers(BaseHTTPRequestHandler):
    def log_message(self, *_: Any) -> None:
        pass

    def reply(self, body: Any, kind: str = "application/json") -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        card, at = self.server, urlparse(self.path)
        if card.gone:
            return self.connection.close()
        if at.path == "/queue":
            return self.reply(card.queue())
        if at.path.startswith("/history/"):
            return self.reply(card.history(at.path.split("/")[-1]))
        if at.path == "/view":
            return self.reply(card.picture(parse_qs(at.query)["filename"][0].removesuffix(".png")), "image/png")
        if at.path == "/system_stats":
            return self.reply({"devices": [{"name": f"cuda:0 {card.gpu} : native", "vram_total": 96 << 30, "vram_free": 40 << 30}], "system": {"ram_total": 200 << 30, "ram_free": 90 << 30}})
        return self.reply({"MiniMaxH3ImageConditioning": {}})

    def do_POST(self) -> None:
        card, body = self.server, self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if card.gone:
            return self.connection.close()
        if self.path == "/upload/image":
            part = next(p for p in body.split(b"--" + self.headers["Content-Type"].split("boundary=")[1].encode()) if b'filename="' in p)
            name = part.split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
            card.files[name] = part.split(b"\r\n\r\n", 1)[1].removesuffix(b"\r\n")
            return self.reply({"name": name})
        said = json.loads(body or b"{}")
        if self.path == "/prompt":
            return self.reply({"prompt_id": card.ask(said["prompt"])})
        card.end(said.get("delete") or [said.get("prompt_id")] if self.path in ("/queue", "/interrupt") else [])
        return self.reply({})


def held_by(graph: dict[str, Any]) -> tuple[str, str] | None:
    """The files of the picture and of the mask that a graph holds, found as ComfyUI would: from the picture it saves back to what the last sampler begins with."""
    of = lambda node, name: graph[node["inputs"][name][0]]
    begins = of(of(of(next(n for n in graph.values() if n["class_type"] == "SaveImage"), "images"), "samples"), "latent_image")
    if begins["class_type"] != "SetLatentNoiseMask":
        return None
    own = of(of(begins, "samples"), "pixels")
    own = of(own, "source") if own["class_type"] == "ImageCompositeMasked" else own
    return own["inputs"]["image"], of(begins, "mask")["inputs"]["image"]


class Card(ThreadingHTTPServer):
    """Answers like ComfyUI on a rented card. A picture takes the time it takes there, divided by `speed`. What a graph holds stays in it, a little softer, as it comes out of the real encoder."""

    daemon_threads = True
    gpu = "NVIDIA A40"

    def __init__(self, speed: float = 60.0) -> None:
        super().__init__(("127.0.0.1", 0), _Answers)
        self.speed, self.gone, self.asked, self.views, self.files, self.lock = speed, False, [], {}, {}, threading.Lock()
        self.address = f"http://127.0.0.1:{self.server_address[1]}"
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def ask(self, graph: dict[str, Any]) -> str:
        given = [i for node in graph.values() for i in (node.get("inputs") or {}).items()]
        width, height = (max(v for k, v in given if k == name and isinstance(v, int)) for name in ("width", "height"))
        seed = next(v for k, v in given if k in ("noise_seed", "seed") and isinstance(v, int))
        with self.lock:
            begins = max([time.time(), *(p["ends"] for p in self.asked if not p["ended"])])
            self.asked.append({"id": f"p{len(self.asked)}", "size": (width, height), "seed": seed, "begins": begins, "ends": begins + seconds(width, height) / self.speed, "ended": False, "held": held_by(graph)})
            return self.asked[-1]["id"]

    def queue(self) -> dict[str, Any]:
        now, left = time.time(), [(n, p) for n, p in enumerate(self.asked) if not p["ended"] and p["ends"] > time.time()]
        return {"queue_running": [[n, p["id"]] for n, p in left if p["begins"] <= now], "queue_pending": [[n, p["id"]] for n, p in left if p["begins"] > now]}

    def history(self, id_: str) -> dict[str, Any]:
        p = next(p for p in self.asked if p["id"] == id_)
        done = p["ended"] or p["ends"] <= time.time()
        status = {"status_str": "error" if p["ended"] else "success"}
        return {id_: {"status": status, "outputs": {"9": {"images": [{"filename": f"{id_}.png"}]}}}} if done else {}

    def picture(self, id_: str) -> bytes:
        p, out = next(p for p in self.asked if p["id"] == id_), io.BytesIO()
        im = paint(p["size"], self.views.get(p["seed"], []), 1 + max(p["size"]) // 2500)
        if p["held"]:
            own, drawn = (Image.open(io.BytesIO(self.files[n])) for n in p["held"])
            im.paste(own.filter(ImageFilter.GaussianBlur(1)), mask=ImageOps.invert(drawn.convert("L")).resize(im.size, Image.NEAREST))
        im.save(out, "PNG", compress_level=1)
        return out.getvalue()

    def end(self, ids: list[str]) -> None:
        for p in self.asked:
            if p["id"] in ids and p["ends"] > time.time():
                p["ended"] = True


# ---------- the programs that measure ----------

CHECKS = (("place", "In its place", "{} % of the outline lies where the layout has it.", 96, 88), ("turned", "Turned as far as asked", "the view is {} degrees from what was asked.", 2, 19),
          ("lamp", "No lamp from one side", "one side is {} brighter than the other.", 0.9, 7.4), ("sharp", "Sharp", "the finest detail is {} times the noise.", 1.7, 0.8))


class Programs:
    """In place of the programs of sheet_studio.run_program. `story` says what goes wrong; `slow` is how long a step takes, in seconds."""

    def __init__(self, engine: Any, card: Card, story: dict[str, Any], slow: float = 0.0) -> None:
        self.engine, self.card, self.story, self.slow, self.tries = engine, card, story, slow, {}

    def __call__(self, args: list[str], say: Callable) -> None:
        getattr(self, args[0])(Path(args[1]), args[2:], say)

    def _bad(self, sheet: str, what: str) -> bool:
        """Count the tries of this kind, and say whether this one is to fail."""
        n = self.tries[sheet, what] = self.tries.get((sheet, what), 0) + 1
        if (sheet, what) in self.story.get("no_room", []) and n == 1:
            tell(say_ := self.say, "held", True)
            time.sleep(2 * self.slow)
            tell(say_, "held", False)
        return n in self.story.get("bad", {}).get((sheet, what), [])

    def figure(self, at: Path, rest: list[str], say: Callable) -> None:
        time.sleep(self.slow)
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_bytes(b"figure")
        paint((600, 900), [{"id": "body_front", "x": 0, "y": 0, "w": 600, "h": 900}]).save(at.with_suffix(".jpg"))
        at.with_suffix(".json").write_text(json.dumps({"ok": True, "outline_mm": 1.5, "normal_deg": 5.5, "widths_pct": 2.0}))

    def order(self, at: Path, rest: list[str], say: Callable) -> None:
        sheet, size, seed = rest[0], rest[1], int(rest[2])
        inputs = json.loads((at / "inputs.json").read_text())
        s, her = self.engine.SHEETS[sheet], inputs["master"]
        (w, h), ids = s.sizes[size], list(s.fields)
        pictures = [(id_, [id_]) for id_ in ids] if s.single else [(sheet, ids)]
        for place, (name, views) in enumerate(pictures):
            across = math.ceil(math.sqrt(len(views) * w / h))
            down = math.ceil(len(views) / across)
            fields = [{"id": v, "label": v.replace("_", " "), "group": v.split("_")[0], "x": n % across * w // across, "y": n // across * h // down, "w": w // across, "h": h // down, "mm_per_px": 0.5}
                      for n, v in enumerate(views)]
            if sheet == "hair":  # heads of a known size, so that the portraits can be laid beside them
                yaw = {id_: yaw for id_, _, yaw in ROUND}
                for f in fields:
                    mm = 467 / f["h"]
                    f.update(yaw=yaw.get(f["id"].removeprefix("hair_"), 0), pitch=45 if f["id"] == "hair_above" else 0, mm_per_px=mm, cx=f["x"] + f["w"] / 2, cy=f["y"] + 148 / mm)
            settings = {"steps": 6, **({"held": self._held(at, fields, (w, h), inputs["cast"])} if inputs.get("hold") and "cast" in inputs else {})}
            seeds = seed + 1000 * place
            self.card.views.update({seeds + k: fields for k in range(20)})
            (at / f"order_{name}.json").write_text(json.dumps({"sheet": sheet, "name": name, "place": place, "width": w, "height": h, "seed": seeds, "prompt": "A made-up sheet.", "settings": settings,
                                                               "references": [{"label": "The locked picture", "path": her, "why": "who she is"}], "fields": fields}))

    def _held(self, at: Path, fields: list[dict[str, Any]], size: tuple[int, int], cast: dict[str, str]) -> dict[str, Any]:
        """The two portraits laid into the sheet by the real code. Only what it reads from real portraits, how large they are and what they show, is known here from their colours."""
        photos, k = {}, size[0] / 896
        for name, f in (("head", fields[0]), ("profile", fields[2])):
            rgb = np.asarray(Image.open(cast[name]).convert("RGB"))
            parts = sum(((rgb == colour).all(2) * hold.IS[part] for colour, part in ((FACE, "face_neck"), (HAIR, "hair"), (LIPS, "upper_lip"), (BODY, "torso"))), np.zeros(rgb.shape[:2], int)).astype(np.uint8)
            y, x = np.nonzero(parts == hold.IS["upper_lip"])
            to = (f[c] + mm / f["mm_per_px"] for c, mm in zip(("cx", "cy"), mouth(f["yaw"])))
            photos[f["id"]] = hold.Photo(rgb, parts, 1 / PORTRAIT, (x.mean() + 0.5, y.mean() + 0.5), tuple(to), y.mean())
        clay = np.asarray(paint(tuple(round(n / k) for n in size), shrunk(fields, k)))
        return hold.write(photos, fields, (clay == CLOTH).all(2), size, at)

    def put_back(self, at: Path, rest: list[str], say: Callable) -> None:
        hold.put_back(json.loads((at / f"order_{rest[0]}.json").read_text()), at / f"{rest[0]}.png")

    def check(self, at: Path, rest: list[str], say: Callable) -> None:
        order, self.say = json.loads((at / f"order_{rest[0]}.json").read_text()), say
        size = next((n for n, s in self.engine.SHEETS[order["sheet"]].sizes.items() if tuple(s) == (order["width"], order["height"])), "final")
        bad = self._bad(order["sheet"], size)
        time.sleep(self.slow)
        checks = []
        for n, f in enumerate(order["fields"]):
            for id_, title, meaning, good, poor in CHECKS:
                wrong = bad and (id_ == "turned" and n in (1, 4) or id_ == "lamp" and n == 0)
                checks.append({"id": id_, "title": title, "field": f["id"], "value": poor if wrong else good, "limit": good, "ok": not wrong, "meaning": f"{f['label']}: {meaning.format(poor if wrong else good)}"})
        if order["settings"].get("held"):
            hold.there(order, at / f"{rest[0]}.png", lambda *c: checks.append(dict(zip(("id", "title", "field", "value", "limit", "ok", "meaning"), c))))
        (at / f"{rest[0]}_check.json").write_text(json.dumps({"ok": all(c["ok"] for c in checks), "checks": checks}))

    def shave_order(self, at: Path, rest: list[str], say: Callable) -> None:
        for place, name in enumerate(("head", "profile")):
            self.card.views[int(rest[0]) + place] = [{"id": name, "x": 0, "y": 0, "w": 512, "h": 512}]
            (at / f"order_{name}_1.json").write_text(json.dumps({"sheet": "shave", "name": f"{name}_1", "place": place, "width": 512, "height": 512, "seed": int(rest[0]) + place, "prompt": "The same, without hair.",
                                                                 "settings": {"steps": 6}, "references": [{"label": "The portrait", "path": json.loads((at / "cast.json").read_text())["cast"][name], "why": "whose hair is taken off"}]}))

    def shave(self, at: Path, rest: list[str], say: Callable) -> None:
        for name in ("head", "profile"):
            (at / f"{name}.png").write_bytes((at / f"{name}_1.png").read_bytes())
        (at / "shaved.json").write_text("{}")

    def grey_order(self, at: Path, rest: list[str], say: Callable) -> None:
        order = json.loads((at / f"order_{rest[0]}.json").read_text())
        w, h = (max(512, order[k] // 2 // 64 * 64) for k in ("width", "height"))
        half = [{**f, **{k: f[k] * w / order["width"] for k in "xywh"}} for f in order["fields"]]
        self.card.views[int(rest[2])] = half
        (at / f"grey_{rest[0]}.json").write_text(json.dumps({"name": f"{rest[0]}_grey", "sheet": order["sheet"], "width": w, "height": h, "seed": int(rest[2]), "prompt": "The same, dressed.", "settings": {"steps": 6},
                                                             "references": [{"label": "The sheet", "path": str(at / f"{rest[0]}.png"), "why": "what is dressed"}]}))

    def grey(self, at: Path, rest: list[str], say: Callable) -> None:
        self.say = say
        bad = self._bad(json.loads((at / f"grey_{rest[0]}.json").read_text())["sheet"], "grey")
        time.sleep(self.slow)
        if not bad:
            im = Image.open(at / f"{rest[0]}_grey_drawn.png").convert("RGB")
            im.save(at / f"{rest[0]}_grey.png", compress_level=1)
            im.thumbnail((2200, 2200))
            im.save(at / f"{rest[0]}_grey_look.jpg")
        (at / f"{rest[0]}_grey.json").write_text(json.dumps({"ok": not bad, "checks": [{"id": "covered", "title": "Dressed", "field": None, "value": 61 if bad else 97, "limit": 93, "ok": not bad,
                                                                                       "meaning": f"{61 if bad else 97} % of the places the underwear has to cover are covered."}]}))

    def maps(self, at: Path, rest: list[str], say: Callable) -> None:
        out, order = at / "maps" / rest[0], json.loads((at / f"order_{rest[0]}.json").read_text())
        out.mkdir(parents=True, exist_ok=True)
        for n in range(len(order["fields"])):
            getattr(say, "noted", say)(f"Normals, view {n + 1} of {len(order['fields'])}")
            time.sleep(self.slow / 8)
        k = max(order["width"], order["height"]) / 1600
        small = [{**f, **{q: f[q] / k for q in "xywh"}} for f in order["fields"]]
        for name, tint in (("normal", (128, 128, 255)), ("depth", (120, 120, 120))):
            im = paint((round(order["width"] / k), round(order["height"] / k)), small)
            Image.blend(im, Image.new("RGB", im.size, tint), 0.6).save(out / f"{name}.png")
        (out / "maps.json").write_text(json.dumps({"ok": True, "checks": [], "seconds": 1}))


# ---------- the machines ----------


class Machine:
    """A folder that looks to the watchdog like a machine: its `runpodctl` and `nvidia-smi` only write down what they are asked."""

    def __init__(self, wants: dict | None = None, *, ctl: str = "", gpu: str = "0", key: str = "k", look_s: float = 0.2) -> None:
        self.top = Path(tempfile.mkdtemp(prefix="thrum-machine-"))
        (self.top / "proc" / "1").mkdir(parents=True)
        (self.top / "proc" / "net").mkdir()
        (self.top / "proc" / "net" / "dev").write_text("a\nb\n eth0: 1000 0 0 0 0 0 0 0 2000 0 0 0 0 0 0 0\n")
        (self.top / "cgroup").mkdir()
        (self.top / "cgroup" / "cpu.stat").write_text("usage_usec 5000000\n")
        names = {"RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": key, "THRUM_WATCHDOG_WANTS": json.dumps(wants or watchdog.WANTS)}
        (self.top / "proc" / "1" / "environ").write_bytes(b"\0".join(f"{k}={v}".encode() for k, v in names.items()))
        self.put("runpodctl", ctl or f'echo "$@" >> {self.top}/asked; echo pod1 RUNNING')
        self.put("nvidia-smi", f"echo {gpu}")
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith("RUNPOD_")}, "PATH": f"{self.top}:{os.environ['PATH']}", "THRUM_WATCHDOG_AT": str(self.top / "dog"),
                    "THRUM_WATCHDOG_PROC": str(self.top / "proc"), "THRUM_WATCHDOG_CGROUP": str(self.top / "cgroup"), "THRUM_WATCHDOG_LOOK_S": str(look_s)}
        self.running: sp.Popen | None = None

    def put(self, name: str, does: str) -> None:
        p = self.top / name
        p.write_text(f"#!/bin/sh\n{does}\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)

    def start(self) -> None:
        self.running = sp.Popen([sys.executable, watchdog.__file__], env=self.env, stdout=sp.DEVNULL, stderr=sp.PIPE)

    def say(self, **new: Any) -> dict:
        said = base64.b64encode(json.dumps(new).encode()).decode()
        return json.loads(sp.run([sys.executable, watchdog.__file__, "say", said], env=self.env, capture_output=True, text=True).stdout)

    def asked(self) -> list[str]:
        p = self.top / "asked"
        return p.read_text().split("\n")[:-1] if p.is_file() else []

    def wait(self, what: Callable[[], Any], most: float = 15.0) -> bool:
        until = time.time() + most
        while time.time() < until:
            if what():
                return True
            time.sleep(0.1)
        return False

    def close(self) -> None:
        if self.running:
            self.running.kill()
            self.running.communicate()
            self.running = None


class Account:
    """The machines of an account: one that draws, one that stands idle, somebody else's without a watchdog, one that cannot be asked, one that has stopped."""

    def __init__(self) -> None:
        now = time.time()
        row = lambda id_, name, gpu, cost, **k: {
            "id": id_, "name": name, "ours": name.startswith("thrum-h3-"), "status": "RUNNING", "actions": [], "gpu": gpu, "gpu_count": 1, "gpu_memory_gb": 48, "datacenter": "EU-RO-1", "cloud": "SECURE",
            "cost_per_hr": cost, "disk_per_hr": 0.01, "total_per_hr": cost, "stop_at": None, "elapsed_min": 61.0, "est_session_usd": cost, "remaining_min": None, "ssh_ready": True, **k}
        self.rows = [row("pod-a", "thrum-h3-aaaaaa", "NVIDIA A40", 0.59), row("pod-b", "thrum-h3-bbbbbb", "NVIDIA RTX PRO 6000 Blackwell Server Edition", 2.69),
                     row("pod-c", "somebody-motion", "NVIDIA A40", 0.59), row("pod-d", "somebody-else", "NVIDIA L40S", 1.15), row("pod-e", "thrum-h3-eeeeee", "NVIDIA H100 NVL", 3.19, status="EXITED", total_per_hr=0)]
        self.dogs, self.hand, self.over = {}, threading.Lock(), False
        for id_, hours in (("pod-a", 12), ("pod-b", 2)):
            self._dog(id_, {"end_at": now + 3600 * hours}, gpu="40" if id_ == "pod-a" else "0")
        self.numbers = {"cpu_s": 100.0, "net_mb": 500.0, "gpu_pct": 0.0}

    def _dog(self, id_: str, wishes: dict[str, Any], gpu: str = "0") -> Machine:
        with self.hand:  # nobody starts one while the trial ends
            if self.over:
                raise ConnectionError("The trial is over.")
            m = self.dogs[id_] = Machine({**watchdog.WANTS, "limit_min": 15, **wishes}, gpu=gpu, look_s=1.0)
            m.start()
            m.wait(lambda: (m.top / "dog" / "state.json").is_file())
            return m

    def list(self) -> list[dict[str, Any]]:
        for id_, m in self.dogs.items():
            if any(("delete" in a or "remove" in a or "stop" in a) for a in m.asked()):
                next(r for r in self.rows if r["id"] == id_).update(status="EXITED", total_per_hr=0)
        return [dict(r) for r in self.rows]

    def probe(self, pod: dict[str, Any], wishes: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if pod["id"] in self.dogs:
            return {"own": self.dogs[pod["id"]].say(**(wishes or {}))}
        return dict(self.numbers) if pod["id"] == "pod-c" else None

    def put(self, pod: dict[str, Any], wishes: dict[str, Any]) -> dict[str, Any]:
        return self._dog(pod["id"], wishes).say()

    def net(self, pod: dict[str, Any], when: float) -> None:
        next(r for r in self.rows if r["id"] == pod["id"])["stop_at"] = datetime.fromtimestamp(when, timezone.utc).isoformat()

    def end(self, pod_id: str, action: str = "stop") -> dict[str, Any]:
        next(r for r in self.rows if r["id"] == pod_id).update(status="EXITED", total_per_hr=0)
        return {"ok": True}

    def overview(self) -> dict[str, Any]:
        rows = self.list()
        return {"online": True, "configured": True, "balance_usd": 41.2, "active_hourly_usd": sum(r["total_per_hr"] for r in rows), "spend_limit_usd": 80, "today_usd": 6.1, "month_usd": 120.0,
                "pods": rows, "tunnel": {"pod_id": "pod-a", "state": "connected"}, "error": ""}

    def close(self) -> None:
        with self.hand:
            self.over = True
            for m in self.dogs.values():
                m.close()


# ---------- all of it ----------


class Trial:
    """A studio with one person, whose casting picture is locked. `small` draws tiny pictures, for the tests. `pause`: how often the studio asks the card for a picture, in seconds."""

    def __init__(self, folder: Path, story: str | dict[str, Any] = "rough", speed: float = 60.0, slow: float = 1.5, small: bool = False, pause: float = 1.5) -> None:
        if os.getenv("THRUM_OFFLINE") != "1":
            raise RuntimeError("A trial only runs with THRUM_OFFLINE=1.")
        from . import providers, server, sheets

        self.server, self.folder, self.undo = server, Path(folder), []
        story = STORIES[story] if isinstance(story, str) else story
        tiny = lambda wh: tuple(max(512, n // 12 // 64 * 64) for n in wh)
        sizes = lambda s: {"draft": (896, 1024), "final": (960, 1088)} if s.holds else {"draft": tiny(s.sizes["draft"]), "final": tuple(n + 64 for n in tiny(s.sizes["final"]))}  # rims are counted in pixels
        engine = SimpleNamespace(**{k: getattr(sheets, k) for k in dir(sheets) if not k.startswith("__")})
        engine.tries = lambda sheet: (3, "Made up for the trial: drawn again twice at most.")  # so that every kind of second try can be seen
        engine.SHEETS = {k: replace(s, sizes=sizes(s)) for k, s in sheets.SHEETS.items()} if small else sheets.SHEETS
        self.card, self.account = Card(speed), Account()
        os.environ["THRUM_TRIAL_CARD"] = self.card.address
        self.programs = Programs(engine, self.card, story, slow)
        connection = SimpleNamespace(pod=lambda: "pod-a", endpoint_url=self.card.address, status=lambda: {"pod_id": "pod-a", "state": "connected"}, mend=lambda: False, connect=lambda id_: {}, open=lambda id_: 0)
        for name, made_up in {"TUNNEL_MANAGER": connection, "list_machines": self.account.list, "probe_pod_work": self.account.probe, "put_watchdog": self.account.put, "stop_behind": self.account.net,
                              "pod_lifecycle_action": self.account.end, "get_runpod_overview": self.account.overview, "provider_configs": self._configs}.items():
            self._in_place(server, name, made_up)
        self._in_place(providers, "time", SimpleNamespace(time=time.time, monotonic=time.monotonic, sleep=lambda s: time.sleep(min(s, pause))))
        self._in_place(server, "WEB_DIR", Path(__file__).parents[2] / "web")  # the pages that lie beside this code, also in a copy of it
        from . import sheet_routes

        self._in_place(sheet_routes, "provider_configs", self._configs)
        self.store = PlaygroundStore(self.folder / "characters")
        self.sheets = Sheets(self.store, engine=engine, run=self._run, draw=sheet_routes.draw_with_h3)
        self.app = server.create_app(store=self.store, sheets=self.sheets)
        self.guard = self.app.state.gpu_guard
        self._person()

    def _in_place(self, module: Any, name: str, made_up: Any) -> None:
        self.undo.append((module, name, getattr(module, name)))
        setattr(module, name, made_up)

    def _configs(self) -> dict[str, Any]:
        return {"minimax_h3": {"endpoint_url": self.card.address}}

    def _run(self, args: list[str], say: Callable) -> None:
        gone = self.programs.story.get("gone")
        if args[0] == "order" and gone == (args[2], args[3]):
            self.card.gone = True
        self.programs(args, say)

    def _person(self) -> None:
        self.person = self.store.create("Trial", preset_id="blank_slate", dna_override={"frame": "female"}).id
        self.cast("gen-aaaaaa01", "gen-aaaaaa02", "pair-1")

    def cast(self, grey: str, bare: str, pair: str) -> None:
        """Lock a new casting sheet of a made-up person, once with and once without the grey clothing."""
        proj, picture = self.store.load(self.person), casting()
        for gid, covering in ((grey, "minimal_neutral_cover"), (bare, "unobstructed_anatomy")):
            rel = f"generations/explore/front_{gid}.png"
            at = self.store.resolve_asset_path(proj.id, rel)
            at.parent.mkdir(parents=True, exist_ok=True)
            picture.save(at, compress_level=1)
            proj.generations.append(GenerationRecord(gid, proj.id, "explore", casting_sheet.FRAMING, "front", "minimax_h3", "m", 1, True, *CASTING, "master", "", "", "", "", covering, None, [], None, rel, "", pair_id=pair))
        proj.hero_front_id, proj.candidates, proj.locked_candidate_id = bare, [], None  # the store makes the candidate from the pair
        self.store.save(proj)

    def look_after_machines(self, every_s: float = 5.0) -> None:
        """What the studio does once a minute, oftener."""

        def go() -> None:
            while self.undo:
                self.guard.check()
                time.sleep(every_s)

        threading.Thread(target=go, daemon=True).start()

    def close(self) -> None:
        for module, name, real in self.undo:
            setattr(module, name, real)
        self.undo = []
        os.environ.pop("THRUM_TRIAL_CARD", None)
        self.account.close()
        self.card.shutdown()
        self.card.server_close()


# ---------- by hand, or in a headless browser ----------

SAYS = "() => { const q = (s) => document.querySelector(s); const now = q('.sheets-now:not([hidden])'); return now ? now.innerText.replace(/\\s+/g, ' ') : ''; }"


def check(address: str, person: str, out: Path, most_s: float = 240.0) -> int:
    """Press "Make everything" and follow it to the end. One picture for every step and every failed try, and one of the window with the machines."""
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    wrong: list[str] = []
    with sync_playwright() as p:
        here = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
        browser = p.chromium.launch(headless=True, executable_path=str(here) if here else None)
        page = browser.new_page(viewport={"width": 1500, "height": 940})
        page.on("pageerror", lambda e: wrong.append(f"fault in the page: {e}"))
        page.on("console", lambda m: wrong.append(f"console: {m.text}") if m.type == "error" else None)
        page.goto(f"{address}/characters/{person}/sheets")
        page.click("[data-all]", timeout=15000)
        seen, until, n = set(), time.time() + most_s, 0
        while time.time() < until:
            job = next(iter(page.request.get(f"{address}/api/jobs").json()["jobs"]), None)
            if not job:
                time.sleep(0.2)
                continue
            item = next((i for i in job["items"] if i["status"] == "running"), None)
            step = next((s for s in (item or {}).get("steps", []) if s["status"] == "running"), None)
            state = (job["status"], item and item["view"], step and step["id"], step and len([t for t in step["tries"] if not t["ok"]]), bool((job.get("now") or {}).get("held")))
            if state not in seen:
                seen.add(state)
                page.wait_for_timeout(1700)  # the page asks every second and a half
                n += 1
                name = f"{n:02d}_" + "_".join(str(s) for s in state[1:] if s) if item else f"{n:02d}_{job['status']}"
                page.screenshot(path=str(out / f"{name}.png"))
                print(f"{name}: {page.evaluate(SAYS)[:240]}", flush=True)
            if job["status"] not in ("queued", "running"):
                print(f"the run ended as {job['status']}: {job['progress_detail']} {job['errors']}", flush=True)
                break
            time.sleep(0.3)
        else:
            wrong.append(f"the run was not through after {most_s:.0f} seconds")
        page.click("#runpodTopPill", timeout=5000)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(out / "machines.png"))
        browser.close()
    print("\n".join(dict.fromkeys(wrong)) or "No faults in the page.")
    return 1 if wrong else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5218)
    ap.add_argument("--story", choices=STORIES, default="rough", help="what goes wrong in the run")
    ap.add_argument("--speed", type=float, help="how many times faster than a real card the made-up one draws: 60, and 600 with --check")
    ap.add_argument("--slow", type=float, help="seconds a program on this Mac takes: 1.5, and .3 with --check")
    ap.add_argument("--check", type=Path, metavar="FOLDER", help="play the run through in a headless browser and save pictures there")
    a = ap.parse_args()
    os.environ.update(THRUM_OFFLINE="1", THRUM_STUDIO_PORT=str(a.port))
    import uvicorn

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # its made-up machines are programs of their own, and end with it
    with tempfile.TemporaryDirectory(prefix="thrum-trial-") as folder:
        trial = Trial(Path(folder), a.story, a.speed or (600 if a.check else 60), (0.3 if a.check else 1.5) if a.slow is None else a.slow, pause=0.1 if a.check else 1.5)
        trial.look_after_machines()
        studio = uvicorn.Server(uvicorn.Config(trial.app, host="127.0.0.1", port=a.port, log_level="warning"))
        address, code = f"http://127.0.0.1:{a.port}", 0
        try:
            if a.check:
                threading.Thread(target=studio.run, daemon=True).start()
                while not studio.started:
                    time.sleep(0.1)
                code = check(address, trial.person, a.check)
                studio.should_exit = True
            else:
                print(f"The studio with a made-up card -> {address}/characters/{trial.person}/sheets", flush=True)
                studio.run()
        finally:
            trial.close()
    sys.exit(code)


if __name__ == "__main__":
    main()

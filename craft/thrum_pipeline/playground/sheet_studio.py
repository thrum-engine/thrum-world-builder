"""The studio's side of the character sheets: what is drawn, what may come next, and the work that draws, checks and maps.

The first step of all is the character's own proportions, read once from the locked picture into `sheets/figure/`, so the clay that lays the views out has
their build and not an average one. `sheets/` knows what a sheet looks like and when it is good. This module keeps the results and the order of work, in files under
`workspace/playground/<character>/sheets/<sheet>/<run>/`:

    order_<name>.json   what was asked for: words, seed, size, references, places of the fields
    <name>_held*.png    the portraits that stand in the sheet already and are not drawn, see sheets/hold.py
    <name>.png          the picture as the model drew it, <name>_look.jpg to look at, <name>_check.json what the checks said
    <name>_identity.json  every view beside the casting sheet, and how far the two are apart, see sheets/identity.py
    <name>_try<k>.png   a try that was not chosen. Every try is kept until a run of the sheet is accepted, so that it can be compared, or taken after all
    maps/<name>/        normals and depth, see sheets/maps.py
    run.json            all of it in short

A run is accepted only when every check passes, and only an accepted run is a reference for the sheets after it. Nothing overrides a check.
The heavy steps run as programs of their own (`python -m thrum_pipeline.playground.sheet_studio ...`), so the studio stays light.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess as sp
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from ..contract import ROOT
from ..receipts import atomic_write_bytes, atomic_write_json
from . import casting_sheet
from .models import CharacterProject, GenerationRecord, infer_generation_layer, utc_now_iso
from .storage import PlaygroundStore
from .telling import Line, tell

Image.MAX_IMAGE_PIXELS = None
SIZES = ("draft", "final")
MAPPED = ("body", "hands_feet", "face")  # the sheets whose shape goes into the sculpt
GREYS = ("body",)  # the bare sheets that get a dressed twin for whoever looks at them
COVERED = "covered"  # the check that says she is dressed; a picture that fails it is not kept
LEVELS = ("ok", "look", "lost")  # how well a view still shows her, from identity.py
DRAFT_FIRST = "Draw a draft that passes first. It costs about a cent and shows whether the sheet works."
LOOK = 2600
TURN = ROOT / "thrum_pipeline/sculpt/joint/turn.py"
RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")


def wants_grey(sheet: str, rec: dict) -> bool:
    return sheet in GREYS and any(not (o.get("grey") or {}).get("ok") for o in rec["orders"])


class Stopped(Exception):
    """The owner cancelled the job."""


def master_picture(store: PlaygroundStore, proj: CharacterProject) -> tuple[GenerationRecord, Path] | None:
    """The locked identity's canonical bare full-body render. Every sheet uses this as its reference so face, hair, proportions, normals, depth, and skin all agree."""
    by_id = {g.id: g for g in proj.generations}
    hero = by_id.get(proj.hero_front_id or "")
    locked = next((c for c in proj.candidates if c.id == proj.locked_candidate_id), None)
    slots = (locked.slots.get("front") or {}) if locked else {}
    wanted = [by_id.get(slots.get("bare", "")), hero] + [
        g for g in reversed(proj.generations) if hero and hero.pair_id and g.pair_id == hero.pair_id
    ]
    for g in wanted:
        if g and g.framing != "portrait" and infer_generation_layer(g) == "bare":
            path = store.resolve_asset_path(proj.id, g.image_relpath)
            if path.is_file():
                return g, path
    return None


def display_picture(store: PlaygroundStore, proj: CharacterProject) -> tuple[GenerationRecord, Path] | None:
    """Optional SFW studio-grey (or clothed) preview derived from the locked identity, for UI display only — never sent as a sheet reference."""
    by_id = {g.id: g for g in proj.generations}
    hero = by_id.get(proj.hero_front_id or "")
    locked = next((c for c in proj.candidates if c.id == proj.locked_candidate_id), None)
    slots = (locked.slots.get("front") or {}) if locked else {}
    wanted = [by_id.get(slots.get(layer, "")) for layer in ("studio_grey", "clothed")] + [
        g for g in reversed(proj.generations) if hero and hero.pair_id and g.pair_id == hero.pair_id
    ] + [hero]
    for g in wanted:
        if g and g.framing != "portrait" and infer_generation_layer(g) in ("studio_grey", "clothed"):
            path = store.resolve_asset_path(proj.id, g.image_relpath)
            if path.is_file():
                return g, path
    return None


def seconds(width: int, height: int) -> float:
    """How long a picture with three references takes on an A40: 67, 122 and 351 seconds were measured at 4, 17 and 48 megapixels."""
    return 58 + 64 * (width * height / 16.6e6) ** 1.45


def whole(sheet: Any, size: str) -> tuple[int, float]:
    """How many pictures a sheet is at this size, and how long they all take on an A40, in seconds."""
    drawn = getattr(sheet, "drawn", {}).get(size) or [sheet.sizes[size]] * (max(1, len(sheet.fields)) if sheet.single else 1)
    return len(drawn), getattr(sheet, "share", 1.0) * sum(seconds(w, h) for w, h in drawn)


class Sheets:
    """`draw(order, say, stop)` -> (png bytes, seconds) and `run(args, say)` (a program) are given from outside, so tests need neither a card nor models."""

    def __init__(self, store: PlaygroundStore, *, engine: Any = None, draw: Callable | None = None, run: Callable | None = None) -> None:
        self.store, self._engine, self.draw_one, self.run = store, engine, draw, run or run_program
        self.since, self.under_way, self.cutting = utc_now_iso(), set(), set()

    @property
    def engine(self) -> Any:
        if self._engine is None:
            from . import sheets

            self._engine = sheets
        return self._engine

    # ---------- files ----------

    def top(self, char_id: str) -> Path:
        return self.store.resolve_asset_path(char_id, "sheets")

    def folder(self, char_id: str, sheet: str, run: str) -> Path:
        if sheet not in self.engine.SHEETS or not RUN_ID.match(run):
            raise KeyError("no such sheet")
        return self.top(char_id) / sheet / run

    def load(self, char_id: str, sheet: str, run: str) -> dict:
        p = self.folder(char_id, sheet, run) / "run.json"
        if not p.is_file():
            raise KeyError("no such run")
        rec = json.loads(p.read_text())
        if rec["status"] == "drawing" and run not in self.under_way and rec["created_at"] < self.since:
            rec.update(status="stopped", error="The studio was closed while this was being drawn.")
        return rec

    def save(self, char_id: str, rec: dict) -> dict:
        atomic_write_json(self.folder(char_id, rec["sheet"], rec["id"]) / "run.json", rec)
        return rec

    def runs(self, char_id: str, sheet: str) -> list[dict]:
        top = self.top(char_id) / sheet
        names = sorted((p.name for p in top.iterdir() if RUN_ID.match(p.name) and (p / "run.json").is_file()), reverse=True) if top.is_dir() else []
        return [self.load(char_id, sheet, n) for n in names]

    def accepted_ids(self, char_id: str) -> dict[str, str]:
        p = self.top(char_id) / "accepted.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    def accepted(self, char_id: str, sheet: str) -> dict | None:
        run = self.accepted_ids(char_id).get(sheet)
        try:
            return self.load(char_id, sheet, run) if run else None
        except KeyError:
            return None

    # ---------- what is there and what may come next ----------

    def made_from(self, proj: CharacterProject, sheet: str) -> dict[str, str]:
        """Names of the master and the accepted sheets that `sheet` is drawn from, as things stand now."""
        found = master_picture(self.store, proj)
        ids = self.accepted_ids(proj.id)
        return {"master": found[0].id if found else "", **{n: ids.get(n, "") for n in self.engine.SHEETS[sheet].needs}}

    def missing(self, proj: CharacterProject, sheet: str) -> str:
        """Why the sheet cannot be drawn yet, or nothing."""
        now = self.made_from(proj, sheet)
        if not now.pop("master"):
            return "Lock a validated bare full-body picture of the character in Casting first."
        for n, run in now.items():
            if not run or not self.accepted(proj.id, n):
                return f"Accept “{self.engine.SHEETS[n].title}” first."
            if self.stale(proj, self.accepted(proj.id, n)):
                return f"“{self.engine.SHEETS[n].title}” is out of date. Draw it again first."
        return ""

    def stale(self, proj: CharacterProject, rec: dict | None) -> bool:
        return bool(rec) and rec["made_from"] != self.made_from(proj, rec["sheet"])

    def why_stale(self, proj: CharacterProject, rec: dict | None) -> str:
        """"casting" when it was drawn from another casting than the one that is locked now, or the title of the sheet that has changed since."""
        if not self.stale(proj, rec):
            return ""
        now = self.made_from(proj, rec["sheet"])
        if rec["made_from"].get("master") != now["master"]:
            return "casting"
        return next((self.engine.SHEETS[n].title for n in now if n in self.engine.SHEETS and rec["made_from"].get(n) != now[n]), "casting")

    def pictures_of(self, char_id: str, rec: dict | None) -> dict | None:
        at = self.folder(char_id, rec["sheet"], rec["id"]) if rec else None
        return {o["name"]: {"picture": str(at / o["picture"]), "order": str(at / f"order_{o['name']}.json")} for o in rec["orders"]} if rec else None

    def photographs(self, proj: CharacterProject) -> dict[str, str]:
        """The locked picture as the sheets take it. A casting sheet is cut into its five photographs: the whole figure from the front, the side and the back, the portrait and the profile."""
        rec, path = master_picture(self.store, proj)
        if rec.framing != casting_sheet.FRAMING:
            return {"front": str(path)}
        return {n: str(p) for n, p in casting_sheet.cut_all(path, self.top(proj.id) / "cast" / rec.id).items()}

    def inputs(self, proj: CharacterProject, sheet: str) -> dict[str, Any]:
        """What the engine draws from: the master from the front, the other photographs of it if there are any, the figure read from them, and picture and order of every accepted sheet it needs."""
        found = self.photographs(proj) if master_picture(self.store, proj) else {}
        out: dict[str, Any] = {"master": found.pop("front", None), "figure": str(self.figure_file(proj)) if master_picture(self.store, proj) else None, "frame": proj.dna.frame}
        if found:
            out["cast"] = found
        if getattr(self.engine.SHEETS[sheet], "holds", False):
            out["hold"] = True
        if sheet == "skin":
            out["said"] = master_picture(self.store, proj)[0].prompt
        shaved = self.shaved_folder(proj) if sheet == "body" and found else None
        if shaved and (shaved / "shaved.json").is_file():
            out["shaved"] = {n: str(shaved / f"{n}.png") for n in ("head", "profile") if (shaved / f"{n}.png").is_file()}
        for n in self.engine.SHEETS[sheet].needs:
            out[n] = self.pictures_of(proj.id, self.accepted(proj.id, n))
        return out

    # ---------- the figure ----------

    def figure_file(self, proj: CharacterProject) -> Path:
        return self.top(proj.id) / "figure" / f"{master_picture(self.store, proj)[0].id}.npz"

    def figure(self, proj: CharacterProject) -> dict | None:
        """How well the proportions were read from the picture that is locked now, or nothing yet."""
        p = self.figure_file(proj).with_suffix(".json") if master_picture(self.store, proj) else None
        if not (p and p.is_file()):
            return None
        from .sheets.figure import beyond

        got = json.loads(p.read_text())
        return {**got, "ok": not beyond(got), "look": f"sheets/figure/{p.stem}.jpg"}

    def read_figure(self, proj: CharacterProject, say: Callable) -> None:
        got = self.figure(proj)
        if not got:
            tell(say, "step", "figure")
            Line(say)("Reading the proportions from the locked picture", key="figure")
            seen = self.photographs(proj)
            self.run(["figure", str(self.figure_file(proj)), *(seen[n] for n in casting_sheet.WHOLE if n in seen)], Line(say))
            got = self.figure(proj)
        if not got["ok"]:
            raise RuntimeError(f"The proportions could not be read well enough from the locked picture (outline {got['outline_mm']} mm off, widths {got['widths_pct']}%). It has to show the whole figure from the front.")

    # ---------- the portrait without hair ----------

    def shaved_folder(self, proj: CharacterProject) -> Path:
        return self.top(proj.id) / "shaved" / master_picture(self.store, proj)[0].id

    def shave(self, proj: CharacterProject, say: Callable, stop: Callable) -> None:
        """Once for a casting sheet: take the hair off her portraits before the first sheet turns them, see sheets/shave.py."""
        seen, at = self.photographs(proj), self.shaved_folder(proj)
        if "head" not in seen or (at / "shaved.json").is_file():
            return
        at.mkdir(parents=True, exist_ok=True)
        cast = at / "cast.json"
        atomic_write_json(cast, {"cast": seen, "frame": proj.dna.frame})
        line = Line(say)
        if not any(at.glob("order_*.json")):
            line("Preparing the portraits without hair")
            self.run(["shave_order", str(at), str(secrets.randbelow(900_000) + 1)], line)
        orders = sorted((json.loads(p.read_text()) for p in at.glob("order_*.json")), key=lambda o: o["place"])
        for n, order in enumerate(orders, 1):
            if (at / f"{order['name']}.png").is_file():  # drawn before the studio was restarted
                continue
            if stop():
                raise Stopped
            line(f"Her portrait without hair, {n} of {len(orders)}")
            png, _ = self.draw_one(order, line, stop)
            atomic_write_bytes(at / f"{order['name']}.png", png)
        line("Choosing the portrait that is nearest to her")
        self.run(["shave", str(at)], line)

    def short(self, proj: CharacterProject, rec: dict) -> dict:
        """A run without its long lists, for the overview."""
        checks = [c for o in rec["orders"] for c in o["check"].get("checks", [])]
        views = [v for o in rec["orders"] for v in (o.get("identity") or {}).get("views", [])]
        maps = rec.get("maps")
        return {**{k: rec[k] for k in ("id", "sheet", "size", "seed", "status", "ok", "created_at")}, "error": rec.get("error", ""),
                "checks": len(checks), "failed": sum(not c["ok"] for c in checks), "person": max((v["level"] for v in views if v["level"]), key=LEVELS.index, default=""), "look": next((self.rel(proj.id, rec, o["look"]) for o in rec["orders"] if o.get("look")), ""),
                "grey": next((self.rel(proj.id, rec, o["grey"]["look"]) for o in rec["orders"] if (o.get("grey") or {}).get("ok")), ""),
                "maps": {k: maps.get(k) for k in ("status", "ok", "where")} if maps else None, "accepted": self.accepted_ids(proj.id).get(rec["sheet"]) == rec["id"], "stale": self.stale(proj, rec), "stale_why": self.why_stale(proj, rec)}

    def rel(self, char_id: str, rec: dict, name: str) -> str:
        return (Path("sheets") / rec["sheet"] / rec["id"] / name).as_posix()

    def full(self, proj: CharacterProject, sheet: str, run: str) -> dict:
        rec = self.load(proj.id, sheet, run)
        rec["base"] = self.rel(proj.id, rec, "")
        rec["accepted"], rec["stale"], rec["stale_why"] = self.accepted_ids(proj.id).get(sheet) == run, self.stale(proj, rec), self.why_stale(proj, rec)
        rec["may_accept"], rec["why_not"] = self.may_accept(proj, rec)
        rec["wants_grey"] = rec["status"] == "done" and wants_grey(sheet, rec)
        rec["cast"], rec["cast_grey"] = self.cast_of(proj, rec), self.cast_in_grey(proj, rec)
        at, top = self.folder(proj.id, sheet, run), self.top(proj.id).parent.resolve()
        for o in rec["orders"]:
            asked = at / f"order_{o['name']}.json"
            o["sent"] = [{"label": a["label"], "why": a["why"], "relpath": Path(a["path"]).resolve().relative_to(top).as_posix()}
                         for a in (json.loads(asked.read_text())["references"] if asked.is_file() else []) if Path(a["path"]).is_file() and Path(a["path"]).resolve().is_relative_to(top)]
        return rec

    def cast_of(self, proj: CharacterProject, rec: dict) -> dict[str, str]:
        """The five photographs of the casting sheet a run was drawn from, to be laid beside its views."""
        at = self.top(proj.id) / "cast" / str(rec["made_from"].get("master"))
        return {n: f"sheets/cast/{at.name}/{n}.png" for n in casting_sheet.NAMES if (at / f"{n}.png").is_file()}

    def overview(self, proj: CharacterProject, usd_per_hour: float, pace: float = 1.0) -> dict:
        """`pace`: how long the card in use takes, an A40 being 1."""
        took = lambda w, h: {"seconds": round(pace * seconds(w, h)), "usd": round(pace * seconds(w, h) / 3600 * usd_per_hour, 3)}
        found, disp, rows = master_picture(self.store, proj), display_picture(self.store, proj), []
        for n, (id_, s) in enumerate(self.engine.SHEETS.items(), 1):
            runs, acc = self.runs(proj.id, id_), self.accepted(proj.id, id_)
            cost = {}
            for q, (w, h) in s.sizes.items():
                many, all_ = whole(s, q)
                cost[q] = {"width": w, "height": h, "pictures": many, "seconds": round(pace * all_), "usd": round(pace * all_ / 3600 * usd_per_hour, 3)}
            if id_ in GREYS:
                from .sheets.grey import SIZES as grey_sizes

                cost.update({f"grey_{q}": {"width": w, "height": h, "pictures": 1, **took(w, h)} for q, (w, h) in grey_sizes.items()})
            rows.append({"id": id_, "number": n, "title": s.title, "what_for": s.what_for, "needs": list(s.needs), "views": len(s.fields), "single": s.single, "cost": cost, "maps": id_ in MAPPED,
                         "sensitive": id_ in GREYS, "tries": self.engine.tries(id_),
                         "waits_for": self.missing(proj, id_), "draft_passed": self.draft_passed(proj, id_), "accepted": acc["id"] if acc else None, "stale": self.stale(proj, acc), "stale_why": self.why_stale(proj, acc),
                         "runs": [self.short(proj, r) for r in runs[:12]]})
        return {
            "master": {"id": found[0].id, "relpath": found[0].image_relpath, "width": found[0].width, "height": found[0].height, "sensitive": True} if found else None,
            "display_master": {"id": disp[0].id, "relpath": disp[0].image_relpath, "width": disp[0].width, "height": disp[0].height} if disp else None,
            "face": (found[0].face_crop_relpath or "") if found else "",
            "figure": self.figure(proj),
            "sheets": rows,
        }

    def all_seconds(self) -> int:
        """All sheets of one character at full size, on an A40."""
        from .sheets.grey import SIZES as grey_sizes

        return round(sum(whole(s, "final")[1] for s in self.engine.SHEETS.values()) + sum(k in GREYS for k in self.engine.SHEETS) * seconds(*grey_sizes["final"]))

    def draft_passed(self, proj: CharacterProject, sheet: str) -> bool:
        return any(r["size"] == "draft" and r["ok"] and not self.stale(proj, r) for r in self.runs(proj.id, sheet))

    def may_accept(self, proj: CharacterProject, rec: dict) -> tuple[bool, str]:
        if rec["size"] != "final":
            return False, "This is a draft. Draw it at full size first."
        if rec["status"] != "done" or not rec["ok"]:
            return False, "Every check has to pass first."
        if self.stale(proj, rec):
            return False, "The master or an earlier sheet has changed since. Draw it again."
        return True, ""

    def accept(self, proj: CharacterProject, sheet: str, run: str) -> dict:
        rec = self.load(proj.id, sheet, run)
        ok, why = self.may_accept(proj, rec)
        if not ok:
            raise PermissionError(why)
        atomic_write_json(self.top(proj.id) / "accepted.json", {**self.accepted_ids(proj.id), sheet: run})
        for p in (self.top(proj.id) / sheet).glob("*/*_try*.png"):  # decided: the pictures that were not chosen go, their small copies stay
            p.unlink(missing_ok=True)
        return rec

    def cast_in_grey(self, proj: CharacterProject, rec: dict) -> dict[str, str] | None:
        """The same five photographs out of the dressed twin of the casting sheet, for whoever must not see the bare ones. Cut out in the background; until they are there the bare ones are shown covered."""
        found, twin = master_picture(self.store, proj), display_picture(self.store, proj)
        if not (found and twin) or found[0].id != rec["made_from"].get("master") or twin[0].framing != casting_sheet.FRAMING or (twin[0].pair_id or "-") != found[0].pair_id:
            return None
        at = self.top(proj.id) / "cast" / f"{twin[0].id}{casting_sheet.DRESSED}"
        if (at / "from.json").is_file():
            return {n: f"sheets/cast/{at.name}/{n}.png" for n in casting_sheet.NAMES}
        if at.name not in self.cutting:
            self.cutting.add(at.name)
            threading.Thread(target=self._cut, args=(twin[1], at), daemon=True).start()
        return None

    def _cut(self, picture: Path, at: Path) -> None:
        try:
            casting_sheet.cut_all(picture, at)
            self.cutting.discard(at.name)
        except Exception:  # noqa: BLE001  stays in `cutting`, so it is not tried at every look
            pass

    def take(self, proj: CharacterProject, sheet: str, run: str, name: str, n: int) -> dict:
        """Put another try in the place of the picture that was chosen; the two change places, so nothing is lost."""
        rec, at = self.load(proj.id, sheet, run), self.folder(proj.id, sheet, run)
        o = next((o for o in rec["orders"] if o["name"] == name), None)
        tries = (o or {}).get("attempts", [])
        now = next((i for i, a in enumerate(tries, 1) if a["seed"] == o["seed"]), None) if o else None
        if rec["status"] != "done" or not now or not 1 <= n <= len(tries):
            raise KeyError("no such try")
        if n == now:
            return rec
        if self.accepted_ids(proj.id).get(sheet) == run:
            raise PermissionError("This run is accepted. Accept another one before changing it.")
        new = at / f"{name}_try{n}.png"
        if not new.is_file():
            raise PermissionError("The picture of this try is gone.")
        (at / f"{name}.png").replace(at / f"{name}_try{now}.png")
        new.replace(at / f"{name}.png")
        self._look(at / f"{name}.png", at / f"{name}_look.jpg")
        for end in ("check", "identity"):
            kept = at / f"{name}_try{n}_{end}.json"
            o[end] = json.loads(kept.read_text()) if kept.is_file() else {}
            atomic_write_json(at / f"{name}_{end}.json", o[end])
        order = json.loads((at / f"order_{name}.json").read_text())
        o["seed"] = order["seed"] = tries[n - 1]["seed"]
        atomic_write_json(at / f"order_{name}.json", order)
        o.pop("grey", None)
        rec["maps"], rec["ok"] = None, all(q["check"].get("ok") for q in rec["orders"])
        return self.save(proj.id, rec)

    @staticmethod
    def _look(picture: Path, out: Path) -> None:
        im = Image.open(picture).convert("RGB")
        im.thumbnail((LOOK, LOOK), Image.LANCZOS)
        im.save(out, quality=90)

    @staticmethod
    def _beside(at: Path, name: str) -> dict:
        p = at / f"{name}_identity.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    def delete(self, proj: CharacterProject, sheet: str, run: str) -> None:
        if self.accepted_ids(proj.id).get(sheet) == run:
            raise PermissionError("This run is accepted. Accept another one before deleting it.")
        shutil.rmtree(self.folder(proj.id, sheet, run))

    # ---------- the work ----------

    def draw(self, proj: CharacterProject, sheet: str, size: str, *, seed: int | None = None, tries: int = 1, say: Callable = print, stop: Callable = lambda: False, again: str = "") -> dict:
        """Draw a sheet and check it; pictures that fail are drawn again from another seed, at most `tries` times each.
        `again`: the studio was restarted in the middle of this; a run begun since that time goes on where it was.

        A draft proves cheaply that places, words and references work. Full size is drawn anew and in one go: the same seed at another size is another picture,
        and a draft that is only enlarged and refined stays soft."""
        why = self.missing(proj, sheet)
        if why:
            raise PermissionError(why)
        if size == "final" and not self.draft_passed(proj, sheet):
            raise PermissionError(DRAFT_FIRST)
        seed = secrets.randbelow(900_000) + 1 if seed is None else int(seed)
        now = time.time()
        rec = self.interrupted(proj, sheet, size, again) if again else None
        going_on = bool(rec)
        rec = rec or {"id": time.strftime("%Y%m%d-%H%M%S-", time.localtime(now)) + f"{int(now % 1 * 1000):03d}{secrets.choice('0123456789abcdef')}", "sheet": sheet, "size": size, "seed": seed, "status": "drawing", "ok": False, "created_at": utc_now_iso(),
               "made_from": self.made_from(proj, sheet), "orders": [], "maps": None}
        at = self.folder(proj.id, sheet, rec["id"])
        at.mkdir(parents=True, exist_ok=going_on)
        self.under_way.add(rec["id"])
        self.save(proj.id, rec)
        try:
            if not going_on:
                self.read_figure(proj, say)
            tell(say, "step", size)
            if not going_on:
                if sheet == "body":
                    self.shave(proj, say, stop)
                atomic_write_json(at / "inputs.json", self.inputs(proj, sheet))
                Line(say)("Laying the sheet out", key=f"order {sheet} {size}")
                self.run(["order", str(at), sheet, size, str(seed)], Line(say))
                rec["laid"] = True
                self.save(proj.id, rec)
            orders = [json.loads(p.read_text()) for p in sorted(at.glob("order_*.json"))]
            if not orders:
                raise RuntimeError("The sheet has no pictures to draw.")
            orders.sort(key=lambda o: o.get("place", 0))
            for o in orders:
                if why := o.get("settings", {}).get("not_held"):
                    print(f"[playground] {proj.id}, sheet “{sheet}”: {why}", flush=True)
                    Line(say).noted(why)
            drawn = {o["name"] for o in rec["orders"]}
            for i, order in enumerate(orders):
                if order["name"] in drawn:
                    continue
                rec["orders"].append(self._draw_until_good(at, order, tries, say, stop, i + 1, len(orders)))
                self.save(proj.id, rec)
            rec["ok"], rec["status"] = all(o["check"]["ok"] for o in rec["orders"]), "done"
        except Stopped:
            rec["status"], rec["error"] = "stopped", "Stopped by you."
        except Exception as exc:
            rec["status"], rec["error"] = "error", str(exc)[:400] or type(exc).__name__
            self.save(proj.id, rec)
            raise
        finally:
            self.under_way.discard(rec["id"])
        return self.save(proj.id, rec)

    def interrupted(self, proj: CharacterProject, sheet: str, size: str, since: str) -> dict | None:
        """The run that was being drawn when the studio was closed, if its pictures were laid out already and it is still drawn from the same pictures."""
        top, now = self.top(proj.id) / sheet, self.made_from(proj, sheet)
        for p in sorted(top.glob("*/run.json"), reverse=True) if top.is_dir() else ():
            rec = json.loads(p.read_text())
            if rec["status"] == "drawing" and rec["size"] == size and rec["created_at"] >= since and rec["id"] not in self.under_way and rec["made_from"] == now and rec.get("laid"):
                return rec
        return None

    def _draw_until_good(self, at: Path, order: dict, tries: int, say: Callable, stop: Callable, part: int = 1, parts: int = 1) -> dict:
        """`part` of `parts`: the place of this picture where a sheet is drawn in several."""
        name = order["name"]
        so_far = at / f"{name}_tries.json"  # what was tried, so that a restart of the studio does not begin from the first try
        known = json.loads(so_far.read_text()) if so_far.is_file() else {"first": order["seed"], "attempts": [], "best": None}
        first, attempts, best = known["first"], known["attempts"], known["best"]
        for k in range(len(attempts), max(1, tries)):
            if attempts and attempts[-1]["ok"] and attempts[-1].get("person") != "lost":
                break
            if stop():
                raise Stopped
            waiting = at / f"{name}.png" if order["seed"] == first + k else None  # drawn just before a restart, not judged yet
            order["seed"] = first + k
            atomic_write_json(at / f"order_{name}.json", order)
            tell(say, "attempt", k + 1, max(1, tries), part, parts)
            line = Line(say, f"{part} of {parts}: " if parts > 1 else "", f" (try {k + 1} of {tries})" if tries > 1 else "")
            line("Getting the picture ready")
            try:
                png, took = (None, 0.0) if waiting and waiting.is_file() else self.draw_one(order, line, stop)
            except Exception:
                if stop():
                    raise Stopped from None
                raise
            if png:
                atomic_write_bytes(at / f"{name}.png", png)
            if stop():
                raise Stopped
            if order.get("settings", {}).get("held"):
                line("Laying the portraits back in", key=f"put_back {order['sheet']} {order['width']}")
                self.run(["put_back", str(at), name], line)
            line("Checking", key=f"check {order['sheet']} {order['width']}" if "sheet" in order else "")
            self.run(["check", str(at), name], line)
            check = json.loads((at / f"{name}_check.json").read_text())
            person = self._beside(at, name)
            lost = sum(v["level"] == "lost" for v in person.get("views", []))
            bad = [c for c in check["checks"] if not c["ok"]]
            failed = [c["id"] + (f":{c['field']}" if c.get("field") else "") for c in bad]
            look = f"{name}_try{k + 1}_look.jpg"
            self._look(at / f"{name}.png", at / look)  # to be seen while the next try is under way, and beside the others later
            atomic_write_json(at / f"{name}_try{k + 1}_check.json", check)
            atomic_write_json(at / f"{name}_try{k + 1}_identity.json", person)
            tell(say, "tried", ok=check["ok"], failed=bad, checks=len(check["checks"]), seconds=took, look="" if check["ok"] else f"sheets/{at.parent.name}/{at.name}/{look}", part=part, parts=parts)
            attempts.append({"seed": order["seed"], "ok": check["ok"], "failed": failed, "seconds": round(took, 1), "person": max((v["level"] for v in person.get("views", []) if v["level"]), key=LEVELS.index, default=""), "look": look})
            (at / f"{name}.png").replace(at / f"{name}_try{k + 1}.png")
            if best is None or [lost, len(failed)] < [best.get("lost", 0), best["bad"]]:  # who it shows comes before how well it is drawn
                best = {"lost": lost, "bad": len(failed), "seed": order["seed"], "try": k + 1}
            atomic_write_json(so_far, {"first": first, "attempts": attempts, "best": best})
            if check["ok"] and not lost:
                break
        n = best["try"]
        (at / f"{name}_try{n}.png").replace(at / f"{name}.png")
        shutil.copyfile(at / f"{name}_try{n}_look.jpg", at / f"{name}_look.jpg")
        check, person = (json.loads((at / f"{name}_try{n}_{end}.json").read_text()) for end in ("check", "identity"))
        order["seed"] = best["seed"]
        atomic_write_json(at / f"order_{name}.json", order)
        atomic_write_json(at / f"{name}_check.json", check)
        atomic_write_json(at / f"{name}_identity.json", person)
        so_far.unlink(missing_ok=True)
        return {"name": name, "picture": f"{name}.png", "look": f"{name}_look.jpg", "width": order["width"], "height": order["height"], "seed": best["seed"],
                "fields": order["fields"], "references": [{**r, "path": Path(r["path"]).name} for r in order["references"]], "prompt": order["prompt"], "check": check, "identity": person, "attempts": attempts}

    def check_again(self, proj: CharacterProject, sheet: str, run: str, *, say: Callable = print) -> dict:
        """Judge the pictures that are there by the checks as they are now."""
        rec, at = self.load(proj.id, sheet, run), self.folder(proj.id, sheet, run)
        tell(say, "step", "check")
        for o in rec["orders"]:
            if o["picture"]:
                Line(say)(f"Checking {o['name']}")
                self.run(["check", str(at), o["name"]], Line(say))
                o["check"], o["identity"] = json.loads((at / f"{o['name']}_check.json").read_text()), self._beside(at, o["name"])
        rec["ok"] = bool(rec["orders"]) and all(o["check"]["ok"] for o in rec["orders"])
        ids = self.accepted_ids(proj.id)
        if ids.get(sheet) == run and not rec["ok"]:
            atomic_write_json(self.top(proj.id) / "accepted.json", {k: v for k, v in ids.items() if k != sheet})
        return self.save(proj.id, rec)

    def grey(self, proj: CharacterProject, sheet: str, run: str, *, tries: int = 2, say: Callable = print, stop: Callable = lambda: False) -> dict:
        """The dressed twin of every picture of a bare run, drawn from it with only the clothing asked for. It is there to be looked at; nothing is read from it."""
        rec, at = self.load(proj.id, sheet, run), self.folder(proj.id, sheet, run)
        if sheet not in GREYS:
            raise PermissionError("This sheet needs no grey version.")
        if rec["status"] != "done" or any(not o["picture"] for o in rec["orders"]):
            raise PermissionError("There is no finished picture to dress.")
        tell(say, "step", "grey")
        for i, o in enumerate(rec["orders"]):
            name, first, made = o["name"], secrets.randbelow(900_000) + 1, None
            for k in range(max(1, tries)):
                if stop():
                    raise Stopped
                if (drawn := at / f"{name}_grey_drawn.png").is_file():  # some of its figures may have come out
                    drawn.replace(at / f"{name}_grey_{k}_drawn.png")
                tell(say, "attempt", k + 1, max(1, tries), i + 1, len(rec["orders"]))
                line = Line(say)
                line("Adding the grey underwear")
                self.run(["grey_order", str(at), name, rec["size"], str(first + k), "told" if k % 2 else "shown"], line)
                order = json.loads((at / f"grey_{name}.json").read_text())
                png, took = self.draw_one(order, line, stop)
                atomic_write_bytes(at / f"{name}_grey_drawn.png", png)
                line("Checking the grey version", key=f"check grey {rec['size']}")
                self.run(["grey", str(at), name], line)
                report = json.loads((at / f"{name}_grey.json").read_text())
                made = {"ok": report["ok"], "seed": first + k, "seconds": round(took, 1), "checks": report["checks"], "picture": f"{name}_grey.png" if report["ok"] else "", "look": f"{name}_grey_look.jpg" if report["ok"] else ""}
                tell(say, "tried", ok=report["ok"], failed=[c for c in report["checks"] if not c.get("ok")], checks=len(report["checks"]), seconds=took, part=i + 1, parts=len(rec["orders"]))
                if report["ok"]:
                    break
            for p in at.glob(f"{name}_grey*_drawn.png"):
                p.unlink()
            rec = self.load(proj.id, sheet, run)
            next(x for x in rec["orders"] if x["name"] == name)["grey"] = made
            self.save(proj.id, rec)
        return rec

    def make_maps(self, proj: CharacterProject, sheet: str, run: str, *, where: str = "mac", quick: bool = False, say: Callable = print, stop: Callable = lambda: False, pod: str = "") -> dict:
        """Normals and depth of every picture of a run, on this Mac or on the rented card `pod`."""
        rec, at = self.load(proj.id, sheet, run), self.folder(proj.id, sheet, run)
        if rec["status"] != "done" or any(not o["picture"] for o in rec["orders"]):
            raise PermissionError("There is no finished picture to read.")
        tell(say, "step", "maps")
        Line(say)("Reading normals and depth", key=f"maps {sheet} {where}")
        rec["maps"] = {"status": "running", "ok": False, "where": where, "quick": quick, "reports": {}}
        self.save(proj.id, rec)
        try:
            for o in rec["orders"]:
                if stop():
                    raise Stopped
                self.run(["maps", str(at), o["name"], where, "quick" if quick else "full", pod], Line(say))
                rec["maps"]["reports"][o["name"]] = json.loads((at / "maps" / o["name"] / "maps.json").read_text())
            rec["maps"].update(status="done", ok=all(r["ok"] for r in rec["maps"]["reports"].values()))
        except Stopped:
            rec["maps"].update(status="stopped")
        except Exception as exc:
            rec["maps"].update(status="error", error=str(exc)[:400])
            self.save(proj.id, rec)
            raise
        return self.save(proj.id, rec)


# ---------- the heavy steps, each a program of its own ----------


STEPS = ROOT / "workspace/playground/_steps"  # one folder for every step under way


def _begun(pid: int) -> str:
    """When this process began, or nothing if it is gone. Numbers of processes are given out again, the two together are not."""
    return sp.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def run_program(args: list[str], say: Callable) -> None:
    """Run one step in its own process, after waiting for a turn so that the Mac is not asked for more than it has.

    The step stands on its own: it writes to a file and goes on when the studio is restarted. Asked for the same step again, the studio then waits for the one under way."""
    heavy = {"figure": 6, "order": 4, "put_back": 2, "check": 6, "maps": 7, "grey_order": 2, "grey": 2, "shave_order": 2, "shave": 6}[args[0]] if not (args[0] == "maps" and args[3] == "card") else 1
    at = STEPS / hashlib.sha256(json.dumps(args).encode()).hexdigest()[:16]
    log, code, who = at / "log", at / "code", at / "who.json"
    own, known = None, json.loads(who.read_text()) if who.is_file() else {}
    if code.is_file() or not known or not known["begun"] or _begun(known["pid"]) != known["begun"]:
        shutil.rmtree(at, ignore_errors=True)
        at.mkdir(parents=True)
        cmd = [sys.executable, str(TURN), "--gb", str(heavy), "--name", "studio", "--first", "--", sys.executable, "-W", "ignore", "-m", "thrum_pipeline.playground.sheet_studio", *args]
        with log.open("w") as out:
            own = sp.Popen(["/bin/sh", "-c", '"$@"; echo $? > "$0.new"; mv "$0.new" "$0"', str(code), *cmd], cwd=ROOT, stdin=sp.DEVNULL, stdout=out, stderr=sp.STDOUT, start_new_session=True,
                           env={**os.environ, "PYTHONUNBUFFERED": "1"})
        known = {"pid": own.pid, "begun": _begun(own.pid), "args": args}
        atomic_write_json(who, known)
    last, read, alive = [], 0, True
    while True:
        alive = own.poll() is None if own else _begun(known["pid"]) == known["begun"]
        ended = code.is_file() or not alive
        text = log.read_text(errors="replace")
        whole_lines = text if ended else text[: text.rfind("\n") + 1]
        for line in whole_lines[read:].splitlines():
            line = line.strip().split("\r")[-1]
            if line and "Loading weights" not in line:
                last = (last + [line])[-6:]
                if line.startswith("[turn] wait"):  # this Mac has no room for the work yet, or has it now
                    tell(say, "held", line.startswith("[turn] waiting"))
                if line.startswith(("[figure] ", "[maps] ")):  # the lines that are meant for the page
                    said = line.split("] ", 1)[1]
                    getattr(say, "noted", say)(said[:1].upper() + said[1:])
        read = len(whole_lines)
        if ended:
            break
        time.sleep(.3)
    if own:
        own.wait()
    got = code.read_text().strip() if code.is_file() else "killed"
    shutil.rmtree(at, ignore_errors=True)
    if got != "0":
        raise RuntimeError(" / ".join(last[-3:]) or f"{args[0]} ended with {got}")


def _figure(out: Path, *pictures: str) -> None:
    """From the front alone, or from the front, the left side and the back."""
    from .sheets.figure import fit

    fit(Path(pictures[0]), out, more=dict(zip(("side", "back"), map(Path, pictures[1:]))))


def _order(at: Path, sheet: str, size: str, seed: str) -> None:
    from . import sheets

    inputs = json.loads((at / "inputs.json").read_text())
    for i, o in enumerate(sheets.orders(sheet, size, int(seed), inputs, at)):
        atomic_write_json(at / f"order_{o.name}.json", {**dataclasses.asdict(o), "place": i})


def _put_back(at: Path, name: str) -> None:
    from .sheets import hold

    hold.put_back(json.loads((at / f"order_{name}.json").read_text()), at / f"{name}.png")


def _shave_order(at: Path, seed: str) -> None:
    from .sheets import shave

    said = json.loads((at / "cast.json").read_text())
    for i, o in enumerate(shave.orders(said["cast"], said["frame"], int(seed), at)):
        atomic_write_json(at / f"order_{o.name}.json", {**dataclasses.asdict(o), "place": i})


def _shave(at: Path) -> None:
    from .sheets import shave

    shave.choose(at, json.loads((at / "cast.json").read_text())["cast"])


def _check(at: Path, name: str) -> None:
    from . import sheets

    inputs, order = json.loads((at / "inputs.json").read_text()), json.loads((at / f"order_{name}.json").read_text())
    kind = sheets.Order
    order = kind(**{f.name: order[f.name] for f in dataclasses.fields(kind) if f.name in order})
    report = sheets.grow.check(order, at / f"{name}.png") if "grown_from" in order.settings else sheets.check(order, at / f"{name}.png", inputs)
    report = dataclasses.asdict(report) if dataclasses.is_dataclass(report) else report
    try:
        person = _identity(order, at / f"{name}.png", inputs)
    except Exception as exc:  # noqa: BLE001  the comparison is there to be looked at; a sheet is not lost over it
        person = {"views": [], "error": f"{type(exc).__name__}: {exc}"[:300]}
    atomic_write_json(at / f"{name}_identity.json", person)
    atomic_write_json(at / f"{name}_check.json", report)


def _identity(order, picture: Path, inputs: dict) -> dict:
    """Every view beside the casting sheet; empty for a character that was cast as a single photograph, and for hands and feet alone."""
    from .sheets import clay, identity

    if not inputs.get("cast"):
        return {"views": []}
    c = clay.clay(inputs.get("figure"), inputs.get("frame"))
    return {"views": identity.compare(order, picture, {"front": inputs["master"], **inputs["cast"]}, 1000 * float(c.v[:, 1].max() - c.v[:, 1].min()))}


def _grey_order(at: Path, name: str, size: str, seed: str, how: str) -> None:
    """`how`: "shown", with the place of the clothing marked in her pictures, or only "told" in words."""
    from .sheets import grey

    said = grey.said_of(at, name)
    picture = at / f"{name}.png"
    if how == "shown":
        picture = at / f"{name}_grey_marked_drawn.png"  # goes with the drawings when the grey version is through
        grey.marked(at / f"{name}.png", said, 6.0, grey.SIZES[size][1]).save(picture, compress_level=3)
    atomic_write_json(at / f"grey_{name}.json", dataclasses.asdict(grey.order(said, picture, size, int(seed), how == "shown")))


def _grey(at: Path, name: str) -> None:
    from .sheets import grey

    out = at / f"{name}_grey.png"
    drawn = [at / f"{name}_grey_drawn.png", *sorted(at.glob(f"{name}_grey_[0-9]_drawn.png"), reverse=True)]  # the newest first
    drawn += [p for p in (at / f"{name}_grey_marked_drawn.png",) if p.is_file()]  # where no drawing came out the flat shapes stay: covered, and the rest of her as it is
    report = grey.finish(at / f"{name}.png", drawn, grey.said_of(at, name), out)
    if report["ok"]:
        look = Image.open(out).convert("RGB")
        look.thumbnail((LOOK, LOOK), Image.LANCZOS)
        look.save(at / f"{name}_grey_look.jpg", quality=90)
    atomic_write_json(at / f"{name}_grey.json", report)


# On the rented machine: an environment of its own that borrows PyTorch from the system, because the drawing program there needs another transformers.
OWN = "/root/maps_env"
PACKAGES = "'transformers==5.27.1' opencv-python-headless scipy pillow accelerate scikit-image requests fastapi pydantic python-multipart"
SETUP = (f"({OWN}/bin/python -c 'import cv2, fastapi, transformers; assert transformers.__version__ == \"5.27.1\"' 2>/dev/null || "
         f"((python -m venv --system-site-packages {OWN} || (python -m pip install -q --break-system-packages virtualenv && python -m virtualenv -q --system-site-packages {OWN})) && "
         f"{OWN}/bin/python -m pip install -q {PACKAGES}))")


def _maps(at: Path, name: str, where: str, how: str, pod: str) -> None:
    rel = at.relative_to(ROOT)
    command = f"python -W ignore -m thrum_pipeline.playground.sheets.maps {shlex.quote(f'{rel}/order_{name}.json')} {shlex.quote(f'{rel}/{name}.png')} {shlex.quote(f'{rel}/maps/{name}')}"
    if where != "card":
        r = sp.run([sys.executable, *shlex.split(command)[1:], *(["--quick"] if how == "quick" else [])], cwd=ROOT)
        sys.exit(r.returncode)
    from ..sculpt.joint import pod as rented

    # The same machine draws and reads: the drawing model leaves the card first and comes back with the next picture.
    rented.STATE = ROOT / "workspace/joint/studio.json"
    rented.STATE.parent.mkdir(parents=True, exist_ok=True)
    rented.STATE.write_text(json.dumps({"id": pod, "gpu": "", "rate": 0, "started": time.time()}))
    clay = [str(p.relative_to(ROOT)) for p in (at / f"{name}_normal.png", at / f"{name}_depth.npy") if p.is_file()]
    print("[maps] getting the rented card ready", flush=True)
    code = rented.do(f"{SETUP} && export PATH={OWN}/bin:$PATH && unset THRUM_OFFLINE && {command}{' --quick' if how == 'quick' else ''}", "--with", f"{rel}/order_{name}.json", f"{rel}/{name}.png", *clay, "--get", f"{rel}/maps/{name}")
    sys.exit(code)


if __name__ == "__main__":
    step, folder, *rest = sys.argv[1:]
    {"figure": _figure, "order": _order, "put_back": _put_back, "check": _check, "maps": _maps, "grey_order": _grey_order, "grey": _grey, "shave_order": _shave_order, "shave": _shave}[step](Path(folder), *rest)

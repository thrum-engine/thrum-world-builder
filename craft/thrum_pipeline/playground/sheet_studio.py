"""The studio's side of the character sheets: what is drawn, what may come next, and the work that draws, checks and maps.

The first step of all is the character's own proportions, read once from the locked picture into `sheets/figure/`, so the clay that lays the views out has
their build and not an average one. `sheets/` knows what a sheet looks like and when it is good. This module keeps the results and the order of work, in files under
`workspace/playground/<character>/sheets/<sheet>/<run>/`:

    order_<name>.json   what was asked for: words, seed, size, references, places of the fields
    <name>.png          the picture as the model drew it, <name>_look.jpg to look at, <name>_check.json what the checks said
    maps/<name>/        normals and depth, see sheets/maps.py
    run.json            all of it in short

A run is accepted only when every check passes, and only an accepted run is a reference for the sheets after it. Nothing overrides a check.
The heavy steps run as programs of their own (`python -m thrum_pipeline.playground.sheet_studio ...`), so the studio stays light.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from ..contract import ROOT
from ..receipts import atomic_write_bytes, atomic_write_json
from .models import CharacterProject, GenerationRecord, infer_generation_layer, utc_now_iso
from .storage import PlaygroundStore

Image.MAX_IMAGE_PIXELS = None
SIZES = ("draft", "final")
MAPPED = ("body", "hands_feet", "face", "skin")  # the sheets whose shape goes into the sculpt
COVERED = "covered"  # the check that says she is dressed; a picture that fails it is not kept
DRAFT_FIRST = "Draw a draft that passes first. It costs about a cent and shows whether the sheet works."
LOOK = 2600
TURN = ROOT / "thrum_pipeline/sculpt/joint/turn.py"
RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")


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
        if g and g.framing == "full_body" and infer_generation_layer(g) == "bare":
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
        if g and g.framing == "full_body" and infer_generation_layer(g) in ("studio_grey", "clothed"):
            path = store.resolve_asset_path(proj.id, g.image_relpath)
            if path.is_file():
                return g, path
    return None


def seconds(width: int, height: int) -> float:
    """How long a picture with three references takes on an A40: 67, 122 and 351 seconds were measured at 4, 17 and 48 megapixels."""
    return 58 + 64 * (width * height / 16.6e6) ** 1.45


class Sheets:
    """`draw(order, say, stop)` -> (png bytes, seconds) and `run(args, say)` (a program) are given from outside, so tests need neither a card nor models."""

    def __init__(self, store: PlaygroundStore, *, engine: Any = None, draw: Callable | None = None, run: Callable | None = None) -> None:
        self.store, self._engine, self.draw_one, self.run = store, engine, draw, run or run_program
        self.since, self.under_way = utc_now_iso(), set()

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

    def pictures_of(self, char_id: str, rec: dict | None) -> dict | None:
        at = self.folder(char_id, rec["sheet"], rec["id"]) if rec else None
        return {o["name"]: {"picture": str(at / o["picture"]), "order": str(at / f"order_{o['name']}.json")} for o in rec["orders"]} if rec else None

    def inputs(self, proj: CharacterProject, sheet: str) -> dict[str, Any]:
        """What the engine draws from: the master, the figure read from it, and picture and order of every accepted sheet it needs."""
        found = master_picture(self.store, proj)
        out: dict[str, Any] = {"master": str(found[1]) if found else None, "figure": str(self.figure_file(proj)) if found else None, "frame": proj.dna.frame}
        for n in self.engine.SHEETS[sheet].needs:
            out[n] = self.pictures_of(proj.id, self.accepted(proj.id, n))
        return out

    # ---------- the figure ----------

    def figure_file(self, proj: CharacterProject) -> Path:
        return self.top(proj.id) / "figure" / f"{master_picture(self.store, proj)[0].id}.npz"

    def figure(self, proj: CharacterProject) -> dict | None:
        """How well the proportions were read from the picture that is locked now, or nothing yet."""
        p = self.figure_file(proj).with_suffix(".json") if master_picture(self.store, proj) else None
        return {**json.loads(p.read_text()), "look": f"sheets/figure/{p.stem}.jpg"} if p and p.is_file() else None

    def read_figure(self, proj: CharacterProject, say: Callable) -> None:
        got = self.figure(proj)
        if not got:
            say("Reading the proportions from the locked picture")
            self.run(["figure", str(self.figure_file(proj)), str(master_picture(self.store, proj)[1])], say)
            got = self.figure(proj)
        if not got["ok"]:
            raise RuntimeError(f"The proportions could not be read well enough from the locked picture (outline {got['outline_mm']} mm off, widths {got['widths_pct']}%). It has to show the whole figure from the front.")

    def short(self, proj: CharacterProject, rec: dict) -> dict:
        """A run without its long lists, for the overview."""
        checks = [c for o in rec["orders"] for c in o["check"].get("checks", [])]
        maps = rec.get("maps")
        return {**{k: rec[k] for k in ("id", "sheet", "size", "seed", "status", "ok", "created_at")}, "error": rec.get("error", ""),
                "checks": len(checks), "failed": sum(not c["ok"] for c in checks), "look": next((self.rel(proj.id, rec, o["look"]) for o in rec["orders"] if o.get("look")), ""),
                "maps": {k: maps.get(k) for k in ("status", "ok", "where")} if maps else None, "accepted": self.accepted_ids(proj.id).get(rec["sheet"]) == rec["id"], "stale": self.stale(proj, rec)}

    def rel(self, char_id: str, rec: dict, name: str) -> str:
        return (Path("sheets") / rec["sheet"] / rec["id"] / name).as_posix()

    def full(self, proj: CharacterProject, sheet: str, run: str) -> dict:
        rec = self.load(proj.id, sheet, run)
        rec["base"] = self.rel(proj.id, rec, "")
        rec["accepted"], rec["stale"] = self.accepted_ids(proj.id).get(sheet) == run, self.stale(proj, rec)
        rec["may_accept"], rec["why_not"] = self.may_accept(proj, rec)
        return rec

    def overview(self, proj: CharacterProject, usd_per_hour: float) -> dict:
        found, disp, rows = master_picture(self.store, proj), display_picture(self.store, proj), []
        for n, (id_, s) in enumerate(self.engine.SHEETS.items(), 1):
            runs, acc = self.runs(proj.id, id_), self.accepted(proj.id, id_)
            many = max(1, len(s.fields)) if s.single else 1
            cost = {q: {"width": w, "height": h, "pictures": many, "seconds": round(many * seconds(w, h)), "usd": round(many * seconds(w, h) / 3600 * usd_per_hour, 3)} for q, (w, h) in s.sizes.items()}
            rows.append({"id": id_, "number": n, "title": s.title, "what_for": s.what_for, "needs": list(s.needs), "views": len(s.fields), "single": s.single, "cost": cost, "maps": id_ in MAPPED,
                         "sensitive": id_ == "body",
                         "waits_for": self.missing(proj, id_), "draft_passed": self.draft_passed(proj, id_), "accepted": acc["id"] if acc else None, "stale": self.stale(proj, acc),
                         "runs": [self.short(proj, r) for r in runs[:12]]})
        return {
            "master": {"id": found[0].id, "relpath": found[0].image_relpath, "width": found[0].width, "height": found[0].height, "sensitive": True} if found else None,
            "display_master": {"id": disp[0].id, "relpath": disp[0].image_relpath, "width": disp[0].width, "height": disp[0].height} if disp else None,
            "figure": self.figure(proj),
            "sheets": rows,
        }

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
        return rec

    def delete(self, proj: CharacterProject, sheet: str, run: str) -> None:
        if self.accepted_ids(proj.id).get(sheet) == run:
            raise PermissionError("This run is accepted. Accept another one before deleting it.")
        shutil.rmtree(self.folder(proj.id, sheet, run))

    # ---------- the work ----------

    def draw(self, proj: CharacterProject, sheet: str, size: str, *, seed: int | None = None, tries: int = 1, say: Callable = print, stop: Callable = lambda: False) -> dict:
        """Draw a sheet and check it; pictures that fail are drawn again from another seed, at most `tries` times each.

        A draft proves cheaply that places, words and references work. Full size is drawn anew and in one go: the same seed at another size is another picture,
        and a draft that is only enlarged and refined stays soft."""
        why = self.missing(proj, sheet)
        if why:
            raise PermissionError(why)
        if size == "final" and not self.draft_passed(proj, sheet):
            raise PermissionError(DRAFT_FIRST)
        seed = secrets.randbelow(900_000) + 1 if seed is None else int(seed)
        now = time.time()
        rec = {"id": time.strftime("%Y%m%d-%H%M%S-", time.localtime(now)) + f"{int(now % 1 * 1000):03d}{secrets.choice('0123456789abcdef')}", "sheet": sheet, "size": size, "seed": seed, "status": "drawing", "ok": False, "created_at": utc_now_iso(),
               "made_from": self.made_from(proj, sheet), "orders": [], "maps": None}
        at = self.folder(proj.id, sheet, rec["id"])
        at.mkdir(parents=True)
        self.under_way.add(rec["id"])
        self.save(proj.id, rec)
        try:
            self.read_figure(proj, say)
            atomic_write_json(at / "inputs.json", self.inputs(proj, sheet))
            say("Laying the sheet out")
            self.run(["order", str(at), sheet, size, str(seed)], say)
            orders = [json.loads(p.read_text()) for p in sorted(at.glob("order_*.json"))]
            if not orders:
                raise RuntimeError("The sheet has no pictures to draw.")
            orders.sort(key=lambda o: o.get("place", 0))
            for i, order in enumerate(orders):
                rec["orders"].append(self._draw_until_good(at, order, tries, say, stop, f"{i + 1} of {len(orders)}: " if len(orders) > 1 else ""))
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

    def _draw_until_good(self, at: Path, order: dict, tries: int, say: Callable, stop: Callable, who: str) -> dict:
        name, first, attempts, best = order["name"], order["seed"], [], None
        for k in range(max(1, tries)):
            if stop():
                raise Stopped
            order["seed"] = first + k
            atomic_write_json(at / f"order_{name}.json", order)
            again = f" (try {k + 1} of {tries})" if tries > 1 else ""
            say(f"{who}Drawing {order['width']} × {order['height']}{again}")
            try:
                png, took = self.draw_one(order, lambda s: say(f"{who}{s}{again}"), stop)
            except Exception:
                if stop():
                    raise Stopped from None
                raise
            atomic_write_bytes(at / f"{name}.png", png)
            if stop():
                raise Stopped
            say(f"{who}Checking{again}")
            self.run(["check", str(at), name], say)
            check = json.loads((at / f"{name}_check.json").read_text())
            failed = [c["id"] + (f":{c['field']}" if c.get("field") else "") for c in check["checks"] if not c["ok"]]
            shown = True
            attempts.append({"seed": order["seed"], "ok": check["ok"], "failed": failed, "seconds": round(took, 1)})
            if best is None or len(failed) < best["bad"]:
                best = {"bad": len(failed), "seed": order["seed"], "check": check, "shown": shown}
                for p in (at / f"{name}_best.png", at / f"{name}_look.jpg"):
                    p.unlink(missing_ok=True)
                if shown:
                    look = Image.open(at / f"{name}.png").convert("RGB")
                    look.thumbnail((LOOK, LOOK), Image.LANCZOS)
                    look.save(at / f"{name}_look.jpg", quality=90)
                    (at / f"{name}.png").replace(at / f"{name}_best.png")
            (at / f"{name}.png").unlink(missing_ok=True)
            if check["ok"]:
                break
        if best["shown"]:
            (at / f"{name}_best.png").replace(at / f"{name}.png")
        order["seed"] = best["seed"]
        atomic_write_json(at / f"order_{name}.json", order)
        atomic_write_json(at / f"{name}_check.json", best["check"])
        return {"name": name, "picture": f"{name}.png" if best["shown"] else "", "look": f"{name}_look.jpg" if best["shown"] else "", "width": order["width"], "height": order["height"], "seed": best["seed"],
                "fields": order["fields"], "references": [{**r, "path": Path(r["path"]).name} for r in order["references"]], "prompt": order["prompt"], "check": best["check"], "attempts": attempts,
                "withheld": not best["shown"]}

    def check_again(self, proj: CharacterProject, sheet: str, run: str, *, say: Callable = print) -> dict:
        """Judge the pictures that are there by the checks as they are now."""
        rec, at = self.load(proj.id, sheet, run), self.folder(proj.id, sheet, run)
        for o in rec["orders"]:
            if o["picture"]:
                say(f"Checking {o['name']}")
                self.run(["check", str(at), o["name"]], say)
                o["check"] = json.loads((at / f"{o['name']}_check.json").read_text())
        rec["ok"] = bool(rec["orders"]) and all(o["check"]["ok"] for o in rec["orders"])
        ids = self.accepted_ids(proj.id)
        if ids.get(sheet) == run and not rec["ok"]:
            atomic_write_json(self.top(proj.id) / "accepted.json", {k: v for k, v in ids.items() if k != sheet})
        return self.save(proj.id, rec)

    def make_maps(self, proj: CharacterProject, sheet: str, run: str, *, where: str = "mac", quick: bool = False, say: Callable = print, stop: Callable = lambda: False, pod: str = "") -> dict:
        """Normals and depth of every picture of a run, on this Mac or on the rented card `pod`."""
        rec, at = self.load(proj.id, sheet, run), self.folder(proj.id, sheet, run)
        if rec["status"] != "done" or any(not o["picture"] for o in rec["orders"]):
            raise PermissionError("There is no finished picture to read.")
        rec["maps"] = {"status": "running", "ok": False, "where": where, "quick": quick, "reports": {}}
        self.save(proj.id, rec)
        try:
            for o in rec["orders"]:
                if stop():
                    raise Stopped
                self.run(["maps", str(at), o["name"], where, "quick" if quick else "full", pod], say)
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


def run_program(args: list[str], say: Callable) -> None:
    """Run one step in its own process, after waiting for a turn so that the Mac is not asked for more than it has."""
    heavy = {"figure": 6, "order": 3, "check": 6, "maps": 7}[args[0]] if not (args[0] == "maps" and args[3] == "card") else 1
    cmd = [sys.executable, str(TURN), "--gb", str(heavy), "--name", "studio", "--first", "--", sys.executable, "-W", "ignore", "-m", "thrum_pipeline.playground.sheet_studio", *args]
    p = sp.Popen(cmd, cwd=ROOT, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    last = []
    for line in p.stdout:
        line = line.strip().split("\r")[-1]
        if line and "Loading weights" not in line:
            last = (last + [line])[-6:]
            if line.startswith(("[figure] ", "[maps] ")):  # the lines that are meant for the page
                said = line.split("] ", 1)[1]
                say(said[:1].upper() + said[1:])
    if p.wait():
        raise RuntimeError(" / ".join(last[-3:]) or f"{args[0]} ended with {p.returncode}")


def _figure(out: Path, picture: str) -> None:
    from .sheets.figure import fit

    fit(Path(picture), out)


def _order(at: Path, sheet: str, size: str, seed: str) -> None:
    from . import sheets

    inputs = json.loads((at / "inputs.json").read_text())
    for i, o in enumerate(sheets.orders(sheet, size, int(seed), inputs, at)):
        atomic_write_json(at / f"order_{o.name}.json", {**dataclasses.asdict(o), "place": i})


def _check(at: Path, name: str) -> None:
    from . import sheets

    inputs, order = json.loads((at / "inputs.json").read_text()), json.loads((at / f"order_{name}.json").read_text())
    kind = sheets.Order
    order = kind(**{f.name: order[f.name] for f in dataclasses.fields(kind) if f.name in order})
    report = sheets.check(order, at / f"{name}.png", inputs)
    atomic_write_json(at / f"{name}_check.json", dataclasses.asdict(report) if dataclasses.is_dataclass(report) else report)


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
    {"figure": _figure, "order": _order, "check": _check, "maps": _maps}[step](Path(folder), *rest)

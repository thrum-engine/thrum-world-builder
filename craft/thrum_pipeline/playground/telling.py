"""What a job of the Sheets page says about itself while it works.

The studio's banner takes one line. The Sheets page takes every step of every sheet: when it began, how long it usually takes, and what became of each try.
The work itself (sheet_studio.py) only calls `say(...)`; the functions below hand the pieces to a `Telling` where there is one, and a plain line to anything else."""

from __future__ import annotations

import re
import time
from pathlib import Path
from statistics import median
from typing import Any, Callable

from . import machines

MAC = "this Mac"  # under this name the times of its own steps are kept beside those of the cards
TITLES = {"figure": "Proportions", "draft": "Draft", "final": "Full size", "check": "Checks", "grey": "Grey version", "maps": "Normals and depth"}
OF = re.compile(r"(\d+) of (\d+)")


def tell(say: Callable, what: str, *args: Any, **more: Any) -> None:
    """Call `what` of a `Telling`; nothing where `say` is only a function."""
    call = getattr(say, what, None)
    if call:
        call(*args, **more)


class Line:
    """`say` for one of several pictures and one of several tries. A plain function gets it all in one line, a `Telling` the pieces as well."""

    def __init__(self, say: Callable, who: str = "", again: str = "") -> None:
        self.say, self.who, self.again = say, who, again

    def __call__(self, text: str, usual_s: float | None = None, key: str = "") -> None:
        line = f"{self.who}{text}{self.again}"
        doing = getattr(self.say, "doing", None)
        doing(text, line, usual_s, key) if doing else self.say(line)

    def held(self, yes: bool) -> None:
        tell(self.say, "held", yes)

    def noted(self, text: str) -> None:
        noted = getattr(self.say, "noted", None)
        noted(text) if noted else self(text)


class Telling:
    """`put(now=..., steps=..., progress_detail=...)` writes into the job. `label` is the sheet's name, `steps` what is planned for it: [(step, usual seconds)]."""

    def __init__(self, put: Callable, label: str, steps: list[tuple[str, float]] = (), *, clock: Callable[[], float] = time.time, book: Path | None = None, remember: Callable[[str, float], Any] = lambda step, seconds: None) -> None:
        """`remember(step, seconds)` hears how long a step took that went well, for one try of everything it holds."""
        self.put, self.label, self.clock, self.book, self.remember = put, label, clock, book, remember
        self.open = ""  # why this sheet was left undone
        self.steps = [self._step(id_, usual) for id_, usual in steps]
        self.now: dict[str, Any] = {}
        self.key = ""
        self._show()

    @staticmethod
    def _step(id_: str, usual: float | None) -> dict[str, Any]:
        return {"id": id_, "title": TITLES.get(id_, id_), "status": "waiting", "usual_s": round(usual) if usual else None, "began": None, "took_s": None, "note": "", "tries": []}

    def _show(self, **more: Any) -> None:
        self.put(steps=[{**s, "tries": list(s["tries"])} for s in self.steps], now=dict(self.now), **more)

    def _running(self) -> dict[str, Any] | None:
        return next((s for s in self.steps if s["status"] == "running"), None)

    # ---------- steps ----------

    def step(self, id_: str, usual: float | None = None) -> None:
        """Begin a step; the one before it is done."""
        running = self._running()
        if running and running["id"] == id_:
            return
        if running:
            self.end("done")
        found = next((s for s in self.steps if s["id"] == id_ and s["status"] == "waiting"), None)
        if not found:
            found = self._step(id_, usual)
            at = next((i for i, s in enumerate(self.steps) if s["status"] == "waiting"), len(self.steps))
            self.steps.insert(at, found)
        for s in self.steps[: self.steps.index(found)]:
            if s["status"] == "waiting":
                s["status"] = "skipped"
        found.update(status="running", began=self.clock())
        self.now = {"step": id_, "text": "", "began": self.clock()}
        self._show()

    def end(self, status: str, note: str = "") -> None:
        """The running step is over: "done", "failed" or "stopped"."""
        self._spent(status == "done")
        s = self._running()
        if s:
            s.update(status=status, took_s=round(self.clock() - s["began"], 1), note=note or s["note"])
            if status == "done":
                self.remember(s["id"], s["took_s"] / max(1.0, len(s["tries"]) / max([1, *(t["parts"] for t in s["tries"])])))
        self.now = {}
        self._show()

    def left(self, why: str) -> None:
        """This sheet stays undone for now, and the work goes on with the next."""
        self.open = why
        self.end("failed", why)

    def spent(self, usd: float) -> None:
        self._show(spent_usd=round(usd, 3))

    # ---------- what is being done ----------

    def __call__(self, text: str) -> None:
        self.doing(text, text)

    def doing(self, text: str, line: str = "", usual_s: float | None = None, key: str = "") -> None:
        """`key` names work of this Mac whose time is remembered for the next time."""
        if text != self.now.get("text"):
            self._spent(True)
            self.key = key
            self.now = {k: v for k, v in self.now.items() if k in ("step", "try", "tries", "part", "parts")} | {"text": text, "began": self.clock(), "usual_s": usual_s or self.usual(key)}
        self._show(progress_detail=f"{self.label}: {line or text}")

    def noted(self, text: str) -> None:
        """How far the work has come, in its own words. Its time goes on."""
        part = OF.search(text)
        self.now.update(note=text, share=int(part[1]) / max(1, int(part[2])) if part else None)
        self._show(progress_detail=f"{self.label}: {text}")

    def held(self, yes: bool) -> None:
        """The Mac has no room for this work yet, or has it now: then its time begins."""
        if self.now.get("held") != yes:
            self.now.update(held=yes, began=self.clock())
            self._show()

    def attempt(self, n: int, of: int, part: int = 1, parts: int = 1) -> None:
        self._spent(True)
        self.now = {k: v for k, v in self.now.items() if k == "step"} | {"text": "", "began": self.clock(), "try": n, "tries": of, "part": part, "parts": parts}
        self._show()

    def tried(self, *, ok: bool, failed: list[dict[str, Any]], checks: int, seconds: float, look: str = "", part: int = 1, parts: int = 1) -> None:
        """What became of a try: `failed` are the checks it did not pass, each with `title`, `meaning` and `field`."""
        s = self._running()
        if s:
            said = [{k: c.get(k) for k in ("id", "title", "meaning", "field")} for c in failed[:8]]
            s["tries"].append({"n": self.now.get("try", 1), "part": part, "parts": parts, "ok": ok, "checks": checks, "bad": len(failed), "failed": said, "seconds": round(seconds, 1), "look": look, "at": self.clock()})
            self._show()

    # ---------- how long it takes ----------

    def usual(self, key: str) -> float | None:
        kept = machines.read(self.book)["times"].get(MAC, {}).get(key) if key else None
        return round(median(kept[-5:])) if kept else None

    def _spent(self, good: bool) -> None:
        if good and self.key and self.now.get("began") and not self.now.get("held"):
            machines.took(MAC, self.key, self.clock() - self.now["began"], self.book)
        self.key = ""

"""The character sheets over HTTP: what there is, and the jobs that draw, check, map and accept, in the studio's own queue."""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..receipts import atomic_write_json
from .models import utc_now_iso
from .providers import PROVIDERS, GenerationJobInput, ProviderError
from . import machines
from .sheet_studio import DRAFT_FIRST, GREYS, MAPPED, Sheets, Stopped, master_picture, seconds, wants_grey, whole
from .runpod_client import provider_configs
from .telling import MAC, Line, Telling, tell

A40_PER_HOUR = 0.59


class DrawRequest(BaseModel):
    size: str = Field("draft", pattern="^(draft|final)$")
    seed: int | None = Field(None, ge=0, le=2**31)
    tries: int = Field(1, ge=1, le=6)


class MapsRequest(BaseModel):
    quick: bool = False


class AllRequest(BaseModel):
    tries: int = Field(6, ge=1, le=6)  # at most; how often a sheet is worth drawing again is measured for each: sheets.tries
    most_usd: float = Field(3.0, gt=0, le=20)


class Unfit(RuntimeError):
    """A sheet, or what was read from it, does not pass its checks however often it is made."""


def draw_with_h3(order: dict, say: Callable, stop: Callable = lambda: False, pace: float = 1.0, again: bool = False) -> tuple[bytes, float]:
    """`pace`: how long the card in use takes, an A40 being 1. `again`: the card may have been asked for this picture before the studio was restarted."""
    from .sheets.graph import graph

    say = say if isinstance(say, Line) else Line(say)

    def told(line: str) -> None:  # the provider speaks of memory, the page of time
        if line.startswith("Uploading"):
            say("Sending the references")
        elif line.startswith("Waiting"):
            say(line)
        else:
            say("Drawing", pace * (seconds(order["width"], order["height"]) + 20))

    w, h, paths = order["width"], order["height"], [Path(r["path"]) for r in order["references"]]
    held = [Path(order["settings"]["held"][k]) for k in ("picture", "mask")] if order.get("settings", {}).get("held") else []
    gone = [p.name for p in (*paths, *held) if not p.is_file()]
    if gone:
        raise ProviderError(f"A picture the sheet is drawn from is missing: {', '.join(gone)}.", code="reference_missing", action="retry")
    out = PROVIDERS["minimax_h3"].generate(
        GenerationJobInput(
            prompt=order["prompt"], negative_prompt="", framing="full_body", quality_tier="master", seed=int(order["seed"]), stage="sheets",
            reference_paths=paths,
            extra_params={"size": [w, h], "graph": lambda names, *kept: graph(order, names, *kept), "held": held, "reference_most": 1 << 20, "downscale_mode": "native", "timeout_s": int(300 + 4 * seconds(w, h)), "stop": stop, "again": again},
            progress_cb=told,
        ),
        provider_configs().get("minimax_h3", {}),
    )
    if (out.width, out.height) != (w, h):
        raise ProviderError(f"Asked for {w} × {h}, got {out.width} × {out.height}.", code="wrong_size", action="retry")
    return out.png_bytes, out.duration_s


def card_is_free(draws: Callable[[], bool], say: Callable, stop: Callable, most: float = 900.0, pause: float = 3.0) -> bool:
    """Wait for the pictures the card still has to draw, because drawing and reading at once do not fit on it. False when it stays busy: then the Mac makes the maps."""
    begun = time.monotonic()
    while draws():
        if stop():
            raise Stopped
        if time.monotonic() - begun > most:
            return False
        say("Waiting for the pictures the card is still drawing")
        time.sleep(pause)
    return True


def add_sheet_routes(app: FastAPI, studio: SimpleNamespace, sheets: Sheets | None = None) -> Sheets:
    """`studio` lends its queue: store, jobs, lock, enqueue, cancelled(job), diag(...), pod() -> (id, dollars an hour), pace() -> its time as a share of an A40's, free_card(),
    gpu() -> the name of the card."""
    ours = sheets is not None or os.getenv("THRUM_OFFLINE") != "1"  # a studio that may draw nothing leaves the work of another one alone
    going_on = threading.Event()  # set while the work of before a restart is taken up again: the card may still be drawing its picture
    sheets = sheets or Sheets(studio.store, draw=lambda order, say, stop: draw_with_h3(order, say, stop, studio.pace(), again=going_on.is_set()))
    deciding, writing = threading.Lock(), threading.Lock()
    book = Path(studio.store.root) / "_sheet_jobs.json"  # the jobs under way, so that a restart of the studio loses none of them

    def noted() -> dict[str, dict]:
        try:
            return json.loads(book.read_text()) if book.is_file() else {}
        except ValueError:
            return {}

    def note(job_id: str, entry: dict | None) -> None:
        """Write down how far a job is; None when it has ended."""
        if entry is not None and studio.cancelled(job_id):
            return
        with writing:
            rows = noted()
            rows.pop(job_id, None) if entry is None else rows.__setitem__(job_id, entry)
            atomic_write_json(book, rows) if rows else book.unlink(missing_ok=True)

    def project(char_id: str):
        try:
            return studio.store.load(char_id)
        except FileNotFoundError:
            raise HTTPException(404, f"Character '{char_id}' not found")
        except (ValueError, PermissionError) as exc:
            raise HTTPException(400, str(exc))

    def known(sheet: str):
        if sheet not in sheets.engine.SHEETS:
            raise HTTPException(404, f"There is no sheet '{sheet}'")
        return sheets.engine.SHEETS[sheet]

    def guarded(call: Callable) -> Any:
        try:
            return call()
        except KeyError:
            raise HTTPException(404, "Not found")
        except PermissionError as exc:
            raise HTTPException(409, str(exc))

    times = studio.store.root / "_machines.json"

    def where(step: str) -> str:
        """Whose time a step takes: the card's, or this Mac's."""
        return (studio.gpu() or MAC) if step in ("draft", "final", "grey", "maps") else MAC

    def usual(sheet: str, step: str) -> float:
        """Seconds a step took the last few times, or else what it should take."""
        gpu = studio.gpu()
        known = machines.read(times)["times"].get(where(step), {}).get(f"{sheet} {step}")
        if known:
            return float(sorted(known[-5:])[len(known[-5:]) // 2])
        if step in ("draft", "final"):
            many, all_ = whole(sheets.engine.SHEETS[sheet], step)
            return studio.pace() * all_ + 40 * many
        if step == "grey":
            return studio.pace() * 75 + 60
        return {"figure": 320.0, "maps": 260.0 if gpu else 900.0}.get(step, 60.0)

    def steps_of(proj, sheet: str) -> list[tuple[str, float]]:
        """What is still to be done for a sheet, in order, with the usual seconds of each."""
        rec, todo = sheets.accepted(proj.id, sheet), []
        if not rec or sheets.stale(proj, rec):
            todo += ["figure"] if master_picture(sheets.store, proj) and not sheets.figure(proj) else []
            todo += [] if sheets.draft_passed(proj, sheet) else ["draft"]
            todo += ["final"] + (["grey"] if sheet in GREYS else []) + (["maps"] if sheet in MAPPED else [])
        else:
            todo += (["grey"] if wants_grey(sheet, rec) else []) + (["maps"] if sheet in MAPPED and not (rec.get("maps") or {}).get("ok") else [])
        return [(s, usual(sheet, s)) for s in todo]

    def job(proj, labels: list[tuple[str, str]], work: Callable, tier: str = "", plans: list[list[tuple[str, float]]] | None = None,
            close: Callable[[], tuple[bool, str]] | None = None, *, entry: dict, **more: Any) -> dict:
        """Put `work(i, say, stop)` for every label into the studio's queue. It returns a line about the result; an exception ends the job. `plans`: the steps of each.
        `close()` says at the end whether all is well, and a line about everything.

        `entry` says what was asked for: `what` and `args` (see RESTART below), and `far`, which the work may keep its own notes in. It is on disk until the job ends.
        After a restart it comes back with its `id`, and the job goes on with the item it was at."""
        job_id, back = entry.get("id") or f"job-{secrets.token_hex(5)}", "id" in entry
        entry.update(id=job_id, char=proj.id, at=entry.get("at", 0), since=entry.get("since") or utc_now_iso())
        entry.setdefault("far", {})
        items = [{"id": f"it-{secrets.token_hex(4)}", "view": key, "label": label, "status": "queued", "generation_id": None, "error": None, "steps": []} for key, label in labels]
        for it in items[: entry["at"]]:
            it["status"] = "done"
        tellings = [Telling(lambda steps, it=it, **_: it.update(steps=steps), it["label"], plan, book=times, remember=lambda step, s, key=it["view"]: machines.took(where(step), f"{key} {step}", s, times))
                    for it, plan in zip(items, plans or [[]] * len(items))]
        state = {"id": job_id, "character_id": proj.id, "character_title": proj.title, "stage": "sheets", "framing": "full_body", "quality_tier": tier, "provider": "minimax_h3", "status": "queued", "now": {}, **more,
                 "total": len(items), "completed": entry["at"], "current_view": labels[0][1], "current_item_id": None, "progress_detail": "Queued…", "items": items, "generated_ids": [], "errors": [], "error_items": [],
                 "created_at": entry["since"]}
        note(job_id, entry)

        def update(**patch: Any) -> None:
            with studio.lock:
                studio.jobs[job_id].update(patch)

        def worker() -> None:
            stop = lambda: studio.cancelled(job_id)
            ended, lines, started_at = "done", [], entry["at"]
            for i, it in enumerate(items):
                if i < entry["at"]:
                    continue
                if stop():
                    ended = "cancelled"
                    break
                going_on.set() if back and i == started_at else going_on.clear()
                with studio.lock:
                    it["status"] = "running"

                def put(steps: list, now: dict, it: dict = it, **line: Any) -> None:
                    with studio.lock:
                        it["steps"] = steps
                        studio.jobs[job_id].update(now={**now, "sheet": it["view"], "label": it["label"]}, **line)

                say = tellings[i]
                say.put = put
                update(status="running", began=time.time() if i == 0 else studio.jobs[job_id].get("began"), current_view=it["label"], current_item_id=it["id"], progress_detail=f"{it['label']}: starting")
                try:
                    lines.append(work(i, say, stop) or "")
                    say.end("done")
                    with studio.lock:
                        it.update(status="error" if say.open else "done", error=say.open or None)
                except Stopped:
                    ended = "cancelled"
                    say.end("stopped")
                    with studio.lock:
                        it["status"] = "cancelled"
                    break
                except Exception as exc:
                    ended = "error"
                    what = exc.summary if isinstance(exc, ProviderError) else str(exc)
                    say.end("failed", what[:300])
                    problem = {**(exc.to_dict() if isinstance(exc, ProviderError) else {"summary": what, "code": "sheet_failed", "action": "retry", "detail": ""}), "view": it["view"]}
                    with studio.lock:
                        it.update(status="error", error=what)
                        studio.jobs[job_id]["errors"].append(what)
                        studio.jobs[job_id]["error_items"].append(problem)
                    studio.diag("sheets", "error", f"{proj.id} ({it['label']}): {what}", detail=problem.get("detail", ""), code=problem.get("code", ""), action=problem.get("action", ""))
                    break
                update(completed=i + 1)
                entry["at"] = i + 1
                note(job_id, entry)
            going_on.clear()
            note(job_id, None)
            with studio.lock:
                for it in items:
                    if it["status"] == "queued":
                        it["status"] = "cancelled"
            last = {"done": next((x for x in reversed(lines) if x), "Done"), "cancelled": "Stopped"}.get(ended)
            if ended == "done" and close:
                good, last = close()
                if not good:
                    ended = "error"
                    with studio.lock:
                        studio.jobs[job_id]["errors"].append(last)
            update(status=ended, now={}, ended=time.time(), current_view="", current_item_id=None, progress_detail=last or f"{studio.jobs[job_id]['errors'][-1]}"[:300])

        return studio.enqueue(job_id, state, worker)

    def verdict(rec: dict) -> str:
        if rec["status"] == "stopped":
            raise Stopped
        bad = sum(not c["ok"] for o in rec["orders"] for c in o["check"]["checks"])
        title = sheets.engine.SHEETS[rec["sheet"]].title
        return f"{title}: every check passed" if rec["ok"] else f"{title}: {bad} check{'' if bad == 1 else 's'} failed"

    def read_maps(char_id: str, sheet: str, run: str, quick: bool, say: Callable, stop: Callable) -> dict:
        tell(say, "step", "maps")
        pod, _ = studio.pod()
        if pod and not card_is_free(studio.card_draws, say, stop):
            pod = ""
        if pod:
            say("Making room on the rented card")
            studio.free_card()
        return sheets.make_maps(project(char_id), sheet, run, where="card" if pod else "mac", quick=quick, say=say, stop=stop, pod=pod)

    @app.get("/api/projects/{char_id}/sheets")
    def sheets_overview(char_id: str):
        proj = project(char_id)
        pod, rate = studio.pod()
        needed = [steps_of(proj, k) for k in sheets.engine.SHEETS]
        left = sum(u for n, steps in enumerate(needed) for s, u in steps if s != "figure" or n == 0)
        return {**sheets.overview(proj, rate or A40_PER_HOUR, studio.pace()), "everything": {"seconds": round(left), "usd": round(left / 3600 * (rate or A40_PER_HOUR), 2)}, "card": {"connected": bool(pod), "usd_per_hour": rate or A40_PER_HOUR, "gpu": studio.gpu()}}

    @app.get("/api/projects/{char_id}/sheets/{sheet}/runs/{run}")
    def sheet_run(char_id: str, sheet: str, run: str):
        known(sheet)
        return guarded(lambda: sheets.full(project(char_id), sheet, run))

    @app.post("/api/projects/{char_id}/sheets/{sheet}/draw")
    def draw_sheet(char_id: str, sheet: str, body: DrawRequest):
        s, proj = known(sheet), project(char_id)
        why = sheets.missing(proj, sheet) or ("" if body.size == "draft" or sheets.draft_passed(proj, sheet) else DRAFT_FIRST)
        if why:
            raise HTTPException(409, why)
        return {"job": start_draw(proj, {"what": "draw", "args": {"sheet": sheet, **body.model_dump()}})}

    def start_draw(proj, entry: dict) -> dict:
        a = entry["args"]
        work = lambda i, say, stop: verdict(sheets.draw(project(proj.id), a["sheet"], a["size"], seed=a["seed"], tries=a["tries"], say=say, stop=stop, again=entry["since"] if going_on.is_set() else ""))
        plans = [([] if sheets.figure(proj) else [("figure", usual(a["sheet"], "figure"))]) + [(a["size"], usual(a["sheet"], a["size"]))]]
        return job(proj, [(a["sheet"], f"{known(a['sheet']).title} ({'draft' if a['size'] == 'draft' else 'full size'})")], work, a["size"], plans, entry=entry)

    @app.post("/api/projects/{char_id}/sheets/{sheet}/runs/{run}/check")
    def check_sheet(char_id: str, sheet: str, run: str):
        s, proj = known(sheet), project(char_id)
        guarded(lambda: sheets.load(char_id, sheet, run))
        return {"job": start_check(proj, {"what": "check", "args": {"sheet": sheet, "run": run}})}

    def start_check(proj, entry: dict) -> dict:
        sheet, run = entry["args"]["sheet"], entry["args"]["run"]
        return job(proj, [(sheet, f"{known(sheet).title} (checks)")], lambda i, say, stop: verdict(sheets.check_again(project(proj.id), sheet, run, say=say)), plans=[[("check", 60.0)]], entry=entry)

    @app.post("/api/projects/{char_id}/sheets/{sheet}/runs/{run}/accept")
    def accept_sheet(char_id: str, sheet: str, run: str):
        known(sheet)
        with deciding:
            guarded(lambda: sheets.accept(project(char_id), sheet, run))
        return sheets_overview(char_id)

    @app.post("/api/projects/{char_id}/sheets/{sheet}/runs/{run}/tries/{name}/{n}")
    def take_try(char_id: str, sheet: str, run: str, name: str, n: int):
        known(sheet)
        with deciding:
            guarded(lambda: sheets.take(project(char_id), sheet, run, name, n))
        return sheets_overview(char_id)

    @app.delete("/api/projects/{char_id}/sheets/{sheet}/runs/{run}")
    def delete_sheet(char_id: str, sheet: str, run: str):
        known(sheet)
        with deciding:
            guarded(lambda: sheets.delete(project(char_id), sheet, run))
        return sheets_overview(char_id)

    @app.post("/api/projects/{char_id}/sheets/{sheet}/runs/{run}/maps")
    def map_sheet(char_id: str, sheet: str, run: str, body: MapsRequest | None = None):
        s, proj, quick = known(sheet), project(char_id), bool(body and body.quick)
        rec = guarded(lambda: sheets.load(char_id, sheet, run))
        if rec["status"] != "done" or any(not o["picture"] for o in rec["orders"]):
            raise HTTPException(409, "There is no finished picture to read.")
        return {"job": start_maps(proj, {"what": "maps", "args": {"sheet": sheet, "run": run, "quick": quick}})}

    def start_maps(proj, entry: dict) -> dict:
        sheet, run, quick = (entry["args"][k] for k in ("sheet", "run", "quick"))
        s = known(sheet)

        def work(i: int, say: Callable, stop: Callable) -> str:
            got = read_maps(proj.id, sheet, run, quick, say, stop)["maps"]
            if got["status"] == "stopped":
                raise Stopped
            return f"{s.title}: normals and depth are ready" if got["ok"] else f"{s.title}: some normals or depth failed their checks"

        return job(proj, [(sheet, f"{s.title} (normals and depth)")], work, plans=[[("maps", usual(sheet, "maps"))]], entry=entry)

    @app.post("/api/projects/{char_id}/sheets/{sheet}/runs/{run}/grey")
    def grey_sheet(char_id: str, sheet: str, run: str):
        """The same sheet with the grey underwear put on, for the SFW view."""
        s, proj = known(sheet), project(char_id)
        rec = guarded(lambda: sheets.load(char_id, sheet, run))
        if sheet not in GREYS:
            raise HTTPException(409, "This sheet needs no grey version.")
        if rec["status"] != "done" or any(not o["picture"] for o in rec["orders"]):
            raise HTTPException(409, "There is no finished picture to dress.")
        return {"job": start_grey(proj, {"what": "grey", "args": {"sheet": sheet, "run": run}})}

    def start_grey(proj, entry: dict) -> dict:
        sheet, run = entry["args"]["sheet"], entry["args"]["run"]
        s = known(sheet)

        def work(i: int, say: Callable, stop: Callable) -> str:
            got = sheets.grey(project(proj.id), sheet, run, say=say, stop=stop)
            return f"{s.title}: the grey version is ready" if all((o.get("grey") or {}).get("ok") for o in got["orders"]) else f"{s.title}: the grey version failed its check, make it again"

        return job(proj, [(sheet, f"{s.title} (grey version)")], work, plans=[[("grey", usual(sheet, "grey"))]], entry=entry)

    @app.post("/api/projects/{char_id}/sheets/draw-all")
    def draw_all(char_id: str, body: AllRequest | None = None):
        """Everything that is missing, in order: draft, full size, accept, grey version, normals and depth. A sheet that cannot be made to pass is left for later, and only what is drawn from it waits with it."""
        opts, proj = body or AllRequest(), project(char_id)
        todo = [k for k in sheets.engine.SHEETS if steps_of(proj, k)]
        if not todo:
            raise HTTPException(409, "Every sheet is accepted and mapped.")
        return {"job": start_all(proj, {"what": "all", "args": opts.model_dump(), "far": {"todo": todo, "usd": 0.0, "left": []}})}

    def start_all(proj, entry: dict) -> dict:
        char_id, opts, spent = proj.id, AllRequest(**entry["args"]), entry["far"]
        todo, left = spent["todo"], spent["left"]

        def work(i: int, say: Callable, stop: Callable) -> str:
            """One sheet. Nothing can be drawn without the first one, so that one ends the job if it fails."""
            title = sheets.engine.SHEETS[todo[i]].title
            why = sheets.missing(project(char_id), todo[i]) if left else ""
            if why:
                left.append(f"{title}: {why[0].lower()}{why[1:].rstrip('.')}")
                tell(say, "left", why)
            else:
                try:
                    make(todo[i], say, stop)
                except Unfit as exc:
                    if todo[i] == "body":
                        raise
                    left.append(str(exc))
                    tell(say, "left", str(exc))
            return ""

        def close() -> tuple[bool, str]:
            if left:
                return False, f"Everything else is done, about ${spent['usd']:.2f} of drawing. Still open: {'; '.join(left)}."
            return True, f"All done, about ${spent['usd']:.2f} of drawing"

        def make(sheet: str, say: Callable, stop: Callable) -> None:
            _, rate = studio.pod()
            often, why = sheets.engine.tries(sheet)
            most = min(opts.tries, often)

            def step(size: str) -> dict:
                if spent["usd"] + studio.pace() * whole(sheets.engine.SHEETS[sheet], size)[1] / 3600 * (rate or A40_PER_HOUR) > opts.most_usd:
                    raise PermissionError(f"Stopped at your limit of ${opts.most_usd:.2f}.")
                rec = sheets.draw(project(char_id), sheet, size, tries=most, say=say, stop=stop, again=entry["since"] if going_on.is_set() else "")
                spent["usd"] += sum(a["seconds"] for o in rec["orders"] for a in o["attempts"]) / 3600 * (rate or A40_PER_HOUR)
                tell(say, "spent", spent["usd"])
                note(entry["id"], entry)
                line = verdict(rec)
                if not rec["ok"]:
                    raise Unfit(f"{line} after {most} {'try' if most == 1 else 'tries'} at {'draft' if size == 'draft' else 'full'} size. {why}")
                if gone := sorted({x["title"].lower() for o in rec["orders"] for v in (o.get("identity") or {}).get("views", []) for x in v["lines"] if x["level"] == "lost"}):
                    raise Unfit(f"{sheets.engine.SHEETS[sheet].title} is drawn well but is not the same person: {', '.join(gone)}. Look at it beside the master, then accept it or draw it again")
                return rec

            now = project(char_id)
            rec = sheets.accepted(char_id, sheet)
            if not rec or sheets.stale(now, rec):
                drawn = next((r for r in sheets.runs(char_id, sheet) if r["created_at"] >= entry["since"] and sheets.may_accept(now, r)[0]), None) if going_on.is_set() else None  # passed just before a restart
                if not drawn and not sheets.draft_passed(now, sheet):
                    step("draft")
                rec = drawn or step("final")
                with deciding:
                    sheets.accept(project(char_id), sheet, rec["id"])
            if wants_grey(sheet, rec):  # only there to be looked at, so nothing waits for it to come out well
                rec = sheets.grey(project(char_id), sheet, rec["id"], say=say, stop=stop)
            if sheet in MAPPED and not (rec.get("maps") or {}).get("ok"):
                got = read_maps(char_id, sheet, rec["id"], False, say, stop)["maps"]
                if got["status"] == "stopped":
                    raise Stopped
                if not got["ok"]:
                    raise Unfit(f"{sheets.engine.SHEETS[sheet].title}: some normals or depth failed their checks")

        plans = [[(s, u) for s, u in steps_of(proj, k) if s != "figure" or n == 0] for n, k in enumerate(todo)]
        return job(proj, [(k, sheets.engine.SHEETS[k].title) for k in todo], work, "final", plans, close, entry=entry, spent_usd=spent["usd"], most_usd=opts.most_usd)

    app.state.forget_sheet_job = lambda job_id: note(job_id, None) if job_id in noted() else None

    # RESTART: every job that was under way goes on, under its old number, so that a page that was looking at it still finds it.
    starts = {"draw": start_draw, "check": start_check, "maps": start_maps, "grey": start_grey, "all": start_all}
    for entry in sorted(noted().values(), key=lambda e: e["since"]) if ours else ():
        try:
            starts[entry["what"]](studio.store.load(entry["char"]), entry)
            studio.diag("sheets", "info", "The studio was restarted; the sheets go on where they were.", code="queue_resumed")
        except Exception as exc:  # noqa: BLE001  one that cannot go on must not keep the studio from starting
            note(entry["id"], None)
            studio.diag("sheets", "error", f"A job could not go on after the restart: {exc}")

    return sheets

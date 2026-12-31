"""The character sheets over HTTP: what there is, and the jobs that draw, check, map and accept, in the studio's own queue."""

from __future__ import annotations

import secrets
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .models import utc_now_iso
from .providers import PROVIDERS, GenerationJobInput, ProviderError
from .sheet_studio import DRAFT_FIRST, MAPPED, Sheets, Stopped, seconds
from .storage import load_custom_provider_configs

A40_PER_HOUR = 0.59


class DrawRequest(BaseModel):
    size: str = Field("draft", pattern="^(draft|final)$")
    seed: int | None = Field(None, ge=0, le=2**31)
    tries: int = Field(1, ge=1, le=6)


class MapsRequest(BaseModel):
    quick: bool = False


class AllRequest(BaseModel):
    tries: int = Field(3, ge=1, le=6)
    most_usd: float = Field(3.0, gt=0, le=20)


def draw_with_h3(order: dict, say: Callable, stop: Callable = lambda: False) -> tuple[bytes, float]:
    from .sheets.graph import graph

    began, clock = [0.0], lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"

    def told(line: str) -> None:  # the provider speaks of memory, the page of time
        if line.startswith(("Rendering on", "VRAM critical")):
            began[0] = began[0] or time.monotonic()
            say(f"Drawing for {clock(time.monotonic() - began[0])}, usually {clock(seconds(order['width'], order['height']) + 20)}")
        else:
            say("Sending the references" if line.startswith("Uploading") else line if line.startswith("Waiting") else "Drawing")

    w, h, paths = order["width"], order["height"], [Path(r["path"]) for r in order["references"]]
    gone = [p.name for p in paths if not p.is_file()]
    if gone:
        raise ProviderError(f"A picture the sheet is drawn from is missing: {', '.join(gone)}.", code="reference_missing", action="retry")
    out = PROVIDERS["minimax_h3"].generate(
        GenerationJobInput(
            prompt=order["prompt"], negative_prompt="", framing="full_body", quality_tier="master", seed=int(order["seed"]), stage="sheets",
            reference_paths=paths,
            extra_params={"size": [w, h], "graph": lambda names: graph(order, names), "reference_most": 1 << 20, "downscale_mode": "native", "timeout_s": int(300 + 4 * seconds(w, h)), "stop": stop},
            progress_cb=told,
        ),
        load_custom_provider_configs().get("minimax_h3", {}),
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
    """`studio` lends its queue: store, jobs, lock, enqueue, cancelled(job), diag(...), pod() -> (id, dollars an hour), free_card()."""
    sheets = sheets or Sheets(studio.store, draw=draw_with_h3)
    deciding = threading.Lock()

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

    def job(proj, labels: list[tuple[str, str]], work: Callable, tier: str = "") -> dict:
        """Put `work(i, say, stop)` for every label into the studio's queue. It returns a line about the result; an exception ends the job."""
        job_id = f"job-{secrets.token_hex(5)}"
        items = [{"id": f"it-{secrets.token_hex(4)}", "view": key, "label": label, "status": "queued", "generation_id": None, "error": None} for key, label in labels]
        state = {"id": job_id, "character_id": proj.id, "character_title": proj.title, "stage": "sheets", "framing": "full_body", "quality_tier": tier, "provider": "minimax_h3", "status": "queued",
                 "total": len(items), "completed": 0, "current_view": labels[0][1], "current_item_id": None, "progress_detail": "Queued…", "items": items, "generated_ids": [], "errors": [], "error_items": [],
                 "created_at": utc_now_iso()}

        def update(**patch: Any) -> None:
            with studio.lock:
                studio.jobs[job_id].update(patch)

        def worker() -> None:
            stop = lambda: studio.cancelled(job_id)
            ended, lines = "done", []
            for i, it in enumerate(items):
                if stop():
                    ended = "cancelled"
                    break
                with studio.lock:
                    it["status"] = "running"
                update(status="running", current_view=it["label"], current_item_id=it["id"], progress_detail=f"{it['label']}: starting")
                try:
                    lines.append(work(i, lambda s, name=it["label"]: update(progress_detail=f"{name}: {s}"), stop) or "")
                    with studio.lock:
                        it["status"] = "done"
                except Stopped:
                    ended = "cancelled"
                    with studio.lock:
                        it["status"] = "cancelled"
                    break
                except Exception as exc:
                    ended = "error"
                    what = exc.summary if isinstance(exc, ProviderError) else str(exc)
                    problem = {**(exc.to_dict() if isinstance(exc, ProviderError) else {"summary": what, "code": "sheet_failed", "action": "retry", "detail": ""}), "view": it["view"]}
                    with studio.lock:
                        it.update(status="error", error=what)
                        studio.jobs[job_id]["errors"].append(what)
                        studio.jobs[job_id]["error_items"].append(problem)
                    studio.diag("sheets", "error", f"{proj.id} ({it['label']}): {what}", detail=problem.get("detail", ""), code=problem.get("code", ""), action=problem.get("action", ""))
                    break
                update(completed=i + 1)
            with studio.lock:
                for it in items:
                    if it["status"] == "queued":
                        it["status"] = "cancelled"
            last = {"done": next((x for x in reversed(lines) if x), "Done"), "cancelled": "Stopped"}.get(ended)
            update(status=ended, current_view="", current_item_id=None, progress_detail=last or f"{studio.jobs[job_id]['errors'][-1]}"[:300])

        return studio.enqueue(job_id, state, worker)

    def verdict(rec: dict) -> str:
        if rec["status"] == "stopped":
            raise Stopped
        bad = sum(not c["ok"] for o in rec["orders"] for c in o["check"]["checks"])
        title = sheets.engine.SHEETS[rec["sheet"]].title
        return f"{title}: every check passed" if rec["ok"] else f"{title}: {bad} check{'' if bad == 1 else 's'} failed"

    def read_maps(char_id: str, sheet: str, run: str, quick: bool, say: Callable, stop: Callable) -> dict:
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
        return {**sheets.overview(proj, rate or A40_PER_HOUR), "card": {"connected": bool(pod), "usd_per_hour": rate or A40_PER_HOUR}}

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
        work = lambda i, say, stop: verdict(sheets.draw(project(char_id), sheet, body.size, seed=body.seed, tries=body.tries, say=say, stop=stop))
        return {"job": job(proj, [(sheet, f"{s.title} ({'draft' if body.size == 'draft' else 'full size'})")], work, body.size)}

    @app.post("/api/projects/{char_id}/sheets/{sheet}/runs/{run}/check")
    def check_sheet(char_id: str, sheet: str, run: str):
        s, proj = known(sheet), project(char_id)
        guarded(lambda: sheets.load(char_id, sheet, run))
        return {"job": job(proj, [(sheet, f"{s.title} (checks)")], lambda i, say, stop: verdict(sheets.check_again(project(char_id), sheet, run, say=say)))}

    @app.post("/api/projects/{char_id}/sheets/{sheet}/runs/{run}/accept")
    def accept_sheet(char_id: str, sheet: str, run: str):
        known(sheet)
        with deciding:
            guarded(lambda: sheets.accept(project(char_id), sheet, run))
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

        def work(i: int, say: Callable, stop: Callable) -> str:
            got = read_maps(char_id, sheet, run, quick, say, stop)["maps"]
            if got["status"] == "stopped":
                raise Stopped
            return f"{s.title}: normals and depth are ready" if got["ok"] else f"{s.title}: some normals or depth failed their checks"

        return {"job": job(proj, [(sheet, f"{s.title} (normals and depth)")], work)}

    @app.post("/api/projects/{char_id}/sheets/draw-all")
    def draw_all(char_id: str, body: AllRequest | None = None):
        """Everything that is missing, in order: draft, full size, accept, normals and depth. Stops at the first sheet that cannot be made to pass."""
        opts, proj = body or AllRequest(), project(char_id)
        todo = [k for k in sheets.engine.SHEETS if not (acc := sheets.accepted(char_id, k)) or sheets.stale(proj, acc) or (k in MAPPED and not (acc.get("maps") or {}).get("ok"))]
        if not todo:
            raise HTTPException(409, "Every sheet is accepted and mapped.")
        spent = {"usd": 0.0}

        def work(i: int, say: Callable, stop: Callable) -> str:
            sheet, (_, rate) = todo[i], studio.pod()

            def step(size: str) -> dict:
                w, h = sheets.engine.SHEETS[sheet].sizes[size]
                if spent["usd"] + seconds(w, h) / 3600 * (rate or A40_PER_HOUR) > opts.most_usd:
                    raise PermissionError(f"Stopped at your limit of ${opts.most_usd:.2f}.")
                rec = sheets.draw(project(char_id), sheet, size, tries=opts.tries, say=say, stop=stop)
                spent["usd"] += sum(a["seconds"] for o in rec["orders"] for a in o["attempts"]) / 3600 * (rate or A40_PER_HOUR)
                line = verdict(rec)
                if not rec["ok"]:
                    raise RuntimeError(f"{line} after {opts.tries} tries at {'draft' if size == 'draft' else 'full'} size")
                return rec

            now = project(char_id)
            rec = sheets.accepted(char_id, sheet)
            if not rec or sheets.stale(now, rec):
                if not sheets.draft_passed(now, sheet):
                    step("draft")
                rec = step("final")
                with deciding:
                    sheets.accept(project(char_id), sheet, rec["id"])
            if sheet in MAPPED and not (rec.get("maps") or {}).get("ok"):
                got = read_maps(char_id, sheet, rec["id"], False, say, stop)["maps"]
                if got["status"] == "stopped":
                    raise Stopped
                if not got["ok"]:
                    raise RuntimeError(f"{sheets.engine.SHEETS[sheet].title}: some normals or depth failed their checks")
            return f"All done, about ${spent['usd']:.2f} of drawing" if i == len(todo) - 1 else ""

        return {"job": job(proj, [(k, sheets.engine.SHEETS[k].title) for k in todo], work, "final")}

    return sheets

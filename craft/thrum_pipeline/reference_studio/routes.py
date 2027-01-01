"""Same-origin reference controls for a loopback studio."""
from __future__ import annotations

from pathlib import Path
from typing import get_args

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from ..contract import ROOT
from .brief import PRESETS, Changes, Fork, NewBrief, Origin, Revision, Role
from .images import MAX_BYTES
from .store import Conflict, ReferenceStore

WEB = ROOT / "web" / "references"
PRIVATE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


def _local(request: Request):
    # The character application's default CORS policy is deliberately broad.
    # This opt-in route only accepts local, same-origin reads and changes.
    origin = request.headers.get("origin")
    site = request.headers.get("sec-fetch-site")
    if (request.url.hostname not in {"127.0.0.1", "localhost", "::1", "testserver"}
            or (origin is not None and origin != str(request.base_url).rstrip("/"))
            or site not in {None, "same-origin", "none"}
            or (request.method != "GET" and request.headers.get("X-Thrum-Reference") != "1")):
        raise HTTPException(403, "Use this studio's reference page")
    try:
        yield
    except FileNotFoundError as exc:
        raise HTTPException(404, "Reference not found") from exc
    except Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, "Reference access not allowed") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(409, "Could not read or write this reference pack") from exc


def mount_references(app: FastAPI, workspace: Path, game: Path | None = None) -> ReferenceStore:
    """Add the reference routes once, before the studio starts serving."""
    if hasattr(app.state, "reference_store"):
        raise ValueError("Reference routes already mounted")
    store = ReferenceStore(workspace, game)
    app.state.reference_store = store
    router = APIRouter(dependencies=[Depends(_local)], tags=["Reference Studio"])

    @router.get("/references")
    def page():
        return FileResponse(WEB / "index.html", headers=PRIVATE)

    @router.get("/references/studio.css")
    def style():
        return FileResponse(WEB / "studio.css", headers=PRIVATE)

    @router.get("/references/studio.js")
    def script():
        return FileResponse(WEB / "studio.js", headers=PRIVATE)

    @router.get("/references/compare.js")
    def compare():
        return FileResponse(WEB / "compare.js", headers=PRIVATE)

    path = "/api/references"

    @router.get(path)
    def catalogue():
        return dict(presets=PRESETS, packs=store.inventory(), roles=get_args(Role), origins=get_args(Origin),
                    game=store.game.name if store.game else None)

    @router.post(path)
    def create(plan: NewBrief):
        return store.create(plan)

    @router.get(path + "/{key}")
    def detail(key: str):
        return store.detail(key)

    @router.put(path + "/{key}")
    def change(key: str, plan: Changes):
        return store.change(key, plan)

    @router.post(path + "/{key}/views/{slot}")
    def upload(key: str, slot: str, revision: int = Form(...), origin: Origin = Form("Upload"),
               file: UploadFile = File(...)):
        if file.size and file.size > MAX_BYTES:
            raise HTTPException(413, "Use an image of at most 48 MiB")
        return store.upload(key, revision, slot, file.file.read(MAX_BYTES + 1), origin)

    @router.get(path + "/{key}/views/{slot}")
    def image(key: str, slot: str, thumbnail: bool = False):
        return Response(store.image(key, slot, thumbnail), media_type="image/png", headers=PRIVATE)

    @router.delete(path + "/{key}/views/{slot}")
    def remove(key: str, slot: str, request: Revision):
        return store.remove(key, slot, request.revision)

    @router.post(path + "/{key}/fork")
    def fork(key: str, request: Fork):
        return store.fork(key, request)

    @router.post(path + "/{key}/lock")
    def lock(key: str, request: Revision):
        return store.lock(key, request.revision)

    @router.post(path + "/{key}/export")
    def export(key: str, request: Revision):
        return store.export(key, request.revision)

    app.include_router(router)
    return store


def link_library(app: FastAPI) -> None:
    """Temporary optional integration until the live character header can take a link."""
    anchor = b'<button id="libraryNewCharBtn"'
    link = b'<a href="/references" class="btn btn-accent">Worlds &amp; kits</a>'

    @app.middleware("http")
    async def library_link(request: Request, call_next):
        response = await call_next(request)
        if (request.method != "GET" or request.url.path not in {"/", "/characters", "/playground.html"}
                or response.status_code != 200 or "text/html" not in response.headers.get("content-type", "")):
            return response
        html = b"".join([part async for part in response.body_iterator])
        headers = dict(response.headers)
        headers.pop("content-length", None)
        return HTMLResponse(html.replace(anchor, link + anchor, 1), headers=headers)

"""Extend the existing Character Playground with offline world and kit briefs."""
from __future__ import annotations

import os
from pathlib import Path

from .routes import link_library, mount_references

__all__ = ["launch", "mount_references", "studio"]


def studio(workspace: Path, game: Path | None = None):
    """Create one host app with its existing library and the reference router."""
    from ..playground.server import create_app
    from ..playground.storage import PlaygroundStore

    app = create_app(store=PlaygroundStore(workspace / "playground"))
    mount_references(app, workspace, game)
    link_library(app)
    return app


def launch(workspace: str | Path, game: str | Path | None, port: int):
    """CLI integration. A separate workspace allows a concurrent, isolated session."""
    import uvicorn

    os.environ["THRUM_OFFLINE"] = "1"
    app = studio(Path(workspace), Path(game) if game else None)
    print(f"Reference Studio → http://127.0.0.1:{port}/references", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port)

"""CLI entry point: `.venv/bin/python -m thrum_pipeline.playground`."""

from __future__ import annotations

import argparse
import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch the Thrum Character Creation Playground server.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=5210, help="Bind port (default: 5210)")
    ap.add_argument("--reload", action="store_true", default=True, help="Enable auto-reload for development (default: on)")
    ap.add_argument("--no-reload", action="store_false", dest="reload", help="Disable auto-reload")
    args = ap.parse_args()
    print(f"Thrum Character Playground -> http://{args.host}:{args.port} (hot reload {'on' if args.reload else 'off'})", flush=True)
    uvicorn.run(
        "thrum_pipeline.playground.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=["thrum_pipeline/playground"] if args.reload else None,
        log_level="info",
    )


if __name__ == "__main__":
    main()

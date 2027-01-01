"""Run one native build in an isolated offline process, leaving the CLI JSON clean."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from ...contract import ROOT
from ...receipts import atomic_write_json
from .api import Task
from .recipe import builder


def run(op: str, out: Path, **args):
    with TemporaryDirectory(dir=out.parent) as tmp:
        result = Path(tmp) / "reply.json"
        log = Path(tmp) / "worker.log"
        if "task" in args:
            args["task"] = asdict(args["task"])
        with log.open("wb") as stream:
            p = subprocess.run(
                [sys.executable, "-m", "thrum_pipeline.asset.concepts.worker"],
                cwd=ROOT, env={**os.environ, "THRUM_OFFLINE": "1"},
                input=json.dumps(dict(op=op, out=out, result=result, **args), default=str).encode(),
                stdout=stream, stderr=subprocess.STDOUT,
            )
        if p.returncode or not result.is_file():
            raise ValueError(f"{op} failed ({p.returncode}). " + log.read_text(errors="replace")[-1400:])
        return json.loads(result.read_bytes())


def execute(msg):
    stage, out = msg["op"], Path(msg["out"])
    if stage == "review":
        from .render import panels
        return panels(Path(msg["build"]), out, msg["settings"])
    raw = msg["task"]
    raw["primary"] = Path(raw["primary"])
    raw["views"] = {k: Path(p) for k, p in raw["views"].items()}
    if raw["size_m"] is not None:
        raw["size_m"] = tuple(raw["size_m"])
    if raw["fit_dir"]:
        raw["fit_dir"] = Path(raw["fit_dir"])
    task = Task(**raw)
    plugin = builder(msg["family"])
    if stage == "fit":
        solved = plugin.fit(task, out)
        for k in ("assumptions", "review"):
            if not isinstance(solved.get(k), list) or not all(isinstance(s, str) for s in solved[k]):
                raise ValueError(f"Expected {k} notes from {msg['family']}")
        if not solved.get("observations"):
            raise ValueError("A fit needs observations")
        atomic_write_json(out / "measurements.json", solved)
        return solved
    if stage == "build":
        return plugin.build(task, msg["fit"], out)
    raise ValueError(stage)


if __name__ == "__main__":
    os.environ["THRUM_OFFLINE"] = "1"
    message = json.load(sys.stdin)
    atomic_write_json(Path(message["result"]), execute(message))

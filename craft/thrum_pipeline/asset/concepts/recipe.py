"""An explicit family per request. Family selection requires human or agent judgement."""
from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import subprocess
from typing import Annotated, Literal

from pydantic import Field, StrictInt, field_validator

from ...contract import ROOT, assert_not_holdout
from ...reference_studio.brief import Digest, Metres, Record, Slug
from .api import Builder
from .registry import PLUGINS

FACTORY = ROOT.parent / "landscapes/factory"
Positive = Annotated[StrictInt, Field(gt=0)]


class Budget(Record):
    # Upper limits per game-facing model. Never silently trade away a detail.
    triangles: Positive | None = None
    bytes: Positive | None = None
    draws: Positive | None = None
    texture_pixels: Positive | None = None


class Request(Record):
    schema_version: Literal[1] = Field(alias="schema")
    id: Slug
    family: Slug
    source: str = Field(min_length=1, max_length=512)
    sha256: Digest | None = None
    slot: Slug | None = None
    use: list[Slug] = Field(default_factory=list, max_length=16)
    span_m: Metres | None = None
    size_m: tuple[Metres, Metres, Metres] | None = None
    intent: str = Field(default="", max_length=6000)
    options: dict = Field(default_factory=dict)
    budget: Budget = Field(default_factory=Budget)

    @field_validator("id", "family")
    @classmethod
    def allowed(cls, value):
        assert_not_holdout(value)
        return value


def builder(name: str) -> Builder:
    if name not in PLUGINS:
        raise ValueError(f"Unknown concept family {name!r}. Run asset recipes for the installed list.")
    # Only studio code can register a plugin. No executable imports from an art folder.
    return import_module("." + PLUGINS[name], __package__)


def families(name=None):
    rows = {}
    for family in [name] if name else PLUGINS:
        plugin = builder(family)
        info = dict(description=plugin.DESCRIPTION, slots=plugin.SLOTS)
        if name:
            info.update(options=plugin.OPTIONS)
        rows[family] = info
    result = dict(families=rows, units="metres, +Y up, +Z front", stages=STAGES)
    if name:
        result.update(recipe=Request.model_json_schema())
    return result


STAGES = ("plan", "fit", "build", "review", "verify")


def load(path: Path):
    # Require finite standard JSON even in fields delegated to a plugin.
    payload = json.loads(path.read_bytes())
    json.dumps(payload, allow_nan=False)
    request = Request.model_validate(payload)
    plugin = builder(request.family)
    process = subprocess.run(
        ["node", str(Path(__file__).with_name("options.mjs"))],
        input=json.dumps([plugin.OPTIONS, request.options]), cwd=FACTORY, text=True, capture_output=True,
    )
    if process.returncode:
        raise ValueError((process.stderr or "Could not check the recipe options").strip()[-1000:])
    return request, plugin

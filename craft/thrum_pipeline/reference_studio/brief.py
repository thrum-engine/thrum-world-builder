"""Plain, versioned briefs. No character records or provider settings."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..contract import assert_not_holdout

PRESETS = json.loads(Path(__file__).with_name("presets.json").read_text(encoding="utf-8"))
Slug = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,47}$")]
Label = Annotated[str, Field(min_length=1, max_length=100)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Metres = Annotated[float, Field(gt=0, le=1e7)]
Role = Literal["mood", "build", "plan", "material", "detail", "scale"]
Origin = Literal["Upload", "Photo", "Sketch", "Model output", "Kit preview", "Game capture"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Constraints(Record):
    size_m: tuple[Metres, Metres, Metres] | None = None
    clearance_m: float = Field(default=0, ge=0, le=1e6)
    placement: str = Field(default="", max_length=1600)
    avoid: str = Field(default="", max_length=1600)


class Concept(Record):
    title: Label
    intent: str = Field(default="", max_length=6000)
    constraints: Constraints = Field(default_factory=Constraints)


class NewBrief(Concept):
    id: Slug
    archetype: Slug

    @field_validator("id")
    @classmethod
    def allowed(cls, value: str) -> str:
        try:
            assert_not_holdout(value)
        except PermissionError as exc:
            raise ValueError("Reserved identifier") from exc
        return value

    @field_validator("archetype")
    @classmethod
    def available(cls, value: str) -> str:
        if value not in PRESETS:
            raise ValueError("Choose a listed reference type")
        return value


class Revision(Record):
    revision: int = Field(ge=0)


class Fork(Revision):
    id: Slug
    title: Label


class ViewLabel(Record):
    label: Label
    role: Role
    origin: Origin = "Upload"
    notes: str = Field(default="", max_length=1200)
    span_m: Metres | None = None


class View(ViewLabel):
    slot: Slug
    file: str
    source_sha256: Digest
    sha256: Digest
    thumbnail_sha256: Digest
    width: int
    height: int
    audit: dict


class Draft(NewBrief, Revision):
    views: list[View] = Field(default_factory=list)


class Changes(Concept, Revision):
    labels: dict[Slug, ViewLabel] = Field(default_factory=dict)

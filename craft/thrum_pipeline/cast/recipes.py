"""The two example recipe types. New families register a schema plus a builder."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contract import assert_not_holdout
from .worker import build_worker
from .wader import build_wader

Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,62}$")]
Color = Annotated[str, Field(pattern=r"^[A-Fa-f0-9]{6}$")]
Fraction = Annotated[float, Field(ge=0, le=1)]


class Pattern(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Recipe(Pattern):
    id: Identifier
    label: str = Field(min_length=1, max_length=128, pattern=r"^[\w '.-]+$")
    biome: Identifier


class Adult(Pattern):
    frame: Literal["male", "female"]
    height: float = Field(ge=1.5, le=2.0)
    years: int = Field(ge=18, le=90)
    athletic: Fraction
    mix: list[Fraction] = Field(min_length=3, max_length=3)
    smile: float = Field(default=0., ge=0., le=.5)

    @model_validator(mode="after")
    def weights(self):
        if not isclose(sum(self.mix), 1.):
            raise ValueError("The three HM08 macro weights must sum to 1.")
        return self


class Dyes(Pattern):
    shell: Color
    trousers: Color
    facing: Color


class Wardrobe(Pattern):
    top: Literal["field-shirt", "field-jacket"]
    footwear: Literal["waders", "deck-shoes"]
    scarf: bool


class Worker(Recipe):
    builder: Literal["worker"]
    body: Adult
    tone: Color
    overlay: Literal["clean", "freckles", "stubble"]
    groom: Literal["short", "braid", "beard"]
    hair: Color
    headwear: Literal["watchcap", "sunhat", "sou'wester"]
    hat_color: Color
    scarf: Color
    dyes: Dyes
    wardrobe: Wardrobe
    equipment: list[Literal["glasses"]] = Field(max_length=1)
    stride: float = Field(ge=.75, le=1.3, description="Metres per one-second Walk loop")


class Plumage(Pattern):
    mantle: Color
    belly: Color
    head: Color
    thigh: Color
    neck: Color
    crown: Color
    bib: Color
    stripe: Color
    shoulder: Color
    primary: Color
    secondary: Color
    coverts: Color


class Wader(Recipe):
    builder: Literal["wader"]
    neck_length: float = Field(ge=.98, le=1.1)
    scale: float = Field(ge=.55, le=1.25)
    bill_length: float = Field(ge=.195, le=.225)
    leg: Color
    bill: Color
    culmen: Color
    crest: bool
    plumage: Plumage


@dataclass(frozen=True)
class Family:
    schema: type[Recipe]
    build: Callable
    sources: tuple[str, ...]


FAMILIES = {
    "worker": Family(Worker, build_worker, ("worker.py", "hm08.py", "../body/mpfb_space.py")),
    "wader": Family(Wader, build_wader, ("wader.py", "wings.py")),
}


def validate(data):
    if not isinstance(data, dict) or not isinstance(data.get("builder"), str):
        raise ValueError("A cast recipe needs a builder")
    family = FAMILIES.get(data["builder"])
    if family is None:
        raise ValueError("Unknown cast family")
    recipe = family.schema.model_validate(data)
    assert_not_holdout(recipe.id)
    return recipe.model_dump()

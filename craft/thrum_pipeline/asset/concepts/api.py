"""Small, offline contract between the reference store and specialist builders.

Plugins never get a provider, project location or the path to a review view.
All reported coordinates use metres, right-handed Y up and +Z for the front.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Task:
    id: str
    primary: Path
    intent: str = ""
    views: dict[str, Path] = field(default_factory=dict)
    size_m: tuple[float, float, float] | None = None
    span_m: float | None = None
    options: dict[str, Any] = field(default_factory=dict)
    fit_dir: Path | None = None


class Builder(Protocol):
    DESCRIPTION: str
    SLOTS: tuple[str, ...]
    OPTIONS: dict

    def fit(self, task: Task, out: Path) -> dict:
        """Write evidence here. Return observations, assumptions and review items."""
        ...

    def build(self, task: Task, fit: dict, out: Path) -> dict:
        """Write master(s) and kit/ here. Return entry, members and optional semantics."""
        ...

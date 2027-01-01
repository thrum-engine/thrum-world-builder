"""Mutable plans and immutable, checked, private reference packs."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

from ..contract import assert_not_holdout
from ..receipts import atomic_write_bytes, atomic_write_json, sha256_bytes
from .brief import PRESETS, Changes, Draft, Fork, NewBrief, Origin, View
from .images import prepare


class Conflict(ValueError):
    """The other tab or destination has a different revision."""


def segment(key: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", key):
        raise ValueError("Choose a lowercase name using letters, numbers and dashes")
    assert_not_holdout(key)
    return key


def below(root: Path, *parts: str) -> Path:
    path = root
    for part in parts:
        if part in {"", ".", ".."} or Path(part).name != part or "\\" in part:
            raise ValueError("Expected a single file name")
        path = path / part
        if path.is_symlink():
            raise ValueError("Reference paths cannot contain links")
    return path


def manifest_bytes(draft: Draft) -> bytes:
    if not draft.intent or not draft.views:
        raise ValueError("Describe the intention and add a reference before locking")
    body = draft.model_dump(mode="json", exclude={"revision": True, "views": {"__all__": {"thumbnail_sha256"}}})
    body.update(schema=1, kind="references", locked=True, license="reference-only",
                files={v.file: v.sha256 for v in draft.views})
    return (json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


class ReferenceStore:
    """Roots come from the local launcher. HTTP requests never name a destination."""

    def __init__(self, workspace: Path, game: Path | None = None):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.game = Path(game).resolve(strict=True) if game else None
        if self.game and not self.game.is_dir():
            raise ValueError("The configured game must be a directory")
        self._writer = RLock()

    def _folder(self, key: str) -> Path:
        return below(self.workspace, "reference-drafts", segment(key))

    def _locked(self, key: str) -> Path:
        return below(self.workspace, "refs", segment(key))

    def _read(self, key: str) -> Draft:
        path = below(self._folder(key), "draft.json")
        if not path.is_file():
            raise FileNotFoundError("Unknown reference pack")
        draft = Draft.model_validate_json(path.read_bytes())
        allowed = {slot for slot, _, _ in PRESETS[draft.archetype]["slots"]}
        slots = {v.slot for v in draft.views}
        if (draft.id != key or len(slots) != len(draft.views) or not slots.issubset(allowed)
                or any(v.file != f"{v.slot}.png" for v in draft.views)):
            raise Conflict("Reference draft metadata changed on disk")
        return draft

    @staticmethod
    def _checked(path: Path, expected: str) -> bytes:
        if not path.is_file():
            raise Conflict("Missing reference file")
        data = path.read_bytes()
        if sha256_bytes(data) != expected:
            raise Conflict("Reference bytes changed after review")
        return data

    def _image(self, key: str, view: View, thumbnail: bool = False) -> bytes:
        digest = view.thumbnail_sha256 if thumbnail else view.sha256
        return self._checked(below(self._folder(key), digest + ".png"), digest)

    def image(self, key: str, slot: str, thumbnail: bool = False) -> bytes:
        for view in self._read(key).views:
            if view.slot == slot:
                return self._image(key, view, thumbnail)
        raise FileNotFoundError("Empty view")

    @staticmethod
    def _verify(folder: Path, draft: Draft) -> str:
        expected = manifest_bytes(draft)
        if not folder.is_dir() or {p.name for p in folder.iterdir()} != {"manifest.json", *(v.file for v in draft.views)}:
            raise Conflict("Incomplete or unexpected files in reference pack")
        if below(folder, "manifest.json").read_bytes() != expected:
            raise Conflict("Another lock already owns this name")
        for view in draft.views:
            ReferenceStore._checked(below(folder, view.file), view.sha256)
        return sha256_bytes(expected)

    def detail(self, key: str) -> dict:
        with self._writer:
            draft = self._read(key)
            folder = self._locked(key)
            digest = self._verify(folder, draft) if folder.exists() else None
            return {**draft.model_dump(mode="json"), "locked": bool(digest), "manifest_sha256": digest}

    def inventory(self) -> list[dict]:
        parent = below(self.workspace, "reference-drafts")
        rows = []
        if parent.is_dir():
            for child in sorted(parent.iterdir()):
                if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
                    continue
                try:
                    draft = self._read(child.name)
                except (FileNotFoundError, PermissionError, ValueError):
                    continue
                rows.append(dict(id=draft.id, title=draft.title, archetype=draft.archetype,
                                 count=len(draft.views), locked=self._locked(draft.id).exists()))
        return rows

    def _create(self, plan: NewBrief, original: Draft | None = None) -> dict:
        folder = self._folder(plan.id)
        if folder.exists() or self._locked(plan.id).exists():
            raise Conflict("This ID already exists. Choose a new version name")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix=".draft-") as tmp:
            candidate = Path(tmp)
            draft = Draft(**plan.model_dump(), revision=0, views=original.views if original else [])
            for view in draft.views:
                atomic_write_bytes(candidate / (view.sha256 + ".png"), self._image(original.id, view))
                atomic_write_bytes(candidate / (view.thumbnail_sha256 + ".png"),
                                   self._image(original.id, view, thumbnail=True))
            atomic_write_json(candidate / "draft.json", draft.model_dump(mode="json"))
            candidate.rename(folder)
        return self.detail(plan.id)

    def create(self, plan: NewBrief) -> dict:
        with self._writer:
            return self._create(plan)

    def _current(self, key: str, revision: int) -> Draft:
        draft = self._read(key)
        if revision != draft.revision:
            raise Conflict("A newer draft exists. Reload before continuing")
        return draft

    def fork(self, key: str, request: Fork) -> dict:
        with self._writer:
            draft = self._current(key, request.revision)
            if self._locked(key).exists():
                self._verify(self._locked(key), draft)
            plan = NewBrief(id=request.id, title=request.title, archetype=draft.archetype,
                            intent=draft.intent, constraints=draft.constraints)
            return self._create(plan, draft)

    @contextmanager
    def _editing(self, key: str, revision: int):
        with self._writer:
            if self._locked(key).exists():
                raise Conflict("This pack is locked. Start a new version")
            draft = self._current(key, revision)
            yield draft
            draft.revision += 1
            atomic_write_json(below(self._folder(key), "draft.json"), draft.model_dump(mode="json"))

    def change(self, key: str, edit: Changes) -> dict:
        with self._editing(key, edit.revision) as draft:
            draft.title, draft.intent, draft.constraints = edit.title, edit.intent, edit.constraints
            views = {v.slot: v for v in draft.views}
            if not edit.labels.keys() <= views.keys():
                raise ValueError("Cannot label an empty view")
            for slot, label in edit.labels.items():
                views[slot] = views[slot].model_copy(update=label.model_dump())
            draft.views = list(views.values())
        return self.detail(key)

    def upload(self, key: str, revision: int, slot: str, original: bytes, origin: Origin) -> dict:
        # Image decoding is the slowest step. Do it outside the write lock
        # and recheck the expected revision before changing any files.
        plan = self._current(key, revision)
        choices = {s: (label, role) for s, label, role in PRESETS[plan.archetype]["slots"]}
        if slot not in choices:
            raise ValueError("Unknown view for this reference type")
        payload, thumbnail, info = prepare(original)
        with self._editing(key, revision) as draft:
            views = {v.slot: v for v in draft.views}
            label, role = choices[slot]
            old = views.get(slot)
            view = View(slot=slot, file=f"{slot}.png", label=old.label if old else label,
                        role=old.role if old else role, origin=origin, **info)
            for digest, data in [(view.sha256, payload), (view.thumbnail_sha256, thumbnail)]:
                dest = below(self._folder(key), digest + ".png")
                if dest.exists():
                    self._checked(dest, digest)
                else:
                    atomic_write_bytes(dest, data)
            views[slot] = view
            draft.views = [views[s] for s in choices if s in views]
        return self.detail(key)

    def remove(self, key: str, slot: str, revision: int) -> dict:
        with self._editing(key, revision) as draft:
            if not any(v.slot == slot for v in draft.views):
                raise ValueError("The selected view is empty")
            draft.views = [v for v in draft.views if v.slot != slot]
        return self.detail(key)

    def _deliver(self, key: str, revision: int, export: bool) -> dict:
        with self._writer:
            draft = self._current(key, revision)
            body = manifest_bytes(draft)
            folder = self._locked(key)
            source = None
            if export:
                if not self.game:
                    raise ValueError("No game configured at launch")
                self._verify(folder, draft)
                source = folder
                folder = below(self.game, "world", "refs", key)
            if not folder.exists():
                folder.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=folder.parent, prefix=".lock-") as tmp:
                    candidate = Path(tmp)
                    for view in draft.views:
                        data = (self._checked(below(source, view.file), view.sha256)
                                if source else self._image(key, view))
                        atomic_write_bytes(candidate / view.file, data)
                    atomic_write_bytes(candidate / "manifest.json", body)
                    self._verify(candidate, draft)
                    candidate.rename(folder)
            digest = self._verify(folder, draft)
            return {"id": key, "manifest_sha256": digest,
                    "path": ("world/" if export else "") + f"refs/{key}/manifest.json"}

    def lock(self, key: str, revision: int) -> dict:
        return self._deliver(key, revision, export=False)

    def export(self, key: str, revision: int) -> dict:
        return self._deliver(key, revision, export=True)

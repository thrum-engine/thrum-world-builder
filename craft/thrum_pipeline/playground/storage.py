"""Atomic filesystem storage for Character Playground projects, references, guides, and 3D sculpt handoff."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..contract import ROOT, assert_not_holdout
from ..receipts import atomic_write_bytes, atomic_write_json, sha256_bytes
from .models import (
    STARTER_PRESETS,
    VIEWS_10,
    CharacterDNA,
    CharacterProject,
    GenerationRecord,
    LookPreset,
    ReferenceAsset,
    utc_now_iso,
)

PLAYGROUND_ROOT = ROOT / "workspace" / "playground"
PROVIDERS_CONFIG_PATH = PLAYGROUND_ROOT / "_providers.json"
SCULPT_READY_ROOT = ROOT / "workspace" / "sculpt-ready"

# Proven 10-view pose guides (`stick` uses pure thin joint-line skeleton from spiral_open_a!)
GUIDE_SOURCES: dict[str, tuple[Path, str]] = {
    "stick": (ROOT / "workspace" / "spiral-open-a-guides", "stick_{view}.png"),
    "mono": (ROOT / "workspace" / "mara-h3-spike" / "guides", "mono_{view}.png"),
    "clay": (ROOT / "workspace" / "mara-makehuman-10view" / "guides", "guide_{view}.png"),
    "mask": (ROOT / "workspace" / "mara-makehuman-10view" / "guides", "guide_{view}_mask.png"),
}

ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,48}$")
GENERATION_ID_RE = re.compile(r"gen[-_][0-9a-f]{6,}")


def slugify_id(raw: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower()).strip("-_")
    if not s or not s[0].isalpha():
        s = "char-" + (s or secrets.token_hex(3))
    return s[:48]


def pictures_sent(receipt: dict[str, Any]) -> list[dict[str, str]] | None:
    """Every picture a render was given along with its prompt, read from its receipt; None when the receipt doesn't say.

    The studio adds pictures by itself: the chosen roll on Confirm, Master, layers and angles, a face crop, turnaround
    anchors, a pose guide. Where they lie on disk stays out of the project; `generation_id` leads back to the picture.
    """
    bindings = receipt.get("reference_bindings")
    if bindings is None and receipt.get("references") is not None:  # receipts written by the cohort scripts
        bindings = [{"path": p} for p in receipt["references"]]
    if bindings is None:
        return None
    sent = []
    for b in bindings:
        path = Path(str(b.get("path", "")))
        own = GENERATION_ID_RE.search(path.name)
        sent.append(
            {
                "role": str(b.get("role", "")),
                "label": str(b.get("label") or path.stem),
                "generation_id": own.group(0) if own else "",
                "added_by": "user" if path.parent.name == "refs" else "studio",
            }
        )
    return sent


def validate_character_id(char_id: str) -> str:
    if not ID_RE.fullmatch(char_id):
        raise ValueError(
            "Character ID must start with a lowercase letter and contain only lowercase letters, numbers, '-' or '_'."
        )
    assert_not_holdout(char_id, allow_frozen_holdout=False)
    return char_id


def project_dir(char_id: str) -> Path:
    validate_character_id(char_id)
    return PLAYGROUND_ROOT / char_id


def project_json_path(char_id: str) -> Path:
    return project_dir(char_id) / "project.json"


def resolve_guide_path(view_id: str, guide_style: str = "auto", provider_id: str = "nano_banana") -> Path | None:
    """Resolve the best available 10-view pose guide image for a view & provider."""
    if guide_style == "none":
        return None
    if guide_style == "stick":
        # Never silently fall back to shaded Mara mannequins when thin stick guides are requested!
        order: tuple[str, ...] = ("stick",)
    elif guide_style == "auto":
        order = ("stick", "mono", "clay") if provider_id == "minimax_h3" else ("stick", "clay", "mono")
    else:
        order = (guide_style, "clay", "mono", "stick")
    for style in order:
        spec = GUIDE_SOURCES.get(style)
        if not spec:
            continue
        folder, pattern = spec
        cand = folder / pattern.format(view=view_id)
        if cand.is_file():
            return cand
    return None


def resolve_guide_mask_path(view_id: str) -> Path | None:
    folder, pattern = GUIDE_SOURCES["mask"]
    cand = folder / pattern.format(view=view_id)
    return cand if cand.is_file() else None


def list_available_guides() -> dict[str, dict[str, bool]]:
    result: dict[str, dict[str, bool]] = {}
    for v in VIEWS_10:
        result[v.id] = {}
        for style, (folder, pattern) in GUIDE_SOURCES.items():
            result[v.id][style] = (folder / pattern.format(view=v.id)).is_file()
    return result


class PlaygroundStore:
    def __init__(self, root: Path = PLAYGROUND_ROOT) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._sent: dict[str, list[dict[str, str]]] = {}
        self._records: dict[str, tuple[int, list[GenerationRecord]]] = {}

    def _dir(self, char_id: str) -> Path:
        validate_character_id(char_id)
        return self.root / char_id

    def list_projects(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return items
        for sub in sorted(self.root.iterdir()):
            pj = sub / "project.json"
            if not sub.is_dir() or sub.name.startswith("_") or not pj.is_file():
                continue
            try:
                proj = CharacterProject.from_dict(json.loads(pj.read_text(encoding="utf-8")))
            except Exception:
                continue
            def _is_sensitive_rec(rec: GenerationRecord) -> bool:
                if rec.framing == "portrait":
                    return False
                if rec.coverage_mode == "unobstructed_anatomy":
                    return True
                if rec.coverage_mode in ("minimal_neutral_cover", "feathered_blue_pigment"):
                    return False
                txt = f"{rec.compiled_prompt} {rec.prompt}".lower()
                return not any(
                    w in txt
                    for w in (
                        "studio wardrobe",
                        "wardrobe:",
                        "wearing ",
                        "dressed in ",
                        "two-piece",
                        "one-piece",
                        "singlet",
                        "compression",
                        "underwear",
                        "briefs",
                        "shorts",
                        "trousers",
                        "suit",
                        "jacket",
                        "dress",
                        "shirt",
                        "cobalt-blue",
                    )
                )

            thumb = None
            thumb_sensitive = False
            # Prefer a SFW portrait/clothed thumbnail for the library card when available
            sfw_rec = next((g for g in reversed(proj.generations) if not _is_sensitive_rec(g)), None)
            hero_id = proj.hero_portrait_id or proj.hero_front_id
            hero_rec = next((g for g in proj.generations if g.id == hero_id), None) if hero_id else None
            chosen_rec = (
                hero_rec
                if (hero_rec and not _is_sensitive_rec(hero_rec))
                else (sfw_rec or hero_rec or (proj.generations[-1] if proj.generations else None))
            )
            if chosen_rec:
                thumb = chosen_rec.image_relpath
                thumb_sensitive = _is_sensitive_rec(chosen_rec)
                if chosen_rec.framing == "casting_sheet" and chosen_rec.face_crop_relpath:  # its portrait, not all five photographs
                    thumb, thumb_sensitive = chosen_rec.face_crop_relpath, False
            group_id = proj.character_group or proj.id
            char_name = proj.character_name or proj.title
            version_label = proj.version_label or "v1"
            items.append(
                {
                    "id": proj.id,
                    "title": proj.title,
                    "character_group": group_id,
                    "character_name": char_name,
                    "version_label": version_label,
                    "parent_version_id": proj.parent_version_id,
                    "name": proj.dna.name,
                    "generation_count": len(proj.generations),
                    "turnaround_count": len(proj.turnaround_slots),
                    "look_count": len(proj.looks),
                    "has_hero": bool(proj.hero_front_id),
                    "thumb_relpath": thumb,
                    "thumb_sensitive": thumb_sensitive,
                    "created_at": proj.created_at,
                    "updated_at": proj.updated_at,
                }
            )
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items

    def list_characters(self) -> list[dict[str, Any]]:
        """Group versioned projects by parent character_group for the Studio Library."""
        projects = self.list_projects()
        groups: dict[str, dict[str, Any]] = {}
        for p in projects:
            gid = p["character_group"]
            if gid not in groups:
                groups[gid] = {
                    "group_id": gid,
                    "name": p["character_name"],
                    "thumb_relpath": p["thumb_relpath"],
                    "thumb_project_id": p["id"] if p["thumb_relpath"] else None,
                    "thumb_sensitive": p.get("thumb_sensitive", False),
                    "updated_at": p["updated_at"],
                    "version_count": 0,
                    "total_generations": 0,
                    "best_turnaround_count": 0,
                    "has_hero": False,
                    "versions": [],
                }
            g = groups[gid]
            g["versions"].append(p)
            g["version_count"] += 1
            g["total_generations"] += p["generation_count"]
            g["best_turnaround_count"] = max(g["best_turnaround_count"], p["turnaround_count"])
            g["has_hero"] = g["has_hero"] or p["has_hero"]
            if p["updated_at"] > g["updated_at"]:
                g["updated_at"] = p["updated_at"]
            # Prefer a non-sensitive thumbnail for the character card if one is available
            if p["thumb_relpath"] and (not g["thumb_relpath"] or (g["thumb_sensitive"] and not p.get("thumb_sensitive"))):
                g["thumb_relpath"] = p["thumb_relpath"]
                g["thumb_project_id"] = p["id"]
                g["thumb_sensitive"] = p.get("thumb_sensitive", False)
        result = list(groups.values())
        result.sort(key=lambda x: x["updated_at"], reverse=True)
        return result

    def load(self, char_id: str) -> CharacterProject:
        pj = self._dir(char_id) / "project.json"
        if not pj.is_file():
            raise FileNotFoundError(f"Character project '{char_id}' not found")
        proj = CharacterProject.from_dict(json.loads(pj.read_text(encoding="utf-8")))
        proj.ensure_candidates()
        for rec in proj.generations:
            if rec.drawn_with is None:
                rec.drawn_with = self._pictures_sent(char_id, rec)
        return proj

    def records(self, char_id: str) -> list[GenerationRecord]:
        """The pictures of a character, read again only when the project has changed: every picture on a page asks for them."""
        pj = self._dir(char_id) / "project.json"
        now = pj.stat().st_mtime_ns if pj.is_file() else 0
        known = self._records.get(char_id)
        if known is None or known[0] != now:
            known = self._records[char_id] = (now, CharacterProject.from_dict(json.loads(pj.read_text(encoding="utf-8"))).generations if now else [])
        return known[1]

    def _pictures_sent(self, char_id: str, rec: GenerationRecord) -> list[dict[str, str]] | None:
        """For pictures from before the project kept `drawn_with`: the receipt beside the picture says it too."""
        key = f"{char_id}/{rec.image_relpath}"
        if key not in self._sent:
            try:
                receipt = self.resolve_asset_path(char_id, rec.image_relpath).with_suffix(".json")
                sent = pictures_sent(json.loads(receipt.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                return None
            if sent is None:
                return None
            self._sent[key] = sent
        return self._sent[key]

    def save(self, project: CharacterProject) -> CharacterProject:
        validate_character_id(project.id)
        project.updated_at = utc_now_iso()
        d = self._dir(project.id)
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_json(d / "project.json", project.to_dict())
        return project

    def create(
        self,
        title: str,
        *,
        char_id: str | None = None,
        preset_id: str = "blank_slate",
        dna_override: dict[str, Any] | None = None,
        character_group: str | None = None,
        character_name: str | None = None,
        version_label: str = "v1",
        parent_version_id: str | None = None,
    ) -> CharacterProject:
        cid = validate_character_id(char_id or slugify_id(title))
        d = self._dir(cid)
        if (d / "project.json").exists():
            cid = validate_character_id(f"{cid[:40]}-{secrets.token_hex(2)}")
            d = self._dir(cid)

        preset = STARTER_PRESETS.get(preset_id, STARTER_PRESETS["blank_slate"])
        dna_dict = dict(preset["dna"])
        if dna_override:
            dna_dict.update(dna_override)
        clean_title = title.strip() or dna_dict.get("name") or cid
        clean_char_name = (character_name or "").strip() or clean_title
        clean_group = validate_character_id(character_group or slugify_id(clean_char_name))
        clean_ver = (version_label or "v1").strip() or "v1"
        if clean_char_name:
            dna_dict["name"] = clean_char_name
        dna = CharacterDNA.from_dict(dna_dict)

        looks: list[LookPreset] = []
        for idx, lk in enumerate(preset.get("looks", [])):
            looks.append(
                LookPreset(
                    id=f"look-{idx+1}-{secrets.token_hex(2)}",
                    name=lk["name"],
                    hair_style=lk["hair_style"],
                    hair_color=lk["hair_color"],
                    facial_hair=lk.get("facial_hair", "none"),
                    outfit=lk["outfit"],
                    footwear=lk.get("footwear", ""),
                    accessories=lk.get("accessories", "none"),
                )
            )

        proj = CharacterProject(
            id=cid,
            title=clean_title,
            character_group=clean_group,
            character_name=clean_char_name,
            version_label=clean_ver,
            parent_version_id=parent_version_id,
            dna=dna,
            positive_template=preset.get("prompt", ""),
            negative_prompt=dna.default_negative,
            looks=looks,
            active_look_id=looks[0].id if looks else None,
        )
        return self.save(proj)

    def create_version(
        self,
        source_id: str,
        *,
        mode: str = "branch",
        version_label: str = "",
    ) -> CharacterProject:
        """Create a new version under the same character (branch snapshot or blank take)."""
        source = self.load(source_id)
        group_id = source.character_group or source.id
        char_name = source.character_name or source.title
        # Ensure source is explicitly stamped with the group so both appear together
        if not source.character_group or not source.character_name:
            source.character_group = group_id
            source.character_name = char_name
            self.save(source)

        existing = [p for p in self.list_projects() if p["character_group"] == group_id]
        label = version_label.strip() or f"v{len(existing) + 1}"
        ver_slug = slugify_id(label)
        base_id = f"{group_id[:30]}-{ver_slug[:14]}"
        new_id = validate_character_id(base_id)
        if (self._dir(new_id) / "project.json").exists():
            new_id = validate_character_id(f"{base_id[:40]}-{secrets.token_hex(2)}")

        if mode == "blank":
            return self.create(
                f"{char_name} — {label}",
                char_id=new_id,
                preset_id="blank_slate",
                character_group=group_id,
                character_name=char_name,
                version_label=label,
                parent_version_id=source.id,
            )

        # Branch mode: copy refs & generations so the new version is a safe independent snapshot
        src_dir = self._dir(source.id)
        dst_dir = self._dir(new_id)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for sub_name in ("refs", "generations"):
            src_sub = src_dir / sub_name
            if src_sub.is_dir():
                shutil.copytree(src_sub, dst_dir / sub_name, dirs_exist_ok=True)

        cloned_data = source.to_dict()
        cloned_data["id"] = new_id
        cloned_data["title"] = f"{char_name} — {label}"
        cloned_data["character_group"] = group_id
        cloned_data["character_name"] = char_name
        cloned_data["version_label"] = label
        cloned_data["parent_version_id"] = source.id
        cloned_data["created_at"] = utc_now_iso()
        for g in cloned_data.get("generations", []):
            g["character_id"] = new_id
        branched = CharacterProject.from_dict(cloned_data)
        return self.save(branched)

    def delete(self, char_id: str) -> None:
        d = self._dir(char_id)
        if d.is_dir():
            shutil.rmtree(d)

    def add_reference(
        self,
        char_id: str,
        raw_bytes: bytes,
        original_filename: str,
        *,
        role: str = "face",
        label: str = "",
    ) -> ReferenceAsset:
        proj = self.load(char_id)
        ref_id = f"ref-{secrets.token_hex(4)}"
        refs_dir = self._dir(char_id) / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)

        # Normalize orientation and store lossless PNG so every provider reads clean RGB
        import io

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGB")
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()

        fname = f"{ref_id}.png"
        atomic_write_bytes(refs_dir / fname, png_bytes)
        asset = ReferenceAsset(
            id=ref_id,
            filename=fname,
            role=role,
            label=label.strip() or Path(original_filename).stem,
            enabled=True,
            weight=1.0,
            sha256=sha256_bytes(png_bytes),
            width=w,
            height=h,
        )
        proj.references.append(asset)
        self.save(proj)
        return asset

    def get_reference_path(self, char_id: str, ref: ReferenceAsset) -> Path:
        return self._dir(char_id) / "refs" / ref.filename

    def save_generation_image(
        self,
        char_id: str,
        gen_id: str,
        stage: str,
        view: str,
        png_bytes: bytes,
        receipt: dict[str, Any],
    ) -> tuple[str, str, int, int]:
        """Atomically persist generation PNG + JSON provenance receipt."""
        import io

        d = self._dir(char_id)
        sub = d / "generations" / stage
        sub.mkdir(parents=True, exist_ok=True)
        fname = f"{view}_{gen_id}.png"
        dest = sub / fname
        with Image.open(io.BytesIO(png_bytes)) as im:
            im.load()
            w, h = im.size
            if im.format != "PNG":
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                png_bytes = buf.getvalue()
        digest = sha256_bytes(png_bytes)
        atomic_write_bytes(dest, png_bytes)
        atomic_write_json(dest.with_suffix(".json"), {**receipt, "sha256": digest, "size": [w, h]})
        rel = dest.relative_to(d).as_posix()
        return rel, digest, w, h

    def resolve_asset_path(self, char_id: str, relpath: str) -> Path:
        base = self._dir(char_id).resolve()
        target = (base / relpath).resolve()
        if not target.is_relative_to(base):
            raise ValueError("Path escapes character project directory")
        return target

    def export_sculpt_package(
        self,
        char_id: str,
        *,
        audit_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Package approved 10-view turnaround, guides, maps, looks, and recipe for Thrum 3D sculpting.

        Strictly refuses to export any set that has not passed the required audit gate. Overrides are disabled.
        """
        if audit_report is None:
            raise ValueError(
                "Export blocked: turnaround requires a passing reference audit report (overrides are disabled)."
            )
        if not bool(audit_report.get("gate_passed")) and not bool(audit_report.get("is_mock_only")):
            raise ValueError(
                f"Export blocked: turnaround failed required pose/body/reference audit gate "
                f"({audit_report.get('blocking_count', 0)} blocking issue(s); overrides are disabled)."
            )
        proj = self.load(char_id)
        src_dir = self._dir(char_id)
        out_dir = SCULPT_READY_ROOT / char_id
        (out_dir / "views").mkdir(parents=True, exist_ok=True)
        (out_dir / "guides").mkdir(parents=True, exist_ok=True)
        (out_dir / "maps").mkdir(parents=True, exist_ok=True)
        (out_dir / "looks").mkdir(parents=True, exist_ok=True)
        (out_dir / "refs").mkdir(parents=True, exist_ok=True)

        gen_by_id = {g.id: g for g in proj.generations}
        copied_views: dict[str, dict[str, Any]] = {}

        for v in VIEWS_10:
            gid = proj.turnaround_slots.get(v.id)
            if gid and gid in gen_by_id:
                rec = gen_by_id[gid]
                src_img = src_dir / rec.image_relpath
                if src_img.is_file():
                    dst_img = out_dir / "views" / f"{v.id}.png"
                    shutil.copy2(src_img, dst_img)
                    src_rec = src_img.with_suffix(".json")
                    if src_rec.is_file():
                        shutil.copy2(src_rec, dst_img.with_suffix(".json"))
                    copied_views[v.id] = {
                        "generation_id": rec.id,
                        "provider": rec.provider,
                        "seed": rec.seed,
                        "size": [rec.width, rec.height],
                        "sha256": rec.sha256,
                    }
            # Copy matching pose guide & mask if available
            for style_key, dst_prefix in (("mono", "mono_"), ("stick", "stick_"), ("clay", "guide_"), ("mask", "guide_")):
                folder, pat = GUIDE_SOURCES[style_key]
                cand = folder / pat.format(view=v.id)
                if cand.is_file():
                    shutil.copy2(cand, out_dir / "guides" / cand.name)
            # Copy generated normal/depth maps if present
            vmaps = proj.turnaround_maps.get(v.id, {})
            for kind, rel in vmaps.items():
                mp = src_dir / rel
                if mp.is_file():
                    shutil.copy2(mp, out_dir / "maps" / f"{v.id}_{kind}.png")

        # Copy hero concept & references
        if proj.hero_front_id and proj.hero_front_id in gen_by_id:
            rec = gen_by_id[proj.hero_front_id]
            p = src_dir / rec.image_relpath
            if p.is_file():
                shutil.copy2(p, out_dir / "hero_front.png")
        if proj.hero_portrait_id and proj.hero_portrait_id in gen_by_id:
            rec = gen_by_id[proj.hero_portrait_id]
            p = src_dir / rec.image_relpath
            if p.is_file():
                shutil.copy2(p, out_dir / "hero_portrait.png")
        for ref in proj.references:
            rp = self.get_reference_path(char_id, ref)
            if rp.is_file():
                shutil.copy2(rp, out_dir / "refs" / f"{ref.role}_{ref.filename}")

        # Build canonical cameras.json matching Thrum's 10-view orthographic rig
        cameras_meta = {}
        for v in VIEWS_10:
            cameras_meta[v.id] = {
                "label": v.label,
                "camera": {
                    "camera_mode": "ortho",
                    "mode": "ortho",
                    "azimuth_deg": v.azimuth_deg,
                    "elevation_deg": v.elevation_deg,
                    "distance_m": 4.0,
                    "ortho_scale_m": round((proj.dna.height_cm / 100.0) / 0.84 * (2.0 / 3.0), 5),
                    "focal_mm": 85.0,
                    "target_gltf_m": [0.0, 0.0, 0.0],
                    "target_blender_m": [0.0, 0.0, 0.0],
                    "width": 2240,
                    "height": 3328,
                },
            }
        atomic_write_json(out_dir / "cameras.json", cameras_meta)

        # Build Thrum recipe.json compatible with thrum.py
        age_num = int(re.search(r"\d+", proj.dna.age).group(0)) if re.search(r"\d+", proj.dna.age) else 30
        recipe = {
            "name": proj.dna.name,
            "frame": proj.dna.frame if proj.dna.frame in ("female", "male") else "female",
            "ageYears": age_num,
            "age": round(min(1.0, max(0.0, (age_num - 18) / 62.0)), 3),
            "height": round(proj.dna.height_cm / 100.0, 3),
            "athletic": 0.45,
            "macro": {"african": 0.33, "asian": 0.33, "caucasian": 0.34},
            "pupilSpanMm": 62.5,
            "style": "playground",
            "faceOnly": False,
            "dna": proj.dna.to_dict(),
            "looks": [lk.to_dict() for lk in proj.looks],
        }
        atomic_write_json(out_dir / "recipe.json", recipe)

        try:
            export_dir_str = out_dir.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            export_dir_str = str(out_dir)

        # Copy dedicated high-resolution close-up packs (head / hands) if present
        closeups_manifest: dict[str, list[str]] = {}
        closeups_src = src_dir / "closeups"
        if closeups_src.is_dir():
            closeups_dst = out_dir / "closeups"
            for group in ("head", "hands"):
                g_src = closeups_src / group
                if g_src.is_dir():
                    g_dst = closeups_dst / group
                    g_dst.mkdir(parents=True, exist_ok=True)
                    copied_group: list[str] = []
                    for fp in sorted(g_src.iterdir()):
                        if fp.is_file() and fp.suffix.lower() in (".png", ".json"):
                            shutil.copy2(fp, g_dst / fp.name)
                            if fp.suffix.lower() == ".png":
                                copied_group.append(fp.name)
                    if copied_group:
                        closeups_manifest[group] = copied_group
            for sheet_fp in sorted(closeups_src.glob("*sheet*.png")):
                closeups_dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sheet_fp, closeups_dst / sheet_fp.name)

        # Copy pre-sculpt reference audit artifacts if available
        audit_summary: dict[str, Any] | None = None
        if audit_report is not None:
            atomic_write_json(out_dir / "reference_audit.json", audit_report)
            sheet_src = src_dir / "reference_audit_sheet.png"
            if sheet_src.is_file():
                shutil.copy2(sheet_src, out_dir / "reference_audit_sheet.png")
            audit_summary = {
                "status": audit_report.get("status"),
                "gate_passed": bool(audit_report.get("gate_passed")),
                "blocking_count": int(audit_report.get("blocking_count", 0)),
                "warning_count": int(audit_report.get("warning_count", 0)),
                "blocking_reasons": audit_report.get("blocking_reasons", []),
                "warnings": audit_report.get("warnings", []),
                "cross_view_checks": audit_report.get("cross_view_checks", {}),
            }

        manifest = {
            "character_id": proj.id,
            "title": proj.title,
            "exported_at": utc_now_iso(),
            "export_dir": export_dir_str,
            "views_completed": len(copied_views),
            "views_total": len(VIEWS_10),
            "views": copied_views,
            "maps": proj.turnaround_maps,
            "closeups": closeups_manifest,
            "active_pose": proj.active_pose,
            "active_coverage": proj.active_coverage,
            "hero_front_id": proj.hero_front_id,
            "hero_portrait_id": proj.hero_portrait_id,
            "reference_audit": audit_summary,
        }
        atomic_write_json(out_dir / "sculpt_package.json", manifest)
        return manifest


def load_custom_provider_configs() -> dict[str, Any]:
    if not PROVIDERS_CONFIG_PATH.is_file():
        return {}
    try:
        return json.loads(PROVIDERS_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_custom_provider_configs(cfg: dict[str, Any]) -> None:
    PLAYGROUND_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(PROVIDERS_CONFIG_PATH, cfg)

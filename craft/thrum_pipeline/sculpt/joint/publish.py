"""Put a finished sculpt in the Sculpt Inspector beside earlier ones: python -m thrum_pipeline.sculpt.joint.publish <ws> --tag v1 --id henrik --name Henrik"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .basewear import style_of
from .cover import cover
from .lock import ORDER
from .model import VIEW_ORDER
from .texture import photograph

ROOT = Path(__file__).resolve().parents[3] / "web" / "public" / "sculpt-inspector"


def depth_picture(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Depth as grey, nearer is lighter, so it can be looked at. The fit reads the raw numbers."""
    m = np.asarray(Image.fromarray(mask if mask.ndim == 2 else mask[..., 0]).resize(z.shape[1::-1], Image.NEAREST)) > 127
    lo, hi = np.nanpercentile(z[m], [0.5, 99.5])
    return np.where(m, 40 + 215 * np.clip((np.nan_to_num(z, nan=-1e9) - lo) / max(hi - lo, 1e-9), 0, 1), 0).astype(np.uint8)


def publish(ws: Path, tag: str, slug: str, name: str, root: Path = ROOT) -> Path:
    """Everything is laid out bare in a temporary folder of the workspace, and only a dressed copy of it reaches the viewer."""
    with tempfile.TemporaryDirectory(dir=ws / tag) as tmp:
        bare = Path(tmp) / f"{slug}_joint_{tag}"
        lay_out(ws, tag, slug, name, bare)
        out = root / bare.name
        with tempfile.TemporaryDirectory(dir=root, prefix=".dressing-") as wait:
            cover(bare, Path(wait) / bare.name, style_of(ws))
            shutil.rmtree(out, ignore_errors=True)
            (Path(wait) / bare.name).rename(out)
    enter(slug, name, tag, root)
    return out


def lay_out(ws: Path, tag: str, slug: str, name: str, out: Path) -> None:
    src, sub = ws / tag, out.name
    (out / "steps").mkdir(parents=True, exist_ok=True)
    (out / "refs").mkdir(exist_ok=True)
    stages = [("base", "Fitted body", "front", src / "base.glb")]
    stages += [(v, f"As in the {v.replace('_', ' ')} photo", v, src / "posed" / v / "sculpt.glb") for v in ORDER if (src / "posed" / v / "sculpt.glb").is_file()]
    stages.append(("sculpt", "In the pose they share", "front", src / "sculpt.glb"))
    for key, _, _, glb in stages:
        shutil.copy2(glb, out / "steps" / f"{key}.glb")
    cams = json.loads((src / "solved_cameras.json").read_text())["views"]
    scores = json.loads((src / "scores.json").read_text())["per_view_pose"]
    views = []
    for i, v in enumerate(VIEW_ORDER):
        shutil.copy2(photograph(ws, v), out / "refs" / f"{v}_photo.png")
        for kind in ("mask", "normal"):
            shutil.copy2(ws / "maps" / f"{v}_{kind}.png", out / "refs" / f"{v}_{kind}.png")
        Image.fromarray(depth_picture(np.load(ws / "maps" / f"{v}_depth.npy"), np.asarray(Image.open(ws / "maps" / f"{v}_mask.png")))).save(out / "refs" / f"{v}_depth.png")
        views.append({
            "view_name": v, "label": v.replace("_", " ").capitalize(), "view_kind": "primary" if i == 0 else "lock", "holdout": False, "camera": cams[v]["camera"],
            "channels": {**{k: f"refs/{v}_{k}.png" for k in ("photo", "mask", "normal", "depth")}, "normal_source": "sapiens2_1b_5b", "depth_source": "sapiens2_5b_pointmap"},
            "diagnostics": {**scores[v], "silhouette": {"iou": scores[v]["iou"], "contour_median_mm": scores[v]["outline_mm_p50"]}, "normal": {"calibrated_normal_deg": scores[v]["normal_deg_p50"]}},
        })
    audits = {f.parent.name: json.loads(f.read_text())["failed_count"] for f in sorted((src / "posed").glob("*/report.json"))}
    manifest = {
        "subject_id": sub, "character_id": slug, "title": f"{name}, joint sculpt {tag}", "scope": "whole_body", "sculpt_glb": "steps/sculpt.glb", "default_stage_idx": 1, "pose_follows_view": len(stages) > 2,
        "lock_audit": {"strict_audit_failures_by_view": audits},
        "views": views,
        "stages": [{"key": k, "label": label, "focus_view": v, "glb": f"steps/{k}.glb"} for k, label, v, _ in stages],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def enter(slug: str, name: str, tag: str, root: Path) -> None:
    """The viewer's list of characters."""
    sub, path = f"{slug}_joint_{tag}", root / "index.json"
    index = json.loads(path.read_text()) if path.is_file() else {"characters": []}
    entry = next((c for c in index["characters"] if c["id"] == slug), None)
    if entry is None:
        entry = {"id": slug, "name": name, "main": None, "experiments": []}
        index["characters"].append(entry)
    item = {"subject_id": sub, "label": f"Joint sculpt {tag}", "scope": "whole_body", "manifest": f"{sub}/manifest.json"}
    # A newer joint sculpt takes the place of the last one; sculpts made another way are left as they are.
    ours = f"{slug}_joint_"
    entry["experiments"] = [e for e in entry.get("experiments", []) if not e["subject_id"].startswith(ours)] + [item]
    if not entry.get("main") or entry["main"]["subject_id"].startswith(ours):
        entry["main"] = item
    path.write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    print(publish(a.workspace, a.tag, a.id, a.name))

"""A workspace for the sculpt from the studio's character sheets, so that `run.py` finds what it needs.

    python -m thrum_pipeline.sculpt.joint.from_sheets ciara workspace/joint/ciara3 [--body RUN] [--show folder]

Sheet 1 shows the whole figure from eight sides and the head from ten, all of one moment, from cameras that are known because the sheet was laid out with them. Its normals, depth
and outlines were read by the studio (`playground/sheets/maps.py`). Here they are only put where the steps of the sculpt look for them:

- `maps/<view>_{mask,normal,depth}` and `cameras.json`: the eight whole figures, each in a frame of its own with one scale for all. There is none from above or below.
- `maps/sharp.json`, `maps/plain/`: the ten heads, three times as large. Each is a picture of its own with a camera of its own, which `stand.py` finds on the sculpt.
- `views/<view>.png`: pictures in which points of face and hands are looked for. `--show` says from which sheet they are cut; without it from the same one.

Only files are copied here; no picture is opened for anybody to see.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
VIEWS = {"front": "front", "front_left": "front_west", "front_right": "front_east", "left": "west", "right": "east", "back_left": "back_west", "back_right": "back_east", "back": "back", "above": "above", "below": "below"}
AZIMUTH = {"front": 0.0, "front_west": 45.0, "front_east": -45.0, "west": 90.0, "east": -90.0, "back_west": 135.0, "back_east": -135.0, "back": 180.0, "above": 0.0, "below": 0.0}
TALL, WIDE = 2496, 1664  # the frame of a whole figure, in pixels
SIDE = 2048  # a head is kept at this size, as every other close-up


def accepted(who: str, sheet: str, run: str = "") -> Path:
    top = ROOT / "workspace/playground" / who / "sheets"
    run = run or json.loads((top / "accepted.json").read_text())[sheet]
    return top / sheet / run


def _put(a: np.ndarray, M: np.ndarray, size: tuple[int, int], fill, k: float) -> np.ndarray:
    """`a` in a frame of its own. Made smaller, it is blurred first, or fine lines would flicker."""
    a = a.astype(np.float32)
    if k < 0.9:
        a = cv2.GaussianBlur(a, (0, 0), 0.45 / k)
    return cv2.warpAffine(a, M, size, flags=cv2.INTER_CUBIC if k > 0.9 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def _normals(path: Path) -> np.ndarray:
    from ..normal_depth import decode_normal_map

    return decode_normal_map(np.asarray(Image.open(path).convert("RGB")), blur_sigma=0.0).astype(np.float32)


def _sheet(show: Path | Image.Image) -> Image.Image:
    return show if isinstance(show, Image.Image) else Image.open(show).convert("RGB")


def figures(run: Path, show: Path | Image.Image, ws: Path, log=print) -> None:
    from ..normal_depth import encode_normal_map

    order = json.loads((run / "order_body.json").read_text())
    fields = [f for f in order["fields"] if f["group"] == "body"]
    maps, sheet = run / "maps/body", _sheet(show)
    for d in ("views", "maps"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    mm = fields[0]["mm_per_px"]
    masks = {f["id"]: np.asarray(Image.open(maps / f"{f['id']}_mask.png").convert("L")) > 127 for f in fields}
    tall = max(int(np.ptp(np.flatnonzero(m.any(1)))) for m in masks.values())
    k = 0.92 * TALL / tall  # the same for all, so that every view has the same scale
    k = min(k, *(0.96 * WIDE / int(np.ptp(np.flatnonzero(m.any(0)))) for m in masks.values()))
    cams, size = {}, (WIDE, TALL)
    for f in fields:
        name = VIEWS[f["id"].split("_", 1)[1]]
        cx, cy = f["cx"] - f["x"], f["cy"] - f["y"]  # where the middle of the clay stands in the field: the drawn figure follows it to some millimetres
        M = np.array([[k, 0, WIDE / 2 - k * (cx + 0.5)], [0, k, TALL / 2 - k * (cy + 0.5)]], np.float32)
        mask = masks[f["id"]]
        on = _put(mask, M, size, 0, k)
        n = _put(_normals(maps / f"{f['id']}_normal.png") * mask[..., None], M, size, 0, k)
        n /= np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))
        z = np.load(maps / f"{f['id']}_depth.npy")
        got = np.isfinite(z)
        share = np.maximum(1e-3, _put(got, M, size, 0, k))
        z = _put(np.where(got, z, 0) / 1000, M, size, 0, k) / share  # metres, as Sapiens says it for a photograph
        Image.fromarray((on > 0.5).astype(np.uint8) * 255).save(ws / "maps" / f"{name}_mask.png")
        Image.fromarray(encode_normal_map(n, mask=on > 0.5)).save(ws / "maps" / f"{name}_normal.png")
        np.save(ws / "maps" / f"{name}_depth.npy", np.where((on > 0.5) & (share > 0.5), z, np.nan)[::2, ::2].astype(np.float32))
        rgb = np.asarray(sheet.crop((f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])))
        Image.fromarray(_put(rgb, M, size, (255, 255, 255), k).clip(0, 255).astype(np.uint8)).save(ws / "views" / f"{name}.png")
        az = AZIMUTH[name]
        cams[name] = {"label": f["label"], "camera": {"azimuth_deg": az, "elevation_deg": 0.0, "ortho_scale_m": WIDE * mm / k / 1000, "camera_mode": "ortho", "mode": "ortho", "distance_m": 4.0, "focal_mm": 85.0,
                                                      "width": WIDE, "height": TALL, "target_blender_m": [0.0, 0.0, 0.0], "target_gltf_m": [0.0, 0.0, 0.0]}}
        assert abs((f["yaw"] - az + 180) % 360 - 180) < 1e-6, f"{f['id']} was not drawn from {az} degrees"
    (ws / "cameras.json").write_text(json.dumps(cams, indent=2))
    log(f"[sheets] {len(fields)} figures at {mm / k:.3f} mm a pixel")


def heads(run: Path, show: Path | Image.Image, ws: Path, log=print) -> None:
    order = json.loads((run / "order_body.json").read_text())
    maps, sheet = run / "maps/body", _sheet(show)
    (ws / "maps/plain").mkdir(parents=True, exist_ok=True)
    (ws / "maps/heads").mkdir(parents=True, exist_ok=True)
    out = {}
    for f in (f for f in order["fields"] if f["group"] == "head"):
        name = VIEWS[f["id"].split("_", 1)[1]]
        key, side = f"head_{name}", max(f["w"], f["h"])
        x0, y0 = (side - f["w"]) / 2, (side - f["h"]) / 2
        k = SIDE / side
        M = np.array([[k, 0, k * x0 + 0.5 * k - 0.5], [0, k, k * y0 + 0.5 * k - 0.5]], np.float32)
        mask = np.asarray(Image.open(maps / f"{f['id']}_mask.png").convert("L")) > 127
        on = _put(mask, M, (SIDE, SIDE), 0, k) > 0.5
        n = _put(_normals(maps / f"{f['id']}_normal.png") * mask[..., None], M, (SIDE, SIDE), 0, k)
        n /= np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))
        picture = ws / "maps/heads" / f"{key}.png"
        rgb = np.asarray(sheet.crop((f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])))
        Image.fromarray(_put(rgb, M, (SIDE, SIDE), (255, 255, 255), k).clip(0, 255).astype(np.uint8)).save(picture)
        rel = picture.relative_to(ROOT).as_posix() if picture.is_relative_to(ROOT) else str(picture)
        np.savez(ws / "maps/plain" / f"{key}.npz", map=np.concatenate([n * on[..., None], on[..., None]], 2).astype(np.float16), stamp=f"{rel}:{picture.stat().st_size}")
        out[key] = {"part": "head", "view": name, "from": rel, "box": [0, 0, SIDE], "inside": [x0 / side, y0 / side, 1 - x0 / side, 1 - y0 / side],
                    "camera": {"yaw": f["yaw"], "pitch": f["pitch"], "roll": 0.0, "mm_per_px": f["mm_per_px"] / k, "stands": False}}
    listed = ws / "maps/sharp.json"
    kept = {a: e for a, e in (json.loads(listed.read_text()) if listed.is_file() else {}).items() if e["part"] != "head"}
    listed.write_text(json.dumps({**out, **kept}, indent=1))
    log(f"[sheets] {len(out)} heads at {next(iter(out.values()))['camera']['mm_per_px']:.3f} mm a pixel")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("who")
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--body", default="", help="a run of sheet 1; without it the accepted one")
    ap.add_argument("--show", type=Path, help="the sheet from which the pictures are cut, laid out like sheet 1")
    a = ap.parse_args()
    run = accepted(a.who, "body", a.body)
    show, ws = a.show or run / "body.png", a.workspace.resolve()
    ws.mkdir(parents=True, exist_ok=True)
    figures(run, show, ws)
    heads(run, show, ws)
    (ws / "snapshot.json").write_text(json.dumps({"source": str(run), "shown": str(show), "made_from": json.loads((run / "run.json").read_text())["made_from"]}, indent=1))


if __name__ == "__main__":
    main()

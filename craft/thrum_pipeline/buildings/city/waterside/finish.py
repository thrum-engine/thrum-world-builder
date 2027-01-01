"""A small shared PBR palette for weathered landing stages and harbour buildings."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ....receipts import sha256_file
from ...surfaces import MATERIALS, generate
from ..geometry import install_palette
from ..harbour.tiles import clay, relief
from .patina import chart, limewash

SOURCES = Path(__file__).resolve().parents[5] / "landscapes/factory/environments/grove/sources"


def patterned_tile():
    """Glazed diamond mosaic for the weathering course under shop windows."""
    y, x = np.indices((128, 512), dtype=np.float32) / 32
    dist = np.abs((x % 1) - 0.5) + np.abs((y % 1) - 0.5)
    edge = np.minimum(abs((x % 1) - 0.5), abs((y % 1) - 0.5))
    colors = np.array([[63, 117, 129], [255, 230, 177], [33, 75, 96], [181, 169, 147]])
    ix = np.where(dist < 0.222, 0, np.where(dist <= 0.453, 1, 2))
    seam = np.maximum(abs((x % 1) - 0.5), abs((y % 1) - 0.5))
    ix[(edge < 0.045) & (dist > 0.267)] = 2
    ix[seam > 0.465] = 3
    return colors[ix].astype("uint8"), relief(0.002 * (ix != 3), (2.35, 0.57))


def maps(directory):
    install_palette()
    MATERIALS.update({
        "Cedar": ("dfac84", 0.79, 0, "wood"),
        "Fir": ("c9946f", 0.75, 0, "wood"),
        "Pitch": ("754e38", 0.84, 0, "wood"),
        "Plank": ("f0c099", 0.72, 0, "wood"),
        "Rope": ("fff0d6", 0.82, 0, "wood"),
        "Patina": ("49706b", 0.57, 0.47, "stone"),
        "Grip": ("68482f", 0.72, 0, "wood"),
        "Signal": ("e25a27", 0.55, 0, "stone"),
        "Opal": ("fff5b0", 0.47, 0, None),
        "Ember": ("ffae69", 0.47, 0, None),
        "Lagoon": ("328579", 0.56, 0, "wood"),
        "Indigo": ("314e86", 0.58, 0, "wood"),
        "Ochre": ("efc77d", 0.87, 0, "lime"),
        "Barrel": ("ffffff", 0.84, 0, "clay"),
        "Burnt": ("d6dddf", 0.84, 0, "clay"),
        "SunTile": ("ffd3a1", 0.84, 0, "clay"),
        "Delft": ("ffffff", 0.39, 0, "mosaic"),
        "Chart": ("ffffff", 0.87, 0, "chart"),
    })
    for wall in ("Peach", "Bath", "Mint", "Stucco"):
        MATERIALS[wall] = (*MATERIALS[wall][:3], "lime")
    generate(directory)
    for kind, paint in (("clay", clay), ("mosaic", patterned_tile), ("chart", chart), ("lime", limewash)):
        for channel, pixels in zip(("color", "normal"), paint(), strict=True):
            Image.fromarray(pixels).save(directory / f"{kind}_{channel}.png")
    source = SOURCES / "drift.png"
    record = json.loads((SOURCES / "rights.json").read_text())["sources"]["drift"]
    if record["decision"] != "approved" or record["sha256"] != sha256_file(source):
        raise ValueError("Unreviewed timber source")
    tile = np.asarray(Image.open(source).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS))
    # Use one neutral board grain across trims, siding and beams. Never bake
    # a camera-dependent shadow or an ambient-light multiplier into the tile.
    neutral = tile.astype(np.float32)
    neutral *= np.array([207, 204, 199]) / np.mean(neutral, axis=(0, 1))
    Image.fromarray(np.uint8(neutral.clip(0, 255))).save(directory / "wood_color.png")
    grain = cv2.resize(tile.mean(2), (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    Image.fromarray(relief(grain * 0.000022, (2.1, 4.8))).save(directory / "wood_normal.png")
    return {"drift": record["sha256"]}


def emission():
    import bpy
    for name, color in (("Opal", (1.0, 0.542, 0.181, 1)), ("Ember", (1, 0.213, 0.036, 1))):
        bs = bpy.data.materials[name].node_tree.nodes["Principled BSDF"]
        bs.inputs["Emission Color"].default_value = color
        bs.inputs["Emission Strength"].default_value = 0.95


def cut_uv(obj):
    """Project each stock cut into the runtime [0,1] UV square, with grain along its run."""
    mesh = obj.data
    layer = mesh.uv_layers.active
    if not layer:
        return
    position = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", position.ravel())
    position += np.array(obj.location)
    count = len(mesh.loops)
    indices = np.empty(count, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    uv = np.empty((count, 2), dtype=np.float32)
    role = obj.name.split(".")[-1]
    normal = np.empty((len(mesh.polygons), 3), dtype=np.float32)
    mesh.polygons.foreach_get("normal", normal.ravel())
    sizes = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    axis = np.repeat(np.argmax(np.abs(normal), axis=1), sizes)
    coords = position[indices]
    if role in {"Tiles", "Dado", "Chart"}:
        # A row of pantiles is the width of one rather than all three roof
        # spans. A mirrored span on the far side still runs towards the ridge.
        for group in np.unique(indices // 8):
            mask = indices // 8 == group
            plane = coords[mask][:, (0, 2 if role == "Dado" else 1)]
            low, high = plane.min(0), plane.max(0)
            plane = (plane - low) / np.maximum(high - low, 0.01)
            if role == "Tiles" and group >= 3:
                plane[:, 1] = 1 - plane[:, 1]
            uv[mask] = plane
        layer.uv.foreach_set("vector", uv.ravel())
        return
    # Keep one coherent projection on a whole plane, including a bevel's
    # large neighbour. An independently fitted triangle would tear the grain.
    for i, axes in enumerate(((1, 2), (0, 2), (0, 1))):
        mask = axis == i
        if not mask.any():
            continue
        a, b = axes
        if i != 2 and role in {"Siding", "Trusses", "Seats", "Nameboard", "Fascia", "Counter", "Boards"}:
            a, b = b, a
        for j, k in enumerate((a, b)):
            values = coords[mask, k]
            low, high = values.min(), values.max()
            uv[mask, j] = 0.5 + (values - (low + high) / 2) / max(1.25, (high - low) * 1.015)
    layer.uv.foreach_set("vector", uv.ravel())

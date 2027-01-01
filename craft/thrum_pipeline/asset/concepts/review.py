"""Keep image comparison and render settings independent from asset generation."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ...receipts import atomic_write_json
from .api import Task
from .worker import run

BACKGROUND = "#202326"


def backed(image, bg=BACKGROUND):
    out = Image.new("RGB", image.size, bg)
    out.paste(image, mask=image.getchannel("A") if "A" in image.getbands() else None)
    return out


def measure(mask, render, edge, folder):
    # Both views must be isolated frontal silhouettes. Keep aspect ratios
    # (anisotropic resizing could make a wrong-height model look perfect).
    def profile(image):
        bounds = image.point(lambda alpha: 255 if alpha >= 128 else 0).getbbox()
        if not bounds:
            raise ValueError("A silhouette is empty")
        return np.asarray(ImageOps.pad(image.crop(bounds), (edge, edge), color=0)) > 127
    a, b = profile(mask), profile(render)
    rgb = np.full((edge, edge, 3), (30, 34, 39), dtype="uint8")
    rgb[a & b] = [176, 184, 181]
    rgb[a & ~b] = [244, 139, 94]
    rgb[~a & b] = [80, 177, 253]
    overlay = Image.fromarray(rgb)
    overlay.save(folder / "silhouette.png")
    return dict(front_iou=round(float(np.sum(a & b) / np.sum(a | b)), 5),
                method="Foreground overlap after centring and uniform scale. No depth or material score.")


def inspect(task: Task, fit: Path, build: Path, out: Path, settings: dict):
    report = run("review", out, build=build, settings=settings)
    size = settings["size"]
    preview = Image.new("RGB", (size * 3, size * 2), BACKGROUND)
    for i, name in enumerate(("front", "oblique", "reverse", "above", "detail", "rake")):
        with Image.open(out / report["views"][name]["file"]) as image:
            preview.paste(backed(image, "#484b4f"), (size * (i % 3), size * (i // 3)))
    preview.save(out / "preview.png")
    rows = [(task.primary, "Source")]
    model = out / "front.png"
    rows.append((model, "Reloaded front"))
    if (fit / "silhouette.png").is_file():
        with Image.open(fit / "silhouette.png") as mask, Image.open(model) as image:
            report["comparison"] = measure(mask.convert("L"), image.getchannel("A"), size, out)
        score = report["comparison"]["front_iou"]
        rows.append((out / "silhouette.png", f"Overlap {score:.1%}"))
    else:
        rows.append((out / "oblique.png", "Oblique"))
    header = max(30, round(.082 * size))
    card = Image.new("RGB", (3 * size, size + header), BACKGROUND)
    paint = ImageDraw.Draw(card)
    font = ImageFont.load_default(size=header // 2)
    for i, (path, label) in enumerate(rows):
        paint.text((i * size + header // 3, header // 5), label, fill="#F2F1EE", font=font)
        with Image.open(path) as image:
            if i == 0 and image.mode == "RGBA" and not np.asarray(image.getchannel("A")).min():
                image = image.crop(image.getchannel("A").getbbox())
            tile = ImageOps.pad(backed(image, "#484b4f"), (size, size), color="#484b4f")
            card.paste(tile, (i * size, header))
    card.save(out / "compare.png")
    atomic_write_json(out / "review.json", report)
    return report

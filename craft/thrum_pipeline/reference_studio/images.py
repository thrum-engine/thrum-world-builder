"""Image intake for nonhuman references. Keep private camera metadata out of locks."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

from ..playground.reference_audit import _srgb_to_linear_Y
from ..receipts import sha256_bytes

MAX_BYTES = 48 * 1024 * 1024
MAX_PIXELS = 50_000_000


def prepare(raw: bytes) -> tuple[bytes, bytes, dict]:
    if len(raw) > MAX_BYTES:
        raise ValueError("Use an image of at most 48 MiB")
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Select one frame before importing")
            if min(image.size) < 64 or max(image.size) > 16000 or image.width * image.height > MAX_PIXELS:
                raise ValueError("Use at least 64 pixels per side and at most 50 megapixels")
            image = ImageOps.exif_transpose(image)
            alpha = image.has_transparency_data
            pixels = image.convert("RGBA" if alpha else "RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Import a single PNG, JPEG or WebP picture") from exc
    pixels.info.clear()
    check = pixels.copy()
    check.thumbnail((512, 512), Image.Resampling.LANCZOS)
    if alpha:
        if check.getchannel("A").getextrema()[1] < 8:
            raise ValueError("The reference is fully transparent")
        check = Image.alpha_composite(Image.new("RGBA", check.size, "white"), check).convert("RGB")
    rgb = np.asarray(check)
    # Share the turnaround audit's linear-light conversion. Body landmarks
    # and white studio backgrounds are inappropriate for landscape sketches.
    luminance = _srgb_to_linear_Y(rgb)
    contrast = float(luminance.std())
    if max(int(np.ptp(rgb[:, :, c])) for c in range(3)) < 3:
        raise ValueError("The reference has no visible detail")
    warnings = []
    if min(pixels.size) < 512:
        warnings.append("Short edge below 512 px")
    if contrast < .02:
        warnings.append("Very low contrast")
    output = io.BytesIO()
    pixels.save(output, format="PNG")
    payload = output.getvalue()
    # Rail thumbnails stay with the draft. A full turnaround of 48 MP
    # captures should decode at most two masters in the comparison window.
    thumbnail = io.BytesIO()
    check.thumbnail((180, 180), Image.Resampling.LANCZOS)
    check.save(thumbnail, format="PNG")
    small = thumbnail.getvalue()
    return payload, small, {
        "width": pixels.width, "height": pixels.height,
        "sha256": sha256_bytes(payload), "source_sha256": sha256_bytes(raw),
        "thumbnail_sha256": sha256_bytes(small),
        "audit": {"linear_mean": round(float(luminance.mean()), 5),
                  "linear_std": round(contrast, 5), "warnings": warnings},
    }

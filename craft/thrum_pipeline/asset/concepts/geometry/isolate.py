"""Single or clustered foregrounds against a studio backdrop."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi


def read_subject(path, crop=None, *, single=True, max_edge=1536):
    with Image.open(path) as image:
        if image.width * image.height > 64_000_000:
            raise ValueError("Provide a reference of at most 64 megapixels.")
        image = ImageOps.exif_transpose(image)
        if crop is not None:
            x, y, w, h = crop
            if min(x, y) < 0 or min(w, h) < 20 or x + w > image.width or y + h > image.height:
                raise ValueError("Keep the full subject crop inside the source image.")
            image = image.crop((x, y, x + w, y + h))
        pixels = list(image.size)
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        rgba = np.asarray(image.convert("RGBA")).astype(np.float32) / 255.0

    rgb, alpha = rgba[..., :3], rgba[..., 3]
    if (alpha < .1).mean() > .025:
        matte = "alpha"
    else:
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        centre = np.median(border, axis=0)
        noise = np.quantile(np.linalg.norm(border - centre, axis=1), .92)
        if noise > .23:
            raise ValueError("Use one isolated subject against transparency or a plain backdrop.")
        # Suppress the weak shadow cast by a subject onto the backdrop.
        distance = np.linalg.norm(rgb - centre, axis=2)
        low = max(.064, float(noise) * 1.5)
        alpha = np.clip((distance - low) / .088, 0, 1)
        matte = "border"
    mask = alpha > .5
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    if not len(sizes) or sizes.max() < 128 or mask.mean() > .965:
        raise ValueError("An isolated subject needs a visible margin and a clear foreground.")
    if single:
        if sizes.max() < .80 * sizes.sum():
            raise ValueError("Multiple subjects. Use crop to select a single isolated subject.")
        keep = labels == (1 + sizes.argmax())
    else:
        keep = np.isin(labels, np.flatnonzero(sizes > sizes.max() * .004) + 1)
    if np.count_nonzero(keep[0]) + np.count_nonzero(keep[-1]) > keep.shape[1] * .18:
        raise ValueError("Uncrop the subject to measure its full silhouette.")
    alpha = alpha * ndi.binary_dilation(keep)
    return rgb, alpha, {"pixels": pixels, "matte": matte, "visible_fraction": round(float(keep.mean()), 5)}


def bounds(mask):
    y, x = np.where(mask)
    return int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1

"""Small copies of large pictures. A casting sheet is 60 MB: a page with twenty of them cannot be looked at, and stepping from one to the next would take seconds.

`small(picture, width)` makes a JPEG once and keeps it in `.small/` beside the picture; `forget(picture)` takes the copies away when the picture goes.
"""

from __future__ import annotations

import threading
from pathlib import Path

from PIL import Image

WIDTHS = (1100, 2752, 5504)  # a card, the panel, the panel zoomed in; above that the picture itself is shown
_one_at_a_time = threading.Lock()  # opened, a picture of 61 megapixels takes 180 MB


def _file(picture: Path, width: int) -> Path:
    return picture.parent / ".small" / f"{picture.name}.{width}.jpg"


def small(picture: Path, width: int) -> Path:
    """The copy that is just wide enough, or the picture itself if it is not wider than that."""
    width = next((w for w in WIDTHS if w >= width), None)
    if width is None or picture.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        return picture
    out = _file(picture, width)
    if out.is_file() and out.stat().st_mtime >= picture.stat().st_mtime:
        return out
    with Image.open(picture) as im:
        if im.width <= width:
            return picture
    with _one_at_a_time:
        if not (out.is_file() and out.stat().st_mtime >= picture.stat().st_mtime):
            make(picture, (width,))
    return out


def make(picture: Path, widths: tuple[int, ...] = WIDTHS) -> None:
    with Image.open(picture) as im:
        rgb = im.convert("RGB")
    for width in sorted((w for w in widths if w < rgb.width), reverse=True):  # each from the next larger one
        rgb = rgb.resize((width, round(rgb.height * width / rgb.width)), Image.LANCZOS, reducing_gap=2.0)
        out = _file(picture, width)
        out.parent.mkdir(exist_ok=True)
        new = out.with_suffix(".new")
        rgb.save(new, "JPEG", quality=92, subsampling=0)
        new.replace(out)


def make_soon(picture: Path) -> None:
    """All copies, in the background: right after a picture was drawn."""

    def work() -> None:
        try:
            with _one_at_a_time:
                make(picture)
        except OSError:
            pass  # taken away again meanwhile

    threading.Thread(target=work, daemon=True).start()


def forget(picture: Path) -> None:
    for p in (picture.parent / ".small").glob(f"{picture.name}.*"):
        p.unlink(missing_ok=True)

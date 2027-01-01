"""Blurs, line filters and Fourier transforms of large pictures: on the graphics card where there is one, by OpenCV and SciPy elsewhere. The numbers are the same to about one in ten thousand."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

import cv2
import numpy as np
from scipy import fft

LEAST = 400_000  # pixels: smaller pictures are not worth the way there and back


@lru_cache(1)
def card():
    try:
        import torch
    except ImportError:
        return None
    return torch.device("cuda") if torch.cuda.is_available() else None


def there(a: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(card())


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.25:
        return a
    r = round(sigma * 4)
    if card() is None or a.shape[0] * a.shape[1] < LEAST or r >= min(a.shape[:2]):
        return cv2.GaussianBlur(a, (0, 0), sigma)
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=card(), dtype=torch.float32) / sigma) ** 2)
        k = k / k.sum()
        v = there(a)
        v = v[None, None] if a.ndim == 2 else v.permute(2, 0, 1)[:, None]
        v = F.conv2d(F.pad(v, (r, r, 0, 0), mode="reflect"), k[None, None, None, :])
        v = F.conv2d(F.pad(v, (0, 0, r, r), mode="reflect"), k[None, None, :, None])
        return (v[0, 0] if a.ndim == 2 else v[:, 0].permute(1, 2, 0)).cpu().numpy()


def even(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """`a` blurred where `w` says it is known."""
    wide = lambda v: v[..., None] if a.ndim == 3 else v
    return blur(a * wide(w), sigma) / wide(np.maximum(blur(w, sigma), 1e-4))


def bank(pictures: tuple[np.ndarray, ...], kernels: list[np.ndarray]) -> Iterator[tuple[np.ndarray, ...]]:
    """Every picture through one kernel after the other."""
    h, w = pictures[0].shape
    r = kernels[0].shape[0] // 2
    if card() is None or h * w < LEAST or r >= min(h, w):
        for k in kernels:
            yield tuple(cv2.filter2D(p, -1, k, borderType=cv2.BORDER_REFLECT_101) for p in pictures)
        return
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        v = F.pad(there(np.stack(pictures))[:, None], (r, r, r, r), mode="reflect")
        for k in kernels:
            out = F.conv2d(v, there(k)[None, None])[:, 0].cpu().numpy()
            yield tuple(out)


def forward(v: np.ndarray, size: tuple[int, int], threads: int = 4) -> np.ndarray:
    if card() is None:
        return fft.rfft2(v, size, workers=threads)
    import torch

    return torch.fft.rfft2(there(v), s=tuple(size)).cpu().numpy()


def backward(c: np.ndarray, size: tuple[int, int], threads: int = 4) -> np.ndarray:
    if card() is None:
        return fft.irfft2(c, size, workers=threads)
    import torch

    return torch.fft.irfft2(torch.from_numpy(np.ascontiguousarray(c, np.complex64)).to(card()), s=tuple(size)).cpu().numpy()

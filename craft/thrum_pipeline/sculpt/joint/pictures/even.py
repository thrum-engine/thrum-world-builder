"""Takes the model's own lattice out of a large picture, before it is decoded. Runs on the rented machine, inside the picture program: pods.py puts this file among its nodes, run.py uses it for
every still.

A large picture comes out of the drawing model with a lattice in it: beyond each line the skin has a different fine texture, up to twice as strong, in squares of about 1050 pixels with straight
edges. It is in the cells of 16 pixels that the model draws, not in the decoder, which knows only tiles of 256 pixels and builds a wall of bricks from larger ones; the same seed gives the same
squares. They measure (longer side - 16) / 4 cells in both directions, as if the model had learned from pictures that were taken in as four tiles to the longer side with sixteen cells shared.

So: along those lines, and only where the picture is smooth, the slow part of the step from cell to cell is replaced by what it is on both sides of the line, and the cells are put together again
from their steps (Poisson). Pores, hairs and marks stay where they are and as they are. The jump of the fine texture across a line falls to a third, to what it is anywhere else on the skin.
"""
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, gaussian_filter1d

CELL, TILES, SHARED = 16, 4, 16
HALF, BESIDE, ALONG = 3, 4, 4.0  # in steps: a line is so wide to each side, so much beside it is asked, and a step counts as slow over so many cells along it


def lines(n: int, longer: int) -> list[int]:
    """Which steps from cell to cell the lattice crosses, on a side of n cells. It is counted from the top left corner, with the same tiles in both directions."""
    step = (longer - SHARED) / TILES
    return [at for k in range(1, TILES) if (at := round(k * step + 1)) < n - 12]


def smooth(rgb: np.ndarray) -> np.ndarray:
    """1 for every cell of a picture (0 to 1) that shows skin, cloth or wall without an edge, a hair or a lash."""
    h, w = (n // CELL for n in rgb.shape[:2])
    light = np.log(np.maximum((rgb[..., :3] @ np.array([.299, .587, .114], np.float32)).clip(0, 1) ** 2.2, 2e-3)).astype(np.float32)
    mean = lambda a: a[:h * CELL, :w * CELL].reshape(h, CELL, w, CELL).mean((1, 3))
    m, fine = mean(light), mean(np.minimum(np.abs(light - gaussian_filter(light, 1.5)), .05))
    return ((np.abs(m - gaussian_filter(m, 2)) < .06) & (fine < .035)).astype(np.float64)


def evened(steps: np.ndarray, at: list[int], on: np.ndarray) -> np.ndarray:
    """steps: from each row of cells to the next. on: which cells are smooth."""
    slow_of = lambda a: gaussian_filter1d(a, ALONG, axis=1)
    both = on[1:] * on[:-1]
    much, new = slow_of(both), steps.copy()
    slow = slow_of(steps * both) / np.maximum(much, 1e-3)
    for c in at:
        a, b = c - HALF, c + HALF + 1
        beside = np.concatenate([slow[max(0, a - BESIDE):a], slow[b:b + BESIDE]]).mean(0)
        new[a:b] -= (slow[a:b] - beside) * np.clip((much[a:b].min(0) - .35) / .3, 0, 1)
    return new


def even(cells: np.ndarray, on: np.ndarray) -> np.ndarray:
    """cells: channels, rows, columns."""
    _, h, w = cells.shape
    down, across = lines(h, max(h, w)), lines(w, max(h, w))
    bend = (2 * np.cos(np.pi * np.arange(h) / h) - 2)[:, None] + (2 * np.cos(np.pi * np.arange(w) / w) - 2)[None]
    bend[0, 0] = 1
    out = np.empty_like(cells, np.float32)
    for c, z in enumerate(cells.astype(np.float64)):
        y, x = evened(np.diff(z, axis=0), down, on), evened(np.diff(z, axis=1).T, across, on.T).T
        flow = np.zeros((h, w))
        flow[:-1] += y
        flow[1:] -= y
        flow[:, :-1] += x
        flow[:, 1:] -= x
        waves = dctn(flow, norm="ortho") / bend
        waves[0, 0] = z.mean() * np.sqrt(h * w)
        out[c] = idctn(waves, norm="ortho")
    return out


class EvenLatent:
    """The node: cells in, cells out. It decodes them once by itself, to see where the picture is smooth."""
    RETURN_TYPES, FUNCTION, CATEGORY = ("LATENT",), "run", "thrum"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    def run(self, samples: dict, vae) -> tuple[dict]:
        import torch
        z = samples["samples"]
        seen = vae.decode(z)
        new = even(z[0, :, 0].float().cpu().numpy(), smooth(seen.reshape(-1, *seen.shape[-3:])[0].float().cpu().numpy()))
        return ({**samples, "samples": torch.from_numpy(new)[None, :, None].to(z)},)


NODE_CLASS_MAPPINGS = {"ThrumEvenLatent": EvenLatent}

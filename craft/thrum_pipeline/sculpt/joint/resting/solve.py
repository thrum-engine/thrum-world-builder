"""Heights that lean the skin the way it leans in the portraits.

Each picture says for every place of the flat head how much steeper the skin should be than the page has it, to the right and up the layout (`ask`), and how much lighter or darker the place is
there than on the page (`light`), of which the page itself knows how it answers to a slope (`answer`). One surface has to explain all of it. It is the smoothest and lowest that does: waves of a
few centimetres are the sculpt's, and nothing here may bend a head.

A fold is also dark because its walls hide each other. No slope says that, and on the side of a face that looks at the lamp it is nearly all there is to see. So beside the surface there is a
second unknown, how much light a place loses. It is the same in all pictures, takes the same of all colours, and only a line (lines.py) may have it: elsewhere it would be freckles."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from ..close.face import CUT, smooth
from .flat import Skin, even
from .lines import along, beside, inside

HANDOVER = 3.0  # mm: of waves this long the pores' relief has half, of longer ones less (close/portrait.py: BROADEST)
BROADEST = 20.0  # mm: waves this long are left to the sculpt by half
MOST = 0.5  # mm, up or down
SURE = 0.08  # how far a slope read by the normal model may be off
FRECKLES, BLUSH, NOISE = 0.05, 0.02, 0.012  # how much of light and shade comes from freckles, from blood and from everything else that no slope explains
DARK = (0.012, 0.15)  # how much light, as a natural logarithm, a place away from all lines may lose, and one in a line
CREST = 3.0  # times harder it is to be lighter than to lose light: the walls of a fold take light away, and hardly anything adds to it
DEEPEST = 0.5  # as a natural logarithm: more no fold of a face at rest loses
ENDS = 3.0  # mm: over this far from where the skin ends it runs out
EVEN = 1.0  # mm over which that changes
CALM = 0.35  # mm: a surface as low as this explains itself; what needs more height has to be seen clearly
STIFF = 0.10  # 1/mm: how much a slope may change over a millimetre before it has to be seen clearly
REACH = 8.0  # mm that the surface runs on, under brows and past the edge of what is seen, until it lies flat


@dataclass
class View:
    name: str
    ask: np.ndarray  # slopes that are missing on the page, to the right and up
    sure: np.ndarray  # 0 to 1
    light: np.ndarray  # what the portrait is lighter by than the page in red, green and blue, natural log
    answer: np.ndarray  # what a slope of 1 to the right, one up, and light lost do to each colour on the page
    lit: np.ndarray  # 0 to 1: how far the light is believed
    paint: np.ndarray  # what freckles, and blood, take of red, green and blue


def fine_part(v: np.ndarray, w: np.ndarray, skin: Skin, broadest: float = BROADEST) -> np.ndarray:
    """What of v changes within a couple of centimetres."""
    return (v - even(v, w + 1e-4, CUT * broadest / float(np.median(skin.mm[w > 0.5])))).astype(np.float32)


def steps(on: np.ndarray, skin: Skin) -> tuple[np.ndarray, list]:
    """Numbers of the unknown heights, and as matrices the slopes to the right and up between each texel and its neighbours, four times: with the neighbour before it or after it, either way."""
    ids = np.full(on.shape, -1, np.int64)
    ids[on] = np.arange(int(on.sum()))
    n = int(on.sum())
    y, x = np.nonzero(on)
    me = ids[on]

    def step(dy: int, dx: int) -> tuple[sparse.csr_matrix, np.ndarray]:
        other = ids[np.clip(y + dy, 0, on.shape[0] - 1), np.clip(x + dx, 0, on.shape[1] - 1)]
        ok = other >= 0
        s = 1.0 if dx > 0 or dy < 0 else -1.0
        return sparse.csr_matrix((np.r_[np.full(ok.sum(), s), np.full(ok.sum(), -s)], (np.r_[me[ok], me[ok]], np.r_[other[ok], me[ok]])), shape=(n, n)), ok

    a, b, c = (sparse.diags(v[on].astype(np.float64)) for v in (1 / skin.right, skin.lean, 1 / skin.up))
    out = []
    for right, up in (((0, 1), (-1, 0)), ((0, -1), (1, 0)), ((0, 1), (1, 0)), ((0, -1), (-1, 0))):
        (R, okr), (U, oku) = step(*right), step(*up)
        sx = a @ R
        out.append((sx, c @ (U - b @ sx), (okr & oku).astype(np.float64)))
    return ids, out


def heights(views: list[View], skin: Skin, line: np.ndarray, way: np.ndarray, say, worn: tuple | None = None, by_light: float = 1.0, rounds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Heights in mm and the logarithm of the light that folds lose, on the same square. line, way: from lines.py. worn: both as the page wore them when the views were taken, which are then part
    of the answer; `ask` counts from the page without them."""
    weight = np.max([v.sure for v in views], 0)
    texel = float(np.median(skin.mm[weight > 0.5]))
    r = int(REACH / texel)
    on = (cv2.dilate((weight > 0.05).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0) & skin.known
    _, ways = steps(on, skin)
    n, k = int(on.sum()), 1 / len(ways)
    by, way = beside(line, way, texel)
    by = cv2.GaussianBlur(by * smooth(inside(weight, texel) / ENDS), (0, 0), 0.5 / texel)
    near = by[on].astype(np.float64)
    laplace = sum(sx.T @ sparse.diags(ok) @ sx + sy.T @ sparse.diags(ok) @ sy for sx, sy, ok in ways) * k
    free = (weight[on]).astype(np.float64)
    low = laplace.T @ laplace * (texel**2 / STIFF**2 * 0.5) + sparse.diags((1 + 8 * (1 - free)) * 0.05 / CALM**2)
    may = 1 / (DARK[0] + (DARK[1] - DARK[0]) * near)
    calm = sparse.identity(n) + laplace * EVEN**2
    slope = lambda h: [sum(s[i] @ h for s in ways) * k for i in (0, 1)]
    before = np.stack([*slope(worn[0][on].astype(np.float64)), worn[1][on].astype(np.float64)]) if worn is not None else np.zeros((3, n))
    data = []
    for v in views:  # near a line, what is seen along all of it counts for each place of it
        l = by[..., None] * 0.95
        mean = lambda a, w: ((1 - l) * a + l * along(a, w, way, texel))[on].astype(np.float64)
        C = np.linalg.inv(FRECKLES**2 * np.outer(v.paint[0], v.paint[0]) + BLUSH**2 * np.outer(v.paint[1], v.paint[1]) + NOISE**2 * np.eye(3))
        J = v.answer[on].astype(np.float64)
        data.append((v.sure[on].astype(np.float64), mean(v.ask, v.sure), by_light * v.lit[on].astype(np.float64) * (1 + 2 * near), J, np.einsum("ncd,ce->nde", J, C), mean(v.light, v.lit) + np.einsum("ncd,dn->nc", J, before), C))
    h, c = (np.zeros(n), np.zeros(n)) if worn is None else (worn[0][on].astype(np.float64), worn[1][on].astype(np.float64))
    left = None
    for turn in range(rounds):
        now = np.stack([*slope(h), c])
        M, b = np.zeros((n, 3, 3)), np.zeros((n, 3))  # what each place says about its two slopes and the light it loses
        # A calm surface is always a little too calm. What it still lacks is asked for once more on top, and after that every fold is as deep as it was seen.
        left = [(0, 0)] * len(data) if turn < 2 else [(p + g - now[:2].T, r + t - np.einsum("ncd,dn->nc", J, now)) for (p, r), (_, g, _, J, _, t, _) in zip(left, data)]
        for (w, g, wl, J, JC, t, C), (p, r) in zip(data, left):
            if turn or worn is not None:  # what one surface cannot explain was read wrongly there
                w = w / (1 + ((now[:2].T - g) ** 2).sum(1) / (3 * SURE) ** 2)
                e = np.einsum("ncd,dn->nc", J, now) - t
                wl = wl / (1 + np.einsum("nc,cd,nd->n", e, C, e) / 12)
            w = w / SURE**2
            M[:, 0, 0] += w
            M[:, 1, 1] += w
            b[:, :2] += w[:, None] * (g + p)
            M += wl[:, None, None] * np.einsum("nde,nef->ndf", JC, J)
            b += wl[:, None] * np.einsum("nde,ne->nd", JC, t + r)
        A, B, rhs = low.copy(), None, np.zeros(2 * n)
        for dx, dy, ok in ways:
            d = lambda i, j: sparse.diags(M[:, i, j] * ok * k)
            A = A + dx.T @ d(0, 0) @ dx + dy.T @ d(1, 1) @ dy + dx.T @ d(0, 1) @ dy + dy.T @ d(1, 0) @ dx
            q = dx.T @ d(0, 2) + dy.T @ d(1, 2)
            B = q if B is None else B + q
            rhs[:n] += dx.T @ (ok * k * b[:, 0]) + dy.T @ (ok * k * b[:, 1])
        rhs[n:] = b[:, 2]
        m2 = sparse.diags(may * np.where(c > 0, CREST, 1.0))
        pale = m2 @ calm @ m2
        A = sparse.bmat([[A, B], [B.T, (pale + pale.T) * 0.5 + sparse.diags(M[:, 2, 2])]], format="csr")
        i = 1 / A.diagonal()
        x, info = cg(A, rhs, x0=np.r_[h, c], rtol=1e-3, maxiter=4000, M=LinearOperator((2 * n, 2 * n), matvec=lambda q: i * q))
        h, c = x[:n], x[n:]
        say(f"round {turn + 1}: heights of {1000 * h.std():.0f} um, light lost in lines {c.min():.2f} to {c.max():.2f}, over {n} places" + (f"; {info} turns were not enough" if info else ""))
    out = np.zeros((2, *on.shape), np.float32)
    out[0][on], out[1][on] = h, DEEPEST * np.tanh(c / DEEPEST)
    return out[0], out[1]


def finer(v: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(v.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)


def handed_over(h: np.ndarray, light: np.ndarray, sure: np.ndarray, skin: Skin, size: int = 2048, cut: float = HANDOVER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heights, light lost and how far they are believed, twice as fine, without the waves that the pores' relief has."""
    up = lambda v: finer(v, size)
    m = float(np.median(skin.mm[sure > 0.5])) * h.shape[0] / size
    broad = lambda v: cv2.GaussianBlur(up(v), (0, 0), CUT * cut / m) if cut else up(v)
    return (MOST * np.tanh(broad(h) / MOST)).astype(np.float32), broad(light).astype(np.float32), smooth(cv2.GaussianBlur(np.clip(up(sure), 0, 1), (0, 0), 1.0 / m) * 1.5 - 0.25)

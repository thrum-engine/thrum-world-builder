"""Somebody who sits is carried by what she sits on. When that is, how high it is, and rows that keep her on it."""

from __future__ import annotations

import json
import subprocess as sp
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

from ....contract import ROOT
from .feet import tidy
from .rig import SIDES, Body
from .solve import D, GROW, Moves, Rows

SOFT = 0.006  # points within about this height of the lowest one share the weight
PRESSED = 1.048  # how high the hip joints are over a board that carries her: about this much of the flesh that is under them with level thighs. How much it is on this body and in these clips, bears() asks
TOUCHES = 0.014  # metres higher than that her flesh meets the board


class Seat:
    def __init__(self, body: Body, m: Moves) -> None:
        self.m, self.body = m, body
        lead = np.array([body.names[i] for i in body.j[np.arange(len(body.v)), body.w.argmax(1)]])
        hip, knee = body.pivot[body.at["LeftUpLeg"], 1], body.pivot[body.at["LeftLeg"], 1]
        # What can meet a seat: buttocks and the upper half of the backs of both thighs.
        back = np.array([n == "Hips" or "UpLeg" in n for n in lead]) & (body.n[:, 2] < -0.25) & (body.v[:, 1] > 0.45 * hip + 0.55 * knee) & (body.v[:, 1] < hip + 0.06)
        i = np.flatnonzero(back)
        i = i[:: max(1, len(i) // 160)]
        self.x, self.j, self.w = m.v[i], m.j[i], m.w[i]
        self.on, self.high, self.at = None, None, None
        self.hips = torch.as_tensor([body.at[s + "UpLeg"] for s in SIDES])
        # The flesh under her hip joints with thighs level.
        sits = torch.zeros(1, m.size, dtype=D)
        for s in SIDES:
            sits[0, m.slot[s + "UpLeg bend"]] = -95 * np.pi / 180
            sits[0, m.slot[s + "Leg bend"]] = 95 * np.pi / 180
        p = m.pose(sits, torch.zeros(len(GROW), dtype=D))
        self.under = PRESSED * float(self.joints(p)[0] - self._low(p)[0][0])  # metres from the board to her hip joints

    def find(self, p: dict, fps: float) -> dict:
        """In which pictures she sits. In the middle of it thighs are level and hips still, which gives the height of the seat; it begins and ends where her flesh meets
        the seat and lets go of it, and not where the hips start to move: whoever gets up leans forward first."""
        at, P = self.body.at, p["P"].numpy()
        hip, knee = (np.mean([P[:, at[s + b], 1] for s in SIDES], 0) for b in ("UpLeg", "Leg"))
        long = np.linalg.norm(self.body.pivot[at["LeftUpLeg"]] - self.body.pivot[at["LeftLeg"]])
        speed = np.linalg.norm(np.gradient(gaussian_filter1d(P[:, at["Hips"]], max(0.5, 0.06 * fps), axis=0), 1 / fps, axis=0), axis=1)
        on = tidy(((hip - knee < 0.42 * long) & (speed < 0.10))[:, None], int(0.4 * fps), int(0.5 * fps))[:, 0]
        if not on.any():
            self.on = None
            return {}
        up = self.joints(p)
        self.high = float(np.median(up[on])) - self.under
        pressed = up < self.high + self.under + TOUCHES
        self.on = on.copy()
        for a, b in zip(np.flatnonzero(np.diff(np.r_[0, on.astype(int)]) == 1), np.flatnonzero(np.diff(np.r_[on.astype(int), 0]) == -1)):
            while a > 0 and pressed[a - 1]:
                a -= 1
            while b < len(on) - 1 and pressed[b + 1]:
                b += 1
            self.on[a : b + 1] = True
        on = self.on
        return {"sits": f"{np.flatnonzero(on)[0]}-{np.flatnonzero(on)[-1] + 1}", "seat_m": round(self.high, 3)}

    def joints(self, p: dict) -> np.ndarray:
        """How high the middle between her hip joints is, picture by picture. That, and not her lowest flesh, says how high she sits: thighs that slope down to the knees hang lower than any seat."""
        return p["P"][:, self.hips, 1].mean(1).numpy()

    def _low(self, p: dict, slopes: bool = False):
        F, N = len(p["P"]), len(self.x)
        e = lambda a: a[None].expand(F, *a.shape)
        X, J, dg = self.m.rows(p, torch.arange(F)[:, None].expand(-1, N), e(self.x), e(self.j), e(self.w))
        s = torch.softmax(-X[..., 1] / SOFT, 1)
        y = (s * X[..., 1]).sum(1)
        return (y.numpy(),) if not slopes else (X, J, dg, s, y)

    def carried(self, fps: float, more: float = 0.0) -> np.ndarray | None:
        """How much of her weight the seat has, picture by picture: it comes within the third of a second after she touches it, and has gone when she leaves it. `more`
        begins earlier and ends later, in seconds."""
        if self.on is None:
            return None
        if more:
            x = np.convolve(self.on, np.ones(2 * int(more * fps) + 1), "same")
            return (x > 0).astype(float)
        n = max(1, int(0.16 * fps))
        k = np.hanning(2 * n + 3)[1:-1]
        x = np.pad(minimum_filter1d(self.on.astype(float), 2 * n + 1, mode="nearest"), n, mode="edge")
        return np.convolve(x, k / k.sum(), "valid")

    def back(self, R: Rows, th: torch.Tensor, fps: float, weight: float = 1.0) -> None:
        """Whoever sits with nothing to lean on lets the pelvis tip backward under a rounded back. Seen from the front a hollow back over a pelvis that is tipped forward
        makes the same picture, and nobody sits like that."""
        if self.on is None:
            return
        has = torch.as_tensor(self.carried(fps), dtype=D)[:, None]
        A = torch.zeros(4, self.m.size, dtype=D)
        for i, bone in enumerate(("Spine", "Spine1", "Spine2")):
            A[i, self.m.slot[bone + " x"]] = A[3, self.m.slot[bone + " x"]] = 1
        mean, wide = (torch.tensor(q, dtype=D) * np.pi / 180 for q in ((7.0, 5.0, 3.0, 15.0), (6.0, 6.0, 6.0, 5.0)))
        R.add("seat", th @ A.T - mean, A[None].expand(len(th), -1, -1), weight * has / wide**2)

    def block(self, p: dict, tall: float) -> dict:
        """What a page puts under her: how high, and where, so that it carries her and stands clear of her legs, while she sits and while she stands. Metres, she looks along +z."""
        on = np.flatnonzero(self.on)
        x, _ = self.m.skin({k: v[torch.as_tensor(on[:: max(1, len(on) // 12)])] if isinstance(v, torch.Tensor) and len(v) == len(self.on) else v for k, v in p.items() if k in ("G", "P", "grow")})
        lead = np.array([self.body.names[i] for i in self.body.j[np.arange(len(self.body.v)), self.body.w.argmax(1)]])
        shin = x[:, torch.as_tensor(np.flatnonzero(np.char.endswith(lead.astype(str), "Leg") & ~np.char.endswith(lead.astype(str), "UpLeg")))].numpy()
        low = shin[..., 1] < tall - 0.02
        front = float(shin[..., 2][low].min()) - 0.015
        up = np.flatnonzero(p["P"][:, self.body.at["Hips"], 1].numpy() > tall + 0.28)[::6]
        if len(up):
            legs = np.flatnonzero(np.char.find(lead.astype(str), "Leg") >= 0)
            y, _ = self.m.skin({k: v[torch.as_tensor(up)] if isinstance(v, torch.Tensor) and len(v) == len(self.on) else v for k, v in p.items() if k in ("G", "P", "grow")})
            y = y[:, torch.as_tensor(legs)].numpy()
            front = min(front, float(y[..., 2][(y[..., 1] > tall - 0.05) & (y[..., 1] < tall + 0.005)].min()) - 0.015)
        sit = x[:, torch.as_tensor(np.flatnonzero(lead == "Hips"))].numpy()
        return {"high": round(tall, 4), "front": round(front, 4), "x": round(float(sit[..., 0].mean()), 4), "wide": 0.50, "deep": round(max(0.40, front - float(sit[..., 2].min()) + 0.06), 3)}

    def rows(self, R: Rows, p: dict, fps: float, weight: float, shared: int, S: dict | None = None) -> dict:
        if self.on is None:
            return {}
        F, m = len(p["P"]), self.m
        X, J, dg = m.rows(p, torch.arange(F)[:, None].expand(-1, 2), m.pivot[self.hips][None].expand(F, -1, -1), self.hips[None, :, None].expand(F, -1, 1), torch.ones(F, 2, 1, dtype=D))
        has = self.carried(fps)
        full = np.flatnonzero(has > 0.98)
        on, k = torch.as_tensor(has, dtype=D), weight * 24 / fps
        # On the seat, and nowhere below its top while she is above it.
        r = X[..., 1].mean(1) - self.high - self.under
        Js = torch.zeros(F, 1, shared, dtype=D)
        if S:
            Js[..., S["grow"]] = dg.mean(1)[..., 1][:, None]
        under = (r < 0).to(D) * (1 - on)
        R.add("seat", r[:, None], J[..., 1].mean(1)[:, None], (k * (on**2 / 0.004**2 + under / 0.02**2))[:, None], Js)
        # A board is level, and she sits on both halves of herself.
        R.add("seat", (X[:, 0, 1] - X[:, 1, 1])[:, None], (J[:, 0, :, 1] - J[:, 1, :, 1])[:, None], (k * on**2 / 0.003**2)[:, None], torch.zeros(F, 1, shared, dtype=D))
        if not len(full):
            return {}
        # And it does not slide on it.
        b, e = full[0], full[-1] + 1
        C, A = X[b:e].mean(1)[:, [0, 2]], J[b:e].mean(1)[..., [0, 2]].transpose(1, 2)
        R.add("seat", C - C.mean(0), A, torch.full((e - b, 2), k / 0.006**2, dtype=D), torch.zeros(e - b, 2, shared, dtype=D), slice(int(b), int(e)))
        self.at = C.mean(0).numpy()
        return {"seat_mm": round(float((r * on).abs().sum() / on.sum() * 1000), 1)}


def bears(who: str, rows: list[dict], home: Path, log=print) -> None:
    """The board under the clips of a chair, as high as it has to be to bear what a seat bears. How flesh gives way only the soft body knows: it lays her on the board and weighs
    her (web/lab/softbody/check.mjs), and a millimetre is a tenth of her weight. Whoever has no soft body yet keeps the first guess, and gets the right height when `show` runs after it."""
    sits = [r for r in rows if r.get("seat")]
    if not sits:
        return
    with tempfile.TemporaryDirectory() as d:
        ask = Path(d) / "rows.json"
        ask.write_text(json.dumps(sits))
        try:
            said = json.loads(sp.run(["node", str(ROOT / "web/lab/motion/tools/seat.mjs"), who, str(home / who), str(ask)], capture_output=True, text=True, check=True).stdout.splitlines()[-1])
        except (OSError, sp.CalledProcessError, IndexError, ValueError) as e:
            said = log(f"[seat] nobody could weigh {who} on her seat, so its height stays a guess: {getattr(e, 'stderr', '') or e}")
    if said:
        for r in sits:
            r["seat"]["high"] = round(r["seat"]["high"] - said["higher"] / 1000, 4)
        log(f"[seat] the board bore {said['share']:.2f} of the weight of {who}: it goes {'down' if said['higher'] > 0 else 'up'} by {abs(said['higher']):.1f} mm to {sits[0]['seat']['high']} m")

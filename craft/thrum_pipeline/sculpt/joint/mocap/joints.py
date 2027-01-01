"""How far a person's joints go. One table for everybody: the solver keeps every film and every clip within it, and the check looks at what the page shows with
the same numbers. A film from one side leaves much open; what no joint can do is no answer.

Every line is a joint, an axis that is turned about, and how far it goes each way, in degrees from the pose the body was sculpted in (standing, arms a little
off, feet flat). Axes are named by what they do and mirrored for the right side. Values are those of healthy grown-ups with a few degrees to spare."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .rig import SIDES, Body, unit
from .solve import ROOT_SIZE

D = torch.float64
RAD = np.pi / 180
X, Y, Z = np.eye(3)
# joint → what it does: (low, high). `*` stands for either side. A name on the left of a line is the direction that counts as positive.
TABLE: dict[str, dict[str, tuple[float, float]]] = {
    "Spine": {"forward": (-15, 32), "turned": (-15, 15), "to the side": (-15, 15)},
    "Spine1": {"forward": (-15, 32), "turned": (-15, 15), "to the side": (-15, 15)},
    "Spine2": {"forward": (-15, 32), "turned": (-15, 15), "to the side": (-15, 15)},
    "Neck": {"forward": (-28, 32), "turned": (-35, 35), "to the side": (-22, 22)},
    "Head": {"forward": (-28, 28), "turned": (-38, 38), "to the side": (-20, 20)},
    "*Shoulder": {"up": (-8, 40), "back": (-26, 22), "rolled": (-12, 12)},
    "*Hand": {"to the palm": (-72, 80), "to the thumb": (-40, 25), "rolled": (-14, 14)},
    "*Foot": {"down": (-42, 55), "outward": (-30, 35), "on its inner edge": (-35, 22)},
}
CALLED = {"Spine": "lower back", "Spine1": "back", "Spine2": "chest", "Neck": "neck", "Head": "head", "Shoulder": "collar bone", "Hand": "wrist", "Foot": "ankle"}


def axis(body: Body, bone: str, does: str) -> np.ndarray:
    """The axis, in the pose at rest, about which a positive turn does what the table says."""
    side = next((s for s in SIDES if bone.startswith(s)), "")
    k, part = (-1 if side == "Right" else 1), bone[len(side) :]  # the left side is at +x, she looks along +z
    if part == "Hand":
        palm, across, along = body.axes[side + "palm"]
        toward = np.cross(across, along)  # which way fingers go when the hand is turned about the knuckles' line
        if does == "to the palm":
            return across * np.sign(toward @ palm)
        if does == "to the thumb":
            return palm * np.sign(np.cross(palm, along) @ across)  # `across` points from the little finger to the forefinger
        return along
    return {
        "forward": X, "turned": Y, "to the side": Z,
        "up": k * Z, "back": k * Y, "rolled": X,
        "down": X, "outward": k * Y, "on its inner edge": k * Z,
    }[does]


def lines(body: Body) -> list[tuple[str, str, np.ndarray, float, float]]:
    """The table for this body: bone, what it does, axis, and the two limits in radians."""
    out = []
    for joint, does in TABLE.items():
        for s in SIDES if joint[0] == "*" else ("",):
            bone = s + joint.lstrip("*")
            out += [(bone, what, axis(body, bone, what), a * RAD, b * RAD) for what, (a, b) in does.items()]
    return out


class Limits:
    """The table as rows of the solver, whose unknowns of these joints are the three parts of one turn."""

    def __init__(self, m) -> None:
        rows = lines(m.body)
        A = np.zeros((len(rows), m.size))
        for i, (bone, _, ax, _, _) in enumerate(rows):
            k = ROOT_SIZE + m.body.slots[bone].start
            A[i, k : k + 3] = ax
        self.A, self.low, self.high = torch.as_tensor(A, dtype=D), *(torch.tensor([r[c] for r in rows], dtype=D) for c in (3, 4))

    def rows(self, R, th: torch.Tensor, wide: float) -> None:
        """Whatever is beyond comes back; `wide` in radians is how strictly."""
        v = th @ self.A.T
        over = v - torch.minimum(torch.maximum(v, self.low), self.high)
        on = (over != 0).any(0)
        if on.any():
            R.add("limit", over[:, on], self.A[on][None].expand(len(th), -1, -1), (over[:, on] != 0).to(D) / wide**2)


class Extension:
    """Full extension in the thigh's own plane, with the rig's resting bend.

    The shin swings about two transverse axes before it twists. Compute the
    sagittal component of the rotated shin exactly at each measured side bend.
    This keeps the limit independent of the subject's leg lengths and stance.
    """
    def __init__(self, m):
        from .bounds import Lower
        self.bend = [m.slot[s+"Leg bend"] for s in SIDES]
        self.side = [m.slot[s+"Leg side"] for s in SIDES]
        self.lower = Lower(self.bend)
        plane = []
        for s in SIDES:
            x, _, thigh = m.body.axes[s+"UpLeg"]
            plane.append(m.body.axes[s+"Leg"] @ np.cross(x, thigh))
        self.plane = torch.tensor(np.asarray(plane).T, dtype=D)

    def limit(self, th):
        side = th[:, self.side]
        a, b, c = self.plane
        # The forward projection, divided by sin(r)/r, is
        # c * r * cot(r) + a * side - b * bend. Near extension r is small.
        bend = (c + a * side) / b
        for _ in range(3):
            r = torch.sqrt(bend**2 + side**2).clamp_min(1.e-9)
            bend = (c * r / torch.tan(r) + a * side) / b
        return bend

    def step(self, th):
        return dict(lower=self.lower, minimum=self.limit(th)-th[:, self.bend])


class Knees:
    """No knee falls far inward of the line from hip to ankle, nor bows far out of it, seen from where hips and foot face. A film from the side shows nothing of that."""

    INWARD, OUTWARD = 4.0 * RAD, 14.0 * RAD  # beyond what the body has at rest

    def __init__(self, m) -> None:
        self.m, self.hips, self.legs = m, m.body.at["Hips"], []
        for s, k in zip(SIDES, (-1.0, 1.0)):  # which way along her left is inward
            j = [m.body.at[s + n] for n in ("UpLeg", "Leg", "Foot")]
            H, K, A = (m.body.pivot[i] for i in j)
            a, b = np.linalg.norm(K - H), np.linalg.norm(A - K)
            share = a / (a + b)
            self.legs.append((torch.tensor(j), k, torch.tensor([share - 1, 1.0, -share], dtype=D), float(k * ((K - H) - share * (A - H))[0]), a * b / (a + b)))

    def rows(self, R, p: dict, wide: float) -> float:
        """`wide` in metres is how strictly. Says how far the worst knee is over its limit, in degrees."""
        F, worst = len(p["P"]), 0.0
        for j, k, w, rest, long in self.legs:
            X, J, _ = self.m.rows(p, torch.arange(F)[:, None].expand(-1, 3), self.m.pivot[j][None].expand(F, -1, -1), j[None, :, None].expand(F, -1, 1), torch.ones(F, 3, 1, dtype=D))
            f = p["G"][:, self.hips, :, 2] + p["G"][:, j[2], :, 2]
            left = torch.stack([f[:, 2], torch.zeros(F, dtype=D), -f[:, 0]], 1)
            left = k * left / left.norm(dim=1, keepdim=True).clamp_min(0.2)
            off = torch.einsum("n,fnc,fc->f", w, X, left) - rest
            over = off - off.clamp(-self.OUTWARD * long, self.INWARD * long)
            worst = max(worst, float(over.abs().max()) / long / RAD)
            if (over != 0).any():
                R.add("knees", over[:, None], torch.einsum("n,fnkc,fc->fk", w, J, left)[:, None], ((over != 0).to(D) / wide**2)[:, None])
        return worst


class Fingers:
    """The fingers of one hand lie side by side. Their skin gives way a little, their bones do not run through each other. A thumb lies on the fingers of a fist or meets a finger tip, and not inside it."""

    PAIRS = (("Index", "Middle"), ("Middle", "Ring"), ("Ring", "Pinky"))
    NEAR = 0.97  # of the two radii together, between the middle lines
    THUMB = 0.001  # metres between the skin of a thumb and that of a finger

    def __init__(self, body: Body, steps: int = 9) -> None:
        self.body, self.t, self.rows_of = body, np.linspace(0, 1, steps), []
        lead = np.array(body.names)[body.j[np.arange(len(body.v)), body.w.argmax(1)]]
        thick = {}
        for s in SIDES:
            across = body.axes[s + "palm"][1]
            for f in ("Index", "Middle", "Ring", "Pinky"):
                a, b = (body.pivot[body.at[f"{s}Hand{f}{k}"]] for k in (3, 4))
                along = unit(b - a)
                q = body.v[lead == f"{s}Hand{f}3"]
                thick[s + f] = float(np.ptp(q @ unit(across - (across @ along) * along)))
        self.pairs = [(s, a, b, np.full((3, 3), 0.5 * (thick[s + a] + thick[s + b]))) for s in SIDES for a, b in self.PAIRS]

        def round_(s: str, f: str) -> np.ndarray:
            """How thick each bone of a finger is with its flesh, from its middle line out."""
            out = []
            for k in (1, 2, 3):
                a, b = (body.pivot[body.at[f"{s}Hand{f}{q}"]] for q in (k, k + 1))
                q, along = body.v[lead == f"{s}Hand{f}{k}"] - a, unit(b - a)
                t = q @ along / np.linalg.norm(b - a)
                out.append(np.median(np.linalg.norm(q - (q @ along)[:, None] * along, axis=1)[(t > 0.15) & (t < 0.85)]))
            return np.array(out)

        for s in SIDES:  # the thumb's first bone lies in the palm and has nothing to do with this
            for f in ("Index", "Middle", "Ring"):
                both = round_(s, "Thumb")[:, None] + round_(s, f) + self.THUMB
                both[0] = 0
                self.pairs.append((s, "Thumb", f, both / self.NEAR))

    def bones(self, s: str, f: str) -> list[int]:
        return [self.body.at[f"{s}Hand{f}{k}"] for k in (1, 2, 3, 4)]

    def between(self, P: np.ndarray):
        """For every pair: how near they may come (3, 3), how near each of three bones of one comes to each of three of the other (F, 3, 3), and where on both."""
        for s, a, b, wide in self.pairs:
            A, B = (P[:, self.bones(s, f)] for f in (a, b))
            on = lambda X: X[:, :-1, None] + self.t[None, None, :, None] * (X[:, 1:] - X[:, :-1])[:, :, None]  # F 3 n 3
            d = np.linalg.norm(on(A)[:, :, None, :, None] - on(B)[:, None, :, None, :], axis=-1).reshape(len(P), 3, 3, -1)
            i = d.argmin(-1)
            yield s, a, b, wide, d.min(-1), self.t[i // len(self.t)], self.t[i % len(self.t)]

    def rows(self, R, m, p: dict, wide: float) -> float:
        """Neighbours that are too near go apart, by their own joints only; `wide` in metres is how strictly. Says how near the nearest are, in millimetres."""
        P, least = p["P"].numpy(), 1.0
        for s, a, b, thick, d, ta, tb in self.between(P):
            near = self.NEAR * thick
            least = min(least, float(d.min())) if a != "Thumb" else least
            for i, k in zip(*np.nonzero((d < near).any(0))):
                f = np.flatnonzero(d[:, i, k] < near[i, k])
                ff, one = torch.as_tensor(f)[:, None], torch.ones(len(f), 1, 1, dtype=D)
                ends = []
                for finger, bone, t in ((a, i, ta), (b, k, tb)):
                    q = self.bones(s, finger)
                    x = self.body.pivot[q[bone]] + t[f, i, k][:, None] * (self.body.pivot[q[bone + 1]] - self.body.pivot[q[bone]])
                    ends.append(m.rows(p, ff, torch.as_tensor(x, dtype=D)[:, None], torch.full((len(f), 1, 1), q[bone]), one)[:2])
                v = (ends[0][0] - ends[1][0])[:, 0]
                if a == "Thumb":
                    u = v
                else:
                    side = p["G"][f, self.body.at[s + "Hand"]] @ torch.as_tensor(self.body.axes[s + "palm"][1], dtype=D)  # from the little finger to the forefinger
                    u = v + 0.3 * near[i, k] * side
                u = u / u.norm(dim=1, keepdim=True)
                own = torch.zeros(ends[0][1].shape[2], dtype=D)
                own[[n for name, n in m.slot.items() if name.startswith((s + a, s + b))]] = 1
                J = torch.einsum("fkc,fc->fk", (ends[0][1] - ends[1][1])[:, 0], u) * own
                R.add("fingers apart", ((v * u).sum(1) - near[i, k]).clamp(max=0)[:, None], J[:, None], torch.full((len(f), 1), wide**-2, dtype=D), None, torch.as_tensor(f))
        return 1000 * least


def beyond(body: Body, turns: dict[str, np.ndarray], spare: float = 4.0) -> list[tuple[str, np.ndarray]]:
    """What a trace of the page does that no joint can: for each line of the table by how many degrees it is over, picture by picture. `turns` has the turn of each bone (F, 4)."""
    out = []
    held = {}
    for bone, what, ax, low, high in lines(body):
        if bone not in held:
            up = body.names[body.parent[body.at[bone]]]
            held[bone] = np.degrees((Rotation.from_quat(turns[up]).inv() * Rotation.from_quat(turns[bone])).as_rotvec())
        a = held[bone] @ ax
        over = np.maximum(a - np.degrees(high), np.degrees(low) - a) - spare
        side = next((s for s in SIDES if bone.startswith(s)), "")
        name = f"{side.lower()} {CALLED[bone[len(side):]]}".strip()
        out.append((f"{name} {{:.0f}}° {what}", np.where(over > 0, a, np.nan), over))
    return out

"""Distance from a sculpt to the true rendered body, in millimetres: python scripts/score_sculpt_benchmark.py workspace/joint/bench/heavy v1

The sculpt is first moved, turned and scaled as a whole onto the truth, since ten photographs do not fix where the figure stands.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thrum_pipeline.sculpt.joint.detail import Fine, pose_fine
from thrum_pipeline.sculpt.joint.fit import State, pose_body, view_rotvec
from thrum_pipeline.sculpt.joint.model import Skin


def distance(v: np.ndarray, w: np.ndarray, truth: trimesh.Trimesh, rounds: int = 25):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    # A dense cloud with normals stands in for exact point-to-triangle distance; the plane distance removes the sampling error.
    p, f = trimesh.sample.sample_surface(truth, 1_500_000, seed=0)
    n = truth.face_normals[f]
    tree = cKDTree(p)
    pick = rng.choice(len(v), min(30000, int((w > 0).sum())), replace=False, p=w / w.sum())
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    for _ in range(rounds):
        x = s * v[pick] @ R.T + t
        d, j = tree.query(x)
        k = d < max(0.02, np.percentile(d, 85))
        a, b = x[k], p[j[k]]
        e = ((b - a) * n[j[k]]).sum(1)
        J = np.concatenate([np.cross(a, n[j[k]]), n[j[k]], (a * n[j[k]]).sum(1)[:, None]], 1)
        q = np.linalg.lstsq(J, e, rcond=None)[0]
        dR = trimesh.transformations.rotation_matrix(np.linalg.norm(q[:3]) + 1e-15, q[:3] + 1e-15)[:3, :3]
        s, R, t = s * (1 + q[6]), dR @ R, (1 + q[6]) * dR @ t + q[3:6]
    x = s * v @ R.T + t
    d, j = tree.query(x)
    plane = np.abs(((x - p[j]) * n[j]).sum(1))
    return np.where(d < 0.004, plane, d) * 1000, x, s


def main() -> None:
    ws, tag = Path(sys.argv[1]), sys.argv[2]
    m = np.load(ws / "truth" / "mesh.npz")
    truth = trimesh.Trimesh(m["v"], m["tris"], process=False)
    skin = Skin()
    fine = None
    for step in ("body", "surface", "detail"):
        p = ws / tag / ("surface.npz" if step == "detail" else f"{step}.npz")
        if not p.is_file() or (step == "detail" and not (ws / tag / "detail_rest.npy").is_file()):
            continue
        st = State.load(p)
        groups = {k: skin.groups[k] > 0.5 for k in ("head",) if k in skin.groups}
        rest, j = skin.rest(st.beta)
        if step == "detail":
            fine = Fine(skin)
            v = pose_fine(skin, fine, st, np.load(ws / tag / "detail_rest.npy"), 0)
            pick = lambda a: fine.P @ a.astype(np.float64) > 0.5
        else:
            v = pose_body(skin, st, rest + st.offset, j, view_rotvec(skin, st, 0))[0].numpy().astype(np.float64)
            pick = lambda a: a
        z = rest.numpy()
        out = pick(~skin.cavity)
        hands, feet = pick(skin.hands), pick(z[:, 1] < np.percentile(z[:, 1], 2) + 0.09)
        head = pick(z[:, 1] > z[:, 1].max() - 0.24)
        d, _, s = distance(v, (out & ~hands).astype(float), truth)
        rest_ = out & ~hands & ~feet & ~head
        row = "  ".join(f"{n} {np.median(d[k & out]):.2f}/{np.percentile(d[k & out], 95):.2f}" for n, k in (("body", rest_), ("head", head), ("hands", hands), ("feet", feet)))
        print(f"{ws.name} {tag} {step:8s} mm p50/p95: {row}  scale {s:.4f}", flush=True)


if __name__ == "__main__":
    main()

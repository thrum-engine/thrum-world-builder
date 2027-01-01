"""How far a sculpted head is from the true one, in millimetres, for a rendered body whose shape is known.

    python scripts/score_head_benchmark.py workspace/joint/bench_close/heavy h7:toes_rest.npy h7:refined_rest.npy
"""

import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_sculpt_benchmark import distance
from thrum_pipeline.sculpt.joint.closeup import bones
from thrum_pipeline.sculpt.joint.detail import Fine, pose_fine
from thrum_pipeline.sculpt.joint.fit import State
from thrum_pipeline.sculpt.joint.model import Skin
from thrum_pipeline.sculpt.sparse_multires import compute_vertex_normals


def main() -> None:
    ws = Path(sys.argv[1])
    m = np.load(ws / "truth" / "mesh.npz")
    truth = trimesh.Trimesh(m["v"], m["tris"], process=False)
    skin = Skin()
    fine = Fine(skin)
    f = lambda a: np.asarray(fine.P @ np.asarray(a).astype(float))
    head = (f(bones(skin, "head")) > 0.6) & (f(skin.cavity) < 0.05) & (f(skin.groups["eyes"]) < 0.05)
    ear = f(skin.groups["ears"]) > 0.3
    v0 = f(skin.v0.numpy())
    middle = v0[head & ~ear].mean(0)
    face = head & ~ear & (v0[:, 2] > middle[2] + 0.02) & (v0[:, 1] < middle[1] + 0.045)
    area = np.asarray(abs(fine.G).T @ np.linalg.norm(v0[fine.i] - v0[fine.j], axis=1) ** 2).ravel()
    for item in sys.argv[2:]:
        tag, name = item.split(":")
        st = State.load(ws / tag / "surface.npz")
        v = pose_fine(skin, fine, st, np.load(ws / tag / name).astype(np.float64), 0)
        d, x, _ = distance(v, (head & ~ear).astype(float), truth)
        n = compute_vertex_normals(x, fine.tris)
        from scipy.spatial import cKDTree

        p, t = trimesh.sample.sample_surface(truth, 1_500_000, seed=1)
        gap, j = cKDTree(p).query(x)
        tn = truth.vertex_normals[truth.faces[t[j]]].mean(1)
        turn = np.degrees(np.arccos(np.clip((n * tn).sum(1) / np.maximum(1e-9, np.linalg.norm(tn, axis=1)), -1, 1)))
        row = []
        for label, w in (("face", face), ("skull", head & ~ear & ~face), ("ears", head & ear)):
            k = np.flatnonzero(w)
            o = k[np.argsort(d[k])]
            c = np.cumsum(area[o]) / area[o].sum()
            q = k[np.argsort(turn[k])]
            cq = np.cumsum(area[q]) / area[q].sum()
            row.append(f"{label} {d[o[np.searchsorted(c, 0.5)]]:.2f}/{d[o[np.searchsorted(c, 0.9)]]:.2f} mm {turn[q[np.searchsorted(cq, 0.5)]]:.1f}/{turn[q[np.searchsorted(cq, 0.9)]]:.1f} deg")
        print(f"{item:28s}", " | ".join(row), flush=True)


if __name__ == "__main__":
    main()

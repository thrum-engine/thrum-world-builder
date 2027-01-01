"""Evaluate the viewer's hand shape before solving contact.

The page attaches a fine vertex to up to four soft-body points. Those
points move with dual-quaternion skinning and pose-dependent shapes.
Use the same native solver with just the affected points. Inertial motion
belongs to the live page and is checked there.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation


def submesh(data, nodes):
    """Keep joint and driver numbering, restricting only the supported points."""
    result = {k: data[k] for k in ("parent", "pivot", "limb", "driver", "driver_data")}
    for k, width in (("driver", 16), ("pivot", 4), ("limb", 20)):
        result[k] = result[k].reshape(-1, width)
    result["rest"] = np.column_stack((data["rest"][nodes], np.zeros(len(nodes)))).astype("f")
    first = data["bind_start"][nodes]
    count = data["bind_start"][nodes + 1] - first
    if np.any(count <= 0):
        raise ValueError("Missing soft-body hand weights")
    start = np.r_[0, np.cumsum(count, dtype=np.int64)]
    keep = (first.astype(np.int64) - start[:-1]).repeat(count) + np.arange(start[-1])
    result["bind_start"] = start.astype(np.uint32)
    result["bind_joint"] = data["bind_joint"][keep]
    weights = data["bind_weight"][keep]
    total = np.add.reduceat(weights, start[:-1])
    # Each packed weight is rounded separately. The live blend normalises
    # its quaternion so this rounding changes only the relative weights.
    from ..softbody.write import STEPS
    if np.any(abs(total - 1) > count * STEPS["bind_weight"] / 2 + 1e-6):
        raise ValueError("Invalid packed hand weights")
    result["bind_weight"] = weights / total.repeat(count)
    active = np.full(len(data["rest"]), -1, dtype=int)
    active[nodes] = np.arange(len(nodes))
    local = active[data["shape_point"]]
    result["shape_point"] = local[local >= 0].astype(np.uint32)
    result["shape_start"] = np.r_[0, np.cumsum(local >= 0)][data["shape_start"]].astype(np.uint32)
    result["shape_move"] = data["shape_move"].reshape(-1, 3)[local >= 0].ravel()
    return result


def binding(v, near, rest):
    """Mean of the rigid transforms belonging to a fine vertex's support."""
    if len(near) != len(v) or np.any(near >= len(rest)) or np.any((near < 0).all(1)):
        raise ValueError("Invalid soft-body hand supports")
    row, col = np.nonzero(near >= 0)
    part = near[row, col]
    value = np.c_[v[row] - rest[part], np.ones(len(row))] / np.bincount(row)[row, None]
    index = 4 * part[:, None] + np.arange(4)
    return csr_matrix((value.ravel(), (row.repeat(4), index.ravel())), shape=(len(v), len(rest) * 4))


def positions(matrix, spin, points):
    n, m = spin.shape[:2]
    rot = Rotation.from_quat(spin.reshape(-1, 4)).as_matrix().reshape(n, m, 3, 3)
    pose = np.concatenate((rot, points[..., None]), axis=-1)
    columns = pose.transpose(1, 3, 0, 2).reshape(m * 4, n * 3)
    return (matrix @ columns).reshape(matrix.shape[0], n, 3).transpose(1, 0, 2)


class Skin:
    def __init__(self, data, names, body, v, near):
        from ..softbody.core import Core

        nodes = np.unique(near[near >= 0])
        if not len(nodes) or nodes[-1] >= len(data["rest"]):
            raise ValueError("No matching hand points in this body")
        local = np.where(near < 0, -1, np.searchsorted(nodes, near))
        self.matrix = binding(v, local, data["rest"][nodes])
        self.index = [body.at[n] for n in names]
        self.ends = [names.index(n) for n in ("LeftFoot", "RightFoot", "Head", "LeftHand", "RightHand")]
        self.solver = Core(submesh(data, nodes))
        self.feet = self.solver.make("feet", len(self.ends))
        self.feet[:, 3] = self.ends

    def posed(self, rotation, pos):
        n = len(pos)
        turn = Rotation.from_matrix(rotation[:, self.index].reshape(-1, 3, 3)).as_quat().reshape(n, -1, 4)
        here = pos[:, self.index]
        solver = self.solver
        spin = np.empty((n, len(solver.spin), 4), np.float32)
        point = np.empty((n, len(solver.goal), 3), np.float32)
        for i in range(n):
            self.feet[:, :3] = here[i, self.ends]
            solver.pose(turn[i], here[i, 0])
            spin[i] = solver.spin
            point[i] = solver.goal[:, :3]
        return positions(self.matrix, spin, point)


def published(body):
    """Older capture workers only have the linear solver cache."""
    from .rig import ROOT

    folder = ROOT / "web/public/lab/softbody"
    path = folder / body.who / "flesh"
    if not path.with_suffix(".json").is_file():
        return None
    from ..softbody.write import unpack, FORM

    data, head = unpack(path)
    shared, info = unpack(folder / "body")
    if (head.get("sha256") != body.sha or head["version"] != FORM or info["version"] != FORM
            or info["points"] != head["points"] or info["vertices"] != head["vertices"]):
        raise ValueError(f"{body.who}: hand skin belongs to a different export")
    near = shared["near"].astype(int).reshape(-1, 4)
    near[near == 65535] = -1
    return data, head["names"], near

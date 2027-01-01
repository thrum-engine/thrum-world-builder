"""Measure the skinned export, including motion between its samples.

Only the Craft writer's single-skin, translation-bind, shared linear timeline
profile is accepted. Refuse other interpolation and transform conventions
rather than measuring their vertices in the wrong space.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .glb_audit import _read_accessor, parse_glb_chunks


class Performance:
    def __init__(self, path):
        doc, binary = parse_glb_chunks(path)
        self._get = lambda index: _read_accessor(doc, binary, index)
        skin, = doc["skins"]
        self.root = skin["skeleton"]
        joints = skin["joints"]
        if joints != list(range(len(joints))):
            raise ValueError("Expected a dense joint table")
        self.joints = [doc["nodes"][i] for i in joints]
        if any(set(node) - {"translation", "children", "name"} for node in self.joints):
            raise ValueError("Expected a translation-only bind")
        self.names = [n["name"] for n in self.joints]
        self.offset = np.array([n["translation"] for n in self.joints], float)
        self.bind = self._get(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        self.takes = {row["name"]: row for row in doc["animations"]}
        if len(set(self.names)) != len(joints) or len(self.takes) != len(doc["animations"]):
            raise ValueError("Duplicate joint or animation")
        self.order = [(self.root, -1)]
        seen = {self.root}
        for index, _ in self.order:
            for child in self.joints[index].get("children", []):
                if child in seen:
                    raise ValueError("Inconsistent joint hierarchy")
                self.order.append((child, index))
                seen.add(child)
        if seen != set(joints):
            raise ValueError("Orphan joint")
        attributes = [prim["attributes"] for mesh in doc["meshes"] for prim in mesh["primitives"]]
        self.rigid = {}
        for attr in attributes:
            v = self._get(attr["POSITION"])
            joint = self._get(attr["JOINTS_0"]).astype(int)
            weight = self._get(attr["WEIGHTS_0"])
            if not np.allclose(weight.sum(1), 1.) or weight.min() < 0 or joint.max() >= len(joints):
                raise ValueError("Unbound vertex or invalid joint")
            rows, columns = np.nonzero(weight == 1.)
            owner = joint[rows, columns]
            for i in np.unique(owner):
                self.rigid.setdefault(self.names[i], []).append(v[rows[owner == i]])
        self.rigid = {name: np.vstack(points) for name, points in self.rigid.items()}

    def sample(self, name):
        take = self.takes[name]
        inputs = {sampler["input"] for sampler in take["samplers"]}
        if len(inputs) != 1:
            raise ValueError("Expected a shared clock")
        keys = self._get(inputs.pop()).ravel()
        if len(keys) < 2 or keys[0] != 0 or not np.all(np.diff(keys) > 0):
            raise ValueError("Invalid clock")
        time = np.empty(2 * len(keys) - 1)
        time[::2] = keys
        time[1::2] = .5 * (keys[1:] + keys[:-1])
        local = np.broadcast_to(np.eye(4), (len(time), len(self.joints), 4, 4)).copy()
        local[:, :, :3, 3] = self.offset
        max_turn = 0.
        for channel in take["channels"]:
            s = take["samplers"][channel["sampler"]]
            if s.get("interpolation", "LINEAR") != "LINEAR":
                raise ValueError("Expected linear interpolation")
            target = channel["target"]
            j = target["node"]
            values = self._get(s["output"])
            if not np.isfinite(values).all() or len(values) != len(keys):
                raise ValueError("Invalid sample stream")
            if target["path"] == "translation" and j == self.root:
                local[::2, j, :3, 3] = values
                local[1::2, j, :3, 3] = .5 * (values[:-1] + values[1:])
            elif target["path"] == "rotation":
                cos = np.sum(values[1:] * values[:-1], axis=1)
                if not np.allclose(np.linalg.norm(values, axis=1), 1.) or cos.min() < 0.:
                    raise ValueError(f"{name} has a discontinuous rotation track")
                # For sign-continuous quaternions the normalized sum is the
                # exact slerp midpoint. Rotation normalizes its input.
                local[::2, j, :3, :3] = Rotation.from_quat(values).as_matrix()
                local[1::2, j, :3, :3] = Rotation.from_quat(values[1:] + values[:-1]).as_matrix()
                max_turn = max(max_turn, float(np.degrees(2 * np.arccos(min(1., cos.min())))))
            else:
                raise ValueError("Unsupported channel")
        if not np.allclose(local[0], local[-1], atol=1e-6):
            raise ValueError(f"{name} does not loop")
        for index, parent in self.order:
            if parent >= 0:
                local[:, index] = local[:, parent] @ local[:, index]
        return Pose(self.names, time, local, local @ self.bind, max_turn)


class Pose:
    def __init__(self, names, time, world, skin, max_turn):
        self.names = names
        self.time = time
        self.world = world
        self.skin = skin
        self.max_turn = max_turn

    def pivots(self, name):
        return self.world[:, self.names.index(name), :3, 3]

    def carry(self, name, vertices):
        """Positions of vertices entirely bound to one bone, in model metres."""
        m = self.skin[:, self.names.index(name)]
        return np.asarray(vertices) @ m[:, :3, :3].transpose(0, 2, 1) + m[:, None, :3, 3]

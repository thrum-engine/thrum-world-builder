"""Rigid glTF node hierarchies. Shared meshes, local TRS and portable motion clips."""

from __future__ import annotations
from copy import deepcopy
import numpy as np
from .delivery import deliver

_DIMS = {"translation": 3, "rotation": 4, "scale": 3}


def _keys(path, values, n):
    if path not in _DIMS:
        raise ValueError(f"{path!r} must be translation, rotation or scale")
    q = np.array(values, dtype=np.float32, copy=True)
    if q.shape != (n, _DIMS[path]) or not np.isfinite(q).all():
        raise ValueError(f"expected {n} finite {path} keys")
    if path == "rotation":
        lengths = np.linalg.norm(q, axis=1, keepdims=True)
        if np.any(lengths < 1.0e-6) or not np.isfinite(lengths).all():
            raise ValueError("use nonzero finite xyzw quaternions")
        q /= lengths
        # Quaternions of opposite sign can represent the same pose. Keep each
        # interval on the short arc so consumers can interpolate consistently.
        for i in range(1, len(q)):
            if np.dot(q[i - 1], q[i]) < 0:
                q[i] *= -1
    return q


class Rig:
    """The root is 0. Child and animation transforms are relative to the parent."""

    def __init__(self, name):
        if not name:
            raise ValueError("name the rig")
        self.name = name
        self.meshes = []
        self._nodes = [{"name": name}]
        self._names = {name}
        self._clips = {}
        self._lights = {}

    def _index(self, n):
        if not isinstance(n, int) or not 0 <= n < len(self._nodes):
            raise ValueError(f"unknown parent or animation target {n!r}")

    def node(self, name, part=None, *, parent=0, **pose):
        self._index(parent)
        if not name or name in self._names:
            raise ValueError(f"each pivot needs a unique name, got {name!r}")
        node = {"name": name}
        for path, value in pose.items():
            node[path] = _keys(path, [value], 1)[0].tolist()
        if part is not None:
            index = next((i for i, m in enumerate(self.meshes) if m is part), None)
            if index is None:
                index = len(self.meshes)
                self.meshes.append(part)
            node["mesh"] = index
        index = len(self._nodes)
        self._nodes[parent].setdefault("children", []).append(index)
        self._nodes.append(node)
        self._names.add(name)
        return index

    def light(
        self, node, *, color=(1.0, 1.0, 1.0), intensity=1.0, distance=None, cone=None
    ):
        """Attach a point or -Z spotlight. Units are linear RGB, cd, metres
        and (inner, outer) half angles in radians. A node has at most one light.
        """
        self._index(node)
        if node in self._lights:
            raise ValueError("this node already has a light")
        rgb = np.asarray(color, dtype=float)
        if (
            rgb.shape != (3,)
            or not np.isfinite(rgb).all()
            or rgb.min() < 0.0
            or rgb.max() > 1.0
        ):
            raise ValueError("light color is linear RGB between zero and one")
        if not np.isfinite(intensity) or intensity < 0.0:
            raise ValueError("light intensity must be finite and nonnegative")
        item = {
            "type": "point",
            "name": self._nodes[node]["name"],
            "intensity": float(intensity),
            "color": rgb.tolist(),
        }
        if distance is not None:
            if not np.isfinite(distance) or distance <= 0.0:
                raise ValueError("light range must be finite and positive")
            item["range"] = float(distance)
        if cone is not None:
            inner, outer = map(float, cone)
            if not 0 <= inner < outer <= np.pi / 2:
                raise ValueError("use 0 <= inner < outer <= pi/2")
            item.update(
                type="spot", spot={"innerConeAngle": inner, "outerConeAngle": outer}
            )
        self._lights[node] = item

    def _values(self, node, path, values, n):
        if path == "intensity":
            val = np.array(values, dtype=np.float32, copy=True)
            if (
                node not in self._lights
                or val.shape != (n,)
                or not np.isfinite(val).all()
                or val.min() < 0.0
            ):
                raise ValueError(
                    "intensity requires a light and one nonnegative value per key"
                )
            return val[:, None]
        if path == "emission":
            val = np.array(values, dtype=np.float32, copy=True)
            if (
                "mesh" not in self._nodes[node]
                or val.shape != (n, 3)
                or not np.isfinite(val).all()
                or val.min() < 0.0
                or val.max() > 1.0
            ):
                raise ValueError(
                    "emission requires a mesh and linear RGB keys in [0,1]"
                )
            return val
        return _keys(path, values, n)

    def channel(self, clip, node, path, times, values, *, interpolation="LINEAR"):
        """Set TRS, lamp intensity or single-material emission once per clip.
        Keys in seconds must strictly increase. Lights and emission use optional
        KHR extensions. Readers without pointer support can still play the TRS.
        """
        self._index(node)
        if not clip or interpolation not in ("LINEAR", "STEP"):
            raise ValueError("name the clip and choose LINEAR or STEP")
        if (node, path) in self._clips.get(clip, {}):
            raise ValueError("channel already registered in this clip")
        t = np.array(times, dtype=np.float32, copy=True)
        if (
            t.ndim != 1
            or not t.size
            or not np.isfinite(t).all()
            or t[0] < 0
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError(
                "times must be finite, nonnegative and strictly increasing"
            )
        q = self._values(node, path, values, len(t))
        self._clips.setdefault(clip, {})[node, path] = (t[:, None], q, interpolation)

    def write(self, doc, accessor):
        doc["nodes"] = deepcopy(self._nodes)
        keys = {}
        lamps = {}

        def use(extension):
            used = doc.setdefault("extensionsUsed", [])
            if extension not in used:
                used.append(extension)

        if self._lights:
            tag = "KHR_lights_punctual"
            use(tag)
            definitions = doc.setdefault("extensions", {}).setdefault(
                tag, {"lights": []}
            )["lights"]
            for index, light in self._lights.items():
                lamps[index] = len(definitions)
                doc["nodes"][index].setdefault("extensions", {})[tag] = {
                    "light": len(definitions)
                }
                definitions.append(deepcopy(light))

        def target(index, path):
            if path in _DIMS:
                return {"node": index, "path": path}
            if path == "intensity":
                ptr = f"/extensions/KHR_lights_punctual/lights/{lamps[index]}/intensity"
            else:
                mesh = self._nodes[index]["mesh"]
                choices = {p["material"] for p in doc["meshes"][mesh]["primitives"]}
                if (
                    len(choices) != 1
                    or sum(n.get("mesh") == mesh for n in self._nodes) != 1
                ):
                    raise ValueError(
                        "animated emission needs one unshared single-material mesh"
                    )
                mat = choices.pop()
                # Some DCC importers group material actions by display name.
                # Give each animated material the stable identity of its owner.
                doc["materials"][mat]["name"] = self._nodes[index]["name"] + " emission"
                doc["materials"][mat].setdefault("emissiveFactor", [0.0, 0.0, 0.0])
                ptr = f"/materials/{mat}/emissiveFactor"
            tag = "KHR_animation_pointer"
            use(tag)
            return {"path": "pointer", "extensions": {tag: {"pointer": ptr}}}

        def buffer(q):
            key = q.shape, q.tobytes()
            if key not in keys:
                keys[key] = accessor(q)
            return keys[key]

        for name, tracks in self._clips.items():
            anim = {"name": name, "channels": [], "samplers": []}
            links = {}
            for (index, path), (times, values, mode) in tracks.items():
                a, b = buffer(times), buffer(values)
                if (a, b, mode) not in links:
                    links[a, b, mode] = len(links)
                    anim["samplers"].append(
                        {"input": a, "output": b, "interpolation": mode}
                    )
                anim["channels"].append(
                    {
                        "sampler": links[a, b, mode],
                        "target": target(index, path),
                    }
                )
            doc.setdefault("animations", []).append(anim)

    def save(self, path):
        return deliver(self, path, rig=self)

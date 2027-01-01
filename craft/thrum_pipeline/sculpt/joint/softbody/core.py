"""The page's own flesh solver (web/lab/softbody/flesh.rs), built natively, so offline shapes and tests use the numbers the page will use."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

CRAFT = Path(__file__).resolve().parents[4]
RUNTIME = CRAFT / "web/lab/softbody/flesh.rs"
CACHE = CRAFT / ".cache"

# Table: number, entries' type, numbers in one entry. Must match `rooms!` in flesh.rs.
ROOMS = {
    "knobs": (0, "f4", 1), "turn": (1, "f4", 4), "root": (2, "f4", 4), "feet": (3, "f4", 4), "pivot": (4, "f4", 4), "parent": (5, "i4", 1),
    "limb": (6, "u4", 20), "rest": (7, "f4", 4), "bind_start": (8, "u4", 1), "bind_joint": (9, "u4", 1), "bind_weight": (10, "f4", 1),
    "shape_start": (11, "u4", 1), "shape_point": (12, "u4", 1), "shape_move": (13, "f4", 1), "amount": (14, "f4", 1), "driver": (15, "u4", 16),
    "driver_data": (16, "f4", 1), "flesh": (20, "f4", 8), "quad": (21, "u4", 4), "muscle": (22, "f4", 4), "work": (23, "f4", 1), "load": (24, "f4", 4),
    "push": (25, "f4", 1), "grip": (26, "f4", 1), "hand": (27, "f4", 12), "along": (28, "f4", 4), "goal": (30, "f4", 4), "point": (31, "f4", 4),
    "speed": (32, "f4", 4), "spin": (33, "f4", 4), "normal": (34, "f4", 4), "feel": (35, "f4", 4), "soft": (36, "f4", 1), "joint": (37, "f4", 8),
    "place": (38, "f4", 4), "shift": (39, "f4", 4), "report": (40, "f4", 1), "hang": (52, "f4", 4), "held": (53, "f4", 1),
}  # flesh.rs has more; these are the ones used here
KNOBS = dict(gravity=9.81, shapes=1.0, roll=1.0, live=1.0, sweeps=2.0, rate=120.0, skin=220.0, tense=12.0, keep=1.0, floor=-1000.0, collar=1.0, reach=0.014, plain=0.0, shear=1.0, least=0.0, meet=1.0, loud=1.0)


def native(source: Path) -> Path:
    """Compile a Rust file to a shared library in the cache, once for each version of it."""
    out = CACHE / f"lib{source.stem}-softbody.so"
    if out.is_file() and out.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return out
    CACHE.mkdir(exist_ok=True)
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
    with TemporaryDirectory(dir=CACHE) as tmp:
        staged = Path(tmp) / out.name
        subprocess.run([rustc, "--edition", "2021", "-O", "-C", "target-cpu=native", "--crate-type", "cdylib", "-o", str(staged), str(source)], check=True)
        staged.replace(out)
    return out


def check_binding(tables: dict[str, np.ndarray], joints: int) -> None:
    """Validate the packed skin weights before the native solver reads them."""
    starts, indices, weights = (np.asarray(tables[k]) for k in ("bind_start", "bind_joint", "bind_weight"))
    points = len(tables["rest"])
    if starts.shape != (points + 1,) or starts.dtype.kind not in "iu" or starts[0] != 0:
        raise ValueError("A skin binding needs a starting offset for each point and one end offset")
    if np.any(starts[1:] <= starts[:-1]):
        raise ValueError("Every point of the skin needs at least one joint")
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or weights.shape != indices.shape or starts[-1] != len(indices):
        raise ValueError("The skin offsets, joint numbers and weights do not agree")
    if np.any(indices >= joints) or np.any(indices < 0):
        raise ValueError("Skin refers to a joint outside the skeleton")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Skin weights must be finite and nonnegative")
    if points and not np.allclose(np.add.reduceat(weights, starts[:-1].astype(np.intp)), 1.0, atol=1e-5):
        raise ValueError("Skin weights must sum to one at each point")


class Core:
    """One solver. Tables are read and written as arrays: `core.turn[:] = ...`."""

    def __init__(self, tables: dict[str, np.ndarray], **knobs: float) -> None:
        n, j = len(tables["rest"]), len(tables["parent"])
        limbs = len(tables["limb"]) if "limb" in tables else 0
        check_binding(tables, j + 5 * limbs)
        # A library keeps one body. Give every Core its own file, even
        # when several build processes share the same compilation cache.
        lib = native(RUNTIME)
        with TemporaryDirectory(dir=CACHE) as private:
            own = Path(private) / lib.name
            shutil.copyfile(lib, own)
            self.lib = ctypes.CDLL(str(own))
        self.lib.room.restype = ctypes.c_void_p
        self.lib.room.argtypes = [ctypes.c_uint32, ctypes.c_size_t]
        self.lib.live.argtypes = [ctypes.c_float]
        self.at: dict[str, np.ndarray] = {}
        self.make("knobs", 32)
        self.set(**KNOBS)
        self.set(**knobs)
        shapes = max(1, len(tables.get("shape_start", [0]))) - 1
        sizes = dict(turn=j, root=1, feet=3, load=n, push=n, grip=n, hand=2, goal=n, point=n, speed=n, spin=n, normal=n, feel=n, soft=n, shift=n, place=j,
                     joint=j + 5 * limbs, amount=shapes, report=8, hang=n, held=n)
        for k, count in sizes.items():
            self.make(k, count)
        for k, v in tables.items():
            if k not in ROOMS:  # the page's own business
                continue
            room = self.make(k, len(v))
            room[...] = np.asarray(v).reshape(room.shape)
        self.lib.ready()

    def make(self, name: str, count: int) -> np.ndarray:
        i, kind, width = ROOMS[name]
        p = self.lib.room(i, count)
        ct = {"f4": ctypes.c_float, "u4": ctypes.c_uint32, "i4": ctypes.c_int32}[kind]
        a = np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ct)), (count * width,)) if count else np.zeros(0, kind)
        self.at[name] = a.reshape(count, width) if width > 1 else a
        return self.at[name]

    def __getattr__(self, name: str) -> np.ndarray:
        if name in ROOMS:
            return self.at[name]
        raise AttributeError(name)

    def set(self, **knobs: float) -> None:
        for k, v in knobs.items():
            self.at["knobs"][list(KNOBS).index(k)] = v

    def pose(self, turn: np.ndarray, root: np.ndarray) -> None:
        self.turn[:] = turn
        self.root[0, :3] = root
        self.lib.pose()
        self.lib.goal()

    def step(self, dt: float) -> None:
        self.lib.live(dt)
        self.lib.finish()


def record(fields: list[tuple[str, object]]) -> np.ndarray:
    """Mixed whole numbers and floats as one row of raw words, the way Rust lays out a #[repr(C)] struct."""
    return np.concatenate([np.atleast_1d(np.asarray(v, np.float32 if k == "f" else np.uint32)).view(np.uint32) for k, v in fields])

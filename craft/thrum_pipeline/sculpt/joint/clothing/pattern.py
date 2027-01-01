"""Sewing patterns as data: read one, grade it to a body, and write it out in the form other tools read.

A panel is an outline drawn as it is seen from outside the garment, u to the viewer's right and v up, in millimetres,
running anticlockwise. Curves are given like GarmentCode's (MIT): control points as shares of the edge, along it and to
its left, so a curve keeps its character when the edge grows; edges marked "smooth" are one curve through the points they share. `specification` writes that project's file format.
"""

from __future__ import annotations

import ast
import json
import math
import operator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "patterns"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
FUNCTIONS = {"max": max, "min": min, "sqrt": math.sqrt, "hypot": math.hypot, "abs": abs}


def fabrics() -> dict[str, dict]:
    return {k: v for k, v in json.loads((HERE / "fabrics.json").read_text()).items() if isinstance(v, dict)}


@dataclass
class Edge:
    name: str
    a: np.ndarray
    b: np.ndarray
    ctrl: np.ndarray | None = None  # two absolute control points of a cubic

    def at(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)[:, None]
        if self.ctrl is None:
            return self.a * (1 - t) + self.b * t
        c, d = self.ctrl
        return self.a * (1 - t) ** 3 + 3 * c * t * (1 - t) ** 2 + 3 * d * t**2 * (1 - t) + self.b * t**3

    def evenly(self, count: int) -> np.ndarray:
        """`count` + 1 points at equal steps along the edge."""
        p = self.at(np.linspace(0, 1, 257))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        return np.column_stack([np.interp(np.linspace(0, s[-1], count + 1), s, p[:, k]) for k in (0, 1)])

    @property
    def length(self) -> float:
        p = self.at(np.linspace(0, 1, 65)) if self.ctrl is not None else np.stack([self.a, self.b])
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

    def flipped(self, name: str) -> "Edge":
        """The same edge on the mirrored panel, still running anticlockwise."""
        m = np.array([-1.0, 1.0])
        return Edge(name, self.b * m, self.a * m, None if self.ctrl is None else self.ctrl[::-1] * m)


def flow(edges: list[Edge]) -> None:
    """One curve through all the points these share, except where they turn back, as at the tip of a dart."""
    for e in edges:
        e.ctrl = np.array([e.a + (e.b - e.a) / 3, e.b - (e.b - e.a) / 3])
    for p, q in zip(edges, edges[1:]):
        d, g = p.b - p.a, q.b - q.a
        if p.b is q.a and d @ g > 0:
            l, k = np.linalg.norm(d), np.linalg.norm(g)
            w = d / l * k + g / k * l
            w /= np.linalg.norm(w)
            p.ctrl[1], q.ctrl[0] = p.b - w * l / 3, q.a + w * k / 3


@dataclass
class Panel:
    name: str
    fabric: str
    edges: list[Edge]
    place: dict
    rests: str

    def edge(self, name: str) -> Edge:
        return next(e for e in self.edges if e.name == name)


@dataclass
class Cut:
    """A pattern graded to one body."""

    name: str
    title: str
    layer: int
    panels: dict[str, Panel]
    seams: list[tuple[str, str]]
    hems: dict[str, float]
    values: dict[str, float] = field(default_factory=dict)
    topstitched: list[str] = field(default_factory=list)  # edges with a line of stitches beside their seam
    lines: dict[str, np.ndarray] = field(default_factory=dict)  # panels whose top is sewn to something worn already: the line it follows on the resting body, in metres, as the outline runs

    def edge(self, ref: str) -> Edge:
        panel, _, name = ref.partition(".")
        return self.panels[panel].edge(name)

    def specification(self) -> dict:
        """GarmentCode's `specification.json`: centimetres, corners once, curves in shares of their edge."""
        panels = {}
        for p in self.panels.values():
            verts = [(e.a / 10).round(4).tolist() for e in p.edges]
            edges = []
            for i, e in enumerate(p.edges):
                row = {"endpoints": [i, (i + 1) % len(p.edges)]}
                if e.ctrl is not None:
                    d = e.b - e.a
                    left = np.array([-d[1], d[0]])
                    row["curvature"] = {"type": "cubic", "params": [[float((c - e.a) @ d / (d @ d)), float((c - e.a) @ left / (d @ d))] for c in e.ctrl]}
                edges.append(row)
            panels[p.name] = {"translation": [0, 0, 0], "rotation": [0, 0, 0], "vertices": verts, "edges": edges, "label": p.fabric}
        at = {(p.name, e.name): i for p in self.panels.values() for i, e in enumerate(p.edges)}
        ref = lambda s: {"panel": s.partition(".")[0], "edge": at[s.partition(".")[0], s.partition(".")[2]]}
        return {"pattern": {"panels": panels, "stitches": [[ref(a), ref(b)] for a, b in self.seams], "panel_order": list(panels)}, "parameters": {}, "parameter_order": [],
                "properties": {"curvature_coords": "relative", "normalize_panel_translation": False, "normalized_edge_loops": True, "units_in_meter": 100}}

    def drawing(self, gap: float = 40.0) -> str:
        """The cut panels laid side by side, as an SVG in millimetres."""
        x, high, body = gap, 0.0, []
        for p in self.panels.values():
            q = np.concatenate([e.at(np.linspace(0, 1, 25))[:-1] for e in p.edges])
            lo, hi = q.min(0), q.max(0)
            put = lambda a: np.column_stack([a[:, 0] - lo[0] + x, hi[1] - a[:, 1] + gap])
            path = lambda a: "M" + "L".join(f"{u:.1f},{v:.1f}" for u, v in put(a))
            hem = {k.partition(".")[2] for k in self.hems if k.startswith(p.name + ".")}
            body.append(f'<path d="{path(q)}Z" class="panel {p.fabric}"/>')
            for e in p.edges:
                body.append(f'<path d="{path(e.at(np.linspace(0, 1, 25)))}" class="{"hem" if e.name in hem else "seam"}"/>')
            mid = put(((lo + hi) / 2)[None])[0]
            body.append(f'<text x="{mid[0]:.0f}" y="{mid[1]:.0f}">{p.name.replace("_", " ")}</text>')
            x, high = x + hi[0] - lo[0] + gap, max(high, hi[1] - lo[1])
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {x:.0f} {high + 2 * gap:.0f}">' + "".join(body) + "</svg>"


class Sheet:
    """Works out a pattern's numbers. Names are tape measurements, design choices, earlier lines, or the length of an edge."""

    def __init__(self, spec: dict, values: dict[str, float]) -> None:
        self.spec, self.values = spec, dict(values)

    def value(self, e) -> float:
        return float(e) if isinstance(e, (int, float)) else self._walk(ast.parse(e, mode="eval").body)

    def _walk(self, n) -> float:
        match n:
            case ast.Constant(value=v) if isinstance(v, (int, float)):
                return float(v)
            case ast.Name(id=k):
                if k not in self.values:
                    raise KeyError(f"{self.spec['name']}: nothing is called '{k}'")
                return self.values[k]
            case ast.BinOp(left=a, op=o, right=b) if type(o) in OPS:
                return OPS[type(o)](self._walk(a), self._walk(b))
            case ast.UnaryOp(op=o, operand=a) if type(o) in OPS:
                return OPS[type(o)](self._walk(a))
            case ast.Call(func=ast.Name(id=f), args=args) if f in FUNCTIONS:
                return FUNCTIONS[f](*(self._walk(a) for a in args))
            case ast.Call(func=ast.Name(id=f), args=args) if f in self.spec.get("shorthand", {}):  # what the pattern itself gives a name
                (*names, body), kept = self.spec["shorthand"][f], self.values
                self.values = kept | dict(zip(names, [self._walk(a) for a in args], strict=True))
                try:
                    return self.value(body)
                finally:
                    self.values = kept
            case ast.Call(func=ast.Name(id=f), args=[y]) if isinstance(self.values.get(f), tuple):  # something measured at every height, asked at one
                at, v = self.values[f]
                o = np.argsort(at)
                return float(np.interp(self._walk(y), at[o], v[o]))
            case ast.Attribute():
                name = ast.unparse(n)
                panel, _, edge = name.partition(".")
                return self.panel(panel).edge(edge).length
        raise ValueError(f"{self.spec['name']}: cannot read '{ast.unparse(n)}'")

    def panel(self, name: str) -> Panel:
        d = self.spec["panels"][name]
        if "mirror" in d:
            m = self.panel(d["mirror"])
            return Panel(name, m.fabric, [e.flipped(e.name) for e in reversed(m.edges)], d.get("place", m.place), d["rests"])
        at = {}

        def point(k):
            if k not in at:
                at[k] = np.array([self.value(v) for v in d["points"][k]])
            return at[k]

        edges, flowing = [], []
        for a, b, label, *curve in d["edges"]:
            a, b = point(a), point(b)
            along = b - a
            left = np.array([-along[1], along[0]])
            if curve == ["smooth"]:
                edges.append(Edge(label, a, b))
                flowing.append(edges[-1])
                continue
            edges.append(Edge(label, a, b, np.array([[self.value(v) for v in c] if isinstance(c[0], str) else a + c[0] * along + c[1] * left for c in curve[0]]) if curve else None))
        flow(flowing)
        if d.get("fold"):
            edges = [Edge(e.name + ".a", e.a, e.b, e.ctrl) for e in edges] + [e.flipped(e.name + ".b") for e in reversed(edges)]
        return Panel(name, d["fabric"], edges, d["place"], d["rests"])

    def solve(self) -> None:
        matched = [(k, v) for k, v in self.spec["let"] if isinstance(v, dict)]
        for k, v in matched:
            self.values[k] = sum(v["between"]) / 2
        for _ in range(4 if matched else 1):  # matched lengths lean on each other a little
            for k, v in self.spec["let"]:
                self.values[k] = self._match(k, v) if isinstance(v, dict) else self.value(v)

    def _match(self, k: str, v: dict) -> float:
        """The number that makes two lengths equal."""
        (a, b), (lo, hi) = v["match"], v["between"]

        def miss(t):
            self.values[k] = t
            return self.value(a) - self.value(b)

        f, g = miss(lo), miss(hi)
        if f * g > 0:
            raise ValueError(f"{self.spec['name']}: no '{k}' between {lo} and {hi} makes {a} equal {b} (off by {f:.0f} and {g:.0f} mm)")
        for _ in range(40):
            mid = (lo + hi) / 2
            if (m := miss(mid)) * f > 0:
                lo, f = mid, m
            else:
                hi = mid
        return (lo + hi) / 2


def grade(pattern: str | Path, measures: dict[str, float | tuple], **design) -> Cut:
    """Cut a pattern to a body. `measures` are in metres, as `Form.measure` and `Form.rounds` give them; `design` overrides its choices."""
    path = Path(pattern)
    spec = json.loads((path if path.suffix else HERE / f"{pattern}.json").read_text())
    if unknown := set(design) - set(spec["design"]):
        raise ValueError(f"{spec['name']} has no design choice called {', '.join(sorted(unknown))}")
    sheet = Sheet(spec, {k: tuple(a * 1000 for a in v) if isinstance(v, tuple) else v * 1000 for k, v in measures.items()} | spec["design"] | design)
    sheet.solve()
    panels = {k: sheet.panel(k) for k in spec["panels"]}
    for p in panels.values():
        p.place = {k: sheet.value(v) if k in ("y", "out") else v for k, v in p.place.items()}
        q = np.concatenate([e.at(np.linspace(0, 1, 25))[:-1] for e in p.edges])
        area = 0.5 * float((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum())
        if area <= 0:
            raise ValueError(f"{spec['name']}: panel {p.name} is drawn clockwise or crosses itself")
    names = {k for k, _ in spec["let"]}
    return Cut(spec["name"], spec["title"], spec["layer"], panels, [tuple(s) for s in spec["seams"]], spec["hems"], {k: v for k, v in sheet.values.items() if k in names}, spec.get("topstitched", []))

"""Planar finish for the end of a turned object, including near-horizontal shoulders.

Use a top image when provided. An uncovered end needs an explicit material prior,
not a streak of azimuthally stretched highlights from an edge in the front view.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry.finish import FINISHES, maps
from ..geometry.isolate import bounds, read_subject

WRAP = .75
GUTTER = .01171875
CAP = .43


def observed(path, edge):
    rgb, alpha, _ = read_subject(path, max_edge=3072)
    x, y, u, v = bounds(alpha > .49)
    if min(u-x, v-y) < 48 or abs((u-x)/(v-y)-1) > .055:
        raise ValueError("The top view needs an isolated, circular lid viewed square-on.")
    a = (np.arange(edge, dtype="f") + .5 - edge/2) / (CAP * edge)
    # Extend the last few clear pixels into the gutter beyond the silhouette.
    tx, ty = np.meshgrid(a, a)
    scale = np.maximum(1, np.hypot(tx,ty) / .967)
    tx = (u+x-1)*.5 + tx/scale*(u-x)*.5
    ty = (v+y-1)*.5 + ty/scale*(v-y)*.5
    if np.mean(cv2.remap(alpha, tx, ty, cv2.INTER_LINEAR) < .7) > .024:
        raise ValueError("The top image has gaps within the measured lid.")
    return cv2.remap(rgb, tx, ty, cv2.INTER_CUBIC)


def inferred(pigment, material, edge, seed, diameter):
    """Continue sampled body colours with a fresh, orientation-neutral finish."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((edge, edge), dtype="f")/edge

    def grain(a, b):
        raw = rng.standard_normal((a, b), dtype="f")
        return cv2.resize(raw, (edge, edge), interpolation=cv2.INTER_CUBIC)

    v = grain(12, 14)*.021 + grain(38, 42)*.016 + grain(edge, edge)*.013
    if material == "wood":
        # Lay boards across the opening at a metric pitch. Vary plank tint,
        # growth-ring width and the little exposed bevel along each joint.
        count = np.clip(round(diameter / .12), 2, 14)
        ripple = grain(9, 8)
        phase = .07*ripple + (x-.5)*count/(CAP*2) + .36
        lines = np.sin((phase + .04*np.sin(21*y) + grain(6, 8)*.04)*42)
        v += .038*lines + .038*grain(12, edge) + .027*grain(26, edge//3)
        board = (x-.5)*count/(CAP*2) + .37 + .002*ripple
        v += rng.uniform(-.082,.071,2*count+3)[np.floor(board).astype(int) + count]
        seam = board - np.round(board)
        width = max(.009, .44*count/edge)
        v -= .61 * np.exp(-(seam/width)**2)
        v += .12 * np.exp(-((seam-width*1.9)/width)**2)
    elif material in ("brass","steel"):
        v += .016*grain(edge, 5)
    return np.clip(pigment * (1 + v[:,:,None]), 0, 1)


def atlas(task, fit, color, surface, body_rows):
    """Three UV islands in one draw. Keep the wrap continuous under mip filtering."""
    seed = task.options.get("seed", 47)
    relief = task.options.get("relief", 1)
    h, w = color.shape[:2]
    pad = round(w * GUTTER)
    side = round(WRAP * w)
    cap = h//2
    out = [np.zeros((h,w,3), dtype="f") for _ in range(3)]
    for image, plane in zip(maps(color, surface[:,None,:], seed, relief), out):
        plane[:, :side] = np.pad(cv2.resize(image,(side - 2*pad,h), interpolation=cv2.INTER_AREA),
                                 ((0,0), (pad,pad), (0,0)), mode="wrap")
    material = fit["material"]
    reference = color[body_rows, ::6]
    if not len(reference):
        reference = color[h//3:2*h//3, ::6]
    pigment = np.median(reference, axis=(0,1))
    for i, name in enumerate(("top","base")):
        img = (observed(task.views[name], cap) if name in task.views else
               inferred(pigment, material, cap, seed+67+i, fit["width_m"]))
        finish = np.array(FINISHES[material], dtype="f")
        for j,k in enumerate(("roughness","metallic")):
            finish[j] = task.options.get(k,finish[j])
        for image, plane in zip(maps(img, finish, seed+310+i, relief),out):
            plane[i*cap:(i+1)*cap, side:] = image
    return tuple(out)


def islands(data, triangles, route, sectors):
    """Split only the seams. True planar UV and tangent for each cap triangle."""
    height, radius, _ = route.T
    dh, dr = np.diff(height), np.diff(radius)
    # Include transitions to a small stopper and the floor of a real cavity.
    # Near-vertical walls use the photographed wrap right up to the lip.
    ends = np.maximum(height[:-1],height[1:]) > height.max()*.89
    ends |= np.minimum(height[:-1],height[1:]) < height.max()*.11
    group = np.where(ends & (abs(dr)>3.2*abs(dh)), np.where(dr<0,1,2), 0)
    # The fan has one half of each polar quad.
    tags = np.repeat(np.r_[group[1:], group[:-1]], sectors)
    flat, indices = np.unique((triangles + tags[:,None]*len(data["POSITION"])).ravel(), return_inverse=True)
    tag, ix = np.divmod(flat,len(data["POSITION"]))
    attrs = {name:values[ix] for name,values in data.items()}
    uv = attrs["TEXCOORD_0"]
    uv[:,0] = GUTTER + uv[:,0]*(WRAP-2*GUTTER)
    for k in (1,2):
        cap = tag == k
        if not cap.any():
            continue
        p = attrs["POSITION"][cap]
        size = np.max(np.hypot(p[:,0],p[:,2]))
        uv[cap] = [.875,.25 if k==1 else .75] + p[:,[0,2]] * [CAP*.25/size,CAP*.5/size]
        n = attrs["NORMAL"][cap].astype(float)
        t = [1.,0.,0.] - n * n[:,0:1]
        singular = np.linalg.norm(t,axis=1)<1e-5
        t[singular] = [0,0,1]
        attrs["TANGENT"][cap,:3] = t/np.linalg.norm(t,axis=1)[:,None]
        attrs["TANGENT"][cap,3] = -1 if k==1 else 1
    return attrs, indices.reshape(-1,3)

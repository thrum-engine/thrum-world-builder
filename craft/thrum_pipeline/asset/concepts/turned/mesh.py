"""Indexed revolved solids, with true openings, continuous normals and a stable foot."""
from __future__ import annotations

import numpy as np

from .measure import reduce_profile
from .caps import islands
from .paint import BORDER


def simplify(points, error, budget):
    while True:
        section = reduce_profile(points, error)
        if len(section) <= budget:
            return section
        error *= 1.14


def rings(fit, tier):
    raw = np.array(fit["profile"], dtype=float)
    height, width = fit["height_m"], fit["width_m"]
    e = min(width, height)
    outer = simplify(raw, e * (.0011, .0031, .012)[tier], (62, 33, 17)[tier])
    r0, r1 = raw[0,1], raw[-1,1]
    wall = fit["wall_m"]
    rim = min(.0018 * e, .2 * wall, .08 * min(r0, r1))
    # A small fillet at the ground avoids a zero-width specular edge. All
    # levels share the same contact ring, widest point and physical height.
    foot = r0 - rim
    route = [(0., 0., .999), (0., foot*.93, .93), (0., foot, 1-BORDER+.003)]
    route.append((rim*.42, r0-rim*.21, 1-BORDER))
    for h, r in outer[1:-1]:
        if rim*.62 < h < height-rim*.62:
            route.append((h, r, 1-BORDER-(h/height)*(1-2*BORDER)))
    # Do not let a camera's last partial pixel create a folded-over rim.
    route.extend([(height-rim*.33, r1, BORDER), (height, r1-rim, BORDER-.003)])
    if fit["hollow"]:
        floor = wall
        target = r1-wall
        route.extend([(height, target+rim, BORDER-.008), (height-rim, target, BORDER-.012)])
        inside = simplify(raw, e*(.0028,.006,.02)[tier], (22, 14, 8)[tier])
        for h, radius in inside[-2:0:-1]:
            if floor+rim < h < height-rim*1.1:
                route.append((h, radius-wall, .012+.061*(h/height)))
        base = np.interp(floor,raw[:,0],raw[:,1])-wall
        route.extend([(floor+rim, base, .011), (floor, base-rim, .009), (floor, 0., .001)])
    else:
        route.extend([(height, r1*.86, .059), (height, 0., .001)])
    route = np.array(route)
    if np.min(route[:,1]) < 0 or np.any(np.linalg.norm(np.diff(route[:,:2],axis=0),axis=1)<1e-8):
        raise ValueError("The chosen wall and lip fold inside the section")
    x = outer[:,0]
    error = float(np.max(np.abs(np.interp(raw[:,0],x,outer[:,1])-raw[:,1])))
    return route, dict(profile_points=len(outer), max_radial_error_m=round(error, 6), seating_radius_m=round(foot, 7))


def turn(route, count):
    # The radial normal follows the metric slope, and the UV seam is welded
    # geometrically. Use a single fan at each pole, never degenerate quads.
    h, r, v = route.T
    slopes = np.diff(route[:,:2],axis=0)
    slopes /= np.linalg.norm(slopes,axis=1)[:,None]
    smooth = np.vstack((slopes[0], slopes[:-1]+slopes[1:], slopes[-1]))
    smooth /= np.linalg.norm(smooth,axis=1)[:,None]
    a = np.linspace(-np.pi, np.pi, count+1)
    radial = np.stack((np.sin(a), a*0, np.cos(a)), axis=1)
    radial[[0,-1],0] = 0
    up = np.array([0,1,0])
    pos = radial[None,:,:] * r[:,None,None] + up * h[:,None,None]
    normal = radial[None,:,:] * smooth[:,0,None,None] - up * smooth[:,1,None,None]
    tangent = np.stack((np.cos(a), a*0, -radial[:,0], a*0-1), axis=1)
    uv = np.stack(np.meshgrid(np.linspace(0,1,count+1),v), axis=-1)
    attrs = dict(POSITION=pos, NORMAL=normal,
                 TANGENT=np.broadcast_to(tangent, (len(r), count+1, 4)), TEXCOORD_0=uv)
    j = np.arange((len(r)-1)*(count+1)).reshape(-1,count+1)[:,:-1]
    k = j + count+1
    faces = np.vstack([np.stack((j, j+1, k), axis=-1)[1:],
                       np.stack((j+1, k+1, k), axis=-1)[:-1]]).reshape(-1,3)
    used, remap = np.unique(faces.ravel(), return_inverse=True)
    data = {n:a.reshape(-1,a.shape[-1])[used].astype("f") for n,a in attrs.items()}
    for a in data.values():
        if not np.isfinite(a).all():
            raise ValueError("Non-finite turned vertex")
    return islands(data, remap.reshape(-1,3), route, count)

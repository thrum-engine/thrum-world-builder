"""Locate the gum between crowns whose cutting edges overlap in a still.

A bared-teeth view can give a good camera and a good view of the gum
while saying very little about the length of one exposed crown. Measure
that boundary in the original pixels. A film can then constrain the other
end when the mouth opens.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .mouth_anatomy import ROWS


def obscured(teeth, uv, labels, clearance, mm):
    """Crown numbers covered by the opposite arch, excluding lip occlusion."""
    out = set()
    for k, crown in teeth.crowns.items():
        if k % 10 > 4:
            continue
        end = teeth.slice(k).stop
        line = np.arange(end-crown.front, end)
        centre = line[abs(crown.c[:crown.front]) < .58]
        point = np.rint(uv[centre]).astype(int)
        inside = np.all((point >= 0) & (point < labels.shape[::-1]), axis=1)
        x, y = point[inside].T
        other = labels[y, x]
        covered = (other > 0) & ((other > 30) != (k > 30)) & (clearance[y, x] > .25*mm)
        if 2*covered.sum() > len(centre):
            out.add(k)
    return out


def transition(probability, clearance, centre, right, root, mm):
    """Follow enamel towards the root on parallel rays 0.1 mm apart.

    Require sustained evidence on *both* sides of an edge. A thin dark
    contact between two teeth is not evidence that the enamel ends there.
    """
    across = np.linspace(-1.6, 1.6, 33)
    depth = np.arange(-2.8, 3.55, .1)
    rays = centre + mm*(right*across[:, None, None] + root*depth[None, :, None])

    def sample(field):
        return map_coordinates(field, [rays[..., 1], rays[..., 0]], order=1, mode="constant", cval=0.)

    p = np.cumsum(np.pad(2.*sample(probability)-1., ((0, 0), (1, 0))), axis=1)
    clear = sample(clearance)
    # Opposite colour classes must each have support over 0.7 mm.
    cut = np.arange(7, len(depth)-6)
    enamel = (p[:, cut]-p[:, cut-7])/7.
    gum = (p[:, cut]-p[:, cut+7])/7.
    inside = (clear[:, cut+5] > .2*mm) & (clear[:, cut-6] > .2*mm)
    valid = inside & (enamel > .16) & (gum > .16)
    evidence = .5*(enamel+gum) - .05*abs(depth[cut])
    scores = np.where(valid, evidence, -1.)
    pick = scores.argmax(1)
    quality = scores[np.arange(len(across)), pick]
    edge = depth[cut[pick]]-.05
    near = (abs(across) <= .6) & (quality > .15)
    if near.sum() < 3 or min(abs(across[near])) > .35:
        return None
    # The tip of a papilla is near the cutting edge. Resist a single
    # falsely early crossing at a specular highlight or contact line.
    height = np.quantile(edge[near], .18)
    strength = np.mean(quality[near & (edge <= height+.3)])
    return height, strength, across, edge, quality


def curve(teeth, k, side):
    """Vertex indices from the contact to the middle of the visible crown."""
    crown = teeth.crowns[k]
    ring = crown.gum_ring[:crown.front]
    if teeth.column[k][side]:
        ring = ring[::-1]
    return teeth.first[k] + ring[:crown.front//2+1]


def anchors(teeth, uv, labels, clearance, mm, probability, active):
    """Point-to-contour constraints on the tip and flanks of each visible gum."""
    hits = []
    for row in ROWS.values():
        for a, b in zip(row, row[1:]):
            if max(a % 10, b % 10) > 4 or (a not in active and b not in active):
                continue
            left, right = curve(teeth, a, 0), curve(teeth, b, 1)
            centre = uv[[left[0], right[0]]].mean(0)
            across = uv[right[-1]] - uv[left[-1]]
            if across[0] < 2.4*mm:
                continue
            across /= np.linalg.norm(across)
            root = np.array([-across[1], across[0]]) * (1 if a > 30 else -1)
            width = np.array([centre-uv[left[-1]], uv[right[-1]]-centre]) @ across / mm
            if min(width) < 1.15:
                continue
            # A different tooth can cover one or both neighbours at an angle.
            sides = centre + mm*(np.array([-.96, .96])[:, None]*across + .40*root)
            xy = np.rint(sides).astype(int)
            if np.any(xy < 0) or np.any(xy >= labels.shape[::-1]):
                continue
            if not np.all(labels[xy[:, 1], xy[:, 0]] == [a, b]):
                continue
            found = transition(probability, clearance, centre, across, root, mm)
            if found is None:
                continue
            height, strength, x, edge, quality = found
            confidence = np.clip(strength/.65, 0., 1.) * np.clip((width.min()-1.15)/.9, 0., 1.)
            if confidence < .1:
                continue
            for k, arc, sign in ((a, left, -1), (b, right, 1)):
                if k not in active:
                    continue
                tip = arc[0]
                hits.append((k, tip, root, height*mm - (uv[tip]-centre) @ root, confidence))
                for i in range(2, len(arc)-1, 2):
                    v = arc[i]
                    tangent = uv[arc[i+1]] - uv[arc[i-1]]
                    if sign * (tangent @ across) < .22*mm:
                        continue
                    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
                    if normal @ root < 0:
                        normal = -normal
                    u, depth = (uv[v]-centre) @ np.column_stack([across, root]) / mm
                    if not .26 <= sign*u <= 1.55:
                        continue
                    j = np.argmin(abs(x-u))
                    off = (edge[j]-depth)*mm*(normal @ root)
                    if quality[j] >= .17 and abs(off) <= .95*mm:
                        hits.append((k, v, normal, off, quality[j]*.63))
    return hits

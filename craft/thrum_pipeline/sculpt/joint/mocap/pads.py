"""Contact on the exported hand, including the sides of each finger.

The light body is accurate enough for overall motion, but the nearest point
on a little finger can be several millimetres from a decimated vertex.
"""
import numpy as np
from scipy.sparse import csr_matrix
import torch

from .rig import FINGERS, SIDES


def capture(names, v, j, w):
    """Retain the same vertices and influences as the final skin."""
    labels = tuple(side + "Hand" for side in SIDES)
    hand = np.array([s.startswith(labels) for s in names])
    selected = hand[j[np.arange(len(v)), w.argmax(1)]]
    return dict(hand_v=v[selected], hand_j=j[selected], hand_w=w[selected], hand_index=np.flatnonzero(selected))


def parts(body, side, v, lead):
    """Palm, three joints per finger, distal palm. Same groups as resting hands."""
    base = side + "Hand"
    names = [base] + [f"{base}{finger}{n}" for finger in FINGERS for n in (1, 2, 3)]
    groups = np.array([next((i for i, n in enumerate(names) if i and bone.startswith(n)), 0)
                       for bone in body.names])
    result = groups[lead]
    wrist = body.pivot[body.at[base]]
    far = (v - wrist) @ body.axes[side + "palm"][2]
    result[(result == 0) & (far > .5 * np.linalg.norm(body.pivot[body.at[base+"Middle1"]] - wrist))] = len(names)
    return result


class Surface:
    """A fixed sparse linear map from bone transforms to all hand vertices."""

    def __init__(self, pivot, v, j, w, part, skin=None):
        self.live = skin
        w = np.asarray(w, float)
        if not len(v) or not np.isfinite(w).all() or np.any(w < 0) or np.any(w.sum(1) <= 0):
            raise ValueError("Invalid hand weights")
        w = w / w.sum(1, keepdims=True)
        self.v, self.j, self.w = (torch.as_tensor(a) for a in (np.asarray(v, float), np.asarray(j, int), w))
        self.slots = np.unique(part)
        self.parts = [np.flatnonzero(part == k) for k in self.slots]
        # Sum w*(R*(v-pivot)+P) with one sparse multiplication per pose batch.
        a, b = np.nonzero(w)
        k = j[a, b].astype(int)
        value = np.c_[v[a]-pivot[k], np.ones(len(a))] * w[a, b, None]
        col = 4*k[:, None] + np.arange(4)
        self.skin = csr_matrix((value.ravel(), (a.repeat(4), col.ravel())),
                               shape=(len(v), 4*len(pivot)))

    def posed(self, rotation, pos):
        if self.live is not None:
            return self.live.posed(rotation, pos)
        n = len(pos)
        matrix = np.concatenate((rotation, pos[..., None]), axis=-1)
        columns = matrix.transpose(1, 3, 0, 2).reshape(self.skin.shape[1], n*3)
        return (self.skin @ columns).reshape(len(self.v), n, 3).transpose(1, 0, 2)

    def nearest(self, rotation, pos, centre):
        return self.closest(self.posed(rotation, pos), centre)

    def closest(self, points, centre):
        sphere = np.empty((len(points), len(self.parts)), dtype=int)
        floor = np.empty_like(sphere)
        for k, ids in enumerate(self.parts):
            q = points[:, ids]
            delta = q - centre[:, None]
            sq = np.einsum("fvi,fvi->fv", delta, delta)
            sphere[:, k] = ids[sq.argmin(1)]
            floor[:, k] = ids[q[..., 1].argmin(1)]
        return sphere, floor

    def rows(self, m, pose, index, points, vertices):
        ff = index.expand(-1, len(self.slots))
        if self.live is None:
            return m.rows(pose, ff, self.v[vertices], self.j[vertices], self.w[vertices])[:2]
        # Hold contact and its current shape fixed within one linear step.
        # Rotate the actual point with each ancestor, sharing the velocity
        # across a joint by its bind weights. Re-evaluate the shape and the
        # active contacts after each step.
        x = torch.from_numpy(points[np.arange(len(points))[:, None], vertices])
        reach = (m.reach[self.j[vertices]] * self.w[vertices][..., None]).sum(-2)
        jac = torch.linalg.cross(pose["om"][ff], x[..., None, :] - pose["hub"][ff], dim=-1)
        jac *= reach[..., None]
        jac[..., :3, :] = torch.eye(3, dtype=jac.dtype)
        return x, jac


def hands(body):
    from . import palm
    live = palm.published(body)
    v, j, w, *indices = body.hand_surface(indexed=live is not None)
    lead = j[np.arange(len(v)), w.argmax(1)]
    for side in SIDES:
        ids = np.array([name.startswith(side + "Hand") for name in body.names])[lead]
        part = parts(body, side, v[ids], lead[ids])
        skin = None
        if live is not None:
            data, names, near = live
            skin = palm.Skin(data, names, body, v[ids], near[indices[0][ids]])
        yield Surface(body.pivot, v[ids], j[ids], w[ids], part, skin)


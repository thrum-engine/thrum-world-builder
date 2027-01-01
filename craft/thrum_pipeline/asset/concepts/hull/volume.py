"""Intersect signed silhouette distances in real units. Limit memory to a single prop."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from .views import CHARTS, index, project


def pull(mask, ranks, size, view):
    """Lift one perspective-free outline to a signed distance field. Inside is negative."""
    right, down, _ = CHARTS[view]
    a, b = index(right), index(down)
    unit = min(size[a] / mask.shape[1], size[b] / mask.shape[0])
    fill = np.pad(np.uint8(mask), 2)
    outer = cv2.distanceTransform(1-fill, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    inner = cv2.distanceTransform(fill, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    pixels = (outer-inner-np.sign(outer-inner)*.5)*unit

    def axis(i, sign, length):
        centres = ranks[i] - (size[1]/2 if i == 1 else 0)
        return np.float32((.5 + np.sign(sign)*centres/size[i])*length + 1.5)

    u, v = np.meshgrid(axis(a,right,mask.shape[1]), axis(b,down,mask.shape[0]), indexing="ij")
    layer = cv2.remap(pixels,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # Replicating distances beyond the crop can shift the zero crossing of a
    # full-width flat face. Continue the metric outer distance past that rim.
    outside = np.maximum.reduce((1.5-u,1.5-v,u-(1.5+mask.shape[1]),v-(1.5+mask.shape[0])))
    layer = np.where(outside > 0, np.maximum(layer, outside*unit), layer)
    return np.moveaxis(layer[..., None], (0,1), (a,b))


def carve(masks, size, pitch, bevel):
    coords = []
    for i, d in enumerate(size):
        n = int(np.ceil(d / pitch)) + 6
        centre = d / 2 if i == 1 else 0
        coords.append(centre + (np.arange(n, dtype="f")-(n-1)/2)*pitch)
    # Opposite views constrain the same axis. Intersect them without a
    # bevel first, so adding a matching back photograph cannot shrink the body.
    layers = {}
    for view, mask in masks.items():
        axis = index(CHARTS[view][2])
        layer = pull(mask, coords, size, view)
        layers[axis] = layer if axis not in layers else np.maximum(layer, layers[axis])
    if len(layers) == 1:
        layers[1] = (np.abs(coords[2]) - size[2]/2)[None,None,:]
    field = layers.pop(2)
    for axis in sorted(layers):
        other = layers[axis]
        if bevel:
            weight = np.maximum(0, 1 - np.abs(field-other)/bevel)
            field = np.maximum(field,other) + .25*bevel*weight*weight
        else:
            field = np.maximum(field,other)
    if field.min() >= 0:
        raise ValueError("No solid remains. Check the viewing directions and proportions.")
    return np.ascontiguousarray(field,dtype="f"), coords


def closed(points, faces):
    # One incoming and one outgoing occurrence of each undirected edge.
    edges = np.concatenate((faces[:, [0,1]],faces[:, [1,2]],faces[:, [2,0]]))
    n = np.int64(len(points))
    a,b = edges.astype(np.int64).T
    return (np.all(a != b) and np.array_equal(np.sort(a*n+b), np.sort(b*n+a)) and
            np.unique(a*n+b).size == len(a))


def signed_volume(points, faces):
    a,b,c = np.asarray(points,dtype=np.float64)[faces].transpose(1,0,2)
    return float(np.einsum("ij,ij->", a, np.cross(b,c)) / 6)


def surface(field, coordinates):
    from skimage.measure import marching_cubes
    from trimesh import Trimesh
    from trimesh.smoothing import filter_taubin

    inside, count = ndi.label(field < 0)
    sizes = np.bincount(inside.ravel(), minlength=2)[1:]
    main = 1 + np.argmax(sizes)
    removed = 1 - sizes.max()/sizes.sum()
    if removed > .02:
        raise ValueError(f"{count} disconnected volumes, {removed:.1%} outside the largest. Separate the parts.")
    if count > 1:
        field[(inside>0) & (inside!=main)] *= -1
    step = float(coordinates[0][1] - coordinates[0][0])
    pts, faces, _, _ = marching_cubes(field, level=.000137 * step, allow_degenerate=False)
    pts = np.float64(pts)*step + np.array([a[0] for a in coordinates],dtype="d")
    mesh = Trimesh(pts,faces,process=False)
    # Two mild shrink/expand pairs remove grid chatter while leaving lettering
    # entirely in the texture and preserving measured profile breaks.
    filter_taubin(mesh, lamb=.34, nu=.36, iterations=4)
    points = np.float32(mesh.vertices)
    points[:,1] -= points[:,1].min()
    faces = np.array(mesh.faces, dtype=np.uint32)
    volume = signed_volume(points,faces)
    if volume < 0:
        faces = np.ascontiguousarray(faces[:,::-1])
    if not closed(points,faces) or abs(volume) < step**3 * 6:
        raise ValueError("The reconstructed solid is open or degenerate. Check the silhouettes and grid size.")
    return points, faces, dict(volume_m3=abs(volume), triangles=len(faces),
                              components=int(count), removed_fraction=round(float(removed),7))


def raster(uv, faces, wh):
    mask = np.zeros(wh[::-1], dtype="uint8")
    xy = np.int32(np.rint((uv*wh-.5)*16))
    for triangle in xy[faces]:
        cv2.fillConvexPoly(mask,triangle,1,shift=4)
    return mask != 0


def overlay(a,b):
    rgb = np.full(a.shape+(3,), (31,35,39), dtype="uint8")
    rgb[a & b] = [174,183,181]
    rgb[a & ~b] = [246,129,67]
    rgb[~a & b] = [65,170,249]
    return Image.fromarray(rgb)


def compare(points, faces, masks, size, out=None):
    scores = {}
    for name, mask in masks.items():
        scale = 384/max(mask.shape)
        shape = tuple(max(8,round(d*scale)) for d in mask.shape[::-1])
        a = cv2.resize(np.uint8(mask),shape,interpolation=cv2.INTER_AREA).astype(bool)
        b = raster(project(points,size,name),faces,shape)
        scores[name] = round(float(np.count_nonzero(a & b)/np.count_nonzero(a | b)),5)
        if out is not None:
            tile = ImageOps.pad(overlay(a,b),(384,384), color="#1f2327")
            tile.save(out/(name + "-comparison.png"))
    return scores

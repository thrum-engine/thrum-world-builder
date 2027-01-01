"""Bake six registered orthographic projections into one relightable material.

Each face gets a gutter for mip filtering. Near a ridge, photographs from the
adjacent side contribute only when they can see the same point on the hull.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..geometry.finish import FINISHES, blur, linear, luma, maps, srgb
from ..geometry.isolate import read_subject
from .views import CHARTS, axes, images, index
from .volume import carve

PAD = .033


def sample(image, u, v):
    return cv2.remap(image, np.float32(u), np.float32(v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def extend(image, valid):
    if not valid.any():
        raise ValueError("An orthographic chart has no coverage")
    indices = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return image[tuple(indices)]


@dataclass
class Plate:
    normal: np.ndarray
    positions: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    source: np.ndarray | None = None


def plate(view, size, field, coords, pitch, count):
    right, down, towards = CHARTS[view]
    a,b,c = index(right),index(down),index(towards)
    block = field.transpose(b,a,c)[::int(np.sign(down)),::int(np.sign(right)),::int(np.sign(towards))]
    void = block < 0
    valid = void.any(axis=2)
    last = np.where(valid, block.shape[2]-1-void[:,:,::-1].argmax(axis=2), 0)
    value = np.take_along_axis(block,last[...,None],axis=-1)[...,0]
    next_value = np.take_along_axis(block,(last+1)[...,None],axis=-1)[...,0]
    t = np.clip(-value/np.maximum(next_value-value,1e-10),0,1)
    z = ((last + t)-(len(coords[c])-1)*.5)*pitch
    z = extend(np.float32(z),valid)
    # Derive a stable normal for projection weights from the signed field.
    # A crease in depth alone may be an occluding part, not a local slope.
    grad = np.stack([np.take_along_axis(np.gradient(block,axis=i),last[...,None],axis=-1)[...,0]
                     for i in (1,0,2)],axis=2)
    grad = extend(grad,valid)
    p = ((np.arange(count,dtype="f")+.5)/count-PAD)/(1-2*PAD)-.5
    x, y = np.meshgrid(p*size[a], p*size[b])
    u = x/pitch + (len(coords[a])-1)*.5
    v = y/pitch + (len(coords[b])-1)*.5
    z = sample(z,u,v)
    basis = axes(view)
    facing = sample(grad,u,v) @ basis
    facing /= np.maximum(1e-9, np.linalg.norm(facing,axis=2,keepdims=True))
    positions = np.stack((x,y,z),axis=-1) @ basis
    return Plate(facing, positions, z, sample(valid.astype("f"),u,v)>.45)


def study(path, observation, plane, amount):
    rgb, alpha, _ = read_subject(path)
    x,y,r,b = observation["bounds_px"]
    raw = rgb[y:b,x:r]
    n = len(plane.valid)
    w = ((np.arange(n,dtype="f")+.5)/n-PAD)/(1-2*PAD)
    u,v = np.meshgrid(w*(r-x)-.5, w*(b-y)-.5)
    # Copy inward colour to transparent texels before filtering. The artist's
    # backdrop cannot bleed onto a bevel, even when it is a bright white matte.
    albedo = sample(extend(raw,alpha[y:b,x:r]>.90),u,v)
    light = linear(albedo)
    # Fit only a broad, bounded illumination trend. Do not remove dark material
    # bands, printing, or recesses as if they were shadows.
    value = luma(light)
    valid = plane.valid & (value>.018) & (value<.84)
    if amount and np.count_nonzero(valid)>200:
        y,x = np.ogrid[-.5:.5:complex(n),-.5:.5:complex(n)]
        dx,dy = np.broadcast_arrays(np.float32(x),np.float32(y))
        design = np.stack((dx,dy,np.ones_like(dx)),axis=-1)
        select = np.where(valid.ravel())[0][::max(1,n*n//12000)]
        a = design.reshape(-1,3)[select]
        b = np.log(np.maximum(value.ravel()[select],.01))
        w = np.ones_like(b)
        for _ in range(4):
            beta = np.linalg.lstsq(a*w[:,None],b*w,rcond=None)[0]
            w = np.minimum(1,.17/np.maximum(abs(a@beta-b),1e-5))
        gain = np.exp(-amount*(design[...,:2] @ np.clip(beta[:2],-.29,.29)))
        light *= gain[...,None]
    return np.float32(np.clip(light,0,1))


def infer(plates, view, seed):
    # Extrapolate texture from edges on unobserved sides without mirroring
    # lettering across the whole reverse face.
    opposite = {"left":"profile","profile":"left","base":"top","top":"base"}
    other = plates.get(opposite.get(view))
    if other is not None and other.source is not None:
        return other.source[::-1] if view in {"base","top"} else other.source[:,::-1]
    front = plates["front"].source
    n = len(front)
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.linspace(0,1,n,dtype="f"),np.linspace(0,1,n,dtype="f"))
    f = blur(cv2.resize(rng.standard_normal((16,16),dtype="f"),(n,n)),2)
    if view in {"top","base"}:
        u,v = xx, (.046 if view=="top" else .954)+.016*f
    else:
        u,v = (.945 if view=="profile" else .055)+.016*f, yy
    return blur(sample(front,u*n,v*n),1.25)


def blend(plates, view, size, pitch, seed):
    own = plates[view]
    n = len(own.valid)
    direction = axes(view)[2]
    base = own.source if own.source is not None else infer(plates, view, seed)
    if len(plates)==1:
        return base
    weight = np.maximum(.25, own.normal @ direction)**4
    rgb = base*weight[...,None]
    for name,plane in plates.items():
        if name == view or plane.source is None:
            continue
        right,down,face = axes(name)
        k = np.maximum(0, own.normal @ face)
        ok = (k>.2) & own.valid
        if not ok.any():
            continue
        xyz = own.positions[ok]
        u,v = ((xyz/size) @ np.stack((right,down),axis=1) * (1-2*PAD) + .5).T*n - .5
        # Remap a packed list of candidate pixels without exceeding OpenCV's
        # 32767-element per-axis limit.
        def fetch(array):
            shape = (-1,512)
            padding = (-len(u)) % shape[1]
            return sample(array,np.pad(u,(0,padding)).reshape(shape),
                          np.pad(v,(0,padding)).reshape(shape)).reshape((-1,)+array.shape[2:])[:len(u)]
        distance = abs(fetch(plane.depth)-(xyz @ face))
        w = k[ok]**4 * np.clip(1.7-distance/(pitch*1.6),0,1)
        rgb[ok] += w[:,None]*fetch(plane.source)
        weight[ok] += w
    mixed = rgb/weight[...,None]
    return extend(mixed,own.valid)


def bake(task, fit, masks):
    size = np.float32(fit["size_m"])
    pitch = fit["pitch_m"]
    volume, coords = carve(masks, size, pitch, fit["bevel_m"])
    count = task.options.get("texture",512)
    plates = {name: plate(name,size,volume,coords,pitch,count) for name in CHARTS}
    amount = task.options.get("delight",.75)
    for name,path in images(task):
        frame = plates[name]
        frame.source = study(path, fit["observations"][name], frame, amount)
    finish = np.array(FINISHES[task.options.get("material","paint")],dtype="f")
    seed = task.options.get("seed",19)
    atlas = [np.empty((2*count,3*count,3),dtype="f") for _ in range(3)]
    for i,view in enumerate(CHARTS):
        row,col = divmod(i,3)
        color = srgb(blend(plates,view,size,pitch,seed+i))
        packed = maps(color, finish, seed+i, task.options.get("relief",1))
        for image,tile in zip(atlas,packed):
            image[row*count:(row+1)*count,col*count:(col+1)*count] = tile
    return atlas, plates

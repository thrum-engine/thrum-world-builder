"""Recover a reusable cylindrical paint layer from one or two axial photographs."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..geometry.finish import FINISHES, linear, luma, srgb
from .caps import atlas
from .measure import silhouette

# Reserve both ends of a wrap for internal faces, end grain and rims.
BORDER = .086


def isolate_paint(rgb, mid, radius, width, amount):
    # Gather samples on the visible half at equal angles. Suppress the final
    # few degrees of silhouette antialiasing and edge background contamination.
    angles = np.linspace(-1.478, 1.478, width, dtype="f")
    x = mid[:,None] - .5 + np.maximum(1, radius[:,None]-2) * np.sin(angles)
    y = np.broadcast_to(np.arange(len(mid), dtype="f")[:, None], x.shape)
    projected = cv2.remap(rgb, np.float32(x), y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    radiance = linear(np.clip(projected, .001, 1))
    brightness = np.log(.016 + luma(radiance))
    # A stable lateral gradient recurring on unrelated rings is likely light.
    # Work in log brightness. Retain the pigment hue even at glancing angles.
    relative = brightness - np.median(brightness, axis=1, keepdims=True)
    falloff = ndi.gaussian_filter1d(np.median(relative, axis=0), max(1., width*.017))
    falloff -= np.quantile(falloff, .54)
    falloff = np.clip(falloff, -.72, .68)
    adjusted = radiance * np.exp(-amount * falloff[None, :, None])

    # Estimate a coloured side light only from chromatic drift shared by
    # most rows. Preserve local glaze, painted motifs and specimen markings.
    log_chroma = np.log(.035+radiance) - brightness[:,:,None]
    offset = log_chroma - np.median(log_chroma,axis=1,keepdims=True)
    tint = ndi.gaussian_filter1d(np.median(offset,axis=0), max(1.,width*.035),axis=0)
    tint = np.clip(tint - np.median(tint,axis=0), -.28,.28)
    adjusted *= np.exp(-.86*amount*tint[None,:,:])
    # The top of a turned shoulder and its underside respond differently.
    # Correct only the component statistically associated with the observed
    # slope. A painted band on a straight cylinder must keep its contrast.
    derivative = np.gradient(ndi.gaussian_filter1d(radius, max(1, len(mid)*.004)))
    slope = derivative / np.hypot(derivative, 1)
    row = np.median(np.log(.016 + luma(adjusted)), axis=1)
    local = row - ndi.gaussian_filter1d(row, max(2, len(mid)*.037))
    use = (abs(slope) > .16) & (abs(slope)<.94)
    gain = 0.
    if use.sum() > 25:
        gain = float(np.clip(np.median(local[use]/slope[use]), -.34, .63))
        adjusted *= np.exp(-slope[:,None,None]*gain*amount)
    # Strong white glints on saturated pigment are particularly noticeable
    # when lit from the opposite side. Replace the excess local luminance
    # conservatively rather than flattening the diffuse pattern.
    y0 = luma(adjusted)
    clip = np.maximum(0, y0 - cv2.GaussianBlur(y0, (0,0), max(1,width*.044), sigmaY=2) - .12)
    achromatic = np.maximum(0, 1 - np.ptp(projected, axis=2) * 7)
    adjusted *= (1 - .75*amount*achromatic*clip/(y0+.02))[...,None]
    return np.float32(np.clip(srgb(adjusted), 0, 1)), dict(
        lateral_ev=np.round(falloff[::max(1,width//16)] / np.log(2), 3).tolist(), vertical_log_gain=round(gain,4))


def wrap(task, fit):
    options = task.options
    edge = options.get("texture", 1024)
    h, w = edge, edge*2
    strength = options.get("delight", .96)
    u = (np.arange(w,dtype="f")+.5)/w
    t = 1 - ((np.arange(h,dtype="f")+.5)/h - BORDER)/(1 - 2*BORDER)
    angle = (u - .5) * (np.pi * 2)
    # The unseen back uses a continuous mirrored finish. For paired views
    # join the two real projections across narrow side bands.
    def sample_view(path, crop=None, sign=1):
        rgb, _, _, radius, mid = silhouette(path, crop)
        strips, light = isolate_paint(rgb, mid, radius, min(1536, w//2), strength)
        height, width = strips.shape[:2]
        s = np.arcsin(np.sin(angle) * .995) * (sign/2.956) + .5
        tx = np.broadcast_to(np.clip(s, 0, 1) * (width-1), (h,w))
        ty = np.broadcast_to((1-np.clip(t, .003, .997))[:,None] * (height-1), (h,w))
        return cv2.remap(strips, np.float32(tx), np.float32(ty), cv2.INTER_LANCZOS4,
                         borderMode=cv2.BORDER_REPLICATE), light
    color, front = sample_view(task.primary, options.get("crop"))
    light = {"front": front}
    if "back" in task.views:
        other, light["back"] = sample_view(task.views["back"], sign=-1)
        alpha = np.clip(.5 + np.cos(angle)*3,0,1)
        alpha = alpha**2 * (3 - 2*alpha)
        color = color * alpha[None,:,None] + other * (1 - alpha[None,:,None])
    material = np.tile(np.float32(FINISHES[fit["material"]]), (h,1))
    for k,j in (("roughness",0),("metallic",1)):
        if k in options:
            material[:,j] = options[k]
    body = (t > .05) & (t < .95)
    for band in options.get("bands", []):
        used = (t>=band["from"]) & (t<=band["to"])
        body &= ~used
        material[used] = FINISHES[band["material"]]
    # Extend the nearest finish over unseen surfaces. Do not continue a
    # projected highlight or a thin line of background down an inner wall.
    for top in (True, False):
        target = color if top else color[::-1]
        cut = round(h*BORDER)
        rim = target[cut+1:cut+max(4, round(h*.014))].mean(axis=0)
        blend = np.minimum(1, np.linspace(0, 1, cut)**2 * 1.8)[:,None,None]
        target[:cut] = np.mean(rim,axis=0)*(1-blend)+rim[None,:,:]*blend
    return atlas(task, fit, color, material, body), light

"""Source-derived blade colour, shading residuals and metric tangent relief."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def save(path, values):
    Image.fromarray(np.uint8(np.clip(values * 255+.5, 0, 255))).save(path, compress_level=4)


def linear(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb+.055) / 1.055)**2.4)


def srgb(rgb):
    return np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb**(1/2.4)-.055)


def _path(luminance, mask, blade):
    """Trace the best continuous bright ridge from attachment to tip.

    The centre prior strengthens at the ends. Smoothness discourages a
    sharp turn onto one of the lateral veins. A low-confidence image
    still yields the straight line between the measured endpoints.
    """
    h = len(mask)
    start, end = (np.array(blade[k])*h-.5 for k in ("base", "tip"))
    ys = np.arange(round(start[1]), round(end[1])-1, -1)
    line = np.linspace(start[0], end[0], len(ys))
    g = ndi.gaussian_filter
    bright = g(luminance, (.009*h, .0014*h))-g(luminance, (.009*h, .011*h))
    x = np.arange(h)
    penalty = ((x[None, :] - line[:, None]) / (.06*h))**2
    cost = penalty + (~mask[ys]) * 8 - np.clip(bright[ys]*6, -.5, 2.5)
    score = 2*penalty[0]
    prev = np.zeros_like(cost, dtype=np.int16)
    for j in range(1, len(ys)):
        choices = np.array([np.roll(score, -1)+.22, score, np.roll(score, 1)+.22])
        prev[j] = 1 - choices.argmin(axis=0)
        score = choices.min(axis=0)+cost[j]
    q = int((score+penalty[-1]*8).argmin())
    seam = np.empty_like(line)
    for j in reversed(range(len(ys))):
        seam[j] = q
        q += prev[j, q]
    smoothed = ndi.gaussian_filter1d(seam, max(h*.011, 1))
    w = np.minimum(1, np.minimum(np.arange(len(ys)), np.arange(len(ys))[::-1])/(h*.04))
    smoothed = smoothed*w + line*(1-w)
    centre = np.interp(x, ys[::-1], smoothed[::-1])
    blade["midrib_u"] = [round(float(t), 6) for t in
                          np.interp(np.linspace(0, 1, 33), np.linspace(0, 1, len(smoothed)), smoothed+.5)/h]
    return np.abs(x[None, :]-centre[:, None])


def _ages(rgb, alpha, normal, orm, vein, seed):
    """Use one measured cuticle for a flush, mature and two older states."""
    n = len(alpha)
    rng = np.random.default_rng(seed)
    y, x = np.indices(alpha.shape)/n
    edge = ndi.distance_transform_edt(alpha>.5)
    # Low-frequency age marks follow the blade margin. Existing pigment
    # changes and errors in the isolated concept stay visible in every tile.
    spots = ndi.gaussian_filter(rng.normal(size=alpha.shape), n*.008)
    edge_decay = np.exp(-edge/(n*.033))
    bronze = np.array([.30, .11, .018])
    patches = np.clip((spots/spots.std() + 1.45*edge_decay - 1.55)*.56, 0, .86)
    patches *= (1-.76*vein)
    # Choose one outer-margin position already on the existing silhouette.
    candidates = np.argwhere((edge > 0) & (edge < 2) & (y > .29) & (y < .74) & (x > .51))
    damage = np.zeros_like(alpha)
    if len(candidates):
        j, i = candidates[rng.integers(len(candidates))]/n
        for dy, dx, r in [(0, .003, .026), (.025, .001, .014), (-.019, .01, .016)]:
            distance = np.hypot(y-j-dy, x-i-dx)
            damage = np.maximum(damage, np.clip((r-distance)*n+.5, 0, 1))
    for k in range(4):
        color = rgb.copy()
        local = alpha.copy()
        finish = orm.copy()
        if k == 1:
            color *= [1.32, 1.23, .86]
            finish[..., 1] -= .07
        if k == 2:
            age = patches[..., None]
            color = color * [1.05, .86, .73]*(1-age) + bronze*age
            finish[..., 1] += .04+.12*patches
        if k == 3:
            color *= [.84, .93, .81]
            finish[..., 1] += .06
            local *= 1-damage
        yield np.dstack((srgb(color), local)), normal, finish


def extract(tex, blade, out, *, strength, roughness, seed):
    n = len(tex)
    alpha = tex[..., 3]
    mask = alpha > .5
    nearest = tuple(ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True))
    rgb = linear(tex[..., :3][nearest])
    # Gaussian normalized convolution avoids measuring the white backdrop
    # as a light source, even around a perforation or the lobes of a maple.
    y = np.log(np.maximum(.001, rgb @ LUMA))
    weights = np.minimum(1, alpha*2) * mask
    g = ndi.gaussian_filter
    low = g(y*weights, n*.063)/np.maximum(.00001, g(weights, n*.063))
    median = float(np.median(low[mask]))
    correction = (np.clip(median-low, -.68, .68)*strength)[nearest]
    albedo = rgb*np.exp(correction[..., None])

    dist = _path(y, mask, blade)
    metres = blade["m_per_uv"]/n
    # A de-lit concept cannot determine true 3D relief. Estimate a
    # micrometre-scale ridge field from two residual bands, then take
    # derivatives in metres. The midrib itself also has a mesh crease.
    veins = np.clip((g(y, n*.0014)-g(y, n*.006))*2.2, 0, 1)
    grain = np.clip(y-g(y, n*.0018), -.36, .36)
    central = np.exp(-.5*(dist/(n*.0039))**2)
    relief = ((veins*.000105 + grain*.000077 + central*.00015)*mask)[nearest]
    dy, dx = np.gradient(relief, metres)
    # glTF uses V increasing in the image's down direction. Tangent
    # handedness follows the exported mesh UVs.
    slopes = np.stack([-dx, -dy, np.ones_like(dx)], axis=2)
    normal = .5+.5*slopes/np.linalg.norm(slopes, axis=2, keepdims=True)
    ao = np.clip(.99 + np.minimum(grain, 0)*.24, .89, 1)
    rough = np.clip(roughness+.11*veins+.18*grain+.03*central, .24, .90)
    orm = np.stack([ao, rough, np.zeros_like(ao)], axis=2)
    ages = list(_ages(albedo, alpha, normal, orm, veins, seed))
    for channel, filename in enumerate(("blade.png", "blade-normal.png", "blade-orm.png")):
        atlas = np.concatenate([np.concatenate([a[channel] for a in pair], axis=1)
                                for pair in (ages[:2], ages[2:])])
        save(out/filename, atlas)
    save(out/"source.png", tex)
    # Keep photometric evidence in the fit directory alongside the masks.
    save(out/"gain.png", .5+correction/1.36)
    return {
        "albedo_srgb": np.round(np.median(srgb(albedo[mask]), axis=0).astype(float), 4).tolist(),
        "estimated_relief_mm": round(float(np.ptp(relief[mask]))*1000, 4),
        "normal_p95_deg": round(float(np.degrees(np.percentile(np.arctan(np.hypot(dx, dy)[mask]), 95))), 2),
        "roughness_range": [round(float(v), 4) for v in np.quantile(rough[mask], [.02, .98])],
        "light_log_std_before": round(float(np.std(low[mask])), 5),
        "light_log_std_after": round(float(np.std((low+correction)[mask])), 5),
    }

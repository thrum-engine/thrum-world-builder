"""Identify periodic held and skipped exposures before fitting the skeleton.

A change to the observation clock is supported only by repeated evidence of
both missing motion and double motion. The two cameras always share one clock.
The film itself, its duration, and real holds in a performance stay untouched.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def differences(rgb: np.ndarray) -> np.ndarray:
    import cv2
    previous = None
    diff = []
    for image in rgb:
        mono = cv2.cvtColor(cv2.resize(image,(192,192),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
        if previous is not None:
            diff.append(np.sqrt(np.mean((mono.astype(float)-previous)**2)))
        previous = mono
    return np.array(diff)


def events(uv: np.ndarray, pixel_motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where every moving track stopped at once, and where the pose advanced twice.

    uv has frames, markers from both views, and pixel coordinates. Do not mix
    displacements from anatomically different, occluded or inferred markers.
    """
    import warnings
    if uv.ndim!=3 or uv.shape[-1]!=2 or len(uv)-1!=len(pixel_motion):
        raise ValueError("Expected marker tracks and one image change per interval")
    dx=np.diff(uv,axis=0)
    speed=np.linalg.norm(dx,axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        motion=np.nanmedian(speed,axis=1)
    enough=np.isfinite(speed).sum(axis=1)>=3
    # Compare against neighbouring exposures, never against another clip's speed.
    med=median_filter(np.nan_to_num(motion),size=7,mode="reflect")
    typical=median_filter(pixel_motion,size=7,mode="reflect")
    held=np.flatnonzero(enough & (motion < .20*med) & (pixel_motion < .33*typical))
    none=np.empty(0,dtype=int)
    if len(held)<3:
        return none,none
    period=np.median(np.diff(held))
    if period<3 or period>max(3,len(dx)//3):
        return none,none
    # Both sides of a skipped exposure have to agree with the larger step.
    # Joint motion can change direction. Compare vectors rather than speeds.
    valid=np.ones(len(dx),bool)
    valid[held]=False
    score=np.full(len(dx),np.nan)
    seq=np.flatnonzero(valid)
    for k,i in enumerate(seq):
        nearby=seq[max(k-2,0):k+3]
        nearby=nearby[nearby!=i]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            expected=np.nanmedian(dx[nearby],axis=0)
        size=np.linalg.norm(expected,axis=-1)
        use=(size>np.nanmedian(motion)*.40)&np.isfinite(dx[i]).all(1)&np.isfinite(expected).all(1)
        if use.sum()<2:
            continue
        r=dx[i,use]
        v=expected[use]
        unit=size[use]
        # Robust contrast between a single and a double interval.
        one=np.linalg.norm(r-v,axis=1)
        two=np.linalg.norm(r-2*v,axis=1)
        score[i]=np.median((one-two)/unit)
    proposed=[]
    for a,b in zip(held,np.r_[held[1:],len(dx)]):
        if not (period-1<=b-a<=period+1):
            continue
        section=score[a+1:b]
        if not len(section) or not np.isfinite(section).any():
            continue
        at=a+1+int(np.nanargmax(section))
        proposed.append((a,at,score[at]))
    # A quiet gesture or sustained hold has no train of matching skipped frames.
    if len(proposed)<3 or np.median([s for _,_,s in proposed])<=0:
        return none,none
    gap=np.array([i-a for a,i,s in proposed if s>0])
    offset=int(np.median(gap))
    candidates=[(a,i if s>0 else a+offset) for a,i,s in proposed
                if s>0 or (np.mean(gap==offset)>.65 and a+offset<len(dx) and a+offset not in held)]
    if len(candidates)<3:
        return none,none
    return tuple(np.asarray(c,dtype=int) for c in zip(*candidates))


def exposures(uv: np.ndarray, pixel_motion: np.ndarray) -> np.ndarray:
    """Map source frames to integer exposure times. No observations at a skipped tick."""
    repeat,skip=events(uv,pixel_motion)
    dt=np.ones(len(pixel_motion),int)
    dt[repeat]=0
    dt[skip]=2
    return np.r_[0,np.cumsum(dt)]

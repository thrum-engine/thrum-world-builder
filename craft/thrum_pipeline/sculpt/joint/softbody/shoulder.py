"""Shoulder rotation shared by the range preview and the soft tissue solver."""
import numpy as np
from scipy.spatial.transform import Rotation


def collar(d: np.ndarray, side: int) -> Rotation:
    """Turn of the collar bone and shoulder blade for an arm that points along `d` in the chest's frame."""
    ease = lambda t: (lambda c: c * c * (3 - 2 * c))(min(max(t, 0.0), 1.0))
    rise = np.arcsin(np.clip(d[1], -1, 1)) + np.pi / 2
    up, fore = 0.5 * ease((rise - 0.5) / 2.1), d[2] * 0.22 * ease((rise - 0.3) / 1.0)
    return Rotation.from_rotvec([0, 0, up * side]) * Rotation.from_rotvec([0, -fore * side, 0])


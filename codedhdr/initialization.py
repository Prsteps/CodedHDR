"""Initialization (Sec. 3.3): every valid reading divided by its exposure; saturated, too dark or missing readings are filled with
the nearest valid reading of the same plane (`classical_fill`)."""
import numpy as np
from scipy.ndimage import distance_transform_edt

DARK_FLOOR = 1.5e-3     # readings at or below this carry no usable signal


def classical_fill(meas: np.ndarray, valid: np.ndarray, amap: np.ndarray) -> np.ndarray:
    """
    Args:
        meas: [4, H, W] readings; valid: [4, H, W] bool mask; amap: [4, H, W] relative exposures.

    Returns:
        [4, H, W] radiance estimate.
    """
    est = meas / amap
    out = np.empty_like(est)
    for c in range(4):
        v = valid[c]
        if v.all():
            out[c] = est[c]
            continue
        _, (iy, ix) = distance_transform_edt(~v, return_indices=True)
        out[c] = est[c][iy, ix]
    return out

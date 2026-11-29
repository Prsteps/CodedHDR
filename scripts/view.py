"""Save a reconstruction (or a frame of one) as PNG images at given exposure values.

The R, G1, G2, B planes are combined into a half-resolution RGB image (no demosaicing), white-balanced, scaled by 2^EV and gamma
encoded. Real captures are stored in the sensor's readout orientation; --rotate turns them upright.

usage: python scripts/view.py OUT/name_hqs.npy --frame 3 --ev 0 -3 --wb 2.4448 1.9576 --rotate
"""
import argparse
import os

import numpy as np
from PIL import Image


def to_rgb(planes, wb, ev, peak):
    rgb = np.stack([planes[0] * wb[0], 0.5 * (planes[1] + planes[2]), planes[3] * wb[1]], -1)
    v = np.clip(rgb / peak * 2.0 ** ev, 0, 1) ** (1 / 2.2)
    return (v * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", help="reconstruction .npy, [4, H, W] or [T, 4, H, W]")
    ap.add_argument("--frame", type=int, default=0, help="frame of a video")
    ap.add_argument("--ev", type=float, nargs="+", default=[0.0], help="exposure values relative to the long exposure")
    ap.add_argument("--wb", type=float, nargs=2, default=[1.0, 1.0], help="gains of red and blue (IMX378: 2.4448 1.9576)")
    ap.add_argument("--rotate", action="store_true", help="rotate by 180 degrees (real captures)")
    a = ap.parse_args()
    x = np.load(a.path)
    planes = x[a.frame] if x.ndim == 4 else x
    for ev in a.ev:
        img = to_rgb(planes, a.wb, ev, peak=1.0)
        if a.rotate:
            img = img[::-1, ::-1]
        out = f"{os.path.splitext(a.path)[0]}_f{a.frame}_ev{ev:+g}.png"
        Image.fromarray(np.ascontiguousarray(img)).save(out)
        print(out)


if __name__ == "__main__":
    main()

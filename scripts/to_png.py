"""Render a reconstruction as PNG images with a tone map (codedhdr/isp.py).

Simulated inputs use the Reinhard tone map of the paper's figures with the colour matrix of the simulated camera and the statistics
of the reference `gt` (Figs. 4 and 5); real captures use an exposure fusion of the white-balanced, upright radiance. The display
settings come from the `display` entry of the input's meta; --frames selects frames of a video.

Input : the reconstruction (.npy, [4, H, W] or [T, 4, H, W]) and the input .npz it was reconstructed from.
Output: OUT/<name>[_fNN].png, and OUT/<name>_ref[_fNN].png for the reference when the input holds one.

usage: python scripts/to_png.py --est out_image/image_sihdr117_zigzag_8bit_hqs.npy --input samples/image_sihdr117_zigzag_8bit.npz --out png
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codedhdr.isp import ExposureFusion, ReinhardDisplay, real_frames  # noqa: E402


def save(img, path):
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(path)
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--est", required=True, help="reconstruction (.npy)")
    ap.add_argument("--input", required=True, help="input .npz (display settings in its meta, reference `gt` if any)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--frames", type=int, nargs="+", help="video frames to render (indices into the chunk); default: all")
    a = ap.parse_args()

    est = np.load(a.est).astype(np.float32)
    z = np.load(a.input)
    d = json.loads(str(z["meta"]))["display"]
    gt = z["gt"].astype(np.float32) if "gt" in z.files else None
    video = est.ndim == 4
    frames = (a.frames if a.frames is not None else range(est.shape[0])) if video else [None]
    name = os.path.basename(a.est)[:-4]
    os.makedirs(a.out, exist_ok=True)
    if d["tonemap"] == "fusion":          # real capture: one exposure gain and one set of fusion weights for the whole clip
        lin = real_frames(est, d["white_balance"], d.get("rotate", 0))
        fuse = ExposureFusion(lin)
        for t in frames:
            save(fuse(lin[t if video else 0]), os.path.join(a.out, f"{name}{f'_f{t:02d}' if video else ''}.png"))
        return
    # simulated: Reinhard with the statistics of the whole reference (of the estimate when there is none), as in scripts/to_video.py
    disp = ReinhardDisplay(d["white_balance"], d["cam_to_rgb"], gt if gt is not None else est)
    for t in frames:
        x = est[t] if video else est
        ref = None if gt is None else (gt[t] if video else gt)
        tag = f"_f{t:02d}" if video else ""
        save(disp(x), os.path.join(a.out, f"{name}{tag}.png"))
        if ref is not None:
            save(disp(ref), os.path.join(a.out, f"{name}_ref{tag}.png"))


if __name__ == "__main__":
    main()

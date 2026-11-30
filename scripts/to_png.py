"""Render a reconstruction as PNG images with the display of the paper's figures (codedhdr/isp.py).

The display settings come from the `display` entry of the input's meta: simulated inputs use the Reinhard tone map with the colour
matrix of the simulated camera and the statistics of the reference `gt` (Figs. 4 and 5); real captures use white balance, exposure
gain, 2^EV and gamma 1/2.2, rotated upright (Fig. 6). --ev overrides the exposure of the real-capture display; --frames selects frames
of a video.

Input : the reconstruction (.npy, [4, H, W] or [T, 4, H, W]) and the input .npz it was reconstructed from.
Output: OUT/<name>[_fNN][_evE].png, and OUT/<name>_ref[_fNN].png for the reference when the input holds one.

usage: python scripts/to_png.py --est out_image/image_sihdr117_zigzag_8bit_hqs.npy --input samples/image_sihdr117_zigzag_8bit.npz --out png
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codedhdr.isp import ReinhardDisplay, exposure_gain, gamma_display  # noqa: E402


def save(img, path):
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(path)
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--est", required=True, help="reconstruction (.npy)")
    ap.add_argument("--input", required=True, help="input .npz (display settings in its meta, reference `gt` if any)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--ev", type=float, nargs="+", help="exposures (EV) of the real-capture display; default: the input's")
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
    for t in frames:
        x = est[t] if video else est
        ref = None if gt is None else (gt[t] if video else gt)
        tag = f"_f{t:02d}" if video else ""
        if d["tonemap"] == "reinhard":
            # statistics of this frame's reference (of the estimate itself when there is no reference)
            disp = ReinhardDisplay(d["white_balance"], d["cam_to_rgb"], ref if ref is not None else x)
            save(disp(x), os.path.join(a.out, f"{name}{tag}.png"))
            if ref is not None:
                save(disp(ref), os.path.join(a.out, f"{name}_ref{tag}.png"))
        else:
            gain = d.get("gain") or exposure_gain(x, d["white_balance"])
            for ev in a.ev if a.ev is not None else [d.get("ev", 0.0)]:
                save(gamma_display(x, d["white_balance"], gain, ev, d.get("rotate", 0)), os.path.join(a.out, f"{name}{tag}_ev{ev:+g}.png"))


if __name__ == "__main__":
    main()

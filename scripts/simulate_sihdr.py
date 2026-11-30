"""Synthesize a coded RAW frame from an SI-HDR scene (Supp. Sec. C.1), as the input of reconstruct_image.py.

1. Reference: the five RAW exposures of the scene (3 EV apart) are black-subtracted and divided by the white level, the ratio
   between adjacent exposures is measured from photosites well exposed in both, and the exposures are averaged with the triangle
   weight of Debevec and Malik, ignoring readings within 0.02 of the black or white level; the central 1935 x 1935 photosites of each
   colour plane (3870 x 3870 of the mosaic) are kept.
2. Scale: the median long reading is 0.25, unless more than 15% of the long or 0.5% of the short readings would saturate.
3. Coded frame: the long and the 64 times shorter exposure are synthesized with Poisson-Gaussian noise (the calibrated noise model
   of the Sony IMX378) and quantized to 8 bits;
   each photosite keeps the exposure that the zig-zag pattern assigns to it. The noise is seeded by the scene name.

Input : a folder with the scene's five CR2 files (from the SI-HDR raw archive).
Output (.npz): meas [4, H, W] readings of the R, G1, G2, B planes (1 = saturation), amap [4, H, W] relative exposures, gt [4, H, W]
               the reference radiance on the same scale (float16), meta.

usage: python scripts/simulate_sihdr.py --raw-dir SIHDR_RAW/117 --scene 117 --out samples/image_sihdr117_zigzag_8bit.npz
"""
import argparse
import glob
import json
import os
import sys
import zlib

import numpy as np
import rawpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codedhdr.isp import cam_to_srgb_from_xyz  # noqa: E402

# SI-HDR camera (Canon): white level of the RAW files
WHITE = 15488.0
# merge
FLOOR = 0.02                    # readings within this of black or white get no weight
OVERLAP = (0.02, 0.9)           # readings used to measure the ratio between adjacent exposures
OVERLAP_MIN = 5000              # photosites needed for that measurement; otherwise the nominal 3 EV
CROP = 1935                     # kept size of each colour plane
# scale
KEY, MAX_LONG_SAT, MAX_SHORT_SAT = 0.25, 0.15, 0.005
# simulated sensor: the calibrated Sony IMX378 (Supp. D.2), 12-bit readings with black 257 and white 4095, 2.62 e-/DN,
# read noise 3.7 e-; the readings are quantized to 8 bits (steps of 16 DN)
DN_BLACK, DN_WHITE = 257.0, 4095.0
GAIN_E_PER_DN, READ_E, ADC_STEP = 2.62, 3.7, 16.0


def load_planes(path):
    """One CR2 frame as [4, H/2, W/2] R, G1, G2, B planes, black-subtracted and divided by the white level, in [0, 1]."""
    with rawpy.imread(path) as r:
        m = r.raw_image_visible.astype(np.float32)
        black = np.asarray(r.black_level_per_channel, np.float32)
    p = np.stack([m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2]])
    p = (p - black[:, None, None]) / (WHITE - black[:, None, None])
    return np.clip(p, 0.0, 1.0)


def center_crop(x, size=CROP):
    h, w = x.shape[-2:]
    y0, x0 = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(x[..., y0:y0 + size, x0:x0 + size])


def display_settings(path):
    """Display of the paper's figures for this camera: the as-shot white balance and the colour matrix camera RGB -> linear sRGB."""
    with rawpy.imread(path) as r:
        cw = np.asarray(r.camera_whitebalance, np.float64)
        xyz = np.asarray(r.rgb_xyz_matrix, np.float64)
    return {"tonemap": "reinhard", "white_balance": [cw[0] / cw[1], 1.0, cw[2] / cw[1]], "cam_to_rgb": cam_to_srgb_from_xyz(xyz).tolist()}


def merge(frames):
    """Step 1: radiance [4, H, W] in units of the middle exposure from the frames [n, 4, H, W] ordered from short to long."""
    n, mid = len(frames), len(frames) // 2
    lo, hi = OVERLAP
    step = np.empty(n - 1)
    for j in range(n - 1):
        a, b = frames[j], frames[j + 1]
        ok = (a > lo) & (a < hi) & (b > lo) & (b < hi)
        r = np.median(b[ok] / a[ok]) if ok.sum() >= OVERLAP_MIN else np.nan
        step[j] = r if (r == r and 4.0 < r < 16.0) else 8.0
    e = np.ones(n)
    for j in range(mid, n - 1):
        e[j + 1] = e[j] * step[j]
    for j in range(mid - 1, -1, -1):
        e[j] = e[j + 1] / step[j]
    w = np.clip(np.minimum(frames, 1.0 - frames) - FLOOR, 0.0, None)
    est = frames / e[:, None, None, None]
    den = w.sum(0)
    out = (w * est).sum(0) / np.maximum(den, 1e-12)
    bad = den < 1e-12                       # no usable reading: the shortest frame if it is bright, else the longest
    if bad.any():
        s, l = np.argmin(e), np.argmax(e)
        out[bad] = np.where(frames[s][bad] > 0.5, est[s][bad], est[l][bad])
    return out.astype(np.float32)


def expose(x, rng):
    """One exposure of radiance x (1 = long-exposure saturation): Poisson shot noise, Gaussian read noise, 8-bit quantizer, clip."""
    electrons = rng.poisson(np.clip(x, 0.0, 4.0) * (DN_WHITE - DN_BLACK) * GAIN_E_PER_DN)
    electrons = electrons + rng.normal(0.0, READ_E, x.shape)
    dn = np.clip(np.rint(electrons / GAIN_E_PER_DN / ADC_STEP) * ADC_STEP + DN_BLACK, 0.0, DN_WHITE)
    return np.clip((dn - DN_BLACK) / (DN_WHITE - DN_BLACK), 0.0, 1.0).astype(np.float32)


def simulate(irr, scene, ratio=64.0):
    """Steps 2-3: scaled reference, coded readings and exposure map, all [4, H, W]."""
    scale = min(KEY / max(float(np.median(irr)), 1e-12),
                1.0 / max(float(np.quantile(irr, 1.0 - MAX_LONG_SAT)), 1e-12),
                ratio / max(float(np.quantile(irr, 1.0 - MAX_SHORT_SAT)), 1e-12))
    x = irr * scale
    rng = np.random.default_rng(zlib.crc32(f"{scene}_{ratio:g}".encode()))
    long, short = expose(x, rng), expose(x / ratio, rng)
    # zig-zag pattern on the R, G1, G2, B planes: R short where (i + j) is odd, G1 long, G2 short, B short where (i + j) is even
    ii, jj = np.indices(x.shape[1:])
    odd = (ii + jj) % 2 == 1
    short_map = np.stack([odd, np.zeros_like(odd), np.ones_like(odd), ~odd])
    meas = np.where(short_map, short, long)
    amap = np.where(short_map, 1.0 / ratio, 1.0).astype(np.float32)
    return x, meas, amap, scale


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", required=True, help="folder with the five CR2 files of one SI-HDR scene")
    ap.add_argument("--scene", required=True, help="scene name, e.g. 117 (seeds the noise)")
    ap.add_argument("--ratio", type=float, default=64.0, help="exposure ratio")
    ap.add_argument("--out", required=True, help="output .npz")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.raw_dir, "*.CR2")) + glob.glob(os.path.join(a.raw_dir, "*.cr2")))
    frames = np.stack([center_crop(load_planes(f)) for f in files])
    frames = frames[np.argsort([float(np.median(f)) for f in frames])]          # short to long
    irr = merge(frames)
    gt, meas, amap, scale = simulate(irr, a.scene, a.ratio)

    meta = {"scene": f"SI-HDR scene {a.scene}", "pattern": "zigzag (Sony IMX378, SME mode)", "ratio": a.ratio,
            "readings": "simulated coded frame, Sony IMX378 noise model, 8-bit, (raw - black) / (white - black)", "gt": "reference HDR radiance (camera RGB planes)",
            "display": display_settings(files[0])}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, meas=meas, amap=amap, gt=gt.astype(np.float16), meta=json.dumps(meta))
    sat = float((np.where(amap < 1, 0, meas) >= 0.98).mean())
    print(f"{a.out}: {meas.shape}, scale {scale:.4g}, {len(files)} exposures, saturated long readings {100 * sat:.2f}%")


if __name__ == "__main__":
    main()

"""Cut a chunk of frames from a video of the CodedHDR SME dataset into the input of reconstruct_video.py.

The readings are normalized as for the paper results: the black level is the per-pixel dark mean (calibration/dark_mean_dn16.npy) at
the long photosites and the dark mean minus a per-colour offset at the short photosites, and the exposure ratio is the measured one
(both stored per video in meta.json, "preprocessing"). The crop is given in coordinates of the stored frame; it must start at an odd
row and column so that the RGGB planes start on red.

Output (.npz): meas_u16 / meas_scale [T, 4, h/2, w/2] readings of the R, G1, G2, B planes (1 = saturation, clipped at 0),
               amap [4, h/2, w/2] relative exposures (1 long, 1 / ratio short), meta (frames, ratio, duty, crop).

usage: python scripts/prepare_sme.py --dataset CodedHDR-SME-Video --scene scene21 --f0 41 --n 7 --crop 1 661 1848 3392 --out chunks
"""
import argparse
import json
import os

import numpy as np

SHORT_4X4 = np.array([[1, 1, 0, 1], [0, 0, 0, 1], [0, 1, 1, 1], [0, 1, 0, 0]], bool)   # stored-frame (row, col) mod 4, BGGR
NORM = 65520.0 - 4110.0                                                                    # 16-bit codes per unit reading
PLANES = ((0, 0), (0, 1), (1, 0), (1, 1))                                                  # R, G1 (red rows), G2 (blue rows), B


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, help="folder of the downloaded dataset")
    ap.add_argument("--scene", required=True, help="e.g. scene21")
    ap.add_argument("--f0", type=int, default=0, help="first frame")
    ap.add_argument("--n", type=int, default=7, help="number of frames")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "X0", "H", "W"), default=None,
                    help="crop in stored-frame coordinates (default: the whole frame)")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()

    d = os.path.join(a.dataset, "videos", a.scene)
    meta = json.load(open(os.path.join(d, "meta.json")))
    H, W, T = meta["height"], meta["width"], meta["num_frames"]
    y0, x0, ch, cw = a.crop or (1, 1, (H - 1) // 4 * 4, (W - 1) // 4 * 4)
    assert y0 % 2 == 1 and x0 % 2 == 1 and ch % 4 == 0 and cw % 4 == 0 and y0 + ch <= H and x0 + cw <= W, "bad crop"
    assert 0 <= a.f0 and a.f0 + a.n <= T, "frames out of range"
    raw = np.memmap(os.path.join(d, "coded_raw.bin"), dtype="<u2", mode="r", shape=(T, H, W))

    pp = meta["preprocessing"]
    ratio = float(pp["exposure_ratio_measured"])
    duty = meta["long_lines"] / meta["sensor_registers"]["0x0340"]                 # long exposure / frame interval
    r0 = pp["dark_row_offset"]                                                       # row of the sensor where the frame starts
    dark = np.load(os.path.join(a.dataset, pp["dark_frame"]))[r0 + y0:r0 + y0 + ch, x0:x0 + cw]
    yy, xx = np.indices((ch, cw))
    short = SHORT_4X4[(y0 + yy) % 4, (x0 + xx) % 4]
    ry, rx = (y0 + yy) % 2, (x0 + xx) % 2                                            # stored frame is BGGR: (1, 1) red, (0, 0) blue
    off_r, off_g, off_b = pp["short_black_offset_dn16_rgb"]
    off = np.where((ry == 1) & (rx == 1), off_r, np.where((ry == 0) & (rx == 0), off_b, off_g))
    black = np.where(short, dark - off, dark)

    frames = list(range(a.f0, a.f0 + a.n))
    meas = np.empty((a.n, 4, ch // 2, cw // 2), np.float32)
    for k, t in enumerate(frames):
        v = np.clip((raw[t, y0:y0 + ch, x0:x0 + cw].astype(np.float32) - black) / NORM, 0.0, 1.0)
        for c, (dy, dx) in enumerate(PLANES):
            meas[k, c] = v[dy::2, dx::2]
    amap = np.stack([np.where(short[dy::2, dx::2], 1.0 / ratio, 1.0) for dy, dx in PLANES]).astype(np.float32)

    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{a.scene}_f{a.f0}_n{a.n}.npz")
    info = dict(scene=a.scene, frames=frames, ratio=ratio, duty=duty, crop=[y0, x0, ch, cw], fps=meta["fps"],
                camera="Sony IMX378, SME mode", orientation="stored frame (rotate by 180 degrees to view upright)")
    np.savez_compressed(out, meas_u16=np.rint(meas * 65535).astype(np.uint16), meas_scale=np.float32(65535), amap=amap,
                        meta=json.dumps(info))
    print(f"{out}: {meas.shape}, ratio {ratio:g}, duty {duty:.4f}, saturated long readings "
          f"{100 * float((np.where(amap[None] < 1, 0, meas) >= 0.98).mean()):.2f}%")


if __name__ == "__main__":
    main()

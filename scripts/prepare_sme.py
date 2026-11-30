"""Cut a chunk of frames from a video of the CodedHDR SME dataset into the input of reconstruct_video.py.

The stored values are 16 times the 12-bit readings; the readings are normalized with the black and white levels of meta.json,
y = (value / 16 - 257) / (4095 - 257), and the short
readings get the exposure ratio of meta.json (measured from the data). The crop is given in coordinates of the stored frame; it must
start at an odd row and column so that the RGGB planes start on red.

Output (.npz): meas_u16 / meas_scale [T, 4, h/2, w/2] readings of the R, G1, G2, B planes (1 = saturation, clipped at 0),
               amap [4, h/2, w/2] relative exposures (1 long, 1 / ratio short), meta (frames, ratio, duty, crop).

usage: python scripts/prepare_sme.py --dataset CodedHDR-SME-Video --scene scene26 --f0 105 --n 7 --crop 1 661 1848 3392 --out chunks
"""
import argparse
import json
import os

import numpy as np

SHORT_4X4 = np.array([[1, 1, 0, 1], [0, 0, 0, 1], [0, 1, 1, 1], [0, 1, 0, 0]], bool)   # stored-frame (row, col) mod 4, BGGR
PLANES = ((0, 0), (0, 1), (1, 0), (1, 1))                                                  # R, G1 (red rows), G2 (blue rows), B


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, help="folder of the downloaded dataset")
    ap.add_argument("--scene", required=True, help="e.g. scene26")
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

    ratio = float(meta["exposure_ratio"])
    duty = meta["long_exposure_ms"] / meta["frame_interval_ms"]                      # long exposure / frame interval
    black, white = meta["black_level"], meta["white_level"]
    yy, xx = np.indices((ch, cw))
    short = SHORT_4X4[(y0 + yy) % 4, (x0 + xx) % 4]

    frames = list(range(a.f0, a.f0 + a.n))
    meas = np.empty((a.n, 4, ch // 2, cw // 2), np.float32)
    for k, t in enumerate(frames):
        v = np.clip((raw[t, y0:y0 + ch, x0:x0 + cw].astype(np.float32) / 16.0 - black) / (white - black), 0.0, 1.0)
        for c, (dy, dx) in enumerate(PLANES):
            meas[k, c] = v[dy::2, dx::2]
    amap = np.stack([np.where(short[dy::2, dx::2], 1.0 / ratio, 1.0) for dy, dx in PLANES]).astype(np.float32)

    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{a.scene}_f{a.f0}_n{a.n}.npz")
    # display of the result (scripts/to_png.py, to_video.py): IMX378 white balance, upright, exposure fusion
    wb = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sensors", "imx378.json")))
    wb = wb["sensor_constants"]["CAMERA_WB"]
    info = dict(scene=a.scene, frames=frames, ratio=ratio, duty=duty, crop=[y0, x0, ch, cw], fps=meta["fps"],
                camera="Sony IMX378, SME mode", orientation="stored frame (rotate by 180 degrees to view upright)",
                display=dict(tonemap="fusion", white_balance=[wb[0], 1.0, wb[2]], rotate=180))
    np.savez_compressed(out, meas_u16=np.rint(meas * 65535).astype(np.uint16), meas_scale=np.float32(65535), amap=amap,
                        meta=json.dumps(info))
    print(f"{out}: {meas.shape}, ratio {ratio:g}, duty {duty:.4f}, saturated long readings "
          f"{100 * float((meas[:, amap >= 1] >= 0.98).mean()):.2f}%")


if __name__ == "__main__":
    main()

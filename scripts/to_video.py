"""Render a video reconstruction as MP4 files with a tone map, played 4 times slower than captured.

Real captures: exposure fusion of the white-balanced, upright radiance (weights fixed over the clip). Simulated videos: the Reinhard
tone map of the paper's figures for the reconstruction and the reference `gt`, with the statistics of the whole reference clip.
Needs ffmpeg on the PATH.

Input : the reconstruction (.npy, [T, 4, H, W]) and the input .npz it was reconstructed from (display settings and capture frame rate
        in its meta, reference `gt` if any).
Output: OUT/<name>.mp4, and OUT/<name>_ref.mp4 for the reference when the input holds one.

usage: python scripts/to_video.py --est out_video_real/video_real_scene26_ball_hqs.npy --input samples/video_real_scene26_ball.npz --out mp4
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codedhdr.isp import ExposureFusion, ReinhardDisplay, real_frames  # noqa: E402

SLOW = 4                    # playback is this many times slower than the capture
OUT_FPS = 30                # frame rate of the MP4 files


def encode(frames, fps, path, crf):
    """[H, W, 3] images in [0, 1] -> H.264 MP4 at `fps` frames per second (resampled to OUT_FPS)."""
    with tempfile.TemporaryDirectory() as tmp:
        for t, im in enumerate(frames):
            h, w = im.shape[0] // 2 * 2, im.shape[1] // 2 * 2
            Image.fromarray((im[:h, :w] * 255 + 0.5).astype(np.uint8)).save(os.path.join(tmp, f"{t:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", os.path.join(tmp, "%04d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow", "-movflags", "+faststart", "-r", str(OUT_FPS), path], check=True)
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--est", required=True, help="video reconstruction (.npy, [T, 4, H, W])")
    ap.add_argument("--input", required=True, help="input .npz (display settings and frame rate in its meta, reference `gt` if any)")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()

    est = np.load(a.est).astype(np.float32)
    z = np.load(a.input)
    meta = json.loads(str(z["meta"]))
    d = meta["display"]
    fps = float(meta["fps"]) / SLOW
    name = os.path.basename(a.est)[:-4]
    os.makedirs(a.out, exist_ok=True)
    if d["tonemap"] == "fusion":          # real capture
        lin = real_frames(est, d["white_balance"], d.get("rotate", 0))
        fuse = ExposureFusion(lin)
        encode([fuse(x) for x in lin], fps, os.path.join(a.out, f"{name}.mp4"), 20)
    else:                                 # simulated video: the reconstruction and its reference, one set of statistics
        gt = z["gt"].astype(np.float32) if "gt" in z.files else None
        disp = ReinhardDisplay(d["white_balance"], d["cam_to_rgb"], gt if gt is not None else est)
        encode([disp(x) for x in est], fps, os.path.join(a.out, f"{name}.mp4"), 21)
        if gt is not None:
            encode([disp(x) for x in gt], fps, os.path.join(a.out, f"{name}_ref.mp4"), 21)


if __name__ == "__main__":
    main()

"""Score an HDR reconstruction against its reference with the image metrics of the paper (Sec. 4.1): PSNR-PU and PSNR-mu.

PSNR-PU: both images are encoded with PU21 (banding + glare fit of Azimi et al.) after mapping the 99.9th percentile of the
         reference to 4000 cd/m^2; PSNR with peak 256.
PSNR-mu: both images are divided by the same 99.9th percentile, clipped to [0, 1] and tone-mapped with the mu-law (mu = 5000).
Both are computed on the R, G1, G2, B planes, so no demosaicing or colour conversion is involved.

Input : the reconstruction (.npy, [4, H, W] from reconstruct_image.py or [T, 4, H, W] from reconstruct_video.py) and the input .npz
        that holds the reference `gt` (one percentile for the whole image or video).

usage: python scripts/evaluate.py --est out_image/image_sihdr117_zigzag_8bit_hqs.npy --ref samples/image_sihdr117_zigzag_8bit.npz
"""
import argparse

import numpy as np

# PU21 banding + glare parameters
PU21 = (0.353487901, 0.3734658629, 8.277049286e-05, 0.9062562627, 0.09150303166, 0.9099517204, 596.3148142)
PEAK_NITS, PU_PEAK, PERCENTILE, MU = 4000.0, 256.0, 99.9, 5000.0


def pu21_encode(nits):
    p = PU21
    yp = np.clip(nits, 0.005, 10000.0) ** p[3]
    return np.maximum(p[6] * (((p[0] + p[1] * yp) / (1.0 + p[2] * yp)) ** p[4] - p[5]), 0.0)


def reference_level(gt):
    return float(np.percentile(gt[gt > 0], PERCENTILE))


def psnr_pu(gt, est):
    s = PEAK_NITS / reference_level(gt)
    mse = np.mean((pu21_encode(gt * s) - pu21_encode(est * s)) ** 2)
    return float(20.0 * np.log10(PU_PEAK / max(np.sqrt(mse), 1e-9)))


def psnr_mu(gt, est):
    peak = reference_level(gt)
    tm = lambda x: np.log1p(MU * np.clip(x / peak, 0.0, 1.0)) / np.log1p(MU)
    return float(-10.0 * np.log10(max(np.mean((tm(gt) - tm(est)) ** 2), 1e-12)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--est", required=True, help="reconstruction (.npy)")
    ap.add_argument("--ref", required=True, help="input .npz with the reference `gt`")
    a = ap.parse_args()

    est = np.load(a.est).astype(np.float64)
    gt = np.load(a.ref)["gt"].astype(np.float64)
    if est.shape != gt.shape:
        raise SystemExit(f"shape mismatch: estimate {est.shape}, reference {gt.shape}")
    print(f"PSNR-PU {psnr_pu(gt, est):.3f} dB   PSNR-mu {psnr_mu(gt, est):.3f} dB")


if __name__ == "__main__":
    main()

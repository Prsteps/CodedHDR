"""CodedHDR, single image: reconstruct HDR radiance from one coded RAW frame (Sec. 3; Table 1, Figs. 1 and 4).

Each reading of the coded frame has its own relative exposure a_p (1 = long, 1/rho = short), given by the exposure map `amap` of
the input, which holds the coding pattern (the sample uses the zig-zag pattern of the Sony IMX378 in SME mode, exposure ratio
rho = 64). The likelihood weights every reading by its inverse noise variance (Eq. 3) and treats saturated readings as one-sided
bounds (Eq. 4), on the mu-law state of the frozen ImageNet diffusion prior. The solver alternates a prior step (the denoiser at
noise level sigma_k, Eq. 7) and a data step (13 Adam steps on the likelihood plus beta_k ||x - x_prior||^2, Eq. 8) over K = 64
levels from sigma = 1 to 0.02 (beta_K = 3000).

Input  (.npz): meas [4, H, W] readings of the R, G1, G2, B planes (1 = saturation), amap [4, H, W] relative exposures,
               optional gt [4, H, W] reference radiance (not used by the reconstruction).
Noise  (.json, --noise): the noise model of the readings, by default the calibrated Sony IMX378 (Supp. D.2) with readings quantized
               to 8 bits, as simulated by scripts/simulate_sihdr.py (sensors/imx378_8bit.json); sensors/imx378.json for 12-bit RAW.
Output: OUT/<name>_hqs.npy [4, H, W] linear camera radiance (the long exposure saturates at 1), OUT/<name>_hqs.json (run time).

usage: python reconstruct_image.py --input CODED.npz --out OUT_DIR
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from loguru import logger

from codedhdr.initialization import DARK_FLOOR, classical_fill
from codedhdr.likelihood import CodedLikelihood, MuLawBridge, load_noise
from codedhdr.prior import DiffusionPrior, load_adm

SAT_LEVEL = 0.98                         # readings at or above this are saturated (one-sided bounds)
MU = 5000.0                              # mu-law state at exposure ratio 64 (scaled with the ratio); x_max = 1.05 ratio
BETA = 3000.0                            # data-step weight beta_K at the last level
LEVELS, SIGMA_MIN, INNER, LR = 64, 0.02, 13, 0.01


def solve(prior, lik, z0):
    """Eqs. 7-8: at each level, the prior step (denoise the noised state at sigma_k), then the data step (Adam, starting from the
    denoised state), then re-noise at the next level."""
    sigmas = np.geomspace(1.0, SIGMA_MIN, LEVELS).tolist()
    noise = lambda v: torch.randn(v.shape, generator=prior.gen, dtype=torch.float32).to(v.device)
    x = z0.clone().float()
    xt = x + sigmas[0] * noise(x)
    for k, s in enumerate(sigmas):
        with torch.no_grad():
            xp = (xt - s * prior.eps(xt, s)).clamp(-1.0, 1.0)
        beta_k = BETA * (sigmas[-1] / s)
        u = xp.clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=LR)
        for _ in range(INNER):
            u.grad = lik.grad(u.detach()) + beta_k * (u.detach() - xp)
            opt.step()
            u.data.clamp_(-1.0, 1.0)
        x = u.detach()
        if k % 8 == 0 or k == len(sigmas) - 1:
            logger.info(f"level {k} sigma {s:.4g} beta_k {beta_k:.4g}: |x - x_prior| rms {float((x - xp).pow(2).mean().sqrt()):.4g}")
        if k + 1 < len(sigmas):
            xt = x + sigmas[k + 1] * noise(x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="coded frame (.npz)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--noise", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sensors", "imx378_8bit.json"),
                    help="noise model of the readings (sensors/*.json)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    z = np.load(args.input)
    meas, amap = z["meas"].astype(np.float32), z["amap"].astype(np.float32)
    name = os.path.basename(args.input)[:-4]
    ratio = 1.0 / float(amap.min())
    noise, _ = load_noise(args.noise)
    logger.info(f"{name}: {tuple(meas.shape)}, exposure ratio {ratio:g}, saturated readings {float((meas >= SAT_LEVEL).mean()):.2%}")

    # likelihood on the mu-law state of the prior
    bridge = MuLawBridge(MU * ratio / 64.0, 1.05 * ratio)
    lik = CodedLikelihood(meas, amap, bridge, device=dev, sat_level=SAT_LEVEL, **noise, sat_taper=0.8,
                          std_z_floor=0.003)

    # initialization: readings divided by their exposure, the rest interpolated
    fill = classical_fill(meas, (meas < SAT_LEVEL) & (meas > DARK_FLOOR), amap).astype(np.float32)
    f4 = torch.from_numpy(fill).to(dev)
    z0 = bridge.to_net(torch.stack([f4[0], 0.5 * (f4[1] + f4[2]), f4[3]])[None])

    # frozen ADM prior on 256 x 256 tiles (overlap 64), then the solver
    prior = DiffusionPrior(load_adm(dev)[0], batch=32, seed=0)
    t0 = time.time()
    x = solve(prior, lik, z0)
    est = lik.to_planes(bridge.to_linear(x))

    np.save(os.path.join(args.out, f"{name}_hqs.npy"), est)
    info = {"input": os.path.basename(args.input), "noise": os.path.basename(args.noise), "seconds": round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(args.out, f"{name}_hqs.json"), "w"), indent=1)
    logger.info(f"reconstruction: {os.path.join(args.out, name + '_hqs.npy')}")


if __name__ == "__main__":
    main()

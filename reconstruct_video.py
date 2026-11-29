"""CodedHDR, video: reconstruct HDR radiance from a chunk of coded RAW frames (Sec. 3.4; Table 2, Figs. 5-7).

Every frame is one coded RAW frame: each reading has its own relative exposure a_p (1 = long, 1/rho = short), given by the
exposure map `amap` of the input, which holds the coding pattern (the samples use the zig-zag pattern of the Sony IMX378 in SME
mode, exposure ratio rho = 64 for the simulated sample and 64.3 for the real one).

Steps (one function each below):
  1. initialize    readings divided by their exposure, the rest interpolated; backward optical flow between the frames
  2. likelihoods   long readings integrate the scene while it moves, so each is predicted from J virtual frames along the flow
                   (Eqs. 9-10), with a motion-uncertainty variance and the rejection of long readings the prediction cannot
                   explain; short readings keep the static term of Eq. 3; saturated readings are one-sided bounds (Eq. 4)
  3. solve         K = 64 noise levels from sigma = 1 to 0.02; at each level a prior step (the frozen diffusion denoiser, Eq. 7)
                   and a data step (Adam on the likelihood plus beta_k ||x - x_prior||^2, Eq. 8), the noise shared by the frames
  4. final step    the last estimate is denoised once more at the noise level of each reading (c = 1 simulated, c = 3 real)
  5. postprocess   real captures only (--real): temporal average along the flow and two chroma steps (codedhdr/postprocess.py)

Input  (.npz): meas_u16 / meas_scale [T, 4, h, w] readings of the R, G1, G2, B planes (1 = saturation), amap [4, h, w] relative
               exposures, meta (frames, ratio, duty = long exposure / frame interval).
Noise  (.json, --noise): the noise model of the readings: sensors/simulated_video.json for the simulated sample,
               sensors/imx378.json (calibrated, Supp. D.2) for the real sensor.
Output: OUT/<name>_hqs.npy [T, 4, h, w] linear camera radiance (the long exposure saturates at 1), OUT/<name>_hqs_info.json.

usage: python reconstruct_video.py --input CHUNK.npz --noise sensors/NOISE.json --out OUT_DIR [--real] [--no-parity]
"""
import argparse
import json
import os
import time

os.environ.setdefault("ADM_COMPILE", "1")       # torch.compile the prior (ADM_COMPILE=0 runs without; same result up to GPU rounding)

import numpy as np
import torch
from loguru import logger

from codedhdr.initialization import DARK_FLOOR, classical_fill
from codedhdr.likelihood import BatchLikelihood, MuLawBridge, expand
from codedhdr.motion import MotionLikelihood, code_demod_grad, code_sign, fill_image, raft_back_flows
from codedhdr.postprocess import dark_chroma_guard, short_chroma_fix, state_noise, temporal_average
from codedhdr.prior import DiffusionPrior, load_adm

SAT_LEVEL = 0.98                # readings at or above this are saturated (one-sided bounds)
MU = 5000.0                     # mu-law state at exposure ratio 64 (scaled with the ratio); x_max = 1.05 ratio


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="chunk of coded frames (.npz)")
    ap.add_argument("--noise", required=True, help="noise model of the readings (sensors/*.json)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=3000.0, help="data-step weight beta_K at the last level; level k uses beta_K sigma_K / sigma_k")
    ap.add_argument("--levels", type=int, default=64, help="number of noise levels K")
    ap.add_argument("--sigma-min", type=float, default=0.02, help="last noise level sigma_K")
    ap.add_argument("--inner", type=int, default=13, help="Adam steps per data step")
    ap.add_argument("--lr", type=float, default=0.01, help="Adam learning rate")
    ap.add_argument("--no-parity", action="store_true", help="no penalty on pattern-periodic artifacts")
    ap.add_argument("--real", action="store_true", help="real capture: final level c = 3, temporal average and the chroma steps")
    ap.add_argument("--final-c", type=float, default=None, help="final denoising level in units of the predicted noise "
                    "(default 1, or 3 with --real); 0 = no final step")
    args = ap.parse_args()
    if args.final_c is None:
        args.final_c = 3.0 if args.real else 1.0
    return args


def load_chunk(path, noise_path):
    """Readings, exposure map and metadata of the chunk; noise model (units of the saturation level) and white balance."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    meas = z["meas_u16"].astype(np.float32) / float(z["meas_scale"])
    amap = z["amap"].astype(np.float32)
    c = json.load(open(noise_path))["sensor_constants"]
    full_scale = (c["DN_MAX"] - c["BLACK"]) * c["E_PER_DN"]                      # electrons at saturation
    noise = dict(sigma_read=c["READ_E"] / full_scale, shot_k=1.0 / full_scale)
    wb = np.array([c["CAMERA_WB"][0], 1.0, c["CAMERA_WB"][2]], np.float32)
    return meas, amap, meta, noise, wb


def initialize(meas, amap, wb, duty, dev):
    """Step 1: filled frames [T, 4, h, w], backward flows [T, 2, h, w] (frame t -> t-1) and the number J of virtual frames."""
    T = meas.shape[0]
    fills = np.stack([classical_fill(meas[t], (meas[t] < SAT_LEVEL) & (meas[t] > DARK_FLOOR), amap) for t in range(T)])
    peak = float(np.percentile(fills, 99.5))
    flows = raft_back_flows(np.stack([fill_image(meas[t], amap, wb, peak, SAT_LEVEL) for t in range(T)]), dev, down=(2, 2))
    # J: one virtual frame per two pixels of the 99th-percentile motion during the long exposure, 8 to 48
    n_sub = [int(np.clip(np.ceil(float(np.percentile(f.norm(dim=0).cpu().numpy(), 99)) * duty / 2.0), 8, 48)) for f in flows]
    return fills, flows, n_sub


def solve(prior, lik, liks, z0, sign, parity_w, args):
    """Step 3 (Eqs. 7-8): at each level, the prior step (denoise the noised state at sigma_k), then the data step (Adam, starting
    from the denoised state, plus the parity penalty), then re-noise at the next level with noise shared by all frames."""
    shared = lambda v: torch.randn((1, *v.shape[1:]), generator=prior.gen, dtype=torch.float32).to(v.device).expand_as(v)
    sigmas = np.geomspace(1.0, args.sigma_min, args.levels).tolist()
    x = z0.clone()
    xt = x + sigmas[0] * shared(x)
    for k, s in enumerate(sigmas):
        for one in liks:
            one.set_level(k, args.levels)                                        # rejection threshold of this level
        with torch.no_grad():
            xp = (xt - s * prior.eps(xt, s)).clamp(-1.0, 1.0)                    # prior step
        beta_k = args.beta * sigmas[-1] / s
        u = xp.clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=args.lr)
        for _ in range(args.inner):                                              # data step
            g = lik.grad(u.detach()) + beta_k * (u.detach() - xp)
            if parity_w > 0:
                g = g + parity_w * code_demod_grad(u.detach(), sign)
            u.grad = g
            opt.step()
            u.data.clamp_(-1.0, 1.0)
        x = u.detach()
        if k % 8 == 0 or k == len(sigmas) - 1:
            logger.info(f"level {k} sigma {s:.4g} beta_k {beta_k:.4g}: |x - x_prior| rms {float((x - xp).pow(2).mean().sqrt()):.4g}")
        if k + 1 < len(sigmas):
            xt = x + sigmas[k + 1] * shared(x)
    return x


def postprocess_real(x, liks, flows, bridge, meas, amap, noise, wb, ratio):
    """Step 5: temporal average of the state along the flow, then the two chroma steps on the colour planes."""
    with torch.no_grad():
        lin = bridge.to_linear(x).clamp(min=0)
        x = temporal_average(x.float(), flows, state_noise(lin.float(), bridge, noise["sigma_read"], noise["shot_k"], ratio))
        for t, one in enumerate(liks):
            one.grad(x[t:t + 1])                                                 # rejection state on the final estimate
        dropped = np.stack([one.dropped[0, 0].cpu().numpy() > 0 for one in liks])
    est = expand(bridge.to_linear(x).clamp(min=0)).cpu().numpy().astype(np.float32)
    est = short_chroma_fix(est, meas, amap)
    return dark_chroma_guard(est, np.clip(meas, 0, None), amap, dropped, wb=(wb[0], wb[2]))


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = os.path.basename(args.input)[:-4]
    logger.add(os.path.join(args.out, name + ".log"))
    dev = torch.device("cuda")
    meas, amap, meta, noise, wb = load_chunk(args.input, args.noise)
    T, ratio, duty = meas.shape[0], float(meta["ratio"]), float(meta["duty"])
    logger.info(f"{name}: {T} frames {tuple(meas.shape[1:])}, exposure ratio {ratio:g}, duty {duty:g}, noise {noise}")

    # 1. initialization and optical flow
    t0 = time.time()
    fills, flows, n_sub = initialize(meas, amap, wb, duty, dev)
    logger.info(f"flow {time.time() - t0:.0f} s, J {n_sub}")

    # 2. likelihoods on the mu-law state of the prior, one per frame
    bridge = MuLawBridge(MU * ratio / 64.0, 1.05 * ratio)
    z0 = bridge.to_net(torch.from_numpy(np.stack([fills[:, 0], 0.5 * (fills[:, 1] + fills[:, 2]), fills[:, 3]], 1)).to(dev))
    liks = [MotionLikelihood(meas[t], amap, bridge, flows[t], duty, n_sub[t], device=dev, sat_level=SAT_LEVEL, **noise) for t in range(T)]
    lik = BatchLikelihood(liks)
    # penalty on the component of the estimate that is periodic with the coding pattern, weighted like the data gradient at the start
    sign = torch.from_numpy(code_sign(amap)).to(dev)[None]
    parity = bool(sign.abs().sum() > 0) and not args.no_parity
    gp = float(code_demod_grad(z0, sign).pow(2).mean().sqrt()) if parity else 0.0
    parity_w = float(lik.grad(z0).pow(2).mean().sqrt()) / gp if gp > 1e-12 else 0.0
    for one in liks:
        one.start_rejection()

    # 3. solver with the frozen ADM prior on 256 x 256 tiles
    prior = DiffusionPrior(load_adm(dev)[0], batch=4, seed=args.seed, shared_noise=True)
    t1 = time.time()
    x = solve(prior, lik, liks, z0, sign, parity_w, args)

    # 4. final denoising step at the noise level of each reading
    if args.final_c > 0:
        x = prior.noise_matched_final(x, (bridge.mu, bridge.x_max, noise["sigma_read"], noise["shot_k"]), c=args.final_c, ratio=ratio)

    # 5. post-processing of real captures
    if args.real:
        est = postprocess_real(x, liks, flows, bridge, meas, amap, noise, wb, ratio)
    else:
        est = expand(bridge.to_linear(x).clamp(min=0)).cpu().numpy().astype(np.float32)

    np.save(os.path.join(args.out, f"{name}_hqs.npy"), est)
    json.dump(dict(input=os.path.basename(args.input), meta=meta, beta=args.beta, levels=args.levels, inner=args.inner,
                   final_c=args.final_c, real=args.real, parity=parity, J=n_sub, seconds=round(time.time() - t1)),
              open(os.path.join(args.out, f"{name}_hqs_info.json"), "w"), indent=1)
    logger.info(f"reconstruction: {os.path.join(args.out, name + '_hqs.npy')} ({time.time() - t1:.0f} s)")


if __name__ == "__main__":
    main()

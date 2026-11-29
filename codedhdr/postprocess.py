"""
Post-processing of real-capture videos (Sec. 4.3; Figs. 6-7), applied after the final denoising step in the order of this file.

1. `temporal_average`: each frame of the state is averaged with its neighbours t-1 and t+1, carried onto it along the optical flow,
   with the weight exp(-0.5 (d / (sqrt(2) sigma_z))^2) of their local difference d against the noise sigma_z of the readings.
2. `short_chroma_fix`: on the zig-zag pattern, green has a short reading at every pixel but red and blue only at half of them, so
   where the long readings are stale (a dark object passed during the exposure) red and blue can take the stale long reading and
   leave a colour fringe. The low-frequency chroma log(R/G), log(B/G) is moved towards that of the interpolated short readings
   where the two differ by more than 3 times the frame's robust spread and the short green reading is reliable.
3. `dark_chroma_guard`: on a dark moving object whose long readings were dropped and whose short readings sit at the noise floor,
   no reading measures the colour; there, the low-frequency chroma is set to neutral after white balance.

The constants are those of the reported runs on the Sony IMX378 (12-bit, black level ~257 DN).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, maximum_filter

NORM_DN16 = 65520.0 - 4110.0            # readings in 16-bit codes per unit of the normalized reading


def state_noise(x: torch.Tensor, bridge, sigma_read: float, shot_k: float, ratio: float) -> torch.Tensor:
    """[T, 1, h, w] noise std of the readings in the state: the long reading where x < 0.95, the short one (x ratio) elsewhere."""
    dzdx = bridge.dz_dx(x)
    s_long = dzdx * torch.sqrt(sigma_read ** 2 + shot_k * x.clamp(min=0))
    s_short = dzdx * ratio * torch.sqrt(sigma_read ** 2 + shot_k * (x / ratio).clamp(min=0))
    return torch.where(x < 0.95, s_long, s_short).mean(1, keepdim=True)


def temporal_average(z: torch.Tensor, flows: torch.Tensor, sz: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """
    Average every frame of the state with its neighbours carried along the backward flow.

    Args:
        z: [T, 3, h, w] state.
        flows: [T, 2, h, w] backward flows (frame t -> t-1), as returned by `raft_back_flows`.
        sz: [T, 1, h, w] noise std of the readings in the state (`state_noise`).
    """
    T, _, h, w = z.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=z.device, dtype=torch.float32),
                            torch.arange(w, device=z.device, dtype=torch.float32), indexing="ij")

    def warp(img, f):
        gx = (xx + f[0]) / (w - 1) * 2 - 1
        gy = (yy + f[1]) / (h - 1) * 2 - 1
        return F.grid_sample(img[None], torch.stack([gx, gy], -1)[None], mode="bilinear", padding_mode="border", align_corners=True)[0]

    out = []
    for t in range(T):
        num, den = z[t].clone(), torch.ones_like(z[t][:1])
        nbs = ([warp(z[t - 1], flows[t])] if t >= 1 else []) + ([warp(z[t + 1], -flows[t + 1])] if t + 1 < T else [])
        for nb in nbs:
            d = F.avg_pool2d((nb - z[t]).abs().mean(0, keepdim=True)[None], 3, 1, 1)[0]
            wgt = torch.exp(-0.5 * (d / (tau * math.sqrt(2.0) * sz[t])) ** 2)
            num, den = num + wgt * nb, den + wgt
        out.append(num / den)
    return torch.stack(out)


def short_chroma_fix(est: np.ndarray, meas: np.ndarray, amap: np.ndarray, sigma_read: float = 3.18e-4, shot_k: float = 9.94e-5,
                     sat: float = 0.98, sig: float = 1.2, z0: float = 3.0) -> np.ndarray:
    """
    Low-frequency chroma from the short readings where the estimate disagrees with them.

    Args:
        est: [T, 4, h, w] estimate (R, G1, G2, B planes).
        meas: [T, 4, h, w] normalized readings; amap: [4, h, w] relative exposures.
    """
    meas = np.clip(meas, 0, None)
    sh = amap < 0.5
    out = est.copy()
    for t in range(est.shape[0]):
        y = meas[t]
        x = y / amap
        ok = sh & (y < sat) & (y > 0)

        def interp(c):
            m = ok[c].astype(np.float32)
            num, den = gaussian_filter(x[c] * m, sig), gaussian_filter(m, sig)
            return num / np.maximum(den, 1e-6), den

        (Rs, dR), (Bs, dB), (Gs, dG) = interp(0), interp(3), interp(2)
        yg = y[2]
        w_snr = np.clip((gaussian_filter(yg / np.sqrt(sigma_read ** 2 + shot_k * yg), sig) - 5) / 10, 0, 1) * (dR > .05) * (dB > .05) * (dG > .05)
        w_sat = (maximum_filter((y * sh).max(0), size=5) < 0.8).astype(np.float32)
        Ge = np.maximum(0.5 * (est[t, 1] + est[t, 2]), 1e-8)
        for c, S in ((0, Rs), (3, Bs)):
            ce = np.log(np.maximum(est[t, c], 1e-8) / Ge)
            cs = np.log(np.maximum(S, 1e-8) / np.maximum(Gs, 1e-8))
            ok_c = (w_snr > 0) & (w_sat > 0)
            lp_m = gaussian_filter(ok_c.astype(np.float32), 3.0)
            d = (gaussian_filter(cs * ok_c, 3.0) - gaussian_filter(ce * ok_c, 3.0)) / np.maximum(lp_m, 1e-6)
            dv = d[ok_c & (lp_m > 0.5)]
            med = float(np.median(dv)) if dv.size > 100 else 0.0
            spread = 1.4826 * float(np.median(np.abs(dv - med))) if dv.size > 100 else 1.0
            w_test = np.clip((np.abs(d - med) / max(spread, 1e-3) - z0) / z0, 0, 1)
            w = w_snr * w_sat * (lp_m > 0.5) * gaussian_filter(w_test, 1.0)
            out[t, c] = np.exp(ce + w * d) * Ge
    return out.astype(np.float32)


def dark_chroma_guard(est: np.ndarray, meas: np.ndarray, amap: np.ndarray, dropped: np.ndarray, wb=(2.4448, 1.9576),
                      lo: float = 15.0, hi: float = 40.0, sup: float = 2.0, c0: float = 25.0, c1: float = 50.0,
                      max_drop: float = 0.30) -> np.ndarray:
    """
    Neutral low-frequency chroma on dark moving objects that no reading measures.

    Args:
        est, meas: [T, 4, h, w] estimate and normalized readings; amap: [4, h, w] relative exposures.
        dropped: [T, h, w] pixels whose long readings left the data term.
        wb: white-balance gains of red and blue (relative to green).
        lo, hi: estimated green level, in 16-bit codes of the short reading, below which the guard is fully on / above which off.
        max_drop: skip the step when more pixels than this were dropped (a moving camera, where stale long readings are the rule).
    """
    if float(dropped.mean()) >= max_drop:
        return est.copy()
    sh = float(amap.min())
    wb = np.asarray(wb, np.float32)
    out = est.copy()
    den_s = {c: np.maximum(gaussian_filter((amap[c] < .5).astype(np.float32), 3), 1e-4) for c in (0, 3)}
    for t in range(est.shape[0]):
        Y = .5 * (est[t, 1] + est[t, 2])
        lpY = np.maximum(gaussian_filter(Y, 3), 1e-7)
        w_lvl = np.clip((hi - lpY * sh * NORM_DN16) / (hi - lo), 0, 1)
        w_stale = np.maximum(np.clip((gaussian_filter(meas[t, 1], 3) / lpY - 1.25) / (sup - 1.25), 0, 1),
                             np.clip(gaussian_filter(dropped[t].astype(np.float32), 4) * 2, 0, 1))
        rs = np.maximum(*[gaussian_filter(meas[t, c] * (amap[c] < .5), 3) / den_s[c] * NORM_DN16 for c in (0, 3)])
        w_col = np.clip((c1 - rs) / (c1 - c0), 0, 1)
        w = gaussian_filter(w_lvl * w_col * w_stale, 2)
        on = (w > .02).astype(np.float32)
        den = np.maximum(gaussian_filter(on, 4), 1e-4)
        lpY_ = np.maximum(gaussian_filter(Y * on, 4) / den, 1e-7)
        for i, c in enumerate((0, 3)):
            lpc = np.maximum(gaussian_filter(np.maximum(est[t, c], 0) * on, 4) / den * wb[i], 1e-7)
            out[t, c] = est[t, c] * np.exp(-w * np.log(lpc / lpY_))
    return out.astype(np.float32)

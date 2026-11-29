"""Motion-aware likelihood for coded video (Sec. 3.4, Supp. E).

The state holds one sharp HDR frame per coded frame: the scene at the end of the frame, when both exposures are read out. A short
reading samples it directly. A long reading integrates the scene while it moves, so it is predicted as the mean of J virtual frames
warped back along the optical flow over the long exposure (Eqs. 9-10, `warp_mean`). Where the flow is unreliable, a
motion-uncertainty variance is added to the long readings, and long readings that the prediction cannot explain leave the data
term (`MotionLikelihood`). `code_demod_grad` penalizes estimates that are periodic with the coding pattern.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from codedhdr.initialization import classical_fill
from codedhdr.likelihood import CodedLikelihood, MuLawBridge, expand, fold

STATIC_PX = 0.5         # flow shorter than this (pixels) is set to zero
FLOW_SIGMA = 3.0        # sigma_u: std of the flow error (pixels) in the motion-uncertainty variance
FLOW_TEST = 2.0         # flow error (pixels) the rejection test allows
TAU = 5.0               # tau of the rejection test and of xi = R / (R + tau^2)
TAU_START = 50.0        # rejection threshold at the first level, decreasing geometrically to TAU


def fill_image(meas: np.ndarray, amap: np.ndarray, wb: np.ndarray, peak: float, sat_level: float = 0.98,
               dark_floor: float = 1.5e-3, blur: float = 1.5) -> np.ndarray:
    """
    Initialized frame as a tone-mapped [h, w, 3] image in [0, 1] for the optical flow.

    Args:
        meas, amap: [4, h, w] readings and relative exposures.
        wb: [3] white balance; peak: radiance mapped to white.
        sat_level, dark_floor: validity thresholds of the initialization.
        blur: Gaussian sigma applied before the flow, against the noise of the short readings.
    """
    f = classical_fill(meas, (meas < sat_level) & (meas > dark_floor), amap)
    rgb = np.stack([f[0], 0.5 * (f[1] + f[2]), f[3]], -1) * wb
    rgb = np.log1p(400.0 * np.clip(rgb / peak, 0.0, 1.0)) / math.log1p(400.0)
    if blur > 0:
        rgb = np.stack([gaussian_filter(rgb[..., c], blur) for c in range(3)], -1)
    return rgb.astype(np.float32)


def raft_back_flows(imgs: np.ndarray, device: torch.device, down: tuple = (2, 2)) -> torch.Tensor:
    """
    Backward optical flow t -> t-1 of every frame, by RAFT (torchvision, 24 iterations) on images downsampled by `down`.

    Args:
        imgs: [T, h, w, 3] images in [0, 1].

    Returns:
        [T, 2, h, w] flows in pixels, (dx, dy); frame 0 takes the negated forward flow 0 -> 1.
    """
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    net = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device) * 2.0 - 1.0
    T, _, hi, wi = x.shape
    h_out, w_out = hi, wi
    hs, ws = max(hi // down[0], 8), max(wi // down[1], 8)
    xs = F.interpolate(x, size=(hs, ws), mode="area") if (hs, ws) != (hi, wi) else x
    ph, pw = (8 - hs % 8) % 8, (8 - ws % 8) % 8
    xs = F.pad(xs, (0, pw, 0, ph), mode="replicate")

    def flow(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            f = net(a[None], b[None], num_flow_updates=24)[-1][0, :, :hs, :ws]
        f = F.interpolate(f[None], size=(h_out, w_out), mode="bilinear", align_corners=False)[0]
        f[0] *= w_out / ws
        f[1] *= h_out / hs
        return f

    out = [-flow(xs[0], xs[1])] + [flow(xs[t], xs[t - 1]) for t in range(1, T)]
    return torch.stack(out)


def warp_mean(x: torch.Tensor, flow: torch.Tensor, duty: float, n_sub: int, return_valid: bool = False):
    """
    Eq. 9: mean of `x` over the long exposure, from J = n_sub virtual frames along the backward flow. A virtual frame a fraction s
    of the frame interval before the readout shows, at pixel p, what the end frame shows at p - s flow(p); s runs over the
    midpoints of [0, duty] (duty = long exposure / frame interval).

    Args:
        x: [1, C, h, w] radiance; flow: [2, h, w] backward flow (dx, dy) in pixels.
        return_valid: also return the [1, 1, h, w] mask of pixels whose samples all fall inside the frame.
    """
    _, _, h, w = x.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    acc = torch.zeros_like(x)
    valid = torch.ones_like(x[:, :1])
    steps = [(k + 0.5) / n_sub * duty for k in range(n_sub)]
    for s in steps:
        px, py = xs - flow[0] * s, ys - flow[1] * s
        gx = 2.0 * px / max(w - 1, 1) - 1.0
        gy = 2.0 * py / max(h - 1, 1) - 1.0
        grid = torch.stack([gx, gy], -1)[None]
        acc = acc + F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
        valid = valid * inside.to(x.dtype)[None, None]
    out = acc / len(steps)
    return (out, valid) if return_valid else out


class MotionLikelihood(CodedLikelihood):
    """
    Likelihood of one coded video frame (Eqs. 9-10 with the motion-uncertainty term of Supp. E). Short readings keep the static term of
    `CodedLikelihood`; long readings are compared with the motion-integrated prediction (gradient by autograd).

    Long-reading variance: sensor noise plus the motion uncertainty (xi a d/2 sigma_u |grad y_hat|)^2 (Supp. Eq. E1), where xi =
    R / (R + tau^2) and R is the noise-normalized squared residual of the pixel's long readings. Rejection: once enabled
    (`start_rejection`), long readings whose residual, alone and in its 5 x 5 neighbourhood, exceeds tau_k^2 (allowing a flow error
    of FLOW_TEST pixels) leave the data term; tau_k decreases geometrically from TAU_START to TAU over the levels (`set_level`) on
    pixels whose long readings agree with the short ones at the start, and is TAU elsewhere.
    """

    def __init__(self, meas: np.ndarray, amap: np.ndarray, bridge: MuLawBridge, flow: torch.Tensor, duty: float, n_sub: int,
                 **kw):
        """
        Args:
            meas, amap, bridge: as `CodedLikelihood` (further keyword arguments are passed on to it).
            flow: [2, h, w] backward flow of the frame (pixels).
            duty: long exposure / frame interval.
            n_sub: number J of virtual frames.
        """
        super().__init__(meas, amap, bridge, **kw)
        self.row_long = (self.a >= 0.999).float()                  # long readings (relative exposure 1)
        self.row_short = 1.0 - self.row_long
        self.n_long = self.row_long.sum(1, keepdim=True)            # long readings per pixel (0..4)
        self.pix_long = (self.n_long > 0).float()
        f = flow.to(self.a.device).float()
        still = f.norm(dim=0, keepdim=True) < STATIC_PX
        self.flow = torch.where(still, torch.zeros_like(f), f)
        self.moving = (~still).float()[None]
        self.duty, self.n_sub = float(duty), int(n_sub)
        self.misfit_u = 1.0                                         # xi of the motion-uncertainty term, updated at every evaluation
        self.robust, self.tmap, self._gobs = False, None, None
        _, self.valid = warp_mean(torch.zeros(1, 1, *self.flow.shape[1:], device=self.a.device), self.flow, self.duty,
                                  self.n_sub, return_valid=True)

    def start_rejection(self):
        """Switch on the rejection of long readings; long readings that the short readings around them contradict at the start
        (`contra_energy` >= tau^2) keep the threshold TAU at every level."""
        self.robust = True
        self.gate = (self.contra_energy() < TAU ** 2).float()

    def set_level(self, k: int, levels: int):
        """Rejection threshold tau_k^2 at level k of `levels`: TAU_START -> TAU geometrically on the gated pixels."""
        f = max(1.0 - k / max(levels - 1, 1), 0.0)
        r2 = (TAU_START / TAU) ** 2
        self.tmap = (r2 ** (f * self.gate)).detach()

    def _long_energy(self, x0: torch.Tensor) -> torch.Tensor:
        """Eq. 10 on the long readings: prediction by `warp_mean`, variance with the motion-uncertainty term, one-sided bounds of
        the saturated long readings; with rejection on, the robust form of `_robust`."""
        pred3 = warp_mean(self.bridge.to_linear(x0), self.flow, self.duty, self.n_sub)
        pred = expand(pred3)
        valid = self.valid
        slope = self.bridge.dz_dx(pred).detach()
        _, shot_k = self.noise
        std_y = torch.sqrt(self.sr ** 2 + shot_k * (self.a * pred).clamp(min=0.0)).detach()
        std_y_ph = std_y
        with torch.no_grad():
            gy, gx = torch.gradient(pred3.mean(1, keepdim=True), dim=(2, 3))
            gmag = torch.sqrt(gx * gx + gy * gy)
            extra = self.a * (0.5 * self.duty) * FLOW_SIGMA * gmag * self.moving * self.misfit_u
            if self.robust:
                # the rejection test allows a flow error of FLOW_TEST pixels, along the larger of the gradients of the
                # prediction and of the observed long readings (a thin structure the long exposure saw but the state lost)
                if self._gobs is None:
                    Lr = (self.x_obs * self.row_long).sum(1, keepdim=True) / self.n_long.clamp(min=1)
                    has = self.pix_long
                    num = F.avg_pool2d(Lr * has, 3, stride=1, padding=1, count_include_pad=False)
                    den = F.avg_pool2d(has, 3, stride=1, padding=1, count_include_pad=False)
                    fill = torch.where(has > 0, Lr, num / den.clamp(min=1e-6))
                    oy, ox = torch.gradient(fill, dim=(2, 3))
                    self._gobs = torch.sqrt(ox * ox + oy * oy)
                g2 = torch.maximum(gmag, self._gobs)
                ex_t = self.a * (0.5 * self.duty) * FLOW_TEST * g2 * self.moving * self.misfit_u
                std_y_ph = torch.sqrt(std_y_ph * std_y_ph + ex_t * ex_t)
            std_tot = torch.sqrt(std_y * std_y + extra * extra)
            rel = (std_y * std_y) / (std_tot * std_tot).clamp(min=1e-20)
            std_y = std_tot
        std_z = ((std_y / self.a) * slope).clamp(min=self.std_z_floor)
        m = self.mask * self.row_long * self.taper * valid
        ef = m * ((pred - self.x_obs) * slope).square() / std_z.square()
        e = 0.5 * ef.sum()
        r2 = torch.relu(self.z_lb - self.bridge.to_net(pred)).square()
        hinge_ph = r2 * self.sat * self.row_long * valid * self.w_lb
        hinge = hinge_ph * rel                     # the bound of a saturated reading is relaxed like its variance
        e = e + 0.5 * hinge.sum()
        if not self.robust:
            return e
        ef = ef + hinge
        std_zp = ((std_y_ph / self.a) * slope).clamp(min=self.std_z_floor)
        ef_ph = m * ((pred - self.x_obs) * slope).square() / std_zp.square() + hinge_ph
        return self._robust(ef, valid, ef_ph)

    def _robust(self, ef: torch.Tensor, valid: torch.Tensor, ef_ph: torch.Tensor) -> torch.Tensor:
        """Robust long term: R = mean energy of the pixel's long readings; a long pixel whose R (the test energy ef_ph, with the
        flow-error allowance) or whose 5 x 5 mean of R exceeds tau_k^2 leaves the data term; xi = R / (R + TAU^2) is updated."""
        nl = self.n_long.clamp(min=1)
        rl = self.pix_long * valid
        E = ef.sum(1, keepdim=True) / nl
        Rp = ef_ph.sum(1, keepdim=True) / nl
        tt = TAU ** 2 * self.tmap if self.tmap is not None else TAU ** 2
        g = (Rp < tt).to(E.dtype)
        num = F.avg_pool2d(Rp * rl, 5, stride=1, padding=2, count_include_pad=False)
        den = F.avg_pool2d(rl, 5, stride=1, padding=2, count_include_pad=False)
        g = g * (num / den.clamp(min=1e-6) < tt).to(E.dtype)
        self.misfit_u = (Rp / (Rp + TAU ** 2)).detach()
        self.dropped = (rl * (1.0 - g)).detach()                    # long pixels out of the data term at the last call
        rho = E * g
        return 0.5 * (nl * rl * rho).sum()

    def contra_energy(self) -> torch.Tensor:
        """Data only: predict every long reading from the short readings of the same state channel in the 3 x 3 neighbourhood,
        carried along the flow, with their noise propagated; [1, 1, h, w] mean of r^2 / (var_long + var_pred) over the pixel's
        long readings."""
        with torch.no_grad():
            k = self.noise[1]
            ms = self.row_short * self.mask
            xs, vs = self.x_obs * ms, (self.sr ** 2 + k * (self.x_obs * self.a).clamp(min=0.0)) / self.a ** 2 * ms
            box = lambda q: F.avg_pool2d(q, 3, stride=1, padding=1, count_include_pad=False) * 9.0
            n3, x3, v3 = box(fold(ms)), box(fold(xs)), box(fold(vs))
            x_hat = x3 / n3.clamp(min=1.0)
            v_hat = v3 / n3.clamp(min=1.0) ** 2
            pred = expand(warp_mean(x_hat, self.flow, self.duty, self.n_sub))
            pv = expand(warp_mean(v_hat, self.flow, self.duty, self.n_sub))
            span = (self.flow.norm(dim=0) * max(self.duty, 1e-3)).clamp(min=1.0, max=float(max(self.n_sub, 1)))[None, None]
            pv = pv / span
            ok = expand((n3 > 0).float())
            yl = self.x_obs * self.a
            var = self.sr ** 2 + k * yl.clamp(min=0.0) + self.a ** 2 * pv
            rl4 = self.row_long * self.valid * ok
            r2 = (self.a * pred - yl).square() / var * self.mask * rl4
            r2 = r2 + torch.relu(self.sat_level - self.a * pred).square() / var * self.sat * rl4
            e = r2.sum(1, keepdim=True) / rl4.sum(1, keepdim=True).clamp(min=1)
            rl = (rl4.sum(1, keepdim=True) > 0).float()
            return (e * rl) / rl.clamp(min=1e-6)

    def grad(self, x0: torch.Tensor) -> torch.Tensor:
        """Gradient with respect to the [1, 3, h, w] state: short readings in closed form, long readings by autograd."""
        x4 = expand(x0)
        g = fold((self.gaussian_grad(x4) + self.bound_grad(x4)) * self.row_short)
        with torch.enable_grad():
            x = x0.detach().clone().requires_grad_(True)
            (gl,) = torch.autograd.grad(self._long_energy(x), x)
        return g + gl


def code_sign(amap: np.ndarray) -> np.ndarray:
    """[3, h, w] sign of the exposure code per state channel (+1 long, -1 short) where the channel's code varies in space, 0 where it
    does not (on the zig-zag, green has a long and a short reading at every pixel)."""
    lg = (amap >= 0.999).astype(np.float32)
    out = np.zeros((3,) + amap.shape[1:], np.float32)
    for c, planes in enumerate(((0,), (1, 2), (3,))):
        if len(planes) == 1:
            s = 2.0 * lg[planes[0]] - 1.0
        else:
            both = lg[planes[0]] != lg[planes[1]]
            s = np.where(both, 0.0, 2.0 * lg[planes[0]] - 1.0)
        if np.unique(s).size > 1:
            out[c] = s
    return out


def code_demod_grad(z: torch.Tensor, sign: torch.Tensor, k: int = 15) -> torch.Tensor:
    """Gradient of the pattern-artifact penalty 0.5 sum (box_k(r sign))^2, where r = z - mean of its 4 neighbours (a high-pass of
    the state), sign = `code_sign`, and box_k a k x 1 local mean."""
    with torch.enable_grad():
        x = z.detach().clone().requires_grad_(True)
        p = F.pad(x, (1, 1, 1, 1), mode="replicate")
        r = x - 0.25 * (p[:, :, :-2, 1:-1] + p[:, :, 2:, 1:-1] + p[:, :, 1:-1, :-2] + p[:, :, 1:-1, 2:])
        m = F.avg_pool2d(r * sign, (k, 1), stride=1, padding=(k // 2, 0), count_include_pad=False)
        e = 0.5 * m.square().sum()
        (g,) = torch.autograd.grad(e, x)
    return g

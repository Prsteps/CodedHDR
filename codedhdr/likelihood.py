"""Likelihood of a coded RAW frame (Sec. 3.2), on the mu-law state of the prior.

A coded frame has four Bayer planes (R, G1, G2, B); every reading y_p has its own relative exposure a_p (1 = long, 1/rho = short),
given by the exposure map `amap`, which holds the coding pattern. The state of the solver is a 3-channel image (R, G, B) in the
mu-law domain of the prior, values in [-1, 1]; `expand` maps it to the four planes (G1 = G2 = G) and `fold` sums per-plane terms
back onto the three channels.

Every unsaturated reading is a Gaussian measurement of a_p x_p with the Poisson-Gaussian variance sigma_r^2 + kappa a_p x_p,
weighted by its inverse (Eq. 3); a reading at or above the saturation level y_c is a one-sided bound a_p x_p >= y_c (Eq. 4).
"""
import json
import math

import numpy as np
import torch


def load_noise(path):
    """Noise model of the readings from sensors/*.json, in units of the saturation level: sigma_r (Gaussian noise added to every
    reading) and kappa (one photoelectron), with kappa = 1 / ((white - black) e-/DN) and sigma_r = kappa * read noise (Supp. D.2).
    Readings quantized more coarsely than one DN (QUANT_DN, e.g. 16 for 8 bits of a 12-bit sensor) add the quantization variance
    step^2 / 12 to sigma_r^2. Also returns the camera white balance (R, G, B)."""
    c = json.load(open(path))["sensor_constants"]
    span = c["DN_MAX"] - c["BLACK"]
    kappa = 1.0 / (span * c["E_PER_DN"])
    sigma_r = math.sqrt((kappa * c["READ_E"]) ** 2 + (c.get("QUANT_DN", 0.0) / span) ** 2 / 12.0)
    wb = np.array([c["CAMERA_WB"][0], 1.0, c["CAMERA_WB"][2]], np.float32)
    return dict(sigma_read=sigma_r, shot_k=kappa), wb


def expand(x: torch.Tensor) -> torch.Tensor:
    """[B, 3, h, w] state -> [B, 4, h, w] planes, G1 = G2 = the state green."""
    return x[:, [0, 1, 1, 2]]


def fold(g: torch.Tensor) -> torch.Tensor:
    """[B, 4, h, w] per-plane terms summed onto the three state channels."""
    return torch.stack([g[:, 0], g[:, 1] + g[:, 2], g[:, 3]], 1)


class MuLawBridge:
    """Mu-law map between linear radiance x and the prior's state z in [-1, 1]: z = 2 log(1 + mu x / x_max) / log(1 + mu) - 1."""

    def __init__(self, mu: float, x_max: float):
        """mu = 5000 rho / 64 and x_max = 1.05 rho in the reported runs (rho = exposure ratio)."""
        self.mu, self.x_max = float(mu), float(x_max)
        self.log1p_mu = math.log1p(self.mu)

    def to_net(self, x: torch.Tensor) -> torch.Tensor:
        """Linear radiance -> state."""
        u = torch.log1p(self.mu * x.clamp(min=0.0) / self.x_max) / self.log1p_mu
        return 2.0 * u - 1.0

    def to_linear(self, z: torch.Tensor) -> torch.Tensor:
        """State -> linear radiance (u is capped so that expm1 cannot overflow)."""
        u = (0.5 * (z + 1.0)).clamp(0.0, 1.25)
        return torch.expm1(u * self.log1p_mu) / self.mu * self.x_max

    def dz_dx(self, x: torch.Tensor) -> torch.Tensor:
        """Slope of `to_net`, which carries a radiance noise std into the state."""
        denom = 1.0 + self.mu * x.clamp(min=0.0) / self.x_max
        return (2.0 / self.log1p_mu) * (self.mu / self.x_max) / denom


class CodedLikelihood:
    """Negative log-likelihood of one coded frame and its gradient with respect to the state (single images)."""

    def __init__(self, meas: np.ndarray, amap: np.ndarray, bridge: MuLawBridge, device: torch.device | str = "cuda",
                 sat_level: float = 0.98, sigma_read: float = 1e-4, shot_k: float = 1.5e-4, sat_taper: float = 0.8,
                 std_z_floor: float = 3e-3):
        """
        Args:
            meas: [4, h, w] readings, black subtracted, 1 = saturation.
            amap: [4, h, w] relative exposure of every reading.
            bridge: the mu-law map of the state.
            sat_level: readings at or above y_c = sat_level are saturated (one-sided bounds).
            sigma_read, shot_k: read-noise std sigma_r and shot-noise gain kappa, in units of saturation.
            sat_taper: readings between sat_taper and sat_level lose weight smoothly toward the saturation level.
            std_z_floor: smallest noise std in the state, which bounds the weight of a reading.
        """
        self.bridge, self.noise, self.std_z_floor = bridge, (sigma_read, shot_k), std_z_floor
        y = torch.as_tensor(meas, dtype=torch.float32, device=device)[None]
        self.a = torch.as_tensor(amap, dtype=torch.float32, device=device)[None]
        self.mask, self.sat = (y < sat_level).float(), (y >= sat_level).float()
        self.x_obs = y / self.a                                   # every reading divided by its exposure
        self.sr = torch.full_like(self.a, float(sigma_read))
        self.taper = 1.0
        if sat_taper > 0:
            t = ((sat_level - y) / (sat_level - sat_taper)).clamp(0.0, 1.0)
            self.taper = t.square()
        self.sat_level = float(sat_level)
        # one-sided bound of a saturated reading, with the weight of a reading at the saturation level
        xb = sat_level / self.a
        self.z_lb = bridge.to_net(xb)
        std_b = torch.sqrt(self.sr ** 2 + shot_k * sat_level)
        self.w_lb = 1.0 / ((std_b / self.a) * bridge.dz_dx(xb)).clamp(min=std_z_floor).square()

    def gaussian_grad(self, x4: torch.Tensor) -> torch.Tensor:
        """Eq. 3 on the [B, 4, h, w] plane state: Gauss-Newton gradient of the weighted squared residual of the unsaturated readings,
        with the variance of the reading the model predicts."""
        x = self.bridge.to_linear(x4)
        slope = self.bridge.dz_dx(x)
        _, shot_k = self.noise
        std_y = torch.sqrt(self.sr**2 + shot_k * (self.a * x).clamp(min=0.0))
        std_z = ((std_y / self.a) * slope).clamp(min=self.std_z_floor)
        return self.mask * self.taper * (x - self.x_obs) * slope / std_z.square()

    def bound_grad(self, x4: torch.Tensor) -> torch.Tensor:
        """Eq. 4: gradient of the quadratic hinge that pushes a saturated reading's prediction up to the saturation level."""
        return -torch.relu(self.z_lb - x4) * self.sat * self.w_lb

    def grad(self, x0: torch.Tensor) -> torch.Tensor:
        """Gradient with respect to the [1, 3, h, w] state."""
        x4 = expand(x0)
        return fold(self.gaussian_grad(x4) + self.bound_grad(x4))

    def to_planes(self, x: torch.Tensor) -> np.ndarray:
        """[1, 3, h, w] radiance -> [4, h, w] planes."""
        return expand(x)[0].detach().cpu().numpy()


class BatchLikelihood:
    """The per-frame likelihoods of a video chunk on a [T, 3, h, w] state."""

    def __init__(self, parts: list):
        self.parts = parts

    def grad(self, x0: torch.Tensor) -> torch.Tensor:
        return torch.cat([p.grad(x0[i:i + 1]) for i, p in enumerate(self.parts)])

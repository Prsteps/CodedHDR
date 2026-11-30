"""Display of reconstructions as in the figures of the paper.

Inputs are the R, G1, G2, B planes of linear camera radiance [4, H, W]; outputs are sRGB images [H, W, 3] in [0, 1].

`ReinhardDisplay` (simulated images and videos, Figs. 4 and 5): white balance -> colour matrix (camera RGB -> linear sRGB / Rec.709)
-> chroma compression -> Reinhard et al. (2002) tone map on the log luminance, split by a guided filter into a base and a detail
layer, with statistics frozen from the reference (key 0.18, log-average luminance, burn-out white = the 99.99th percentile of the
reference luminance) -> highlight roll-off -> gamut map -> sRGB transfer function. Every method shown next to a reference uses the
same statistics.

`gamma_display` (real captures, Fig. 6): white balance, exposure gain times 2^EV, clipping, gamma 1/2.2, and rotation by 180 degrees
(the camera was mounted upside down). The gain maps the median of the white-balanced radiance to 0.18 unless it is given.
"""
import numpy as np
from scipy.ndimage import uniform_filter

REC709 = np.array([0.2126, 0.7152, 0.0722])
XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])


def planes_to_rgb(p):
    """[4, H, W] R, G1, G2, B planes -> [H, W, 3] camera RGB (G = mean of G1 and G2)."""
    return np.stack([p[0], 0.5 * (p[1] + p[2]), p[3]], -1).astype(np.float64)


def cam_to_srgb_from_xyz(rgb_xyz_matrix):
    """Colour matrix camera RGB -> linear sRGB from the camera's XYZ -> camera matrix (as stored in RAW files), rows normalized so
    that white stays white."""
    c = np.asarray(rgb_xyz_matrix, np.float64)[:3, :3] @ np.linalg.inv(XYZ_TO_SRGB)
    return np.linalg.inv(c / c.sum(1, keepdims=True))


def _lum(v):
    return v @ REC709


def _box(a, r):
    return uniform_filter(a, 2 * r + 1, mode="reflect")


def _guided(img, r, eps):
    m = _box(img, r)
    var = _box(img * img, r) - m * m
    a = var / (var + eps)
    b = m - a * m
    return _box(a, r) * img + _box(b, r)


def _chroma_compress(v):
    """Pull out-of-gamut (negative) components toward the luminance."""
    y = _lum(v)[..., None]
    d = v - y
    sc = np.where(d < -1e-6, y / np.maximum(-d, 1e-6), 1.0).min(-1, keepdims=True).clip(0, 1)
    return np.maximum(y + sc * d, 0)


def _finish(v):
    """Highlight roll-off toward white, soft gamut map, sRGB transfer function."""
    y = np.maximum(_lum(v), 0)[..., None]
    t = np.clip((y - 0.85) / 0.15, 0, 1)
    w = t * t * (3 - 2 * t)
    v = v * (1 - w) + y * w
    beta = 32.0
    ex = np.maximum(np.logaddexp(0, beta * (v.max(-1, keepdims=True) - 1)) / beta - np.logaddexp(0, -beta) / beta, 0)
    v = np.clip(v / (1 + ex), 0, 1)
    return np.clip(np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-8), 1 / 2.4) - 0.055), 0, 1)


class ReinhardDisplay:
    """Tone map of the simulated figures. wb: [3] white balance; cam_to_rgb: [3, 3] camera RGB -> linear sRGB; reference: [4, H, W]
    (or [T, 4, H, W]) radiance whose statistics are frozen for every image shown with it."""

    def __init__(self, wb, cam_to_rgb, reference):
        self.wb, self.m = np.asarray(wb, np.float64), np.asarray(cam_to_rgb, np.float64)
        ref = reference.reshape(-1, *reference.shape[-3:])
        y = np.concatenate([_lum(self._linear(r)).ravel() for r in ref])
        pos = y[y > 0]
        self.logmean = float(np.exp(np.log(pos + 1e-6).mean()))
        self.white = 0.18 * float(np.percentile(pos, 99.99)) / self.logmean

    def _linear(self, planes):
        return _chroma_compress(np.clip(planes_to_rgb(planes) * self.wb, 0, None) @ self.m.T)

    def __call__(self, planes):
        v = self._linear(planes)
        lum = np.maximum(_lum(v), 1e-6)
        lg = np.log(lum)
        base = _guided(lg.astype(np.float32), max(1, int(min(lum.shape) * 0.02)), 0.16)
        sc = 0.18 * np.exp(base) / self.logmean
        mapped = sc * (1 + sc / self.white ** 2) / (1 + sc) * np.exp(lg - base).clip(0.05, 20)
        return _finish(v * (mapped / lum)[..., None])


def exposure_gain(planes, wb):
    """Gain that maps the median of the white-balanced radiance (mean of R, G, B) to 0.18."""
    return 0.18 / max(float(np.median((planes_to_rgb(planes) * np.asarray(wb)).mean(-1))), 1e-12)


def gamma_display(planes, wb, gain, ev=0.0, rotate=180):
    """Display of the real captures: white balance, gain 2^EV, clip, gamma 1/2.2, rotation (degrees, multiple of 90)."""
    v = np.clip(planes_to_rgb(planes) * np.asarray(wb) * gain * 2.0 ** ev, 0, 1) ** (1 / 2.2)
    return np.rot90(v, rotate // 90)

"""Display of reconstructions as in the figures of the paper.

Inputs are the R, G1, G2, B planes of linear camera radiance [4, H, W]; outputs are sRGB images [H, W, 3] in [0, 1].

`ReinhardDisplay` (simulated images and videos, Figs. 4 and 5): white balance -> colour matrix (camera RGB -> linear sRGB / Rec.709)
-> chroma compression -> Reinhard et al. (2002) tone map on the log luminance, split by a guided filter into a base and a detail
layer, with statistics frozen from the reference (key 0.18, log-average luminance, burn-out white = the 99.99th percentile of the
reference luminance) -> highlight roll-off -> gamut map -> sRGB transfer function. Every method shown next to a reference uses the
same statistics.

`ExposureFusion` (real captures): the white-balanced radiance, scaled so that its median is 0.18 (`real_frames`) and turned upright
(the camera was mounted upside down), is rendered at -4, -2, 0 and +2 EV with gamma 1/2.2, and the renderings are fused with weights
computed once from the temporal mean of the clip.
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


def real_frames(est, wb, rotate=180, gain=None):
    """Linear RGB frames of a real capture for `ExposureFusion`: [T, 4, H, W] (or [4, H, W]) planes -> list of [H, W, 3], white-balanced,
    turned by `rotate` degrees and scaled by `gain` (default: the median of the whole clip maps to 0.18)."""
    est = est.reshape(-1, *est.shape[-3:])
    lin = [np.rot90(planes_to_rgb(x) * np.asarray(wb), rotate // 90) for x in est]
    gain = gain or 0.18 / max(float(np.median(np.stack(lin).mean(-1))), 1e-12)
    return [x * gain for x in lin]


class ExposureFusion:
    """Display of the real-capture videos: exposure fusion (Mertens-style well-exposedness weights, Laplacian-pyramid blending) of the
    -4, -2, 0 and +2 EV gamma renderings, with the weights computed once from the temporal mean of the clip, so the tone map is fixed
    over time and the video does not flicker. Frames are white-balanced, exposure-scaled [H, W, 3] linear RGB."""

    EVS, LEVELS = (-4.0, -2.0, 0.0, 2.0), 6

    def __init__(self, frames):
        import cv2
        self.cv2 = cv2
        ref = np.mean(frames, 0)
        ws = np.stack([np.exp(-((self._gamma(ref, e).mean(-1) - 0.5) ** 2) / (2 * 0.2 ** 2)) + 1e-6 for e in self.EVS])
        ws /= ws.sum(0, keepdims=True)
        self.wp = [self._gauss(np.ascontiguousarray(w).astype(np.float32)) for w in ws]

    @staticmethod
    def _gamma(lin, ev):
        return (np.clip(lin * 2.0 ** ev, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255

    def _gauss(self, a):
        p = [a]
        for _ in range(self.LEVELS - 1):
            p.append(self.cv2.pyrDown(p[-1]))
        return p

    def _lap(self, a):
        g = self._gauss(a)
        return [g[i] - self.cv2.pyrUp(g[i + 1], dstsize=g[i].shape[1::-1]) for i in range(self.LEVELS - 1)] + [g[-1]]

    def __call__(self, lin):
        out = None
        for wp, e in zip(self.wp, self.EVS):
            b = [lv * w[..., None] for lv, w in zip(self._lap(self._gamma(lin, e)), wp)]
            out = b if out is None else [o + x for o, x in zip(out, b)]
        r = out[-1]
        for lv in reversed(out[:-1]):
            r = self.cv2.pyrUp(r, dstsize=lv.shape[1::-1]) + lv
        return np.clip(r, 0, 1)

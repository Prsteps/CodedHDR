"""The frozen diffusion prior (Sec. 3.3): the released ImageNet 256x256 ADM model of Dhariwal and Nichol, used as a denoiser.

`load_adm` wraps the network as an epsilon predictor over variance-exploding (VE) noised inputs in [-1, 1] (x = x0 + sigma eps).
`DiffusionPrior` applies it to whole frames: 256 x 256 tiles with 64-pixel overlap blended by a Hann window (`eps`). The prior is
frozen; nothing is trained.
"""
from __future__ import annotations

import math
import os
import os.path as osp
import sys
from typing import Callable, Tuple

import torch
from loguru import logger

# Dhariwal and Nichol's released 256x256 unconditional ImageNet model, and
# the checkout that defines it. `ADM_CKPT` overrides the weights path.
ADM_DIR = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "external", "guided_diffusion")
ADM_CKPT = os.environ.get(
    "ADM_CKPT", "256x256_diffusion_uncond.pt"
)
# The flags the model card publishes for this checkpoint. They are not
# defaults and a wrong one loads without complaint but predicts noise.
ADM_ARGS = dict(
    image_size=256, num_channels=256, num_res_blocks=2, channel_mult="",
    learn_sigma=True, class_cond=False, attention_resolutions="32,16,8",
    num_head_channels=64, resblock_updown=True, use_scale_shift_norm=True,
    use_fp16=False,
)


def _ve_wrap(abar: torch.Tensor) -> Callable[[float], int]:
    """
    Index lookup taking a VE sigma to the nearest VP training timestep.

    Karras preconditioning: a VP model trained at timestep i sees inputs of
    unit variance, so a VE input at sigma is passed as x/sqrt(1+sigma^2) and
    the requested sigma is matched against the schedule's own VE levels,
    sigma_i = sqrt((1 - abar_i) / abar_i).

    Args:
        abar: [T] cumulative alpha product of the training schedule.

    Returns:
        A callable sigma -> timestep index.
    """
    sigmas = ((1.0 - abar) / abar).sqrt()
    logger.info(f"prior VE range: [{float(sigmas[0]):.4g}, "
                f"{float(sigmas[-1]):.4g}] over {len(sigmas)} steps")

    def index(sigma: float) -> int:
        t = torch.tensor([sigma], device=sigmas.device, dtype=sigmas.dtype)
        i = min(int(torch.searchsorted(sigmas, t)), len(sigmas) - 1)
        if i > 0 and (sigma - float(sigmas[i - 1])) < (float(sigmas[i]) - sigma):
            i -= 1
        return i

    return index


def load_adm(
    device: torch.device | str = "cuda", fp16: bool = True
) -> Tuple[Callable[[torch.Tensor, float], torch.Tensor], torch.device]:
    """
    ADM ImageNet-256 unconditional, from the authors' checkpoint and UNet.

    Args:
        device: Target device.
        fp16: Run the UNet under autocast. Halves activation memory and is
            what makes a tiled full-frame field affordable.

    Returns:
        (eps_fn mapping ([B,3,H,W], sigma) -> [B,3,H,W], device).
    """
    if ADM_DIR not in sys.path:
        sys.path.insert(0, ADM_DIR)
    from guided_diffusion.gaussian_diffusion import get_named_beta_schedule
    from guided_diffusion.script_util import create_model

    dev = torch.device(device)
    logger.info(f"Loading frozen pixel prior ADM 256 uncond from {ADM_CKPT}")
    if not os.path.isfile(ADM_CKPT):
        raise FileNotFoundError(f"ADM checkpoint not found at {ADM_CKPT}: download 256x256_diffusion_uncond.pt and set ADM_CKPT (README)")
    net = create_model(**ADM_ARGS).to(dev).eval()
    net.load_state_dict(torch.load(ADM_CKPT, map_location="cpu"))
    net.requires_grad_(False)
    if os.environ.get("ADM_COMPILE", "0") == "1":
        # compiled network (on by default in reconstruct_video.py; ADM_COMPILE=0 runs without)
        logger.info("ADM: torch.compile(mode=max-autotune-no-cudagraphs)")
        net = torch.compile(net, mode="max-autotune-no-cudagraphs")
    betas = torch.as_tensor(get_named_beta_schedule("linear", 1000),
                            dtype=torch.float32)
    index = _ve_wrap((1.0 - betas).cumprod(dim=0).to(dev))

    def eps_fn(x: torch.Tensor, sigma: float) -> torch.Tensor:
        i = index(sigma)
        x_in = x / math.sqrt(1.0 + sigma * sigma)
        t = torch.full((x.shape[0],), i, device=dev, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            # learn_sigma puts a variance in the trailing channels; drop it.
            out = net(x_in, t)[:, :3]
        return out.float()

    return eps_fn, dev


class DiffusionPrior:
    """The ADM denoiser applied to full frames of the mu-law state (shape [B, 3, h, w], values in [-1, 1])."""

    def __init__(self, eps_fn: Callable[[torch.Tensor, float], torch.Tensor], tile: int = 256, overlap: int = 64, batch: int = 4,
                 seed: int = 0, shared_noise: bool = False):
        """
        Args:
            eps_fn: from `load_adm`.
            tile, overlap: tile size and overlap of the tiled denoiser.
            batch: tiles per network call (memory only).
            seed: seed of the noise draws of `residual` (and of the solvers, which draw from `self.gen`).
            shared_noise: one noise draw shared by all frames of a video chunk.
        """
        self.eps_fn, self.tile, self.overlap, self.batch, self.shared_noise = eps_fn, tile, overlap, batch, shared_noise
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def eps(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        The prior's epsilon at one VE level, tiled if the frame is too large.

        Tiles are blended with a separable Hann window that sums to one across the overlap.

        Args:
            x: [B, 3, h, w] VE-noised state.
            sigma: VE noise level.

        Returns:
            [B, 3, h, w] epsilon prediction.
        """
        _, _, h, w = x.shape
        tile = self.tile
        if tile <= 0 or (h <= tile and w <= tile):
            return self.eps_fn(x, sigma)
        tile = min(tile, h, w)
        stride = max(tile - self.overlap, 1)
        ys = sorted({*range(0, max(h - tile, 0) + 1, stride), h - tile})
        xs = sorted({*range(0, max(w - tile, 0) + 1, stride), w - tile})
        win = torch.hann_window(tile, periodic=False, device=x.device,
                                dtype=x.dtype).clamp(min=1e-3)
        win2 = win[:, None] * win[None, :]
        out, acc = torch.zeros_like(x), torch.zeros_like(x[:, :1])
        # Every (frame, tile) pair is one network call; frames of a batch share nothing here.
        coords = [(b, y, u) for b in range(x.shape[0]) for y in ys for u in xs]
        for i in range(0, len(coords), self.batch):
            chunk = coords[i:i + self.batch]
            crops = torch.cat([x[b:b + 1, :, y:y + tile, u:u + tile] for b, y, u in chunk])
            pred = self.eps_fn(crops, sigma)
            for (b, y, u), p in zip(chunk, pred):
                out[b, :, y:y + tile, u:u + tile] += p * win2
                acc[b, :, y:y + tile, u:u + tile] += win2
        return out / acc.clamp(min=1e-6)

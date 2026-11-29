# CodedHDR: Single-Shot HDR from Coded Frames

Reconstruction code of the paper. CodedHDR recovers high-dynamic-range radiance from a single coded RAW frame, in which each
photosite integrates either a long or a short exposure, and extends to videos of such frames with a motion-aware likelihood.
The prior is a frozen, pretrained ImageNet diffusion model (ADM); nothing is trained or fine-tuned.

- Paper: arXiv link coming soon
- Real coded RAW videos (Sony IMX378, SME mode): [CodedHDR SME Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-SME-Video)
- Rendered HDR videos with ground truth: [CodedHDR Rendered HDR Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-Rendered-Video)

## Setup

Linux with an NVIDIA GPU (24 GB is enough for the samples; CUDA 12.x) and Python 3.12 or 3.13.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

Download the ADM prior (`256x256_diffusion_uncond.pt`, 2.1 GB, released with guided-diffusion) and point `ADM_CKPT` at it:

```bash
wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt
export ADM_CKPT=$PWD/256x256_diffusion_uncond.pt
```

The video code also uses RAFT optical flow from `torchvision`, whose weights are downloaded on first use. It compiles the prior with
`torch.compile` (the first call takes a few minutes); `ADM_COMPILE=0` turns this off and gives the same result up to GPU rounding.

## Quick start: the three samples

```bash
# single image, simulated (SI-HDR scene 117, zig-zag pattern, exposure ratio 64)
python reconstruct_image.py --input samples/image_sihdr117_zigzag_8bit.npz --out out_image

# video, simulated (rendered night street, zig-zag pattern, exposure ratio 64)
python reconstruct_video.py --input samples/video_sim_night_street_zigzag.npz --noise sensors/simulated_video.json --out out_video_sim

# video, real capture (crop of the toy-gun video, Sony IMX378 in SME mode, exposure ratio 64.3)
python reconstruct_video.py --input samples/video_real_imx378_toy_gun.npz --noise sensors/imx378.json --out out_video_real

# PNG images of a result at several exposure values
python scripts/view.py out_video_real/video_real_imx378_toy_gun_hqs.npy --frame 3 --ev 0 -3 --wb 2.4448 1.9576 --rotate
```

## Images: from SI-HDR to the HDR reconstruction

Download the RAW exposures of [SI-HDR](https://www.repository.cam.ac.uk/handle/1810/340049) (`raw.zip`; five CR2 files per scene),
synthesize the coded frame of a scene, and reconstruct it:

```bash
python scripts/simulate_sihdr.py --raw-dir SI-HDR/raw/117 --scene 117 --out coded/image_sihdr117_zigzag_8bit.npz
python reconstruct_image.py --input coded/image_sihdr117_zigzag_8bit.npz --out out_image
```

`simulate_sihdr.py` merges the five exposures into the reference HDR image, scales it, and synthesizes the long and short exposures
(exposure ratio 64) with Poisson-Gaussian noise and an 8-bit quantizer on the zig-zag pattern. The noise is seeded by the scene
name, so the image sample in `samples/` is exactly this output for scene 117.

## Real captures from the SME dataset

Download the [dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-SME-Video), cut a chunk of frames (and optionally a crop),
and reconstruct it:

```bash
python scripts/prepare_sme.py --dataset CodedHDR-SME-Video --scene scene21 --f0 41 --n 7 --crop 1 661 1848 3392 --out chunks
python reconstruct_video.py --input chunks/scene21_f41_n7.npz --noise sensors/imx378.json --out out_scene21
```

`prepare_sme.py` normalizes the readings with the black and white levels of the dataset and uses the exposure ratio measured from the
captured data. Chunks of 7 frames are a good size for a 24 GB GPU.

## Outputs

Each run writes to its output folder (`<input>` is the input file name without `.npz`):

- `<input>_hqs.npy`: linear camera radiance, `[4, H, W]` (image) or `[T, 4, H, W]` (video), the R, G1, G2, B planes (G1 = G2),
  scaled so that the long exposure saturates at 1. Real captures are in the sensor's readout orientation (rotate by 180 degrees).
- `<input>_hqs.json` (image) or `<input>_hqs_info.json` and `<input>.log` (video): settings, run time and the log.

## Input format

A coded frame is stored as the readings of its four colour planes and an exposure map:

- `meas` `[4, H, W]` (image) or `meas_u16 / meas_scale` `[T, 4, H, W]` (video): readings of the R, G1, G2, B planes normalized so
  that 1 is saturation.
- `amap` `[4, H, W]`: relative exposure of every reading (1 for long, 1/rho for short). It holds the coding pattern and the
  exposure ratio, so any pattern can be used.
- `meta` (video): `ratio` (exposure ratio), `duty` (long exposure / frame interval) and the frame indices.

## Method and code

| Paper | Code |
|---|---|
| Likelihood of the coded readings: inverse-variance weights, saturated readings as one-sided bounds (Eqs. 3-4) | `codedhdr/likelihood.py` |
| Mu-law state of the prior | `codedhdr/likelihood.py` (`MuLawBridge`) |
| Initialization: readings divided by their exposure, the rest interpolated | `codedhdr/initialization.py` |
| Frozen ADM prior on 256 x 256 tiles; final noise-matched denoising step | `codedhdr/prior.py` |
| Solver: K = 64 noise levels from 1 to 0.02, beta_K = 3000, 13 Adam steps per data step (Eqs. 7-8) | `reconstruct_image.py`, `reconstruct_video.py` |
| Motion-aware long-exposure prediction along the backward RAFT flow (Eqs. 9-10), motion uncertainty, noise shared across frames | `codedhdr/motion.py`, `reconstruct_video.py` |
| Calibrated noise models | `sensors/` |

```
reconstruct_image.py      single coded frame -> HDR image
reconstruct_video.py      chunk of coded frames -> HDR video
codedhdr/                 likelihood, motion model, prior, initialization
scripts/simulate_sihdr.py SI-HDR RAW exposures -> coded frame (image input)
scripts/prepare_sme.py    SME dataset video -> input chunk
scripts/view.py           reconstruction -> PNG images at given exposure values
sensors/                  noise models (simulated frames, calibrated Sony IMX378)
samples/                  three test inputs
external/guided_diffusion network definition of the ADM prior (MIT license)
```

## Citation

The citation will be added with the arXiv version.

## License

MIT (see `LICENSE`). `external/guided_diffusion` is under its own MIT license.

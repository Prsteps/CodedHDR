# CodedHDR: Single-Shot HDR from Coded Frames

CodedHDR recovers HDR images and videos from coded RAW frames, in which each photosite records a long or a short exposure, using a
frozen pretrained diffusion prior (ADM).

- Paper: arXiv link coming soon
- [CodedHDR SME Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-SME-Video): 27 real coded RAW videos (Sony IMX378, SME mode)
- [CodedHDR Rendered HDR Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-Rendered-Video): 10 rendered HDR videos with ground truth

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

## Inputs and outputs

Inputs store the readings of the R, G1, G2, B planes (1 = saturation) and an exposure map `amap` (1 long, 1/ratio short), so any
coding pattern can be used. Outputs (`<input>_hqs.npy`) are linear camera radiance, scaled so that the long exposure saturates at 1.

## Code

```
reconstruct_image.py       single coded frame -> HDR image
reconstruct_video.py       chunk of coded frames -> HDR video
codedhdr/likelihood.py     likelihood of the coded readings, mu-law state
codedhdr/motion.py         optical flow and motion-aware likelihood (video)
codedhdr/prior.py          frozen ADM prior and the final denoising step
codedhdr/initialization.py initial estimate from the readings
scripts/                   simulate_sihdr.py (SI-HDR -> coded frame), prepare_sme.py (SME video -> input chunk)
sensors/                   noise models (simulated, Sony IMX378)
external/guided_diffusion  ADM network definition (MIT license)
```

## License

MIT (see `LICENSE`).

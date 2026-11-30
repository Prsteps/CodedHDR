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

## Run

```bash
# image: SI-HDR RAW exposures (raw.zip from https://www.repository.cam.ac.uk/handle/1810/340049) -> coded frame -> HDR
python scripts/simulate_sihdr.py --raw-dir SI-HDR/raw/117 --scene 117 --out coded/sihdr117.npz
python reconstruct_image.py --input coded/sihdr117.npz --out out_image

# video, simulated
python reconstruct_video.py --input samples/video_sim_night_street_zigzag.npz --noise sensors/simulated_video.json --out out_video_sim

# video, real capture from the SME dataset
python scripts/prepare_sme.py --dataset CodedHDR-SME-Video --scene scene21 --f0 41 --n 7 --crop 1 661 1848 3392 --out chunks
python reconstruct_video.py --input chunks/scene21_f41_n7.npz --noise sensors/imx378.json --out out_scene21
```

`samples/` also holds the SI-HDR scene 117 input (`image_sihdr117_zigzag_8bit.npz`, the output of `simulate_sihdr.py`) and a real
capture (`video_real_imx378_toy_gun.npz`), which run without any download.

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

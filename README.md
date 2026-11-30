# CodedHDR: Single-Shot HDR from Coded Frames

CodedHDR recovers HDR images and videos from coded RAW frames, in which each photosite records a long or a short exposure, using a
frozen pretrained diffusion prior (ADM).

- Paper: arXiv link coming soon
- [CodedHDR SME Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-SME-Video): 27 real coded RAW videos (Sony IMX378, SME mode)
- [CodedHDR Rendered HDR Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-Rendered-Video): 10 rendered HDR videos with ground truth

## Setup

Linux with an NVIDIA GPU and Python 3.12 or 3.13.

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

# video, simulated (rendered night street, row-pair pattern, exposure ratio 64)
python reconstruct_video.py --input samples/video_sim_night_street_rowpair.npz --out out_video_sim

# video, real capture (crop of the toy-gun video, Sony IMX378 in SME mode, exposure ratio 64.3)
python reconstruct_video.py --input samples/video_real_imx378_toy_gun.npz --out out_video_real
```

## Images: from SI-HDR to the HDR reconstruction

Download the RAW exposures of [SI-HDR](https://www.repository.cam.ac.uk/handle/1810/340049) (`raw.zip`; five CR2 files per scene),
synthesize the coded frame of a scene, and reconstruct it:

```bash
python scripts/simulate_sihdr.py --raw-dir SI-HDR/raw/117 --scene 117 --out coded/image_sihdr117_zigzag_8bit.npz
python reconstruct_image.py --input coded/image_sihdr117_zigzag_8bit.npz --out out_image
python scripts/evaluate.py --est out_image/image_sihdr117_zigzag_8bit_hqs.npy --ref coded/image_sihdr117_zigzag_8bit.npz
```

`simulate_sihdr.py` merges the five exposures into the reference HDR image, scales it, and synthesizes the long and short exposures
(exposure ratio 64) with the noise model of the Sony IMX378 and an 8-bit quantizer on the zig-zag pattern. The noise is seeded by
the scene name, so the image sample in `samples/` is exactly this output for scene 117.

`evaluate.py` computes PSNR-PU and PSNR-μ as in the paper (the 99.9th percentile of the reference is mapped to 4000 cd/m² for PU21).
For scene 117 it gives PSNR-PU 34.92 dB and PSNR-μ 41.92 dB. The simulated video sample also holds its reference
(`python scripts/evaluate.py --est out_video_sim/video_sim_night_street_rowpair_hqs.npy --ref samples/video_sim_night_street_rowpair.npz`
gives PSNR-PU 26.88 dB).

## Real captures from the SME dataset

Download the [dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-SME-Video), cut a chunk of frames (and optionally a crop),
and reconstruct it:

```bash
python scripts/prepare_sme.py --dataset CodedHDR-SME-Video --scene scene21 --f0 41 --n 7 --crop 1 661 1848 3392 --out chunks
python reconstruct_video.py --input chunks/scene21_f41_n7.npz --out out_scene21
```

`prepare_sme.py` normalizes the readings with the black and white levels of the dataset and uses the exposure ratio measured from the
captured data. Chunks of 7 frames are a good size for a 24 GB GPU.

## Viewing the results

`scripts/to_png.py` renders a reconstruction with the display of the paper's figures. Simulated inputs use the Reinhard tone map
with the colour matrix of the simulated camera and the statistics of the reference (Figs. 4 and 5); real captures use the camera
white balance, an exposure gain, 2^EV and gamma 1/2.2, rotated upright (Fig. 6). The settings are stored in the input's metadata
(`display`; `simulate_sihdr.py` and `prepare_sme.py` write them).

```bash
python scripts/to_png.py --est out_image/image_sihdr117_zigzag_8bit_hqs.npy --input samples/image_sihdr117_zigzag_8bit.npz --out png
python scripts/to_png.py --est out_video_sim/video_sim_night_street_rowpair_hqs.npy --input samples/video_sim_night_street_rowpair.npz --out png --frames 6
python scripts/to_png.py --est out_video_real/video_real_imx378_toy_gun_hqs.npy --input samples/video_real_imx378_toy_gun.npz --out png --ev 0 2
```

For simulated inputs it also writes the reference (`*_ref*.png`). `--frames` selects video frames and `--ev` the exposures of the
real-capture display (the toy-gun panel of Fig. 6 is shown at +2 EV).

## Noise model

All inputs, real and simulated, use the noise model calibrated on the Sony IMX378 (`sensors/imx378.json`: 2.62 e⁻/DN, read noise
3.7 e⁻, black level 257, white level 4095, i.e. κ = 9.94e-5 and σ_r = 3.68e-4). The simulated images are quantized to 8 bits, so
`sensors/imx378_8bit.json` adds the quantization variance (16 DN)²/12 to the read noise. `reconstruct_video.py` reads
`imx378.json` and `reconstruct_image.py` reads `imx378_8bit.json` by default; `--noise` selects another file.

## Inputs and outputs

Inputs store the readings of the R, G1, G2, B planes (1 = saturation) and an exposure map `amap` (1 long, 1/ratio short), so any
coding pattern can be used. Outputs (`<input>_hqs.npy`) are linear camera radiance, scaled so that the long exposure saturates at 1.

## Code

```
reconstruct_image.py       single coded frame -> HDR image
reconstruct_video.py       chunk of coded frames -> HDR video
codedhdr/likelihood.py     likelihood of the coded readings, mu-law state
codedhdr/motion.py         optical flow and motion-aware likelihood (video)
codedhdr/prior.py          frozen ADM prior
codedhdr/initialization.py initial estimate from the readings
codedhdr/isp.py            display of the paper's figures (tone maps)
scripts/                   simulate_sihdr.py (SI-HDR -> coded frame), prepare_sme.py (SME video -> input chunk),
                           evaluate.py (PSNR-PU and PSNR-μ against the reference), to_png.py (reconstruction -> PNG)
sensors/                   noise model of the Sony IMX378: imx378.json (12-bit RAW), imx378_8bit.json (8-bit readings)
external/guided_diffusion  ADM network definition (MIT license)
```

## License

MIT (see `LICENSE`).

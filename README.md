# CodedHDR: Single-Shot HDR from Coded Frames

CodedHDR recovers HDR images and videos from coded RAW frames, in which each photosite records a long or a short exposure, using a
frozen pretrained diffusion prior (ADM).

- Paper: arXiv link coming soon
- [CodedHDR SME Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-SME-Video): 27 real coded RAW videos (Sony IMX378, SME mode)
- [CodedHDR Rendered HDR Video Dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-Rendered-Video): 10 rendered HDR videos with ground truth

## Setup

Linux with an NVIDIA GPU (the image sample needs about 23 GB of GPU memory, a 7-frame video chunk 6 to 9 GB) and Python 3.12 or 3.13.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

Download the ADM prior (`256x256_diffusion_uncond.pt`, 2.1 GB, released with guided-diffusion) and point `ADM_CKPT` at it:

```bash
wget https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt
export ADM_CKPT=$PWD/256x256_diffusion_uncond.pt
```

The video code also uses RAFT optical flow from `torchvision`, whose weights are downloaded on first use. It compiles the prior with
`torch.compile` (the first call takes a few minutes); `ADM_COMPILE=0` turns this off. The metrics stay the same either way, but single
pixels can differ, because GPU arithmetic is not deterministic; for the same reason, two runs on the same video are not bit-identical.

## Quick start: the three samples

```bash
# single image, simulated (SI-HDR scene 117, zig-zag pattern, exposure ratio 64)
python reconstruct_image.py --input samples/image_sihdr117_zigzag_8bit.npz --out out_image

# video, simulated (rendered stage with a neon sign, fast pan, row-pair pattern, exposure ratio 64)
python reconstruct_video.py --input samples/video_sim_stage_rowpair.npz --out out_video_sim

# video, real capture (a ball tossed and caught, crop of SME scene26, Sony IMX378 in SME mode, exposure ratio 64.3)
python reconstruct_video.py --input samples/video_real_scene26_ball.npz --out out_video_real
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
the scene name and the exposure ratio, so the image sample in `samples/` is exactly this output for scene 117.

`evaluate.py` computes PSNR-PU and PSNR-μ as in the paper (the 99.9th percentile of the reference is mapped to 4000 cd/m² for PU21).
For scene 117 it gives PSNR-PU 34.91 dB and PSNR-μ 41.91 dB. The simulated video sample also holds its reference
(`python scripts/evaluate.py --est out_video_sim/video_sim_stage_rowpair_hqs.npy --ref samples/video_sim_stage_rowpair.npz`
gives PSNR-PU 29.94 dB).

## Real captures from the SME dataset

Download the [dataset](https://huggingface.co/datasets/Prsteps/CodedHDR-SME-Video), cut a chunk of frames (and optionally a crop),
and reconstruct it:

```bash
python scripts/prepare_sme.py --dataset CodedHDR-SME-Video --scene scene26 --f0 105 --n 7 --crop 1 661 1848 3392 --out chunks
python reconstruct_video.py --input chunks/scene26_f105_n7.npz --out out_scene26
```

`prepare_sme.py` normalizes the readings with the black and white levels of the dataset and uses the exposure ratio measured from the
captured data. Chunks of 7 frames are a good size for a 24 GB GPU. The real sample is exactly its output for `--scene scene26 --f0 105
--n 7 --crop 313 1941 1536 2112`.

## Viewing the results

`scripts/to_png.py` and `scripts/to_video.py` tone-map a reconstruction for display. Simulated inputs use the Reinhard tone map of the
paper's figures, with the colour matrix of the simulated camera and the statistics of the reference (Figs. 4 and 5); real captures
use an exposure fusion of the white-balanced radiance, rotated upright. The settings are stored in the input's metadata (`display`;
`simulate_sihdr.py` and `prepare_sme.py` write them).

```bash
python scripts/to_png.py --est out_image/image_sihdr117_zigzag_8bit_hqs.npy --input samples/image_sihdr117_zigzag_8bit.npz --out png
python scripts/to_png.py --est out_video_real/video_real_scene26_ball_hqs.npy --input samples/video_real_scene26_ball.npz --out png --frames 3
python scripts/to_video.py --est out_video_sim/video_sim_stage_rowpair_hqs.npy --input samples/video_sim_stage_rowpair.npz --out mp4
python scripts/to_video.py --est out_video_real/video_real_scene26_ball_hqs.npy --input samples/video_real_scene26_ball.npz --out mp4
```

For simulated inputs both scripts also write the reference (`*_ref*`); `--frames` selects video frames. The images show one pixel
per 2 x 2 Bayer cell (R, the mean of the two greens, B), without demosaicing. The MP4 files (H.264, 30 fps,
need `ffmpeg`) play 4 times slower than captured.

## Noise model

All inputs, real and simulated, use the noise model calibrated on the Sony IMX378 (`sensors/imx378.json`: 2.62 e⁻/DN, read noise
3.7 e⁻, black level 257, white level 4095, i.e. κ = 9.94e-5 and σ_r = 3.68e-4). The simulated images are quantized to 8 bits, so
`sensors/imx378_8bit.json` adds the quantization variance (16 DN)²/12 to the read noise. `reconstruct_video.py` reads
`imx378.json` and `reconstruct_image.py` reads `imx378_8bit.json` by default; `--noise` selects another file.

## Inputs and outputs

Inputs store the readings of the R, G1, G2, B planes (1 = saturation), as `meas` [4, H, W] for an image and as `meas_u16 / meas_scale`
[T, 4, H, W] for a video, and an exposure map `amap` [4, H, W] (1 long, 1/ratio short), so any coding pattern can be used. Outputs
(`<input>_hqs.npy`) are linear camera radiance, scaled so that the long exposure saturates at 1.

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
                           evaluate.py (PSNR-PU and PSNR-μ against the reference), to_png.py (reconstruction -> PNG),
                           to_video.py (video reconstruction -> MP4)
sensors/                   noise model of the Sony IMX378: imx378.json (12-bit RAW), imx378_8bit.json (8-bit readings)
external/guided_diffusion  ADM network definition (MIT license)
```

## License

MIT (see `LICENSE`).

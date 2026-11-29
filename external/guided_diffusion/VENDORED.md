# guided-diffusion (Dhariwal and Nichol, NeurIPS 2021)

The network definition of the released ImageNet 256x256 unconditional ADM model, copied from
https://github.com/openai/guided-diffusion (MIT license, see `LICENSE`); the training-only modules are left out (`losses.py`, `logger.py` and `fp16_util.py` stay because the network imports them). `codedhdr/prior.py` (`load_adm`) builds the network with
the flags of the released checkpoint (`ADM_ARGS`) and loads the weights from `ADM_CKPT`.

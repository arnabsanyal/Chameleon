---
license: mit
tags:
- quantization
- post-training-quantization
- mixed-format
- diffusion
---

<p align="center"><img src="chameleon-header.svg" alt="Chameleon: Dynamic Format Adapter for Efficient Diffusion" width="600"></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.33496">Paper (arXiv 2609.33496)</a> · <a href="https://openreview.net/forum?id=mRLcwDPSTy">OpenReview (ICLR 2027)</a> · <a href="https://arnabsanyal.com/iclr2027/chameleon.html">Project page</a> · <a href="https://github.com/arnabsanyal/Chameleon">Code (GitHub)</a> ·
  <a href="https://huggingface.co/collections/arnabsanyal/chameleon-6b24f227116c0ba77d4fa619">Collection</a>
</p>

# Chameleon

Index of the Hugging Face release of *Chameleon: Dynamic Format Adapter for Efficient Diffusion* (Arnab Sanyal and
Sandeep Chinchali, ICLR 2027). Chameleon is a post-training quantizer that holds the bit width fixed and chooses the
number format itself, per weight channel and per activation layer and timestep bucket. It ships no new weights: each
model repo below records what Chameleon chose for one public checkpoint.

| Repository | Base model | Contents |
|---|---|---|
| [Chameleon-stable-diffusion-xl-base-1.0](https://huggingface.co/arnabsanyal/Chameleon-stable-diffusion-xl-base-1.0) | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | W8A8 and W4A8 calibration files: weight formats and activation lookup table |
| [Chameleon-sdxl-turbo](https://huggingface.co/arnabsanyal/Chameleon-sdxl-turbo) | [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo) | records of the weight formats chosen at load time (this path needs no calibration file) |
| [Chameleon-PixArt-XL-2-1024-MS](https://huggingface.co/arnabsanyal/Chameleon-PixArt-XL-2-1024-MS) | [PixArt-alpha/PixArt-XL-2-1024-MS](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS) | W8A8 and W4A8 calibration files: weight formats and activation lookup table |
| [chameleon-coco-samples](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples) (dataset) | | the 24,576 COCO-2014 images behind each Chameleon and FP16 row of Table 1 |

This repository first held all the calibration files. They moved, unchanged, to the model repos above, so the
checksums are the same; `results/table1.json` stays here.

## Results (Table 1)

clean-FID against COCO-2014 val and CLIP score against the generating captions, over 24,576 images per row. Lowest
quantized FID per backbone and bit width in bold. SDXL: 50 steps, CFG 7.5, 1024×1024. SDXL-Turbo: 1 step, no CFG,
512×512. PixArt-α: 20 steps, CFG 4.5, 1024×1024.

{{RESULTS}}

## Citation

```bibtex
@inproceedings{sanyal2027chameleon,
  title         = {Chameleon: Dynamic Format Adapter for Efficient Diffusion},
  author        = {Sanyal, Arnab and Chinchali, Sandeep},
  booktitle     = {International Conference on Learning Representations (ICLR)},
  year          = {2027},
  url           = {https://openreview.net/forum?id=mRLcwDPSTy},
  eprint        = {2609.33496},
  archivePrefix = {arXiv}
}
```

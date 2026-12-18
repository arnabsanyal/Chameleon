---
license: mit
base_model: stabilityai/stable-diffusion-xl-base-1.0
base_model_relation: quantized
pipeline_tag: text-to-image
tags:
- quantization
- post-training-quantization
- fp8
- int8
- int4
- microscaling
- mixed-format
- diffusion
- sdxl
language:
- en
---

<p align="center"><img src="chameleon-header.svg" alt="Chameleon: Dynamic Format Adapter for Efficient Diffusion" width="600"></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.33496">Paper (arXiv 2609.33496)</a> · <a href="https://openreview.net/forum?id=mRLcwDPSTy">OpenReview (ICLR 2027)</a> · <a href="https://arnabsanyal.com/iclr2027/chameleon.html">Project page</a> · <a href="https://github.com/arnabsanyal/Chameleon">Code (GitHub)</a> ·
  <a href="https://huggingface.co/collections/arnabsanyal/chameleon-6b24f227116c0ba77d4fa619">Collection</a>
</p>

# Chameleon · stable-diffusion-xl-base-1.0

These are the calibration outputs of **Chameleon** for
[stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) at W8A8
and W4A8, from the paper *Chameleon: Dynamic Format Adapter for Efficient Diffusion* (Arnab Sanyal and Sandeep
Chinchali, ICLR 2027).

Chameleon holds the bit width fixed and chooses the number format itself. Each weight output channel gets the format
that reconstructs it best (INT8-sym, INT8-asym or MXINT8 at 8 bits; INT4-sym, INT4-asym, NF4, FP4 E2M1, MXINT4 or
MXFP4 at 4 bits); a channel for which no format reaches 20 dB SNR stays in FP16. Each activation layer gets a format
per timestep bucket (INT8-asym, FP8 E4M3 or FP8 E5M2, routed by activation kurtosis and the diffusion
signal-to-noise ratio), and the UNet skip connections use MXFP8. As in the paper, 372 convolution and linear layers
are quantized; the attention Q/K/V projections and the stem and head convolutions stay in FP16.

Chameleon ships **no new weights**: it quantizes the public checkpoint when the model loads. Each file here records
what calibration chose, so the Table 1 rows reproduce without recalibrating.

## Files

| File | Setting | Contents |
|---|---|---|
| [`w8a8/chameleon_sdxl_w8a8.json`](https://huggingface.co/arnabsanyal/Chameleon-stable-diffusion-xl-base-1.0/blob/main/w8a8/chameleon_sdxl_w8a8.json) | W8A8 | weight format of every output channel and the activation lookup table: 372 layers × 10 timestep buckets (18 MB) |
| [`w4a8/chameleon_sdxl_w4a8.json`](https://huggingface.co/arnabsanyal/Chameleon-stable-diffusion-xl-base-1.0/blob/main/w4a8/chameleon_sdxl_w4a8.json) | W4A8 | the same at 4-bit weights (18 MB) |
| `results.json` | | FID and CLIP of every SDXL row of Table 1 |
| `SHA256SUMS` | | checksums of the files above |

What calibration chose, over the 994,880 output channels of the 372 layers:

- **W8A8 weights:** MXINT8 for all but one channel (INT8-asym).
- **W4A8 weights:** MXINT4 82.8%, MXFP4 8.5%, NF4 1.2%, INT4-asym 24 channels, and FP16 7.6% (channels where no
  4-bit format reaches 20 dB).
- **Activations (both files):** of the 3,720 (layer, bucket) entries, 2,266 use FP8 E5M2, 1,240 FP8 E4M3, 124
  INT8-asym, and the 90 of the nine skip-connection layers MXFP8.

## Usage

Set up the [code repository](https://github.com/arnabsanyal/Chameleon) first (see its README), then:

```bash
hf download arnabsanyal/Chameleon-stable-diffusion-xl-base-1.0 --local-dir artifacts/sdxl
CAPS=data/coco/annotations/captions_val2014.json

# W4A8: no calibration pass, the activation lookup table is in the file
python src/sdxl-chameleon/generation/chameleon_generation.py --weight-bits 4 \
    --load-weights artifacts/sdxl/w4a8/chameleon_sdxl_w4a8.json \
    --coco-captions $CAPS --num-samples 24576 --num-inference-steps 50 --guidance-scale 7.5 --batch-size 1
```

Use `--weight-bits 8` with the `w8a8` file for the W8A8 row. The base checkpoint is downloaded from its own
repository and stays under its own licence.

## Results (Table 1)

50 steps, CFG 7.5, 1024×1024. clean-FID against COCO-2014 val and CLIP score against the generating captions, over
24,576 images per row. Lowest quantized FID per bit width in bold.

{{RESULTS}}

The Chameleon and FP16 images are in
[datasets/arnabsanyal/chameleon-coco-samples](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples)
(splits `sdxl_chameleon_w8a8`, `sdxl_chameleon_w4a8`, `sdxl_fp16`).

## Provenance

These two files were regenerated from the released code with the Table 1 settings (128 calibration samples,
10 timestep buckets, minimum SNR 20 dB), because the files from the original runs were not kept. Their weight format
counts and the activation formats of all 10 buckets are identical to the statistics those runs recorded. Images
generated with them show the same scenes as the Table 1 images, but are not byte-identical to them.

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

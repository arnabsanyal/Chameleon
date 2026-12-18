---
license: mit
base_model: PixArt-alpha/PixArt-XL-2-1024-MS
base_model_relation: quantized
pipeline_tag: text-to-image
tags:
- quantization
- post-training-quantization
- fp8
- int8
- int4
- nf4
- mixed-format
- diffusion
- dit
- pixart-alpha
language:
- en
---

<p align="center"><img src="chameleon-header.svg" alt="Chameleon: Dynamic Format Adapter for Efficient Diffusion" width="600"></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.33496">Paper (arXiv 2609.33496)</a> · <a href="https://openreview.net/forum?id=mRLcwDPSTy">OpenReview (ICLR 2027)</a> · <a href="https://arnabsanyal.com/iclr2027/chameleon.html">Project page</a> · <a href="https://github.com/arnabsanyal/Chameleon">Code (GitHub)</a> ·
  <a href="https://huggingface.co/collections/arnabsanyal/chameleon-6b24f227116c0ba77d4fa619">Collection</a>
</p>

# Chameleon · PixArt-XL-2-1024-MS

These are the calibration outputs of **Chameleon** for the PixArt-α Diffusion Transformer
[PixArt-alpha/PixArt-XL-2-1024-MS](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS) at W8A8 and W4A8, from
the paper *Chameleon: Dynamic Format Adapter for Efficient Diffusion* (Arnab Sanyal and Sandeep Chinchali, ICLR 2027).

Chameleon holds the bit width fixed and chooses the number format itself. On the DiT path each linear layer gets a
group size (32 to 288 input channels) and a weight format (INT8-sym, INT8-asym or MXINT8 at 8 bits; INT4-asym, NF4 or
FP4 E2M1 at 4 bits), and each activation layer gets a format per timestep bucket, routed by activation kurtosis and
the diffusion signal-to-noise ratio and scaled per sample at run time. At W4A8 the (group size, format) choice
minimizes the layer's output error on calibration inputs (input-aware selection).

Chameleon ships **no new weights**: it quantizes the public checkpoint when the model loads. Each file here records
what calibration chose, so the Table 1 rows reproduce without recalibrating.

## Files

| File | Setting | Contents |
|---|---|---|
| [`w8a8/chameleon_pixart_w8a8.json`](https://huggingface.co/arnabsanyal/Chameleon-PixArt-XL-2-1024-MS/blob/main/w8a8/chameleon_pixart_w8a8.json) | W8A8 | weight format of every layer and the activation lookup table: 282 layers × 10 timestep buckets |
| [`w4a8/chameleon_pixart_w4a8.json`](https://huggingface.co/arnabsanyal/Chameleon-PixArt-XL-2-1024-MS/blob/main/w4a8/chameleon_pixart_w4a8.json) | W4A8 | input-aware (group size, format) of every layer and the activation lookup table: 282 layers × 10 timestep buckets |
| `results.json` | | FID and CLIP of every PixArt-α row of Table 1 |
| `SHA256SUMS` | | checksums of the files above |

What calibration chose, over the 282 linear layers:

- **W8A8 weights:** INT8-asym in every layer, with groups of 32 (280 layers) or 64 (2).
- **W4A8 weights:** INT4-asym in 213 layers and NF4 in 69, all with groups of 32. No layer is kept at a higher
  precision.
- **Activations (both files):** of the 2,820 (layer, bucket) entries, 2,789 use FP8 E5M2 and 31 FP8 E4M3.

## Usage

Set up the [code repository](https://github.com/arnabsanyal/Chameleon) first (see its README), then:

```bash
hf download arnabsanyal/Chameleon-PixArt-XL-2-1024-MS --local-dir artifacts/pixart-alpha
CAPS=data/coco/annotations/captions_val2014.json

# W4A8 with input-aware weight selection: no calibration pass, the activation lookup table is in the file
python src/chameleon-dit/generation/chameleon_dit_generation.py --weight-bits 4 --input-aware-weights \
    --load-weights artifacts/pixart-alpha/w4a8/chameleon_pixart_w4a8.json \
    --coco-captions $CAPS --num-samples 24576 --num-inference-steps 20 --guidance-scale 4.5 --batch-size 30
```

Use `--weight-bits 8` with the `w8a8` file, and no `--input-aware-weights`, for the W8A8 row. The Table 1 runs used
`--batch-size 30`; with it and the same software stack, the images reproduce byte for byte. The base checkpoint is
downloaded from its own repository and stays under its own licence.

## Results (Table 1)

20 steps, CFG 4.5, 1024×1024. clean-FID against COCO-2014 val and CLIP score against the generating captions, over
24,576 images per row. Lowest quantized FID per bit width in bold.

{{RESULTS}}

The Chameleon and FP16 images are in
[datasets/arnabsanyal/chameleon-coco-samples](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples)
(splits `pixart_chameleon_w8a8`, `pixart_chameleon_w4a8`, `pixart_fp16`).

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

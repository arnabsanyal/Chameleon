---
license: mit
base_model: stabilityai/sdxl-turbo
base_model_relation: quantized
pipeline_tag: text-to-image
tags:
- quantization
- post-training-quantization
- int8
- int4
- nf4
- microscaling
- mixed-format
- diffusion
- sdxl-turbo
- few-step
language:
- en
---

<p align="center"><img src="chameleon-header.svg" alt="Chameleon: Dynamic Format Adapter for Efficient Diffusion" width="600"></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.33496">Paper (arXiv 2609.33496)</a> · <a href="https://openreview.net/forum?id=mRLcwDPSTy">OpenReview (ICLR 2027)</a> · <a href="https://arnabsanyal.com/iclr2027/chameleon.html">Project page</a> · <a href="https://github.com/arnabsanyal/Chameleon">Code (GitHub)</a> ·
  <a href="https://huggingface.co/collections/arnabsanyal/chameleon-6b24f227116c0ba77d4fa619">Collection</a>
</p>

# Chameleon · sdxl-turbo

This is **Chameleon** on the few-step path, for [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo)
at W8A8 and W4A8 (one sampler step), from the paper *Chameleon: Dynamic Format Adapter for Efficient Diffusion*
(Arnab Sanyal and Sandeep Chinchali, ICLR 2027).

**There is no calibration file for this model, by design.** With a single sampler step there is no timestep axis to
route activations along, so on this path Chameleon adapts the weights only:

- **Weights:** Chameleon chooses each layer's formats from the public weights, deterministically, when the model
  loads. At 8 bits each output channel gets INT8-sym, INT8-asym or MXINT8; at 4 bits each layer gets a group size
  (32 to 288) and a format (INT4-asym, NF4, FP4 E2M1, MXINT4 or MXFP4), whichever reconstructs it best.
- **Activations:** MixDQ's calibrated static scales and mixed-precision configs
  ([MixDQ](https://github.com/A-suozhang/MixDQ), Zhao et al., ECCV 2024). The code repository fetches them from
  MixDQ's own repository; they are not redistributed here.

So the code repository alone reproduces the Table 1 rows. This repo records the formats that choice makes for every
one of the 777 quantized layers, so you can inspect them without running the model.

## Files

| File | Setting | Contents |
|---|---|---|
| [`w8a8/chameleon_sdxl-turbo_w8a8_formats.json`](https://huggingface.co/arnabsanyal/Chameleon-sdxl-turbo/blob/main/w8a8/chameleon_sdxl-turbo_w8a8_formats.json) | W8A8 | per layer: shape and the number of output channels in each format |
| [`w4a8/chameleon_sdxl-turbo_w4a8_formats.json`](https://huggingface.co/arnabsanyal/Chameleon-sdxl-turbo/blob/main/w4a8/chameleon_sdxl-turbo_w4a8_formats.json) | W4A8 | per layer: shape, group size, format and its SNR |
| `results.json` | | FID and CLIP of every SDXL-Turbo row of Table 1 |
| `SHA256SUMS` | | checksums of the files above |

What the load-time choice picks, over the 777 layers:

- **W8A8:** of 1,480,640 output channels, INT8-asym 68.8%, MXINT8 26.5% and INT8-sym 4.8%.
- **W4A8:** INT4-asym in 769 layers and NF4 in 8, all with groups of 32, as reported in the paper's appendix.

The records were made with the weight-fold logger of the code repository and the Table 1 flags:

```bash
python src/ablations/patches/rebuttal_turbo_fold.py --target lcm -- \
    --chameleon-weights --w-bit 4 --a-bit 8 --num-inference-steps 1 --guidance-scale 0.0 \
    --height 512 --width 512 --coco-captions $CAPS --num-samples 1 --output-dir formats/w4a8
```

## Usage

Set up the [code repository](https://github.com/arnabsanyal/Chameleon) first (see its README), including its MixDQ
setup, then:

```bash
bash third_party/mixdq/apply_patch.sh     # MixDQ's pipeline with the fake-quant path and the Chameleon weight fold
bash third_party/mixdq/fetch_configs.sh   # MixDQ's configs, checked against the paper's copies
CAPS=data/coco/annotations/captions_val2014.json

# W4A8: Chameleon weights on top of MixDQ's calibrated activations
python src/chameleon-lcm/generation/chameleon_lcm_generation.py --chameleon-weights --w-bit 4 --a-bit 8 \
    --num-inference-steps 1 --guidance-scale 0.0 --height 512 --width 512 \
    --coco-captions $CAPS --num-samples 24576
```

Use `--w-bit 8` for the W8A8 row. The base checkpoint and MixDQ's pipeline are downloaded from their own repositories
and stay under their own licences.

## Results (Table 1)

1 step, no CFG, 512×512. clean-FID against COCO-2014 val and CLIP score against the generating captions, over 24,576
images per row. Lowest quantized FID per bit width in bold.

{{RESULTS}}

The Chameleon and FP16 images are in
[datasets/arnabsanyal/chameleon-coco-samples](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples)
(splits `turbo_chameleon_w8a8`, `turbo_chameleon_w4a8`, `turbo_fp16`).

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

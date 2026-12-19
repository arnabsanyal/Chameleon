<p align="center">
  <img src="https://arnabsanyal.com/iclr2027/images/brand/chameleon-logo.svg" alt="Chameleon logo" width="180">
</p>

<h1 align="center">Chameleon</h1>
<p align="center"><b>Dynamic Format Adapter for Efficient Diffusion</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.33496"><img src="https://img.shields.io/badge/arXiv-2609.33496-b31b1b.svg" alt="arXiv"></a>
  <a href="https://arnabsanyal.com/iclr2027/chameleon.html"><img src="https://img.shields.io/badge/Project-Page-2bb3a0.svg" alt="Project page"></a>
  <a href="https://huggingface.co/collections/arnabsanyal/chameleon-6b24f227116c0ba77d4fa619"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-ffd21e.svg" alt="Hugging Face collection"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.11-ee4c2c.svg" alt="PyTorch 2.11">
  <a href="https://openreview.net/forum?id=mRLcwDPSTy"><img src="https://img.shields.io/badge/ICLR-2027-4b44ce.svg" alt="ICLR 2027"></a>
</p>

<p align="center">
  <a href="https://arnabsanyal.com/">Arnab Sanyal</a> &nbsp;·&nbsp; Sandeep Chinchali<br>
  The University of Texas at Austin
</p>

> **TL;DR** Every diffusion PTQ method we compare against fixes the number format (almost always INT8) and only
> tunes scales around it. Chameleon keeps the bit-width fixed and makes the format itself a choice, made per weight
> channel and per activation layer (optionally per timestep bucket) from two cheap statistics. It gets the best FID
> in all six backbone × bit-width settings we test, and a real mixed-format kernel runs PixArt-α 1.09× faster than
> FP16. Accepted at ICLR 2027.

<p align="center">
  <img src="https://arnabsanyal.com/iclr2027/images/qdiffusion_w4a8.jpg" width="15%" alt="Q-Diffusion">
  <img src="https://arnabsanyal.com/iclr2027/images/chameleon_sdxl_w4a8.jpg" width="15%" alt="Chameleon on SDXL">
  &nbsp;
  <img src="https://arnabsanyal.com/iclr2027/images/mixdq_w4a8.jpg" width="15%" alt="MixDQ">
  <img src="https://arnabsanyal.com/iclr2027/images/chameleon_lcm_w4a8.jpg" width="15%" alt="Chameleon on SDXL-Turbo">
  &nbsp;
  <img src="https://arnabsanyal.com/iclr2027/images/qdit_w4a8.jpg" width="15%" alt="Q-DiT">
  <img src="https://arnabsanyal.com/iclr2027/images/chameleon_dit_w4a8.jpg" width="15%" alt="Chameleon on PixArt-alpha">
  <br>
  <sub>W4A8, COCO-2014 caption <i>"An old city fire hydrant has 'Love was found here' painted on it."</i>
  Pairs, left to right: Q-Diffusion vs. Chameleon (SDXL), MixDQ vs. Chameleon (SDXL-Turbo), Q-DiT vs. Chameleon (PixArt-α).</sub>
</p>

## Abstract

Post-training quantization (PTQ) is the standard way to run modern diffusion models on memory-constrained
accelerators, yet every existing diffusion PTQ scheme fixes the number format in advance and only tunes the scale,
zero point, or per-layer bit-width. At a fixed bit-width the best format depends on the distribution being encoded,
and that distribution differs across weight channels, across layers, and along the diffusion timestep, where
activation distributions slide from heavy-tailed and noise-dominated to tightly clustered and structured. We propose
Chameleon, a PTQ framework that holds the bit-width fixed and treats the format itself as a discrete variable, chosen
per weight channel and per activation layer, optionally refined per timestep bucket. Activation formats come from
{INT8, FP8 E4M3, FP8 E5M2, MXFP8, MXINT8}, selected ahead of time from two cheap statistics (empirical kurtosis and
the closed-form diffusion SNR) and stored in a lookup table; weight formats come from {INT8, MXINT8} at 8 bits or
{INT4, NF4, FP4 E2M1, MXINT4, MXFP4} at 4 bits, selected offline by reconstruction error. An architectural fork adapts
the same selection layer to multi-step UNets, single-step distilled models, and Diffusion Transformers. Most of the
gain comes from the per-layer choice; the timestep refinement helps mainly at 6-bit activations. Across SDXL,
SDXL-Turbo, and PixArt-α on COCO-2014, Chameleon achieves the best FID in all six backbone × bit-width settings, with
CLIP within 0.24 of the FP16 reference and the best of all quantized methods at W4A8. On PixArt-α, a real
mixed-format kernel runs 1.09× faster than FP16 end-to-end with 3× smaller weights.

## How it works

<p align="center"><img src="https://arnabsanyal.com/iclr2027/images/chameleon_schematic.png" width="95%" alt="Chameleon framework overview"></p>

- **Weights** are static, so their format is chosen offline by maximizing reconstruction SQNR:
  - **SDXL** and **SDXL-Turbo at 8 bits:** per output channel.
  - **SDXL-Turbo at 4 bits:** per layer, jointly with the group size g ∈ {32, 64, 128, 192, 288}, over INT4-asym,
    NF4 and FP4 E2M1. MXINT4 and MXFP4 already carry one scale per 32-element block, so they are searched at g = 32.
  - **PixArt-α:** per layer, the same (g, f) search over INT4-asym, NF4 and FP4 E2M1. At 4 bits the SQNR is
    input-aware: each input channel's error is weighted by its activation energy from a short calibration pass.
- **Activations** depend on the input, so their format is chosen from calibration statistics and stored in a lookup
  table per layer and, optionally, per timestep bucket (`--num-buckets`, default 10; `--num-buckets 1` gives one
  format per layer). The runtime reads it once per layer per step:

  | Condition (checked in order)                    | Activation format |
  |-------------------------------------------------|-------------------|
  | UNet shortcut-concatenation layer               | MXFP8 E4M3        |
  | kurtosis κ > 5 or diffusion SNR < 0.2           | FP8 E5M2          |
  | κ ≤ 3 and SNR > 2                               | INT8 (asymmetric) |
  | otherwise                                       | FP8 E4M3          |

  On SDXL, against the best single fixed format, the per-layer choice is worth 0.82 FID and the timestep axis a
  further 0.12, which is within calibration-seed variation at 8-bit activations. At 6-bit activations, five buckets
  give the best result (Appendix A.14).
- **An architectural fork** threads the same selection layer through each model family's established PTQ recipe
  instead of replacing it: Q-Diffusion-style static scales for UNets, MixDQ's calibrated activations for the
  one-step SDXL-Turbo (Chameleon supplies only the weights there; the nine up-block `conv_shortcut` layers stay FP16,
  and MixDQ's BOS-aware bypass is no longer needed), and Q-DiT-style dynamic per-sample scaling for DiTs. Per-path
  diagrams: [UNet](https://arnabsanyal.com/iclr2027/images/unet_schematic.png),
  [few-step (SDXL-Turbo)](https://arnabsanyal.com/iclr2027/images/turbo_schematic.png),
  [DiT](https://arnabsanyal.com/iclr2027/images/dit_schematic.png).
- **MX formats.** The activation-side MX formats follow the OCP specification: one power-of-two (E8M0) scale per
  32-element block. On SDXL the weight-side MX formats use an unconstrained per-block scale, which is more expressive
  than the specification allows. Rounding it to a power of two costs about 3.5 dB SQNR on real SDXL weights
  (Appendix A.12). The SDXL-Turbo path already uses power-of-two scales, and the PixArt-α path selects no MX weight
  format.

## Results

COCO-2014, 24,576 prompts (one image per caption). Clean-FID against the full val2014 set; CLIP-score with
ViT-L/14 (cosine × 100). All quantized numbers use fake quantization (values are rounded to the chosen format and
computed in FP16) on a single A100; real-kernel speed is in the next section.

| Backbone | Method | Bits | FID ↓ | CLIP ↑ |
|---|---|---|---:|---:|
| **SDXL** (50 steps, CFG 7.5, 1024²) | FP16 | W16A16 | 16.16 | 26.88 |
| | Q-Diffusion | W8A8 | 14.70 | 26.77 |
| | PTQ4DM | W8A8 | 14.65 | 26.68 |
| | **Chameleon** | W8A8 | **14.23** | 26.70 |
| | Q-Diffusion | W4A8 | 21.41 | 26.27 |
| | PTQ4DM | W4A8 | 21.82 | 26.21 |
| | **Chameleon** | W4A8 | **14.43** | **26.64** |
| **SDXL-Turbo** (1 step, no CFG, 512²) | FP16 | W16A16 | 21.63 | 26.63 |
| | MixDQ | W8A8 | 21.43 | 26.64 |
| | **Chameleon** | W8A8 | **20.93** | 26.62 |
| | MixDQ | W4A8 | 24.50 | 25.88 |
| | **Chameleon** | W4A8 | **21.29** | **26.85** |
| **PixArt-α** (20 steps, CFG 4.5, 1024²) | FP16 | W16A16 | 27.63 | 25.99 |
| | Q-DiT | W8A8 | 27.69 | 25.99 |
| | **Chameleon** | W8A8 | **24.33** | 25.81 |
| | Q-DiT | W4A8 | 23.53 | 25.73 |
| | **Chameleon** | W4A8 | **22.24** | **26.09** |

Ablations (routing signals, palette, bucket count, per-fork additions) are in Appendix A.9 of the paper and in
[`src/ablations`](src/ablations). The additional experiments of Appendix A.14 (threshold and error-norm sensitivity,
the role of FP8 E5M2, MoFQ- and TDQ-style baselines, calibration seeds, equal group size on PixArt-α, SDXL-Turbo
layer sensitivity) run from [`src/ablations/appendix_a14`](src/ablations/appendix_a14).

## Real kernels

[`src/kernels`](src/kernels) has a Triton W4A8 kernel that reproduces Chameleon's PixArt-α numerics exactly
(per-layer outputs within 9 × 10⁻⁴ of fake quantization). One kernel serves every weight format through a 32-entry
decode table, so mixing formats across layers adds no kernel variants.

| PixArt-α, 1024², 20 steps, batch 1, RTX 6000 Ada | ms / image | vs. FP16 | Transformer weights |
|---|---:|---:|---:|
| FP16 (cuBLAS) | 2,776 | 1.00× | 1,165 MB |
| Chameleon, real kernel | 2,555 | **1.09×** | 392 MB |

On a GB200, a variant with power-of-two block scales (Chameleon-MX) runs every format as one cuBLAS MXFP8 GEMM. Its
GEMMs are 1.74× faster than FP16, but end to end it only matches FP16, because attention and elementwise work take 70%
of each step.

For SDXL-Turbo, [`src/kernels/unet`](src/kernels/unet) stores all 777 quantized layers as 4-bit codes and reproduces
the paper's fake-quant model bit for bit: every layer output and every generated image is identical. UNet weights
shrink from 4,897 MB to 1,667 MB. With CUDA graphs on a GB200, a UNet step takes 13.41 ms against 11.08 ms in FP16 at
batch 1 (0.83×, rising to 0.87× at batch 4 and 8), and runs 1.8–2.3× faster than fake quantization. Kernels for the
multi-step SDXL path are future work.

## Cite this work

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

## Contact

Arnab Sanyal — [sanyal@utexas.edu](mailto:sanyal@utexas.edu) · [arnabsanyal.com](https://arnabsanyal.com/).
Bug reports and questions are welcome as GitHub issues.

## Installing Dependencies

Tested on Linux with an NVIDIA A100 80 GB, CUDA 13.0, Python 3.12 and PyTorch 2.11. The PixArt-α kernels in
[`src/kernels`](src/kernels) also need a GPU with FP8 tensor cores (RTX 6000 Ada or newer); the SDXL-Turbo kernels
run on any recent NVIDIA GPU.

```bash
git clone https://github.com/arnabsanyal/Chameleon.git
cd Chameleon/install
bash install.sh      # creates the `chameleon` conda env, installs requirements and builds MixDQ's kernels
bash verify.sh       # checks the environment
cd ..
conda activate chameleon
```

`install/environment.yml` is the exact conda environment the paper's numbers were produced with
(`conda env create -f install/environment.yml`), if you prefer to pin everything.

**MixDQ setup (needed for both SDXL-Turbo rows).** MixDQ ships its quantized SDXL-Turbo as a Hugging Face custom
pipeline that supports W8A8 only. Run these once after installing (and the first again if you clear the Hugging Face
cache):

```bash
bash third_party/mixdq/apply_patch.sh      # patch MixDQ's pipeline: W4A8 fake-quant path + Chameleon weight fold
bash third_party/mixdq/fetch_configs.sh    # download MixDQ's mixed-precision configs from its repository
```

See [`third_party/mixdq`](third_party/mixdq) for what each step changes and the pinned upstream revisions.

### Paths and data

All scripts read two environment variables and otherwise default to folders inside the repository:

| Variable | Default | Contents |
|---|---|---|
| `CHAMELEON_DATA_ROOT` | `./data` | datasets; COCO-2014 is expected at `coco/val2014/` and `coco/annotations/captions_val2014.json` |
| `CHAMELEON_OUTPUT_ROOT` | `./outputs` | generated images, scores and calibration artifacts |

```bash
mkdir -p data/coco && cd data/coco
wget http://images.cocodataset.org/zips/val2014.zip && unzip -q val2014.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip && unzip -q annotations_trainval2014.zip
cd ../..
```

## Reproducing the paper

Each backbone has a Python entry point and an interactive `run_*.sh` menu next to it; the menus' "COCO evaluation"
options are the configurations behind Table 1. The commands below are their non-interactive equivalents, run from
the repository root. Use `--num-samples 24576` for the full table, or fewer for a quick check.

```bash
CAPS=data/coco/annotations/captions_val2014.json

# SDXL (UNet path): calibrates the activation LUT, selects per-channel weight formats, then generates
python src/sdxl-chameleon/generation/chameleon_generation.py --weight-bits 4 \
    --coco-captions $CAPS --num-samples 24576 --num-calibration-samples 128 \
    --num-inference-steps 50 --guidance-scale 7.5 \
    --save-weights outputs/chameleon/sdxl_w4a8_weights.json --output-dir outputs/chameleon/coco_eval

# SDXL-Turbo (few-step path): Chameleon weights on top of MixDQ's calibrated activations
python src/chameleon-lcm/generation/chameleon_lcm_generation.py --chameleon-weights --w-bit 4 --a-bit 8 \
    --num-inference-steps 1 --guidance-scale 0.0 --height 512 --width 512 \
    --coco-captions $CAPS --num-samples 24576

# PixArt-alpha (DiT path): W4A8 uses input-aware (g, f) weight selection
python src/chameleon-dit/generation/chameleon_dit_generation.py --weight-bits 4 --input-aware-weights \
    --num-calibration-samples 128 --num-inference-steps 20 --guidance-scale 4.5 \
    --coco-captions $CAPS --num-samples 24576 --save-weights outputs/chameleon-dit/w4a8.json

# Score a folder of generated images: clean-FID vs. val2014 and CLIP vs. the matching captions
python src/paper_figures/score_24k.py <image_dir> --label <name>
```

`--save-weights` / `--load-weights` (and `--save-activation-lut` / `--load-activation-lut` on SDXL) store and reuse
the calibration artifacts, so a configuration only has to be calibrated once. `--num-buckets 1` on SDXL and PixArt-α
drops the timestep axis and keeps one activation format per layer.

Baselines live beside the Chameleon paths (see the table below). For example, the MixDQ W4A8 baseline uses MixDQ's
released mixed-precision configs:

```bash
python src/mixdq-lcm/generation/mixdq_lcm_generation.py --w-bit 8 \
    --w-config src/mixdq-lcm/generation/configs/weight_4.00.yaml \
    --a-config src/mixdq-lcm/generation/configs/act_8.00.yaml \
    --coco-captions $CAPS --num-samples 24576
```

### Repository layout

| Folder | Role |
|---|---|
| `src/sdxl-chameleon` | **Chameleon**, UNet path (SDXL): activation LUT, per-channel weight formats, MXFP8 shortcut pin |
| `src/chameleon-lcm` | **Chameleon**, few-step path (SDXL-Turbo): adaptive weight fold over MixDQ |
| `src/chameleon-dit` | **Chameleon**, DiT path (PixArt-α): joint (group size, format) weights, dynamic per-sample activation scaling |
| `src/baseline` | FP16 reference, SDXL |
| `src/lcm` | FP16 reference, SDXL-Turbo |
| `src/pixart-alpha` | FP16 reference, PixArt-α |
| `src/q-baselines` | Q-Diffusion and PTQ4DM baselines, SDXL |
| `src/mixdq-lcm` | MixDQ baseline, SDXL-Turbo |
| `src/q-dit` | Q-DiT baseline, PixArt-α |
| `src/ablations` | ablation arms (Appendix A.9) and additional experiments (Appendix A.14) with a parallel GPU dispatcher; see its README |
| `src/kernels` | real W4A8 kernels and latency benchmarks: PixArt-α (Appendix A.14) and SDXL-Turbo (`unet/`) |
| `src/paper_figures` | scoring (`score_24k.py`) and figure-building scripts |
| `src/test` | metrics: clean-FID, CLIP-score, timing instrumentation |
| `install` | environment installer, verifier and pinned conda environment |
| `third_party/mixdq` | patch for MixDQ's Hugging Face pipeline |
| `huggingface` | scripts and cards for publishing the calibration artifacts and samples |

## Model artifacts and samples

Chameleon does not ship quantized weights: it quantizes the public checkpoints
([SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0),
[SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo),
[PixArt-α XL/2 1024-MS](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS)) at load time. What is worth
downloading is the calibration output (activation LUTs and weight-format configs, from about 100 KB to 18 MB per
file) and the generated samples, all on the Hugging Face Hub ([collection](https://huggingface.co/collections/arnabsanyal/chameleon-6b24f227116c0ba77d4fa619)),
with one model repo per backbone:

| Model repo | Base model | Contents |
|---|---|---|
| [Chameleon-stable-diffusion-xl-base-1.0](https://huggingface.co/arnabsanyal/Chameleon-stable-diffusion-xl-base-1.0) | SDXL base 1.0 | W8A8 and W4A8 calibration files |
| [Chameleon-sdxl-turbo](https://huggingface.co/arnabsanyal/Chameleon-sdxl-turbo) | SDXL-Turbo | records of the weight formats chosen at load time |
| [Chameleon-PixArt-XL-2-1024-MS](https://huggingface.co/arnabsanyal/Chameleon-PixArt-XL-2-1024-MS) | PixArt-α XL/2 1024-MS | W8A8 and W4A8 calibration files |

- **Calibration files** (SDXL, PixArt-α): one per setting, holding the weight formats and the activation LUT. Pass a
  file to `--load-weights` to skip calibration; each model card has the commands and its rows of Table 1.
- **SDXL-Turbo** needs no file: its weight formats are chosen at load time on top of MixDQ's activation configs. Its
  repo records the formats chosen for each of the 777 layers.
- **Index**: [arnabsanyal/chameleon](https://huggingface.co/arnabsanyal/chameleon) links the repos and holds every Table 1
  score (`results/table1.json`).
- **Generated samples**: [arnabsanyal/chameleon-coco-samples](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples). The 24,576 scored COCO-2014 images
  of every Chameleon and FP16 row of Table 1 (about 250 GB), as WebDataset shards with the caption, seed and CLIP
  score of each image.

The scripts that build these repositories are in [`huggingface`](huggingface).

## Extending Chameleon

The format palette, the routing rule and the architectural fork are kept separate so that each can change on its
own: palettes and quantizers live in `*_quant.py`, the routing thresholds in `snr_format_selector.py`, and the
model-specific wiring in each path's `*_generation.py`. A new backbone typically needs only a new path folder that
reuses the palette and the routing rule.

## TODO

- [x] Release calibration artifacts (activation LUTs, weight-format configs) for the SDXL and PixArt-α settings of
  Table 1, and the SDXL-Turbo weight-format records, one model repo per backbone ([index](https://huggingface.co/arnabsanyal/chameleon))
- [x] Release the generated COCO-2014 samples behind Table 1 ([arnabsanyal/chameleon-coco-samples](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples))
- [x] Measure latency and memory with real low-precision kernels: PixArt-α W4A8 on RTX 6000 Ada and GB200
  ([`src/kernels`](src/kernels), Appendix A.14)
- [x] Real kernels for the few-step path (SDXL-Turbo W4A8): bit-identical to fake quantization, 2.8× less UNet
  memory ([`src/kernels`](src/kernels#sdxl-turbo-few-step-path-unet))
- [ ] Make the SDXL-Turbo kernels faster than FP16: a GEMM that consumes the 4-bit weights and INT8 activations
  directly at cuBLAS speed
- [ ] Real kernels for the multi-step SDXL path: per-channel mixed weight formats and INT8 / FP8 / MXFP8 activations
- [ ] Tune the exact kernel for Hopper, where it is currently slower than FP16
- [ ] Rank SDXL weight formats by L1 instead of L2 (Appendix A.14, Table 10) and rerun the SDXL rows of Table 1

## References

- **Q-Diffusion**: Li et al., ICCV 2023 — [github.com/Xiuyu-Li/q-diffusion](https://github.com/Xiuyu-Li/q-diffusion)
- **PTQ4DM**: Shang et al., CVPR 2023 — [github.com/42Shawn/PTQ4DM](https://github.com/42Shawn/PTQ4DM)
- **MixDQ**: Zhao et al., ECCV 2024 — [github.com/A-suozhang/MixDQ](https://github.com/A-suozhang/MixDQ), [huggingface.co/nics-efc/MixDQ](https://huggingface.co/nics-efc/MixDQ)
- **Q-DiT**: Chen et al., CVPR 2025
- **OCP Microscaling (MX) formats**: [OCP MX specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- **clean-fid**: Parmar et al., CVPR 2022 — [github.com/GaParmar/clean-fid](https://github.com/GaParmar/clean-fid)

## License

[MIT](LICENSE). `third_party/mixdq/mixdq_pipeline.patch` modifies MixDQ's Hugging Face pipeline (MIT); MixDQ's configs
are downloaded from its repository rather than redistributed. See [`third_party/mixdq`](third_party/mixdq).

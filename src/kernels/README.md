# Real low-precision kernels (W4A8)

Every quality number in the paper uses fake quantization: values are rounded to the chosen format and computed in
FP16. This folder holds real kernels for two of Chameleon's paths:

- the **DiT path (PixArt-α W4A8)**, measured in Appendix A.14 and described first below;
- the **few-step path (SDXL-Turbo W4A8)**, added after the paper, in [`unet/`](unet) and
  [its own section](#sdxl-turbo-few-step-path-unet). Its output is bit-identical to the paper's fake-quant model.

The multi-step SDXL path has no real kernels yet; see [Scope](#scope).

## What is here

| File | Role |
|---|---|
| `chameleon_w4a8_v2.py` | Triton W4A8 kernel that reproduces Chameleon-DiT's numerics exactly (the "real kernel" row of Table 16) |
| `chameleon_w4a8.py` | weight packing, format tables and the first kernel version; `chameleon_w4a8_v2.py` imports from it |
| `mx_quant.py` | Chameleon-MX quantizers: the same 4-bit palette with power-of-two (E8M0) block-32 scales, which Blackwell runs natively |
| `e2e_pixart.py` | end-to-end harness: swaps the 282 quantized linears of PixArt-α and reports latency, weight memory and image PSNR |
| `bench_v2.py` | per-layer and whole-model timing of the quantized linears over 20 steps (the "linear layers only" row of Table 16) |
| `verify_images.py` | regenerates COCO prompts with the real kernel and compares them image by image with fake quantization |
| `e2e_diag.py` | helper for `verify_images.py step`: runs the real and fake-quant layers side by side on the same inputs |
| `mx_layer_check.py` | Blackwell only: per-layer numerics and speed of the MX path against its fake-quant reference |
| `step_profile.py` | splits one denoiser step into GEMM, attention, quantization and elementwise time (`torch.profiler`) |
| `layer_shapes.py` | lists the GEMM shapes of every quantized linear in PixArt-α |

## How the exact kernel works

- **Weights** are stored as 4-bit codes with the per-group (g = 32) scales Chameleon-DiT selected. INT4-asym and FP4
  E2M1 values decode exactly into FP8 E4M3, so they feed FP8 tensor cores directly. NF4 levels are not representable
  in E4M3, so NF4 layers use FP16 MMA (upcasting an FP8 activation to FP16 is exact).
- **Activations** are quantized per tensor to the FP8 format the activation LUT picks for the current timestep
  bucket (E4M3 or E5M2), with one round-to-nearest-even cast.
- **One kernel serves every weight format** through a 32-entry decode table, so mixing formats across layers adds no
  kernel variants.

Per-layer outputs match fake quantization within 9 × 10⁻⁴.

## Requirements

- A GPU with FP8 tensor cores. The exact kernel targets the RTX 6000 Ada (sm_89). It also runs on Hopper and
  Blackwell, but there it is slower than FP16, so use the MX variant on Blackwell. A100s (sm_80) have no FP8 and
  cannot run either kernel.
- The `chameleon` environment from [`install`](../../install) (PyTorch 2.11 and the Triton it ships with).
- A PixArt-α W4A8 configuration saved by the DiT path, for example:

  ```bash
  python src/chameleon-dit/generation/chameleon_dit_generation.py --weight-bits 4 --input-aware-weights \
      --num-calibration-samples 128 --num-samples 1 --save-weights outputs/chameleon-dit/w4a8.json
  export CHAM_DIT_CFG=outputs/chameleon-dit/w4a8.json
  ```

## Reproducing Table 16

Run from the repository root. Each call prints a JSON summary and saves it, with the generated images, under `--out`.

```bash
python src/kernels/e2e_pixart.py --mode fp16  --graph --out outputs/kernels   # FP16 reference
python src/kernels/e2e_pixart.py --mode fakeq         --out outputs/kernels   # fake quantization (paper numerics)
python src/kernels/e2e_pixart.py --mode real  --graph --out outputs/kernels   # exact Chameleon kernel
python src/kernels/bench_v2.py --graph                                         # quantized linear layers only
```

`--graph` captures each denoiser step as a CUDA graph, which removes kernel launch overhead from the timing. The
fake-quant path cannot be graphed.

On Blackwell, `--mode mx` runs the Chameleon-MX variant as one cuBLAS MXFP8 GEMM per layer and `--mode mxfakeq` is
its fake-quant reference. The FID of Chameleon-MX comes from
[`src/ablations/patches/rebuttal_dit_mx.py`](../ablations/patches/rebuttal_dit_mx.py).

**Checking fidelity.** Image PSNR between the real kernel and fake quantization is low (about 18 dB), even though
the per-layer error is below 10⁻³. That is not a kernel bug: the W4A8 sampling trajectory amplifies tiny
differences, and even the paper's own fake-quant code produces visibly different images on a different GPU type
while its FID stays the same. Compare generated images with FID instead, or compare one denoiser step at a time:

```bash
python src/kernels/verify_images.py step                       # same input latent, real vs. fake-quant, per step
python src/kernels/verify_images.py gen --mode real --n 30     # regenerate 30 COCO prompts with the real kernel
```

## Results (paper, Appendix A.14)

PixArt-α at 1024², 20 steps, batch 1, RTX 6000 Ada:

| Configuration | ms / image | vs. FP16 | Transformer weights |
|---|---:|---:|---:|
| FP16 (cuBLAS) | 2,776 | 1.00× | 1,165 MB |
| Fake quantization (paper) | 4,712 | 0.59× | – |
| Chameleon, real kernel | 2,555 | **1.09×** | 392 MB |
| Quantized linear layers only (CUDA graphs) | 1,206 vs. 1,432 | 1.19× | – |

On a GB200, Chameleon-MX is bit-exact against its own fake-quant reference. Its GEMMs are 1.74× faster than FP16
(4.00 vs. 6.95 ms per step), but end to end it only matches FP16 (494 vs. 493 ms per image), because attention and
elementwise work take 70% of each step. The power-of-two scales cost +0.93 FID relative to exact Chameleon and still
beat Q-DiT at g = 32.

## SDXL-Turbo (few-step path, `unet/`)

The few-step path quantizes SDXL-Turbo with MixDQ's static per-tensor INT8 activations and Chameleon's per-layer
weight palette: 769 of its 777 quantized layers use INT4-asym and 8 use NF4, all with groups of 32. The real-kernel
version stores every one of these layers as 4-bit codes and reproduces the paper's fake-quant model **bit for bit**.
On a GB200 and a GH200, all 777 layer outputs and the generated images are identical to the fake-quant model's.

| File | Role |
|---|---|
| `unet/turbo_w4a8.py` | weight packing (4-bit codes, FP32 group scales, 4-bit zero points or the NF4 table) and the Triton kernels |
| `unet/e2e_turbo.py` | end-to-end harness: builds the Table 1 W4A8 model, swaps its 777 layers, checks bit-identity per layer and per image, and times FP16, fake quantization and the real kernels |
| `unet/test_turbo_w4a8.py` | per-layer exactness and speed of the linear kernels, on real Turbo layers |
| `unet/test_turbo_w4a8_conv.py` | the same for the convolutions |
| `unet/profile_turbo.py` | splits one UNet step into GEMM, convolution and elementwise time (`torch.profiler`) |

**How it works.** For each quantized layer, one Triton kernel quantizes the layer's input exactly as MixDQ's fake
quantization does (IEEE division by the scale, round half to even, clamp to [−128, 127]) and, in the same launch,
decodes the layer's 4-bit weights into a shared FP16 buffer. The layer then makes the same `F.linear` or `F.conv2d`
call as the fake-quant model. The quantized activation keeps its input's memory layout, so cuBLAS and cuDNN take the
same code path and the output is identical. One 56 MB buffer, sized for the largest layer, serves every layer.

**Results.** UNet only, 512 × 512, one step, CUDA graphs, milliseconds per step:

| GPU | Batch | FP16 | Fake quantization (paper) | Real kernels | vs. FP16 | vs. fake quant. |
|---|---:|---:|---:|---:|---:|---:|
| GB200 | 1 | 11.08 | 24.34 | 13.41 | 0.83× | 1.8× |
| GB200 | 4 | 17.14 | 41.74 | 19.74 | 0.87× | 2.1× |
| GB200 | 8 | 25.71 | 68.65 | 29.50 | 0.87× | 2.3× |
| GH200 | 1 | 13.61 | 29.06 | 16.71 | 0.81× | 1.7× |
| GH200 | 4 | 23.63 | 55.91 | 27.71 | 0.85× | 2.0× |
| GH200 | 8 | 37.46 | 96.04 | 42.90 | 0.87× | 2.2× |

UNet weights shrink from 4,897 MB in FP16 to 1,667 MB, plus the 56 MB decode buffer: 2.8× less memory.

**Why it is slower than FP16.** At these sizes Turbo's GEMMs and convolutions are compute-bound, so 4-bit storage
cannot speed up the FP16 GEMM itself, and every step adds two passes the FP16 model does not have: decoding the
weights and quantizing the activations. `turbo_w4a8.py` also has two GEMMs that skip the decode: a Triton kernel that
dequantizes the 4-bit weights in registers (same operands, different accumulation order) and an exact INT8-MMA
kernel. Both are slower than decode plus cuBLAS on an RTX A5000, a GH200 and a GB200, so the harness picks the decode
path for every GEMM shape. The INT8 kernel is held back by rescaling its accumulator every 32 inputs, the same
bottleneck as on PixArt-α.

**Reproducing.** The harness needs MixDQ's pipeline with the W4A8 fake-quant patch that the few-step generator
([`src/chameleon-lcm`](../chameleon-lcm)) uses, and any recent NVIDIA GPU (no FP8 needed). Run from the repository
root:

```bash
python src/kernels/unet/e2e_turbo.py --out outputs/kernels/e2e_turbo.json               # end to end, with checks
python src/kernels/unet/test_turbo_w4a8.py --out outputs/kernels/turbo_linear.json      # per layer: linears
python src/kernels/unet/test_turbo_w4a8_conv.py --out outputs/kernels/turbo_conv.json   # per layer: convolutions
```

## Scope

- **Linears and convolutions only.** Attention and normalization stay in FP16 on both paths. The nine up-block
  shortcut convolutions of SDXL-Turbo, which stay in FP16 in the paper's model (Table 1), stay in FP16 here too.
- **No multi-step SDXL kernels yet.** The SDXL path mixes weight formats per output channel within a layer, switches
  activations between INT8 and FP8 across timesteps, and uses MXFP8 on skip connections. Each of these needs a new
  kernel design.
- **SDXL-Turbo is not faster than FP16.** It saves memory and runs about twice as fast as fake quantization, but a
  speedup over FP16 needs a GEMM that consumes the 4-bit weights and INT8 activations directly at cuBLAS speed.
- **Hopper.** The PixArt-α kernel runs but is slower than FP16 there. Tuning for Hopper is future work.

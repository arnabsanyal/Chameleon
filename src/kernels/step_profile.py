"""Where does one PixArt denoiser step spend GPU time? (torch.profiler, CUDA kernel time by category)
Usage: python step_profile.py --mode fp16|mx|real  [--out file.json]
Categories: gemm (cuBLAS/cutlass/scaled_mm), attention (flash/fmha/sdpa), quant (our Triton amax/cast/
epilogue/W4A8), norm+elementwise (layernorm, gelu, add/mul, copies), other."""
import argparse, collections, json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_pixart as E
from diffusers import PixArtAlphaPipeline
from torch.profiler import profile, ProfilerActivity


def cat(name):
    n = name.lower()
    if any(k in n for k in ("flash", "fmha", "attention", "sdpa", "cudnn_generated_fort_native_sdpa", "softmax")):
        return "attention"
    if any(k in n for k in ("_amax", "_cast", "_mx_epilogue", "_w4a8", "_act_quant")):
        return "quant(triton)"
    if any(k in n for k in ("gemm", "cutlass", "nvjet", "sm90_xmma", "sm100", "cublas", "matmul", "scaled_mm")):
        return "gemm"
    if any(k in n for k in ("layer_norm", "layernorm", "gelu", "elementwise", "vectorized", "reduce", "copy", "cat", "silu")):
        return "norm+elementwise"
    return "other"


ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True); ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = json.load(open(E.CFG))
pipe = PixArtAlphaPipeline.from_pretrained(cfg["model_id"], torch_dtype=torch.float16).to("cuda")
pipe.set_progress_bar_config(disable=True)
if a.mode != "fp16":
    E.install(pipe, cfg, a.mode)
pe, pm, ne, nm = pipe.encode_prompt(E.PROMPTS[0], do_classifier_free_guidance=True)
kw = dict(prompt=None, negative_prompt=None, prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne,
          negative_prompt_attention_mask=nm, guidance_scale=4.5, output_type="latent")
pipe(num_inference_steps=2, **kw)                         # warm-up / autotune
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    pipe(num_inference_steps=4, **kw)
    torch.cuda.synchronize()
tot = collections.Counter(); names = collections.Counter()
for ev in prof.key_averages():
    t = ev.self_device_time_total if hasattr(ev, "self_device_time_total") else ev.self_cuda_time_total
    if t > 0:
        tot[cat(ev.key)] += t; names[(cat(ev.key), ev.key[:90])] += t
steps = 4
allt = sum(tot.values())
res = {k: v / steps / 1e3 for k, v in tot.items()}           # ms per denoiser step (CFG batch 2)
print(f"[{a.mode}] {torch.cuda.get_device_name()} GPU time per step: {allt / steps / 1e3:.2f} ms")
for k, v in sorted(res.items(), key=lambda kv: -kv[1]):
    print(f"   {k:18s} {v:7.2f} ms  ({100 * v / (allt / steps / 1e3):4.1f}%)")
print("   top kernels:")
for (c, n), v in names.most_common(12):
    print(f"     {v / steps / 1e3:6.2f} ms  [{c}] {n}")
if a.out:
    json.dump(dict(mode=a.mode, per_step_ms=res, total_ms=allt / steps / 1e3,
                   top=[(c, n, v / steps / 1e3) for (c, n), v in names.most_common(40)]), open(a.out, "w"), indent=1)

"""Is real-vs-fakeq image divergence a wiring bug or trajectory chaos?

1. one transformer forward on real inputs: output rel-err real vs fakeq (same inputs)
2. chaos baseline: fp16 pipeline vs fp16 with weights perturbed by ~1e-3 relative noise
3. per-step latent divergence real vs fakeq
"""
import json, sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_pixart as E
from diffusers import PixArtAlphaPipeline


class Both(E.QLinear):
    MODE = "real"
    MODES = ("fakeq", "real", "fakeq32")

    def __init__(self, lin, wfmt, lut):
        super().__init__(lin, wfmt, lut, "real")
        self.w = E.pack_weight(lin.weight.data.half(), 32, wfmt)["dq"].half()

    def forward(self, x):
        self.mode = Both.MODE
        return super().forward(x)


def psnr(a, b): return E.psnr(a, b)


def main():
    cfg = json.load(open(E.CFG))
    pipe = PixArtAlphaPipeline.from_pretrained(cfg["model_id"], torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    tr = pipe.transformer
    fp_w = {n: tr.get_submodule(n).weight.data.clone() for n in cfg["layers"]}
    enc = [pipe.encode_prompt(p, do_classifier_free_guidance=True) for p in E.PROMPTS[:4]]

    lat_log = []
    def cb(p, i, t, kw):
        lat_log.append(kw["latents"].float().clone()); return kw

    def run(i, seed, log=False):
        pe, pm, ne, nm = enc[i]
        lat_log.clear()
        return (pipe(prompt=None, negative_prompt=None, prompt_embeds=pe, prompt_attention_mask=pm,
                     negative_prompt_embeds=ne, negative_prompt_attention_mask=nm, num_inference_steps=20,
                     guidance_scale=4.5, generator=torch.Generator("cuda").manual_seed(seed), output_type="np",
                     callback_on_step_end=cb if log else None).images[0] * 255).round().astype(np.uint8)

    # 2. chaos baseline in fp16
    base = [run(i, 42 + i) for i in range(4)]
    torch.manual_seed(0)
    for n in cfg["layers"]:
        w = tr.get_submodule(n).weight
        w.data = fp_w[n] * (1 + 1e-3 * torch.randn_like(fp_w[n]))
    pert = [run(i, 42 + i) for i in range(4)]
    print("chaos baseline: fp16 vs fp16*(1+1e-3 noise) PSNR =",
          np.mean([psnr(a, b) for a, b in zip(base, pert)]))
    for n in cfg["layers"]:
        tr.get_submodule(n).weight.data = fp_w[n]

    # install dual-mode layers
    for name, L in cfg["layers"].items():
        parent, child = name.rsplit(".", 1); mod = tr.get_submodule(parent)
        setattr(mod, child, Both(getattr(mod, child), E.FMT_ID[L["weight_format"]],
                                 cfg["activation_lut"][name]["format_lut"]))
    orig = tr.forward
    cap = {}
    def fwd(*a, timestep=None, **k):
        E.STATE["t"] = int(timestep.flatten()[0].item())
        if "args" not in cap: cap.update(args=a, kw=dict(k, timestep=timestep))
        return orig(*a, timestep=timestep, **k)
    tr.forward = fwd

    # 3. per-step latent divergence + images
    out = {}
    for m in ("fakeq", "real"):
        Both.MODE = m
        imgs = [run(i, 42 + i, log=(i == 0)) for i in range(4)]
        out[m] = (imgs, [l.clone() for l in lat_log])
    print("image PSNR real vs fakeq =", np.mean([psnr(a, b) for a, b in zip(out["real"][0], out["fakeq"][0])]))
    print("latent rel-diff per step (real vs fakeq):",
          [f"{float((a - b).norm() / b.norm()):.1e}" for a, b in zip(out["real"][1], out["fakeq"][1])])

    # 1. single forward, identical inputs (first step's inputs captured above)
    with torch.no_grad():
        E.STATE["t"] = int(cap["kw"]["timestep"].flatten()[0].item())
        res = {}
        for m in ("fakeq", "real"):
            Both.MODE = m
            res[m] = orig(*cap["args"], **cap["kw"])[0].float()
    print("single forward rel-err real vs fakeq =",
          float((res["real"] - res["fakeq"]).norm() / res["fakeq"].norm()))


if __name__ == "__main__":
    main()

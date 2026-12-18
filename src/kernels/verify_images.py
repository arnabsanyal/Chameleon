"""Image-level reproducibility vs the stored paper images (PixArt-alpha W4A8, Chameleon-DiT iaw).

The paper run generated COCO prompts 0..N-1 in batches of 30 (per-tensor activation scales span
the whole batch, so batch composition matters) with generator seed = global image index.

  gen   --mode real|fakeq : regenerate prompts [0, N) in ONE batch of --bs with the real Triton
                            kernel (or the harness fake-quant) -> <out>/<mode>/<idx>.png
  cmp   <dirA> <dirB>     : per-image PSNR / max|diff| / %pixels within +-1, +-4 (8-bit)
  step                    : teacher-forced single denoiser step (same latent in) real vs fakeq

Paper-path regeneration (bit-for-bit the paper code) is done separately with
  chameleon_dit_generation.py --load-weights <cfg> --num-samples N --batch-size 30 ...
"""
import argparse, glob, json, os, sys
import numpy as np, torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "chameleon-dit", "generation"))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def cmp(da, db, n=None):
    fa = sorted(glob.glob(f"{da}/*.png"))[:n]
    rows = []
    for f in fa:
        g = os.path.join(db, os.path.basename(f))
        if not os.path.exists(g):
            continue
        a, b = np.asarray(Image.open(f).convert("RGB")), np.asarray(Image.open(g).convert("RGB"))
        d = np.abs(a.astype(int) - b.astype(int))
        rows.append(dict(img=os.path.basename(f), psnr=psnr(a, b), maxdiff=int(d.max()),
                         within1=float((d <= 1).mean()), within4=float((d <= 4).mean()),
                         identical=bool(d.max() == 0)))
    p = np.array([r["psnr"] for r in rows if np.isfinite(r["psnr"])] or [np.inf])
    summ = dict(a=da, b=db, n=len(rows), n_identical=sum(r["identical"] for r in rows),
                psnr_mean=float(p.mean()), psnr_min=float(p.min()), psnr_median=float(np.median(p)),
                within1_mean=float(np.mean([r["within1"] for r in rows])),
                within4_mean=float(np.mean([r["within4"] for r in rows])))
    return summ, rows


def gen(a):
    import e2e_pixart as E
    from chameleon_dit_generation import load_coco_captions
    from diffusers import PixArtAlphaPipeline
    cfg = json.load(open(E.CFG))
    pipe = PixArtAlphaPipeline.from_pretrained(cfg["model_id"], torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    E.install(pipe, cfg, a.mode)
    prompts = load_coco_captions(a.captions, a.n, 0)
    out = os.path.join(a.out, a.mode); os.makedirs(out, exist_ok=True)
    with torch.no_grad():
        for bs in range(0, len(prompts), a.bs):
            batch = prompts[bs:bs + a.bs]
            gens = [torch.Generator(device="cuda").manual_seed(bs + j) for j in range(len(batch))]
            res = pipe(prompt=batch, num_inference_steps=20, guidance_scale=4.5, generator=gens)
            for j, im in enumerate(res.images):
                im.save(f"{out}/{bs + j:05d}.png")
    print("generated", len(prompts), "->", out)


def step(a):
    """Same latent / same conditioning into one denoiser forward: real vs fakeq output error,
    at several timesteps along the paper trajectory."""
    import e2e_pixart as E
    from e2e_diag import Both
    from chameleon_dit_generation import load_coco_captions
    from diffusers import PixArtAlphaPipeline
    cfg = json.load(open(E.CFG))
    pipe = PixArtAlphaPipeline.from_pretrained(cfg["model_id"], torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    tr = pipe.transformer
    for name, L in cfg["layers"].items():
        parent, child = name.rsplit(".", 1); mod = tr.get_submodule(parent)
        setattr(mod, child, Both(getattr(mod, child), E.FMT_ID[L["weight_format"]],
                                 cfg["activation_lut"][name]["format_lut"]))
    orig = tr.forward; caps = []
    def fwd(*x, timestep=None, **k):
        E.STATE["t"] = int(timestep.flatten()[0].item())
        caps.append((tuple(t.clone() for t in x), {kk: (v.clone() if torch.is_tensor(v) else v) for kk, v in k.items()},
                     timestep.clone()))
        return orig(*x, timestep=timestep, **k)
    tr.forward = fwd
    Both.MODE = "fakeq"
    prompts = load_coco_captions(a.captions, a.bs, 0)
    gens = [torch.Generator(device="cuda").manual_seed(j) for j in range(len(prompts))]
    with torch.no_grad():
        pipe(prompt=prompts, num_inference_steps=20, guidance_scale=4.5, generator=gens, output_type="latent")
        res = []
        for i, (x, k, t) in enumerate(caps):
            E.STATE["t"] = int(t.flatten()[0].item()); o = {}
            for m in ("fakeq", "real", "fakeq32"):
                Both.MODE = m
                o[m] = orig(*x, timestep=t, **k)[0].float()
            res.append(dict(step=i, t=E.STATE["t"],
                            rel_err=float((o["real"] - o["fakeq"]).norm() / o["fakeq"].norm()),
                            control_fp32accum_rel_err=float((o["fakeq32"] - o["fakeq"]).norm() / o["fakeq"].norm())))
            print(res[-1], flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "cmp", "step"])
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--mode", default="real")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--bs", type=int, default=30)
    ap.add_argument("--out", default="verify_out")
    ap.add_argument("--json", default=None)
    ap.add_argument("--captions", default=os.environ.get(
        "COCO_CAPTIONS", os.path.join(os.environ.get("CHAMELEON_DATA_ROOT", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "data")), "coco/annotations/captions_val2014.json")))
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a)
    elif a.cmd == "cmp":
        s, rows = cmp(a.dirs[0], a.dirs[1], a.n)
        print(json.dumps(s, indent=1))
        if a.json:
            json.dump(dict(summary=s, rows=rows), open(a.json, "w"), indent=1)
    else:
        r = step(a)
        if a.json:
            json.dump(r, open(a.json, "w"), indent=1)

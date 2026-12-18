"""Chameleon-MX per-layer check on Blackwell: numerics (cuBLAS MXFP8 vs MX fake-quant) and speed
(fp16 cuBLAS vs MX path, CUDA graphs), for each PixArt GEMM shape x weight format x act format.
Also probes whether cuBLAS accepts E5M2 activations with E4M3 weights under MX block scaling."""
import json, sys, os, torch, torch.nn.functional as F
from triton.testing import do_bench_cudagraph
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_pixart as E

SHAPES = [(8192, 1152, 1152), (8192, 1152, 4608), (8192, 4608, 1152), (240, 1152, 1152), (240, 4096, 1152)]
torch.manual_seed(0); dev = "cuda"; out = []
print(torch.cuda.get_device_name())
for M, K, N in SHAPES:
    x = torch.randn(M, K, device=dev, dtype=torch.float16); x[:, torch.randperm(K)[:8]] *= 20
    w = torch.randn(N, K, device=dev, dtype=torch.float16) * .02
    b = torch.randn(N, device=dev, dtype=torch.float16) * .01
    lin = torch.nn.Linear(K, N, device=dev, dtype=torch.float16); lin.weight.data, lin.bias.data = w, b
    t16 = do_bench_cudagraph(lambda: F.linear(x, w, b)) * 1e3
    for wf, wn in ((E.FMT_INT4_ASYM, "INT4"), (E.FMT_NF4, "NF4"), (E.FMT_FP4, "FP4")):
        mx = E.QLinear(lin, wf, [1] * 10, "mx"); ref = E.QLinear(lin, wf, [1] * 10, "mxfakeq")
        for code, af in ((1, "e4m3"), (2, "e5m2")):
            mx.lut = ref.lut = [code] * 10
            r = dict(M=M, K=K, N=N, w=wn, act=af, us_fp16=t16)
            try:
                y, yr = mx(x).float(), ref(x).float()
                r["relerr"] = float((y - yr).norm() / yr.norm())
                r["us_mx"] = do_bench_cudagraph(lambda: mx(x)) * 1e3
                r["speedup"] = t16 / r["us_mx"]
            except Exception as e:
                r["error"] = str(e)[:300]
            out.append(r)
            print(json.dumps(r), flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "mx_layer_check.json", "w"), indent=1)

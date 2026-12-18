#!/usr/bin/env python3
"""Figure -- SDXL-Turbo (few-step) path of Chameleon, drawn as clean editable SVG.

Same visual system as Figures 3 and 4 (figstyle.py palette, dashed callout panels).
Every number is measured (rebuttal experiment E5, SDXL-Turbo W4A8, 5k COCO, A100):
  * per-layer (g, f) choices and per-block layer counts come from
    ablations/rebuttal/e5_turbo_base/turbo_weight_formats.json (read below when present);
  * sensitivity = FID when ONE block group's weights are switched to per-output-channel
    symmetric INT4 (all layers stay 4-bit), base Chameleon 26.72 (e5_turbo_rv_*);
  * MixDQ "W4" bit allocation from its weight_4.00.yaml (2/4/8 bits on 209/347/238
    layers; up-blocks 114/190/106 of 410).

Regenerate: ./src/paper_figures/build_figs.sh fig_turbo_schematic
"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import Fig, C, INK, GRAY, SW_BOX, group_base, wfit, measure, rich

W, H = 1376, 800
f = Fig(W, H)
SUB, LBL = 0.80, "#555555"
BRICK = "#B15A47"                                  # Figure 3's collapse / shortcut accent
FOOT = "#333333"

# ------------------------------------------------------------ measured data ---
FMT_NAME = {3: "INT4-asym", 4: "NF4", 5: "FP4 E2M1", 6: "MXINT4", 7: "MXFP4"}
SRC = os.path.join(os.environ.get("CHAMELEON_OUTPUT_ROOT", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "outputs")), "ablations/rebuttal/e5_turbo_base/turbo_weight_formats.json")
BLOCK_KEYS = ["down_blocks.0", "down_blocks.1", "down_blocks.2", "mid_block",
              "up_blocks.0", "up_blocks.1", "up_blocks.2"]
if os.path.exists(SRC):
    layers = json.load(open(SRC))["layers"]
    def bkey(n):
        p = n.split(".")
        return ".".join(p[:2]) if p[0] in ("down_blocks", "up_blocks") else p[0]
    COUNT = collections.Counter(bkey(l["layer"]) for l in layers)
    NF4 = collections.Counter(bkey(l["layer"]) for l in layers if l["format"] == 4)
    CHOICE = collections.Counter((l["group_size"], l["format"]) for l in layers)
    NLAYERS = len(layers)
else:                                              # frozen copy of the measured values
    COUNT = {"down_blocks.0": 6, "down_blocks.1": 52, "down_blocks.2": 207, "mid_block": 108,
             "up_blocks.0": 315, "up_blocks.1": 76, "up_blocks.2": 9}
    NF4 = {"up_blocks.1": 3, "up_blocks.2": 4, "add_embedding": 1}
    CHOICE = {(32, 3): 769, (32, 4): 8}
    NLAYERS = 777
assert NLAYERS == 777 and CHOICE[(32, 3)] == 769 and CHOICE[(32, 4)] == 8, "turbo formats changed"

BASE = 26.72                                       # Chameleon, 5k
SENS = [("FFN", 26.45), ("mid block", 26.85), ("attention", 27.18),
        ("down blocks", 27.26), ("ResNet blocks", 225.76), ("up blocks", 244.22)]
MIXDQ_ALL, MIXDQ_UP = (209, 347, 238), (114, 190, 106)

# ======================================================== A: execution path ===
f.text(24, 40, "SDXL-Turbo: one denoising step at 512 × 512, no CFG", 18, "b", anchor="start")
BW, BH = 176, 50
L1, L2, L3, LM = 150, 228, 306, 384
def blk(x, row): return (x, row - BH / 2, x + BW, row + BH / 2)
D0, D1, D2 = blk(40, L1), blk(110, L2), blk(180, L3)
U0, U1, U2 = blk(520, L3), blk(590, L2), blk(660, L1)
MID = (300, LM - BH / 2, 560, LM + BH / 2)
BLK = [("box-d0", D0, C["down"], "DownBlock2D", "down_blocks.0"),
       ("box-d1", D1, C["attn"], "CrossAttnDownBlock2D", "down_blocks.1"),
       ("box-d2", D2, C["deep"], "CrossAttnDownBlock2D", "down_blocks.2"),
       ("box-u0", U0, C["deep"], "CrossAttnUpBlock2D", "up_blocks.0"),
       ("box-u1", U1, C["attn"], "CrossAttnUpBlock2D", "up_blocks.1"),
       ("box-u2", U2, C["down"], "UpBlock2D", "up_blocks.2")]
CH = {"down_blocks.0": 320, "down_blocks.1": 640, "down_blocks.2": 1280,
      "up_blocks.0": 1280, "up_blocks.1": 640, "up_blocks.2": 320}
def sub(k): return f"{CH[k]} ch · {COUNT[k]} layers"
b = group_base([(BW, BH, 8, 5, [(m, 1.0, "n"), (sub(k), SUB, "n")]) for *_, m, k in BLK], cap=15.5)
for ident, r, fill, m, k in BLK:
    f.box(ident, r[0], r[1], BW, BH, fill, [(m, 1.0, "n"), (sub(k), SUB, "n")], b, padx=8, pady=5)
f.box("box-mid", MID[0], MID[1], MID[2] - MID[0], BH, C["mid"],
      [("Mid block", 1.0, "n"), (f"cross-attn, 1280 ch · {COUNT['mid_block']} layers", SUB, "n")], b, padx=8, pady=5)

LAT = (40, 58, 216, 96)
OUT = (660, 58, 836, 96)
f.box("box-latent", LAT[0], LAT[1], LAT[2] - LAT[0], LAT[3] - LAT[1], C["latent"],
      [("Noisy latent 4 × 64 × 64", 1.0, "n")], 13.5, padx=6, pady=4)
f.box("box-out", OUT[0], OUT[1], OUT[2] - OUT[0], OUT[3] - OUT[1], C["latent"],
      [("Denoised latent (1 step)", 1.0, "n")], 13.5, padx=6, pady=4)
f.arrow("e-lat-d0", [(128, LAT[3]), (128, D0[1])])
f.arrow("e-d0-d1", [(170, D0[3]), (170, D1[1])])
f.arrow("e-d1-d2", [(240, D1[3]), (240, D2[1])])
f.arrow("e-d2-mid", [(250, D2[3]), (250, LM), (MID[0], LM)])
f.arrow("e-mid-u0", [(MID[2], LM), (608, LM), (608, U0[3])])
f.arrow("e-u0-u1", [(680, U0[1]), (680, U1[3])])
f.arrow("e-u1-u2", [(750, U1[1]), (750, U2[3])])
f.arrow("e-u2-out", [(748, U2[1]), (748, OUT[3])])
# encoder skips -> decoder (concatenated at each up-block ResNet input)
for ident, src, dst, y in (("e-skip1", D0, U2, L1), ("e-skip2", D1, U1, L2), ("e-skip3", D2, U0, L3)):
    f.arrow(ident, [(src[2], y), (dst[0], y)], color=GRAY, sw=1.8, dash="7 5")
f.text(440, L1 - 8, "encoder skips, concatenated into the up-block inputs", 13, "i", fill=LBL)

# NF4 chips on the two up-blocks that take NF4 layers
def tag(x, y, t, fill, ink="#000000"):
    w = measure(t, "n") * 12.5 + 12
    f.rect(x - w, y - 9, w, 18, fill, INK, 1.0, rx=5)
    f.text(x - w / 2, y + 4.5, t, 12.5, fill=ink)
for r, k in ((U1, "up_blocks.1"), (U2, "up_blocks.2")):
    tag(r[2] - 4, r[3] + 13, f"NF4 × {NF4[k]}", C["e5m2"])

# sensitivity overlay: brick outline around the collapsing (skip-concatenated) up path
PAD = 10
UPX0, UPY0, UPX1, UPY1 = U0[0] - PAD, U2[1] - PAD, U2[2] + PAD, U0[3] + PAD + 18
f.emit(f'  <path id="up-outline" d="M {UPX0} {U0[1] - PAD} L {U1[0] - PAD} {U0[1] - PAD} '
       f'L {U1[0] - PAD} {U1[1] - PAD} L {U2[0] - PAD} {U1[1] - PAD} L {U2[0] - PAD} {UPY0} '
       f'L {UPX1} {UPY0} L {UPX1} {UPY1} L {UPX0} {UPY1} Z" fill="none" stroke="{BRICK}" '
       f'stroke-width="2.4" stroke-dasharray="8 5" stroke-linejoin="round"/>')
f.text((UPX0 + UPX1) / 2 + 30, UPY1 + 20, "per-channel INT4 here collapses (FID 244)", 13, "b", fill=BRICK)
AX1 = UPX1 + 4

# ========================================================= B: weight callout ==
PX, PY, PW, PH = 868, 20, 494, 414
f.panel("callout-weight", PX, PY, PW, PH)
f.text(PX + PW / 2, PY + 32, "W₄ Weight Quantization (Offline)", 18, "b")
f.text(PX + PW / 2, PY + 56, "Per-layer joint (g, f) search, every layer at 4 bits.", 15)
GS = [288, 192, 128, 64, 32]
FM = [3, 4, 5, 6, 7]
CWD, CHT = 66, 30
GX, GY = PX + 112, PY + 84
SHADE0, SHADE1, SHADE3, NA = "#DCE6F2", "#FBE9C4", "#E8922E", "#F4F4F4"
for r, g in enumerate(GS):
    for c, fm in enumerate(FM):
        n = CHOICE.get((g, fm), 0)
        mx = fm in (6, 7) and g != 32                 # MX formats carry their own 32-blocks
        fill = NA if mx else (SHADE3 if n > 100 else SHADE1 if n else SHADE0)
        f.rect(GX + c * CWD, GY + r * CHT, CWD, CHT, fill, INK, 1.0)
        if mx:
            f.text(GX + c * CWD + CWD / 2, GY + r * CHT + CHT * 0.66, "–", 13, fill="#999999")
        elif n:
            f.text(GX + c * CWD + CWD / 2, GY + r * CHT + CHT * 0.68, str(n), 15, "b",
                   fill="#FFFFFF" if n > 100 else "#000000")
    f.text(GX - 8, GY + r * CHT + CHT * 0.68, str(g), 14, anchor="end")
for c, fm in enumerate(FM):
    f.text(GX + c * CWD + CWD / 2 + 4, GY + 5 * CHT + 24, FMT_NAME[fm], 12.5, rotate=-30)
f.text(GX - 46, GY + 2.5 * CHT, "Group size (g)", 13.5, rotate=-90)
f.text(GX + 2.5 * CWD, GY + 5 * CHT + 64, "Format (f)", 14)
WFOOT = [f"{CHOICE[(32, 3)]} of {NLAYERS} layers (99%): INT4-asym at g = 32;",
         f"{CHOICE[(32, 4)]}: NF4 at g = 32 (7 in the up-blocks); FP4 and MX never chosen.",
         "Block counts exclude the 4 time/added-embedding linears.",
         "INT4-sym is not in the few-step palette; MX formats use 32-blocks (–).",
         "The 9 up-block conv_shortcut layers stay FP16."]
ws = min(13.0, *(wfit(t, "n", PW - 30) for t in WFOOT))
for i, t in enumerate(WFOOT):
    f.text(PX + PW / 2, GY + 5 * CHT + 92 + i * 17, t, ws, fill=FOOT)
assert GY + 5 * CHT + 92 + 4 * 17 + 6 < PY + PH, "weight footer overflows"
assert AX1 < PX - 8, "up-path outline runs into the weight panel"

# ===================================================== C: sensitivity panel ==
BY0, BHH = 452, 334
SX, SW_ = 14, 520
f.panel("callout-sens", SX, BY0, SW_, BHH)
f.text(SX + SW_ / 2, BY0 + 32, "Layer Sensitivity", 18, "b")
f.text(SX + SW_ / 2, BY0 + 56, "one block group → per-output-channel INT4 (still 4-bit)", 14)
LX, ZX, RX = SX + 132, SX + 250, SX + SW_ - 24      # label column, zero line, right edge
SCALE = 160.0                                       # px per FID unit
RY, RHH = BY0 + 80, 28
for i, (nm, fid) in enumerate(SENS):
    y = RY + i * (RHH + 8)
    d = fid - BASE
    f.text(LX, y + RHH * 0.66, nm, 14, anchor="end")
    if fid > 100:
        f.rect(ZX, y + 3, RX - ZX - 70, RHH - 6, BRICK, INK, 1.0, rx=2)
        f.text(ZX + (RX - ZX - 70) / 2, y + RHH * 0.67, f"collapse (FID {fid:.0f})", 13.5, "b", fill="#FFFFFF")
        bx = RX - 70                                  # axis-break marks
        f.emit(f'  <path d="M {bx + 6} {y + 2} L {bx + 14} {y + RHH - 2} M {bx + 14} {y + 2} '
               f'L {bx + 22} {y + RHH - 2}" stroke="{INK}" stroke-width="1.6" fill="none"/>')
    else:
        x0, w = (ZX, d * SCALE) if d >= 0 else (ZX + d * SCALE, -d * SCALE)
        f.rect(x0, y + 3, w, RHH - 6, C["attn"] if d >= 0 else C["lut"], INK, 1.0, rx=2)
        lx = ZX + d * SCALE + (8 if d >= 0 else -8)
        f.text(lx, y + RHH * 0.66, f"{d:+.2f}", 13.5, anchor="start" if d >= 0 else "end")
ZY0, ZY1 = RY - 6, RY + len(SENS) * (RHH + 8) - 2
f.emit(f'  <path d="M {ZX} {ZY0} L {ZX} {ZY1}" stroke="{INK}" stroke-width="1.6"/>')
f.text(ZX, ZY1 + 18, f"ΔFID vs Chameleon ({BASE:.2f}, 5k)", 13, fill=FOOT)
assert ZY1 + 18 + 6 < BY0 + BHH, "sensitivity panel overflows"

# ========================================================= D: bit allocation ==
MX0, MW = SX + SW_ + 18, 440
f.panel("callout-bits", MX0, BY0, MW, BHH)
f.text(MX0 + MW / 2, BY0 + 32, "Bits per Layer at W₄", 18, "b")
f.text(MX0 + MW / 2, BY0 + 56, "MixDQ mixes bit-widths; Chameleon keeps 4 bits", 14)
BITCOL = {2: C["e5m2"], 4: C["e4m3"], 8: C["int8"]}
BARS = [("MixDQ, all layers", MIXDQ_ALL), ("MixDQ, up-blocks", MIXDQ_UP),
        ("Chameleon, all layers", (0, NLAYERS, 0))]
BX0, BXW, BRH = MX0 + 24, MW - 48, 34
for i, (nm, (n2, n4, n8)) in enumerate(BARS):
    y = BY0 + 100 + i * 66
    f.text(BX0, y - 8, nm, 14, "b", anchor="start")
    tot, x = n2 + n4 + n8, BX0
    for bits, n in ((2, n2), (4, n4), (8, n8)):
        if not n: continue
        w = BXW * n / tot
        f.rect(x, y, w, BRH, BITCOL[bits], INK, 1.0)
        lab = f"{n} @ {bits}b"
        if measure(lab, "n") * 13 < w - 6:
            f.text(x + w / 2, y + BRH * 0.64, lab, 13)
        x += w
LY = BY0 + 100 + 3 * 66 - 6
for k, (bits, col) in enumerate(BITCOL.items()):
    lx = MX0 + 60 + k * 120
    f.rect(lx, LY - 11, 16, 14, col, INK, 1.0)
    f.text(lx + 22, LY, f"{bits}-bit", 13, anchor="start")
f.text(MX0 + MW / 2, LY + 30, "Table 1, W₄A₈ FID: MixDQ 24.50, Chameleon 21.29", 13.5, fill=FOOT)
assert LY + 30 + 6 < BY0 + BHH, "bit panel overflows"

# =================================================== E: activation callout ==
EX0 = MX0 + MW + 18; EW = W - 14 - EX0
f.panel("callout-act", EX0, BY0, EW, BHH)
f.text(EX0 + EW / 2, BY0 + 32, "A₈ Activations (Runtime)", 18, "b")
BUL = ["one step: no timestep axis, no format LUT",
       "MixDQ's calibrated static scales and",
       "  mixed-precision assignment, unchanged",
       "MixDQ's BOS-aware bypass dropped:",
       "  batched inference restored",
       "Chameleon owns the weights only"]
bs = min(14.5, *(wfit("• " + t, "n", EW - 36) for t in BUL))
for i, t in enumerate(BUL):
    ind = t.startswith("  ")
    f.text(EX0 + 18 + (measure("• ", "n") * bs if ind else 0), BY0 + 74 + i * 30, t.strip() if ind else "• " + t, bs, anchor="start")
assert BY0 + 74 + 5 * 30 + 8 < BY0 + BHH, "activation bullets overflow"

# ================================================================ checks ===
BOXES = {"d0": D0, "d1": D1, "d2": D2, "u0": U0, "u1": U1, "u2": U2, "mid": MID, "lat": LAT, "out": OUT}
ks = list(BOXES)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        a, c = BOXES[ks[i]], BOXES[ks[j]]
        assert not (a[0] < c[2] and c[0] < a[2] and a[1] < c[3] and c[1] < a[3]), f"overlap {ks[i]}/{ks[j]}"
assert D2[2] < U0[0] - 20 and D1[2] < U1[0] - 20 and D0[2] < U2[0] - 20, "skip arrows too short"
f.h = H
f.save("images/fig_turbo_schematic.svg")

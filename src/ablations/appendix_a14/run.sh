#!/usr/bin/env bash
# Appendix A.14 — additional experiments (5,000 COCO images per arm).
#
# Every arm uses the first 5,000 captions with the same per-image seeds, clean-FID reference and CLIP scoring as
# Table 1. FID depends on sample size, so these numbers are comparable only with each other.
#
#   t9   routing-threshold sensitivity, SDXL W4A8                         (Table 9)
#   t10  weight-format ranking objective: L1 / L-inf / cosine, SDXL W4A8  (Table 10; L2 = t9_shipped)
#   t11  format of the E5M2-routed slots, SDXL W4A8                       (Table 11)
#   t12  MoFQ-style and TDQ-style adaptation, SDXL W4A8                   (Table 12)
#   t13  timestep buckets: calibration seeds at W4A8, and W4A6            (Table 13)
#   t14  equal group size (g = 32) and Chameleon-MX, PixArt-alpha W4A8    (Table 14, real-kernel FID)
#   t17  SDXL-Turbo weight formats and per-block sensitivity              (Table 17)
#
# Usage:  GPU_IDS=0,1,2,3 bash run.sh [t9|t10|t11|t12|t13|t14|t17|all]   (default: all)
#         ABL_ONLY="t9_klow2.5 t13_a6_b5" bash run.sh all                 (only the named arms)
# Prerequisites: the MixDQ setup in the top-level README for t17.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NUM_SAMPLES="${NUM_SAMPLES:-5000}"
source "$SCRIPT_DIR/../common/paths.sh"
source "$SCRIPT_DIR/../common/dispatch.sh"
dispatch_init "${NUM_GPUS:-4}"

WHAT="${1:-all}"
OUT="$OUT_ROOT/appendix_a14"; mkdir -p "$OUT"
QDIT_DIR="$REPO_ROOT/src/q-dit/generation"

# SDXL images do not depend on the batch size (static activation scales), so AB_BATCH_SIZE can be lowered on
# smaller GPUs. PixArt-alpha uses per-batch dynamic scales: keep AB_DIT_BATCH=6 to reproduce the paper exactly.
SDXL_ARGS="--weight-bits 4 --num-samples $NUM_SAMPLES --num-inference-steps $SDXL_STEPS \
--batch-size $AB_BATCH_SIZE --num-calibration-samples $AB_CALIB_SAMPLES --coco-captions \"$COCO_CAPTIONS\""
DIT_ARGS="--num-samples $NUM_SAMPLES --num-inference-steps $DIT_STEPS --guidance-scale 4.5 \
--batch-size $AB_DIT_BATCH --coco-captions \"$COCO_CAPTIONS\""
LCM_ARGS="--coco-captions \"$COCO_CAPTIONS\" --num-samples $NUM_SAMPLES --w-bit 4 --a-bit 8 \
--chameleon-weights --num-inference-steps 1 --guidance-scale 0.0 --height 512 --width 512"

want() { [[ "$WHAT" == all || "$WHAT" == "$1" ]]; }

patch_row() {  # patch_row <arm> <patch.py> <target> <patch args> <driver args>
    local arm="$1" patch="$2" target="$3" pargs="$4" cli="$5" row="$OUT/$1"
    needs_run "$row" || return 0
    emit_row_job "a14_$arm" "$row" <<EOF
cd "$PATCH_DIR"
python $patch --target $target $pargs -- $cli --output-dir "$row"
bash "$COMMON_DIR/score.sh" "$row"
EOF
}

driver_row() {  # driver_row <arm> <dir> <script.py> <driver args>
    local arm="$1" dir="$2" script="$3" cli="$4" row="$OUT/$1"
    needs_run "$row" || return 0
    emit_row_job "a14_$arm" "$row" <<EOF
cd "$dir"
python $script $cli --output-dir "$row"
bash "$COMMON_DIR/score.sh" "$row"
EOF
}

sdxl() { patch_row "$1" "$2" sdxl "$3" "$SDXL_ARGS ${4:-}"; }

if want t9 || want t10; then
    # Shipped rule (also the L2 row of Table 10 and B = 10, seed 0 of Table 13). --mode rule keeps the rule's LUT
    # and only records how often an error-argmin LUT would agree with it.
    sdxl t9_shipped rebuttal_oracle_lut.py "--mode rule"
fi
if want t9; then
    sdxl t9_klow2.5  rebuttal_set_thresholds.py "--k-low 2.5"
    sdxl t9_klow3.5  rebuttal_set_thresholds.py "--k-low 3.5"
    sdxl t9_khigh4.5 rebuttal_set_thresholds.py "--k-high 4.5"
    sdxl t9_khigh6   rebuttal_set_thresholds.py "--k-high 6.0"
    sdxl t9_tau0.1_1 rebuttal_set_thresholds.py "--tau-low 0.1 --tau-high 1.0"
    sdxl t9_tau0.5_5 rebuttal_set_thresholds.py "--tau-low 0.5 --tau-high 5.0"
fi
if want t10; then
    sdxl t10_l1   rebuttal_weight_norm.py "--norm l1"
    sdxl t10_linf rebuttal_weight_norm.py "--norm linf"
    sdxl t10_cos  rebuttal_weight_norm.py "--norm cos"
fi
if want t11; then
    sdxl t11_e4m3       rebuttal_e5m2_noise.py "--mode e4"      # E5M2-routed slots use E4M3, same range
    sdxl t11_e4m3_noise rebuttal_e5m2_noise.py "--mode noise"   # ... plus noise with E5M2's error energy
fi
if want t12; then
    sdxl t12_tdq        rebuttal_tdq_proxy.py "--clip minmax --zero --headroom 1.5" "--num-buckets 10"
    sdxl t12_mofq_act   rebuttal_oracle_lut.py "--mode oracle --candidates INT8_ASYM,FLOAT8_E4M3" "--num-buckets 1"
    sdxl t12_mofq_full  rebuttal_mofq_full.py  "--mode oracle --candidates INT8_ASYM,FLOAT8_E4M3" "--num-buckets 1"
fi
if want t13; then
    for s in 0 1000 2000; do
        sdxl "t13_b1_s$s" rebuttal_calib_seed.py "--seed-offset $s" "--num-buckets 1"
    done
    for s in 1000 2000; do                                       # seed 0 at B = 10 is t9_shipped
        sdxl "t13_b10_s$s" rebuttal_calib_seed.py "--seed-offset $s" "--num-buckets 10"
    done
    for b in 1 5 10; do
        sdxl "t13_a6_b$b" rebuttal_a6.py "" "--num-buckets $b"
    done
    sdxl t13_a6_e2m3 rebuttal_a6.py "--force FLOAT8_E4M3" "--num-buckets 10"   # single format: FP6 E2M3
    for b in 1 10; do
        patch_row "t13_dit_a6_b$b" rebuttal_a6.py dit "" "--weight-bits 4 --input-aware-weights $DIT_ARGS --num-buckets $b"
    done
fi
if want t14; then
    driver_row t14_qdit_g32  "$QDIT_DIR" q_dit_generation.py "--weight-bits 4 --act-bits 8 --group-size 32 $DIT_ARGS"
    driver_row t14_qdit_g128 "$QDIT_DIR" q_dit_generation.py "--weight-bits 4 --act-bits 8 --group-size 128 $DIT_ARGS"
    for f in INT4_ASYM FP4_E2M1 NF4; do
        patch_row "t14_cham_g32_$f" rebuttal_dit_fixed_gf.py dit "--group-sizes 32 --formats $f" \
            "--weight-bits 4 --input-aware-weights $DIT_ARGS"
    done
    # Adaptive formats: the full (g, f) search settles on g = 32 for every layer, so this is the shipped path.
    driver_row t14_cham_adaptive "$DIT_DIR" chameleon_dit_generation.py "--weight-bits 4 --input-aware-weights $DIT_ARGS"
    # Chameleon-MX: power-of-two (E8M0) block-32 weight scales, as run by the Blackwell kernel in src/kernels.
    patch_row t14_cham_mx rebuttal_dit_mx.py dit "" "--weight-bits 4 --input-aware-weights $DIT_ARGS"
fi
if want t17; then
    # Base run also writes turbo_weight_formats.json (the format and group-size counts quoted in A.14).
    patch_row t17_base rebuttal_turbo_fold.py lcm "" "$LCM_ARGS"
    for g in down mid up attn ff resnet; do
        patch_row "t17_revert_$g" rebuttal_turbo_fold.py lcm "--revert $g --revert-to naive" "$LCM_ARGS"
    done
fi

dispatch_wait
echo "=== Appendix A.14 ($WHAT) complete: $OUT ==="

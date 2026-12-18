"""What goes to the Hugging Face Hub, and where it comes from.

Source paths are relative to CHAMELEON_OUTPUT_ROOT (the folder the generation scripts write to), so the same
manifest works on any machine that holds the original runs.
"""

import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUTPUT_ROOT = os.environ.get("CHAMELEON_OUTPUT_ROOT", os.path.join(REPO_ROOT, "outputs"))

NAMESPACE = os.environ.get("CHAMELEON_HF_NAMESPACE", "arnabsanyal")
DATASET_REPO = os.environ.get("CHAMELEON_HF_DATASET_REPO", f"{NAMESPACE}/chameleon-coco-samples")
# The index repo links the per-backbone repos and holds the scores of every Table 1 row.
INDEX_REPO = f"{NAMESPACE}/chameleon"

# One model repo per backbone, named after its base model, so the Hub links each to its base model.
# `table` is the backbone name used in the Table 1 rows below.
BACKBONES = {
    "sdxl": dict(repo=f"{NAMESPACE}/Chameleon-stable-diffusion-xl-base-1.0",
                 base_model="stabilityai/stable-diffusion-xl-base-1.0", table="SDXL"),
    "sdxl-turbo": dict(repo=f"{NAMESPACE}/Chameleon-sdxl-turbo", base_model="stabilityai/sdxl-turbo",
                       table="SDXL-Turbo"),
    "pixart-alpha": dict(repo=f"{NAMESPACE}/Chameleon-PixArt-XL-2-1024-MS",
                         base_model="PixArt-alpha/PixArt-XL-2-1024-MS", table="PixArt-alpha"),
}

# Calibration artifacts, keyed by backbone and by their path in its repo. Each file is the complete input to
# --load-weights: the SDXL and PixArt-alpha files embed the activation LUT next to the per-layer weight formats.
ARTIFACTS = {
    "sdxl": {
        "w8a8/chameleon_sdxl_w8a8.json": "chameleon/saved_configs/coco_eval_w8a8_10b.json",
        "w4a8/chameleon_sdxl_w4a8.json": "chameleon/saved_configs/coco_eval_w4a8_10b.json",
    },
    "pixart-alpha": {
        "w8a8/chameleon_pixart_w8a8.json": "chameleon-dit/saved_configs/coco_eval_w8a8_10b.json",
        "w4a8/chameleon_pixart_w4a8.json": "chameleon-dit/saved_configs/coco_eval_w4a8_10b_iaw.json",
    },
}

# SDXL-Turbo has no calibration file: Chameleon's weight formats are chosen deterministically from the public
# weights at load time, and the activations are MixDQ's calibrated configs, fetched from MixDQ
# (third_party/mixdq/fetch_configs.sh), not redistributed. Its repo holds a record of the formats chosen for every
# layer, made by the weight-fold logger with the Table 1 flags:
#   python src/ablations/patches/rebuttal_turbo_fold.py --target lcm -- --chameleon-weights --w-bit {8,4} \
#       --a-bit 8 --num-inference-steps 1 --guidance-scale 0.0 --height 512 --width 512 --num-samples 1 \
#       --coco-captions <captions> --output-dir $CHAMELEON_OUTPUT_ROOT/chameleon-lcm/weight_formats/w{8,4}a8
TURBO_FORMAT_LOGS = {
    "w8a8/chameleon_sdxl-turbo_w8a8_formats.json": "chameleon-lcm/weight_formats/w8a8/turbo_weight_formats.json",
    "w4a8/chameleon_sdxl-turbo_w4a8_formats.json": "chameleon-lcm/weight_formats/w4a8/turbo_weight_formats.json",
}
TURBO_LAYERS = 777

# Table 1 rows: (split name, image folder, backbone, method, bits). Image folders hold 00000.png ... 24575.png,
# where image i uses the i-th caption of the seed-42 shuffle of captions_val2014.json and generator seed i.
CHAMELEON_ROWS = [
    ("sdxl_chameleon_w8a8", "chameleon/coco_eval/w8a8", "SDXL", "Chameleon", "W8A8"),
    ("sdxl_chameleon_w4a8", "chameleon/coco_eval/w4a8", "SDXL", "Chameleon", "W4A8"),
    ("turbo_chameleon_w8a8", "chameleon-lcm/coco_eval_w8a8", "SDXL-Turbo", "Chameleon", "W8A8"),
    ("turbo_chameleon_w4a8", "chameleon-lcm/coco_eval_w4a8", "SDXL-Turbo", "Chameleon", "W4A8"),
    ("pixart_chameleon_w8a8", "chameleon-dit/coco_eval/w8a8_chameleon_dit_10b", "PixArt-alpha", "Chameleon", "W8A8"),
    ("pixart_chameleon_w4a8", "chameleon-dit/coco_eval/w4a8_chameleon_dit_10b_iaw", "PixArt-alpha", "Chameleon", "W4A8"),
]
FP16_ROWS = [
    ("sdxl_fp16", "coco_baseline/images", "SDXL", "FP16", "W16A16"),
    ("turbo_fp16", "lcm/coco_eval", "SDXL-Turbo", "FP16", "W16A16"),
    ("pixart_fp16", "pixart-alpha-dit/coco_eval", "PixArt-alpha", "FP16", "W16A16"),
]
BASELINE_ROWS = [
    ("sdxl_qdiffusion_w8a8", "quantized/coco_eval/qdiffusion/w8a8/images", "SDXL", "Q-Diffusion", "W8A8"),
    ("sdxl_qdiffusion_w4a8", "quantized/coco_eval/qdiffusion/w4a8/images", "SDXL", "Q-Diffusion", "W4A8"),
    ("sdxl_ptq4dm_w8a8", "quantized/coco_eval/ptq4dm/w8a8/images", "SDXL", "PTQ4DM", "W8A8"),
    ("sdxl_ptq4dm_w4a8", "quantized/coco_eval/ptq4dm/w4a8/images", "SDXL", "PTQ4DM", "W4A8"),
    ("turbo_mixdq_w8a8", "mixdq-lcm/coco_eval_w8a8", "SDXL-Turbo", "MixDQ", "W8A8"),
    ("turbo_mixdq_w4a8", "mixdq-lcm/coco_eval_w4a8", "SDXL-Turbo", "MixDQ", "W4A8"),
    ("pixart_qdit_w8a8", "q-dit/coco_eval/w8a8_g128", "PixArt-alpha", "Q-DiT", "W8A8"),
    ("pixart_qdit_w4a8", "q-dit/coco_eval/w4a8_g128", "PixArt-alpha", "Q-DiT", "W4A8"),
]
ROW_SETS = {
    "chameleon": CHAMELEON_ROWS,
    "fp16": FP16_ROWS,
    "baselines": BASELINE_ROWS,
}

NUM_IMAGES = 24576


def score_file(image_dir):
    """coco_score.json sits next to the images (some runs keep both in an images/ subfolder)."""
    for d in (image_dir, os.path.dirname(image_dir)):
        p = os.path.join(OUTPUT_ROOT, d, "coco_score.json")
        if os.path.isfile(p):
            return p
    return None


def clip_file(image_dir):
    for d in (image_dir, os.path.dirname(image_dir)):
        p = os.path.join(OUTPUT_ROOT, d, "clip_fixed.json")
        if os.path.isfile(p):
            return p
    return None


def rows(names):
    out = []
    for n in names:
        out += ROW_SETS[n]
    return out

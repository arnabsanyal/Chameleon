# Releasing artifacts to the Hugging Face Hub

The tooling that builds the Hub repositories linked from the main README: one model repo per backbone, named after
its base model so the Hub lists it as a quantization of that model, an index repo, and the samples dataset. You need
the original runs (`CHAMELEON_OUTPUT_ROOT`), COCO captions (`CHAMELEON_DATA_ROOT`) and `huggingface_hub`
(`hf auth login`).

| Hub repo | Built by | Contents | Size |
|---|---|---|---|
| [`arnabsanyal/Chameleon-stable-diffusion-xl-base-1.0`](https://huggingface.co/arnabsanyal/Chameleon-stable-diffusion-xl-base-1.0) (model) | `stage_model_repo.py` | SDXL calibration artifacts (W8A8, W4A8), SDXL scores, card | ~36 MB |
| [`arnabsanyal/Chameleon-sdxl-turbo`](https://huggingface.co/arnabsanyal/Chameleon-sdxl-turbo) (model) | `stage_model_repo.py` | records of the weight formats chosen at load time (W8A8, W4A8), SDXL-Turbo scores, card | ~0.4 MB |
| [`arnabsanyal/Chameleon-PixArt-XL-2-1024-MS`](https://huggingface.co/arnabsanyal/Chameleon-PixArt-XL-2-1024-MS) (model) | `stage_model_repo.py` | PixArt-α calibration artifacts (W8A8, W4A8), PixArt-α scores, card | ~0.4 MB |
| [`arnabsanyal/chameleon`](https://huggingface.co/arnabsanyal/chameleon) (model) | `stage_model_repo.py` | index of the repos above and every Table 1 score (`results/table1.json`) | ~0.2 MB |
| [`arnabsanyal/chameleon-coco-samples`](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples) (dataset) | `pack_samples.py` | the 24,576 scored COCO images per Table 1 row, as WebDataset shards | ~250 GB (Chameleon + FP16) |

`manifest.py` lists every file and image folder that goes out; the cards are in `cards/`, and
`cards/gen_header.py` rebuilds their header image from the logo on the project page.

## Steps

```bash
export CHAMELEON_OUTPUT_ROOT=/path/to/runs CHAMELEON_DATA_ROOT=/path/to/data
cd huggingface

# 1. SDXL-Turbo format records (GPU, ~2 min each): log the formats the load-time fold chooses, with the Table 1 flags
for b in 8 4; do python ../src/ablations/patches/rebuttal_turbo_fold.py --target lcm -- --chameleon-weights \
    --w-bit $b --a-bit 8 --num-inference-steps 1 --guidance-scale 0.0 --height 512 --width 512 --num-samples 1 \
    --coco-captions $CHAMELEON_DATA_ROOT/coco/annotations/captions_val2014.json \
    --output-dir $CHAMELEON_OUTPUT_ROOT/chameleon-lcm/weight_formats/w${b}a8; done

# 2. Model repos: copy and check the artifacts, collect the scores, write README.md, LICENSE and SHA256SUMS
#    into ../hf_model/<repo name>/ for each of the four model repos
python stage_model_repo.py --out ../hf_model

# 3. Confirm the PixArt-alpha artifacts reproduce their released images (GPU, ~15 min each)
for f in ../hf_model/Chameleon-PixArt-XL-2-1024-MS/w?a8/*.json; do bash verify_artifacts.sh "$f" 30 30; done   # SDXL: see Provenance

# 4. Dataset repo: pack the Chameleon and FP16 rows (~1 GB shards; rerun to resume)
python pack_samples.py --out ../hf_samples --rows chameleon fp16      # add `baselines` for all 17 rows (~490 GB)

# 5. Upload (new repos are created private; flip them to public on the Hub after a look). Each model repo is made
#    to mirror its folder, so files no longer staged are deleted from it. Free accounts have 100 GB of private
#    storage, so check one split privately (--only <split>), make the dataset repo public, then upload the rest.
bash upload.sh model   ../hf_model
bash upload.sh dataset ../hf_samples
```

What stays out on purpose:
- **No SDXL-Turbo calibration file.** Chameleon's weights are folded at load time over MixDQ's activation configs,
  which are fetched from MixDQ and not redistributed; its repo holds only records of the formats the fold chooses.
- **No base-model weights or COCO images.** They are downloaded from their own sources under their own licences.
- **Only the configs behind Table 1.** Exploratory calibration variants and bucket-count ablation LUTs are left out.
- **Only the Chameleon and FP16 sample rows by default.** The baseline-method rows are regenerable with
  `src/q-baselines`, `src/mixdq-lcm` and `src/q-dit`, and would double the size.

## Provenance of the four calibration configs

- **PixArt-α W8A8 and W4A8** (checked 2026-10-01): the configs saved by the Table 1 runs. Regenerating images 0-29 from them at the runs'
  batch size of 30 gives 30/30 byte-identical PNGs (`verify_artifacts.sh <cfg> 30 30`). At batch size 1 the same
  configs give different images (batched kernels change the numerics), so pass the original batch size.
- **SDXL W8A8 and W4A8** (released 2026-12-18): fresh calibrations from the released code with the Table 1 settings
  (128 calibration samples, 10 buckets, min SNR 20 dB). The SDXL quantizer is algorithmically unchanged since the
  Table 1 commit and calibration is deterministic (fixed prompts and seeds), and the fresh files make the same choices
  as the Table 1 runs: the per-channel weight-format counts and the activation formats of all 10 timestep buckets
  are identical to the `chameleon_stats.json` those runs wrote (February 2026). The Table 1 images were generated
  under an older software stack, and even FP16 images from that period do not regenerate bit-exactly, so images
  from these files show the same scenes as the table's but are not byte-identical.

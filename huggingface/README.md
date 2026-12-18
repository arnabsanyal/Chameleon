# Releasing artifacts to the Hugging Face Hub

The tooling that builds the two Hub repositories linked from the main README. You need the original runs
(`CHAMELEON_OUTPUT_ROOT`), COCO captions (`CHAMELEON_DATA_ROOT`) and `huggingface_hub` (`hf auth login`).

| Hub repo | Built by | Contents | Size |
|---|---|---|---|
| [`arnabsanyal/chameleon`](https://huggingface.co/arnabsanyal/chameleon) (model) | `stage_model_repo.py` | calibration artifacts for SDXL and PixArt-α (W8A8, W4A8), Table 1 scores, card | ~36 MB |
| [`arnabsanyal/chameleon-coco-samples`](https://huggingface.co/datasets/arnabsanyal/chameleon-coco-samples) (dataset) | `pack_samples.py` | the 24,576 scored COCO images per Table 1 row, as WebDataset shards | ~250 GB (Chameleon + FP16) |

`manifest.py` lists every file and image folder that goes out; the cards are in `cards/`.

## Steps

```bash
export CHAMELEON_OUTPUT_ROOT=/path/to/runs CHAMELEON_DATA_ROOT=/path/to/data
cd huggingface

# 1. Model repo: copy and check the artifacts, collect the scores, write README.md and SHA256SUMS
python stage_model_repo.py --out ../hf_model

# 2. Confirm the PixArt-alpha artifacts reproduce their released images (GPU, ~15 min each)
for f in ../hf_model/pixart-alpha/w?a8/*.json; do bash verify_artifacts.sh "$f" 30 30; done   # SDXL: see Provenance

# 3. Dataset repo: pack the Chameleon and FP16 rows (~1 GB shards; rerun to resume)
python pack_samples.py --out ../hf_samples --rows chameleon fp16      # add `baselines` for all 17 rows (~490 GB)

# 4. Upload (both repos are created private; flip them to public on the Hub after a look). Free accounts have
#    100 GB of private storage, so check one split privately (--only <split>), make the dataset repo public, then
#    upload the rest.
bash upload.sh model   ../hf_model
bash upload.sh dataset ../hf_samples
```

What stays out on purpose:
- **No SDXL-Turbo artifact.** Chameleon's weights are folded at load time over MixDQ's activation configs, which are
  fetched from MixDQ and not redistributed.
- **No base-model weights or COCO images.** They are downloaded from their own sources under their own licences.
- **Only the configs behind Table 1.** Exploratory calibration variants and bucket-count ablation LUTs are left out.
- **Only the Chameleon and FP16 sample rows by default.** The baseline-method rows are regenerable with
  `src/q-baselines`, `src/mixdq-lcm` and `src/q-dit`, and would double the size.

## Provenance of the four configs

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

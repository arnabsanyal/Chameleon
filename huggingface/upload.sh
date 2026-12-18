#!/usr/bin/env bash
# Upload staged folders to the Hugging Face Hub (run `hf auth login` first).
#
#   bash huggingface/upload.sh model   hf_model      # from stage_model_repo.py: every <hf_model>/<repo name>/
#   bash huggingface/upload.sh dataset hf_samples    # from pack_samples.py
#
# Model folders go to <namespace>/<folder name> (namespace: CHAMELEON_HF_NAMESPACE, default arnabsanyal), and each
# repo is made to mirror its folder: files no longer staged are deleted. The dataset goes to
# CHAMELEON_HF_DATASET_REPO (default arnabsanyal/chameleon-coco-samples). New repos are created private; make them
# public on the Hub once you have checked them.
set -euo pipefail

kind="${1:?usage: upload.sh model|dataset <folder>}"
folder="${2:?usage: upload.sh model|dataset <folder>}"
PYTHON="${PYTHON:-python}"
namespace="${CHAMELEON_HF_NAMESPACE:-arnabsanyal}"

case "$kind" in
  model)
    jobs=()
    for d in "$folder"/*/; do
      d="${d%/}"
      [ -f "$d/README.md" ] || { echo "$d/README.md missing; stage the folder first" >&2; exit 1; }
      jobs+=("$namespace/$(basename "$d")=$d")
    done
    [ ${#jobs[@]} -gt 0 ] || { echo "$folder holds no staged repos" >&2; exit 1; } ;;
  dataset)
    [ -f "$folder/README.md" ] || { echo "$folder/README.md missing; stage the folder first" >&2; exit 1; }
    find "$folder" -name '*.tmp' | grep -q . && { echo "$folder has unfinished *.tmp shards" >&2; exit 1; }
    jobs=("${CHAMELEON_HF_DATASET_REPO:-$namespace/chameleon-coco-samples}=$folder") ;;
  *) echo "unknown kind: $kind" >&2; exit 1 ;;
esac

"$PYTHON" - "$kind" "${jobs[@]}" <<'EOF'
import sys
from huggingface_hub import HfApi

kind, jobs = sys.argv[1], [j.split("=", 1) for j in sys.argv[2:]]
api = HfApi()
for repo, folder in jobs:
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
    if kind == "model":
        # Mirror the folder: delete_patterns="*" removes remote files that are no longer staged (.gitattributes stays).
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder, delete_patterns="*",
                          commit_message="Chameleon calibration artifacts and Table 1 scores (v1.0-iclr2027)")
    elif hasattr(api, "upload_large_folder"):
        # huggingface_hub 1.x: resumable, multi-commit upload for the ~250 GB of shards.
        api.upload_large_folder(repo_id=repo, repo_type=kind, folder_path=folder)
    else:
        # huggingface_hub 2.x removed upload_large_folder: upload_folder itself splits large folders into several
        # commits and resumes when re-run.
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder,
                          commit_message="Chameleon COCO-2014 samples (v1.0-iclr2027)")
    print(f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}")
EOF

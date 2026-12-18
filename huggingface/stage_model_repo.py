"""Assemble the Hugging Face model repos in a local folder: one repo per backbone, plus the index.

    CHAMELEON_OUTPUT_ROOT=/path/to/runs python huggingface/stage_model_repo.py --out hf_model

Each <out>/<repo name>/ is ready for `bash huggingface/upload.sh model hf_model`, which uploads it to
<namespace>/<repo name>. Nothing is uploaded here.
"""

import argparse
import hashlib
import json
import os
import shutil

from manifest import (ARTIFACTS, BACKBONES, INDEX_REPO, NUM_IMAGES, OUTPUT_ROOT, REPO_ROOT, ROW_SETS,
                      TURBO_FORMAT_LOGS, TURBO_LAYERS, score_file)

HERE = os.path.dirname(os.path.abspath(__file__))

# Only the paper's metrics leave the machine; run paths and scorer bookkeeping stay behind.
SCORE_KEYS = ("fid", "clip_mean", "clip_std", "n_images")

# WeightFormat codes of src/chameleon-lcm/generation/chameleon_lcm_quant.py, as logged by the weight-fold logger.
TURBO_FORMAT_NAMES = {0: "INT8_SYM", 1: "INT8_ASYM", 2: "MXINT8", 3: "INT4_ASYM", 4: "NF4", 5: "FP4_E2M1",
                      6: "MXINT4", 7: "MXFP4_E2M1"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_dir(out, repo_id):
    return os.path.join(out, repo_id.split("/")[1])


def stage_artifacts(backbone, dst_root):
    for dst, src in ARTIFACTS[backbone].items():
        src = os.path.join(OUTPUT_ROOT, src)
        with open(src) as f:
            cfg = json.load(f)
        bits = int(dst.split("/")[0][1])
        assert cfg["model_id"] == BACKBONES[backbone]["base_model"], (src, cfg["model_id"])
        assert cfg["weight_bits"] == bits, (src, cfg["weight_bits"])
        assert cfg["num_buckets"] == 10, (src, cfg["num_buckets"])
        assert cfg.get("activation_lut"), f"{src} has no embedded activation LUT"
        os.makedirs(os.path.join(dst_root, os.path.dirname(dst)), exist_ok=True)
        shutil.copyfile(src, os.path.join(dst_root, dst))
        print(f"  {dst:44s} {len(cfg['layers']):4d} layers  <- {os.path.relpath(src, OUTPUT_ROOT)}")


def stage_turbo_formats(dst_root):
    """Turn the weight-fold logs into readable records of the formats chosen for every layer."""
    for dst, src in TURBO_FORMAT_LOGS.items():
        src = os.path.join(OUTPUT_ROOT, src)
        with open(src) as f:
            log = json.load(f)
        bits = int(dst.split("/")[0][1])
        layers = log["layers"]
        assert log.get("revert") is None, f"{src} comes from a sensitivity run (revert={log['revert']})"
        assert len(layers) == TURBO_LAYERS, (src, len(layers))
        assert all(e["w_bit"] == bits and not e["reverted"] and e["layer"] != "?" for e in layers), src
        record, totals = {}, {}
        for e in layers:
            if bits == 4:
                fmt = TURBO_FORMAT_NAMES[e["format"]]
                record[e["layer"]] = {"shape": e["shape"], "group_size": e["group_size"], "format": fmt,
                                      "snr_db": round(e["snr_db"], 3)}
                key = f"{fmt} g={e['group_size']}"
                totals[key] = totals.get(key, 0) + 1
            else:
                counts = {TURBO_FORMAT_NAMES[int(k)]: v for k, v in sorted(e["codes"].items(), key=lambda kv: int(kv[0]))}
                record[e["layer"]] = {"shape": e["shape"], "channel_formats": counts}
                for k, v in counts.items():
                    totals[k] = totals.get(k, 0) + v
        unit = "layers" if bits == 4 else "output channels"
        out = {
            "model_id": BACKBONES["sdxl-turbo"]["base_model"],
            "weight_bits": bits,
            "selection": ("per layer, best (group size, format) by SNR" if bits == 4
                          else "per output channel, best format by SNR"),
            "activations": "MixDQ's calibrated static scales and mixed-precision configs (not included)",
            f"totals ({unit})": dict(sorted(totals.items(), key=lambda kv: -kv[1])),
            "layers": record,
        }
        os.makedirs(os.path.join(dst_root, os.path.dirname(dst)), exist_ok=True)
        with open(os.path.join(dst_root, dst), "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
        print(f"  {dst:44s} {len(record):4d} layers  {out[f'totals ({unit})']}")


def load_scores():
    table = []
    for split, image_dir, backbone, method, bits in [r for rs in ROW_SETS.values() for r in rs]:
        path = score_file(image_dir)
        assert path, f"no coco_score.json for {image_dir}"
        with open(path) as f:
            s = json.load(f)
        assert s["n_images"] == NUM_IMAGES and s.get("n_missing", 0) == 0, (path, s["n_images"])
        assert "clip_fixed_date" in s, f"{path} predates the caption-alignment fix"
        row = {"split": split, "backbone": backbone, "method": method, "bits": bits}
        row.update({k: s[k] for k in SCORE_KEYS})
        table.append(row)
        print(f"  {split:24s} FID {s['fid']:6.2f}  CLIP {s['clip_mean']:5.2f}")
    return table


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def results_table(rows, with_backbone):
    """Markdown table of Table 1 rows: FP16 first, then each bit width with the baselines before Chameleon.
    The lowest quantized FID per (backbone, bit width) is set in bold."""
    backbones = [spec["table"] for spec in BACKBONES.values()]
    bits_order = {"W16A16": 0, "W8A8": 1, "W4A8": 2}
    best = {}
    for r in rows:
        if r["bits"] != "W16A16":
            k = (r["backbone"], r["bits"])
            best[k] = min(best.get(k, float("inf")), r["fid"])
    rows = sorted(rows, key=lambda r: (backbones.index(r["backbone"]), bits_order[r["bits"]],
                                       r["method"] == "Chameleon"))
    head = ["Method", "Bits", "FID ↓", "CLIP ↑"]
    lines = ["| " + " | ".join((["Backbone"] if with_backbone else []) + head) + " |",
             "|" + "---|" * (2 + with_backbone) + "---:|---:|"]
    shown = None
    for r in rows:
        fid = "%.2f" % r["fid"]
        if r["bits"] != "W16A16" and r["fid"] == best[(r["backbone"], r["bits"])]:
            fid = "**%s**" % fid
        cells = [r["method"], r["bits"], fid, "%.2f" % r["clip_mean"]]
        if with_backbone:
            name = r["backbone"].replace("PixArt-alpha", "PixArt-α")
            cells.insert(0, name if r["backbone"] != shown else "")
            shown = r["backbone"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def finish(dst_root, card, rows, with_backbone=False, license_file=True):
    with open(os.path.join(HERE, "cards", card)) as f:
        text = f.read()
    assert text.count("{{RESULTS}}") == 1, card
    with open(os.path.join(dst_root, "README.md"), "w") as f:
        f.write(text.replace("{{RESULTS}}", results_table(rows, with_backbone)))
    shutil.copyfile(os.path.join(HERE, "cards", "chameleon-header.svg"), os.path.join(dst_root, "chameleon-header.svg"))
    if license_file:
        shutil.copyfile(os.path.join(REPO_ROOT, "LICENSE"), os.path.join(dst_root, "LICENSE"))
    sums = []
    for root, _, files in os.walk(dst_root):
        for name in sorted(files):
            p = os.path.join(root, name)
            rel = os.path.relpath(p, dst_root)
            if rel not in ("README.md", "SHA256SUMS", "LICENSE", "chameleon-header.svg"):
                sums.append(f"{sha256(p)}  {rel}")
    with open(os.path.join(dst_root, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sorted(sums, key=lambda l: l.split("  ")[1])) + "\n")
    print(f"  -> {dst_root}: {len(sums)} files + README.md + SHA256SUMS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="staging folder (created; must be empty or absent)")
    args = ap.parse_args()

    if os.path.isdir(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} is not empty")
    os.makedirs(args.out, exist_ok=True)

    print("Table 1 scores:")
    table = load_scores()

    for backbone, spec in BACKBONES.items():
        dst_root = repo_dir(args.out, spec["repo"])
        print(f"{spec['repo']} (base model {spec['base_model']}, from {OUTPUT_ROOT}):")
        if backbone in ARTIFACTS:
            stage_artifacts(backbone, dst_root)
        else:
            stage_turbo_formats(dst_root)
        rows = [r for r in table if r["backbone"] == spec["table"]]
        write_json(os.path.join(dst_root, "results.json"), rows)
        finish(dst_root, f"model_card_{backbone}.md", rows)

    dst_root = repo_dir(args.out, INDEX_REPO)
    print(f"{INDEX_REPO} (index):")
    write_json(os.path.join(dst_root, "results", "table1.json"), table)
    finish(dst_root, "index_card.md", table, with_backbone=True, license_file=False)


if __name__ == "__main__":
    main()

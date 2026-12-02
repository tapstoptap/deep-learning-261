"""M3 evaluation: every trained configuration on one split, plus modality zeroing and inference timing.

Usage: python src/evaluate_m3.py --split val     (M2 and M3 configs; M2 numbers are re-checked against eval_val.json)
       python src/evaluate_m3.py --split test    (once: M3 configs and zeroing only; models a-d come from eval_test.json)

Writes results/eval_<split>_m3.json and results/preds_<split>_m3.npz (predicted vocabulary index per run).
"""
import argparse
import json
import platform
import statistics
import sys
import time

import numpy as np
import torch
import yaml

from datasets.grid import grid_store
from datasets.vqa import A3, load_rows, load_vocab
from models import build_model, load_checkpoint_state
from train import DEV, predict, tensors
from utils.metrics import per_question, summarise

M2_CONFIGS = ["unimodal_b", "unimodal_a", "fusion_simple"]
M3_CONFIGS = ["fusion_improved", "abl_e_nogrid_attn", "abl_e_ce", "abl_e_k1000", "abl_e_bert_ft2"]
ZERO_CONFIGS = ["fusion_simple", "fusion_improved"]
POSTHOC_CONFIGS = ["fusion_simple_tuned", "fusion_improved_tuned", "abl_e_ce_tuned"]  # report/M3_POSTHOC.md


class Zero:
    """View of an input set that returns zeros (modality removed at test time)."""

    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, key):
        return torch.zeros_like(self.x[key])


def timed(model, image, text, repeats=3):
    predict(model, image, text)  # warm-up
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        predict(model, image, text)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return len(image) / statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--force", action="store_true", help="overwrite existing test results")
    ap.add_argument("--posthoc", action="store_true", help="evaluate the post-hoc tuned models only")
    args = ap.parse_args()
    tag = "posthoc" if args.posthoc else "m3"
    out_path = A3 / "results" / f"eval_{args.split}_{tag}.json"
    if args.split == "test" and out_path.exists() and not args.force:
        sys.exit(f"{out_path} exists: test is evaluated once per final checkpoint")

    configs = POSTHOC_CONFIGS if args.posthoc else (M2_CONFIGS if args.split == "val" else []) + M3_CONFIGS
    data = load_rows(["train", args.split])
    rows = data[args.split]
    store = grid_store("train2014" if args.split == "val" else "val2014")
    # the grid store is indexed by image id within its COCO source; rows of this split share one source
    cache = {}

    def inputs(cfg, vocab):
        key = (cfg.get("k", 771), cfg.get("features", "pooled"), cfg.get("finetune_bert_layers", 0))
        if key not in cache:
            image, text, soft = tensors(rows, vocab, cfg, store)
            cache[key] = (image, text, soft.cpu().numpy())
        return cache[key]

    res = {"split": args.split, "n_questions": len(rows),
           "env": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                   "python": platform.python_version()}, "models": {}}
    preds = {}

    def run(label, cfg, name, zero=None):
        vocab = load_vocab(cfg.get("k", 771))
        image, text, targets = inputs(cfg, vocab)
        if zero == "image":
            image = Zero(image)
        elif zero == "text":
            text = Zero(text)
        entry = {"k": len(vocab), "oracle_vqa_acc": 100 * float(targets.max(1).mean()), "seeds": {}}
        for seed in cfg["seeds"]:
            ck = torch.load(A3 / "checkpoints" / f"{name}_s{seed}.pt", map_location=DEV, weights_only=True)
            model = build_model(cfg, len(vocab)).to(DEV)
            load_checkpoint_state(model, ck["state_dict"])
            idx = predict(model, image, text).cpu().numpy()
            _, v, e = per_question(idx, rows, vocab, targets)
            entry["seeds"][str(seed)] = {**summarise(v, e, rows), "epoch": ck["epoch"]}
            preds[f"{label}_s{seed}"] = idx.astype(np.int16)
            if seed == 261 and zero is None:
                entry["inference_questions_per_s"] = timed(model, image, text)
        runs = list(entry["seeds"].values())
        keys = [k for k in runs[0] if k != "epoch"]
        entry["mean"] = {k: float(np.mean([r[k] for r in runs])) for k in keys}
        entry["std"] = {k: float(np.std([r[k] for r in runs], ddof=1)) for k in keys}
        res["models"][label] = entry
        print(f"{label:34s} VQA {entry['mean']['vqa_acc']:.2f} ± {entry['std']['vqa_acc']:.2f}  "
              f"(yes/no {entry['mean']['vqa_acc_yes/no']:.2f}, number {entry['mean']['vqa_acc_number']:.2f}, "
              f"other {entry['mean']['vqa_acc_other']:.2f})")

    for name in configs:
        cfg = yaml.safe_load(open(A3 / "configs" / f"{name}.yaml"))
        run(name, cfg, name)
    for name in [] if args.posthoc else ZERO_CONFIGS:
        cfg = yaml.safe_load(open(A3 / "configs" / f"{name}.yaml"))
        for zero in ("image", "text"):
            run(f"{name}|zero_{zero}", cfg, name, zero)

    if args.split == "val" and not args.posthoc:  # the M2 models must reproduce the M2 val numbers
        m2 = json.loads((A3 / "results" / "eval_val.json").read_text())["models"]
        for name in M2_CONFIGS:
            d = abs(res["models"][name]["mean"]["vqa_acc"] - m2[name]["mean"]["vqa_acc"])
            print(f"M2 check {name}: |difference to eval_val.json| = {d:.4f}")
            assert d < 0.05, name
    out_path.write_text(json.dumps(res, indent=1))
    np.savez_compressed(A3 / "results" / f"preds_{args.split}_{tag}.npz", **preds)


if __name__ == "__main__":
    main()

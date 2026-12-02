"""Post-hoc hyperparameter search for d, e and e-CE on seed 261, validation only (see report/M3_POSTHOC.md).

Usage: python src/tune.py        (writes results/tune_posthoc.json and the three *_tuned configs)
"""
import itertools
import json

import torch
import yaml

from datasets.grid import grid_store
from datasets.vqa import A3, hard_labels, load_rows, load_vocab
from train import DEV, run_seed, tensors

FAMILIES = {"d": "fusion_simple", "e": "fusion_improved", "e_ce": "abl_e_ce"}
LRS, DROPOUTS, EPOCHS = [1e-4, 3e-4, 1e-3], [0.3, 0.5], 40


def main():
    vocab = load_vocab(771)
    data = load_rows(["train", "val"])
    grid = grid_store("train2014")
    out = {"grid": {"lr": LRS, "dropout": DROPOUTS, "epochs": EPOCHS, "seed": 261}, "runs": {}, "selected": {}}
    for fam, base in FAMILIES.items():
        base_cfg = yaml.safe_load(open(A3 / "configs" / f"{base}.yaml"))
        train, val = tensors(data["train"], vocab, base_cfg, grid), tensors(data["val"], vocab, base_cfg, grid)
        hard = torch.from_numpy(hard_labels(data["train"], vocab)).to(DEV) if base_cfg.get("loss") == "hard_ce" else None
        rows = []
        for lr, dp in itertools.product(LRS, DROPOUTS):
            cfg = {**base_cfg, "name": f"tune_{fam}", "epochs": EPOCHS, "lr": lr, "dropout": dp, "seeds": [261]}
            log = run_seed(cfg, 261, train, val, len(vocab), hard, save=False)
            rows.append({"lr": lr, "dropout": dp, "best_val": log["best_val_vqa_acc"], "best_epoch": log["best_epoch"]})
        out["runs"][fam] = rows
        # highest best-val; ties: lower lr, then higher dropout
        best = sorted(rows, key=lambda r: (-r["best_val"], r["lr"], -r["dropout"]))[0]
        out["selected"][fam] = best
        cfg = {**base_cfg, "name": f"{base}_tuned", "epochs": EPOCHS, "lr": best["lr"], "dropout": best["dropout"],
               "seeds": [261, 262, 263]}
        (A3 / "configs" / f"{base}_tuned.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (A3 / "results" / "tune_posthoc.json").write_text(json.dumps(out, indent=1))
    for fam, rows in out["runs"].items():
        print(fam, *[f"lr {r['lr']:g} dp {r['dropout']}: {r['best_val']:.2f}@{r['best_epoch']}" for r in rows], sep="\n  ")
        print("  selected:", out["selected"][fam])


if __name__ == "__main__":
    main()

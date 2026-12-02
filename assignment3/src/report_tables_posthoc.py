"""Post-hoc tuning tables (report/M3_POSTHOC.md): results/posthoc_results.{json,md} and results/tables/posthoc_*.tex.

Usage: python src/report_tables_posthoc.py   (test columns appear once eval_test_posthoc.json exists)
"""
import json

import numpy as np

from datasets.vqa import A3
from report_tables_m3 import SEEDS, TYPES, effect, per_seed, table

R = A3 / "results"
FAM = [("fusion_simple_tuned", "fusion_simple", "d: concat fusion"),
       ("fusion_improved_tuned", "fusion_improved", "e: attention fusion (BCE)"),
       ("abl_e_ce_tuned", "abl_e_ce", "e + hard cross-entropy")]


def ms(m, c="vqa_acc"):
    return f"{m['mean'][c]:.2f} ± {m['std'][c]:.2f}"


def main():
    tex = R / "tables"
    tune = json.loads((R / "tune_posthoc.json").read_text())
    ev = {"val": {**json.loads((R / "eval_val_m3.json").read_text())["models"],
                  **json.loads((R / "eval_val_posthoc.json").read_text())["models"]}}
    if (R / "eval_test_posthoc.json").exists():
        ev["test"] = {**json.loads((R / "eval_test.json").read_text())["models"],
                      **json.loads((R / "eval_test_m3.json").read_text())["models"],
                      **json.loads((R / "eval_test_posthoc.json").read_text())["models"]}
    md, out = ["# Post-hoc tuning results (exploratory)\n", "Protocol: `report/M3_POSTHOC.md`. Search on seed 261, validation only.\n"], {"verdicts": {}}

    rows = []
    for fam, label in (("d", "d: concat fusion"), ("e", "e: attention fusion (BCE)"), ("e_ce", "e + hard cross-entropy")):
        for r in tune["runs"][fam]:
            rows.append([label, f"{r['lr']:g}", r["dropout"], f"{r['best_val']:.2f}", r["best_epoch"],
                         "selected" if (r["lr"], r["dropout"]) == (tune["selected"][fam]["lr"], tune["selected"][fam]["dropout"]) else ""])
    md.append("## Search (seed 261, 40 epochs, validation VQA accuracy)\n" + table(
        ["model", "lr", "dropout", "best val", "best epoch", ""], rows, "posthoc_search", tex))

    for split, m in ev.items():
        rows = []
        for tuned, base, label in FAM:
            rows += [[f"{label}, untuned (20 ep)"] + [f"{m[base]['mean'][c]:.2f} ± {m[base]['std'][c]:.2f}" for c in TYPES],
                     [f"{label}, tuned (40 ep)"] + [f"{m[tuned]['mean'][c]:.2f} ± {m[tuned]['std'][c]:.2f}" for c in TYPES]]
        md.append(f"## Tuned vs untuned, {split}\n" + table(["model", "VQA acc", "yes/no", "number", "other", "what color"],
                                                           rows, f"posthoc_{split}", tex))
    v = ev["val"]
    pairs = [("H3': tuned e vs tuned d", "fusion_improved_tuned", "fusion_simple_tuned"),
             ("H4': tuned e (BCE) vs tuned e + CE", "fusion_improved_tuned", "abl_e_ce_tuned"),
             ("tuned d vs untuned d", "fusion_simple_tuned", "fusion_simple"),
             ("tuned e vs untuned e", "fusion_improved_tuned", "fusion_improved"),
             ("tuned e + CE vs untuned e + CE", "abl_e_ce_tuned", "abl_e_ce")]
    rows = []
    for label, a, b in pairs:
        e = effect(v[a], v[b])
        out["verdicts"][label] = e
        rows.append([label, f"{e['mean_diff']:+.2f}", ", ".join(f"{x:+.2f}" for x in e["per_seed"]), e["verdict"]])
    md.append("## Decision rule applied to validation (first minus second)\n" + table(
        ["comparison", "mean diff", "per seed", "verdict"], rows, "posthoc_verdicts", tex))
    if "test" in ev:
        t = ev["test"]
        rows = [[label, f"{t[a]['mean']['vqa_acc'] - t[b]['mean']['vqa_acc']:+.2f}"] for label, a, b in pairs]
        md.append("## Mean difference on test (confirmation only)\n" + table(["comparison", "mean diff"], rows,
                                                                            "posthoc_test_diff", tex))
    (R / "posthoc_results.json").write_text(json.dumps(out, indent=1))
    (R / "posthoc_results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

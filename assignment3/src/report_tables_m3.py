"""Collect M2 and M3 evaluation files and training logs into results/m3_results.{json,md} and
results/tables/*.tex (LaTeX table bodies for the final report and slides).

The decision rule and hypothesis criteria are the ones fixed in report/M3_DESIGN.md.
Usage: python src/report_tables_m3.py        (val only until eval_test_m3.json exists)
"""
import json

import numpy as np

from datasets.vqa import A3

R = A3 / "results"
SEEDS = ("261", "262", "263")
TYPES = ["vqa_acc", "vqa_acc_yes/no", "vqa_acc_number", "vqa_acc_other", "vqa_acc_what_color"]
COLS = [("vqa_acc", "VQA acc"), ("exact_match", "exact match"), ("vqa_acc_yes/no", "yes/no"),
        ("vqa_acc_number", "number"), ("vqa_acc_other", "other"), ("vqa_acc_what_color", "what color")]
MAIN = [("prior", "a: question-type prior"), ("unimodal_a", "c: image only"), ("unimodal_b", "b: text only"),
        ("fusion_simple", "d: concat fusion"), ("abl_e_nogrid_attn", "e0: product fusion, mean grid"),
        ("fusion_improved", "e: attention fusion")]
ABL = [("fusion_improved", "e: attention fusion (reference)"), ("abl_e_ce", "e + hard cross-entropy"),
       ("abl_e_k1000", "e + K = 1000"), ("abl_e_bert_ft2", "e + BERT top-2 fine-tuned")]
ZERO = [("fusion_simple", "d"), ("fusion_improved", "e")]


def tex_escape(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_") \
        .replace("±", r"$\pm$").replace("−", "-").replace("≥", r"$\geq$")


def table(head, rows, name, tex_dir, spec=None):
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    md += "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)
    spec = spec or "l" + "r" * (len(head) - 1)
    tex = "\\begin{tabular}{" + spec + "}\n\\toprule\n" + " & ".join(tex_escape(h) for h in head) + " \\\\\n\\midrule\n"
    tex += "".join(" & ".join(tex_escape(c) for c in r) + " \\\\\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n"
    (tex_dir / f"{name}.tex").write_text(tex)
    return md


def per_seed(entry, col="vqa_acc"):
    return np.array([entry["seeds"][s][col] for s in SEEDS])


def effect(a, b):
    """Pre-registered rule: same sign on all seeds and |mean diff| > 2 x the larger std."""
    d = per_seed(a) - per_seed(b)
    sd = max(np.std(per_seed(a), ddof=1), np.std(per_seed(b), ddof=1))
    same = bool((d > 0).all() or (d < 0).all())
    big = bool(abs(d.mean()) > 2 * sd)
    verdict = ("a>b" if d.mean() > 0 else "b>a") if same and big else "no clear effect"
    return {"mean_diff": float(d.mean()), "per_seed": d.tolist(), "same_sign": same, "larger_than_2std": big,
            "verdict": verdict}


def gaps(a, b):
    return {c: per_seed(a, c) - per_seed(b, c) for c in TYPES}


def main():
    tex_dir = R / "tables"
    tex_dir.mkdir(exist_ok=True)
    ev = {"val": {**json.loads((R / "eval_val.json").read_text())["models"],
                  **json.loads((R / "eval_val_m3.json").read_text())["models"]}}
    meta = {"val": json.loads((R / "eval_val_m3.json").read_text())}
    t_path = R / "eval_test_m3.json"
    if t_path.exists():
        ev["test"] = {**json.loads((R / "eval_test.json").read_text())["models"],
                      **json.loads(t_path.read_text())["models"]}
        meta["test"] = json.loads(t_path.read_text())
    out, md = {"verdicts": {}}, ["# M3 results\n", "All accuracies in %. Trained models: mean ± sample std over seeds 261, 262, 263; "
                                   "models a–d are the M2 runs (unchanged checkpoints).\n"]

    for split, models in ev.items():
        n = meta[split]["n_questions"]
        md.append(f"## Main comparison, {split} (n = {n:,})\n")
        rows = []
        for key, label in MAIN:
            m = models[key]
            rows.append([label] + [f"{m['mean'][c]:.2f}" if key == "prior" else
                                   f"{m['mean'][c]:.2f} ± {m['std'][c]:.2f}" for c, _ in COLS])
        md.append(table(["model"] + [c for _, c in COLS], rows, f"main_{split}", tex_dir))

        md.append(f"## Ablations, {split}\n")
        rows = []
        for key, label in ABL:
            m = models[key]
            rows.append([label, f"{m['k']}", f"{m['oracle_vqa_acc']:.2f}"] +
                        [f"{m['mean'][c]:.2f} ± {m['std'][c]:.2f}" for c in TYPES] +
                        [f"{100 * m['mean']['vqa_acc'] / m['oracle_vqa_acc']:.1f}"])
        md.append(table(["configuration", "K", "oracle", "VQA acc", "yes/no", "number", "other", "what color",
                         "% of oracle"], rows, f"ablation_{split}", tex_dir))

        md.append(f"## Modality zeroed at test time, {split}\n")
        rows = []
        for key, label in ZERO:
            for zero in ("image", "text"):
                m = models[f"{key}|zero_{zero}"]
                rows.append([f"{label}, {zero} zeroed"] + [f"{m['mean'][c]:.2f} ± {m['std'][c]:.2f}" for c in TYPES])
            m = models[key]
            rows.append([f"{label}, intact"] + [f"{m['mean'][c]:.2f} ± {m['std'][c]:.2f}" for c in TYPES])
        for key, label in (("unimodal_b", "b: text only (trained)"), ("unimodal_a", "c: image only (trained)")):
            m = models[key]
            rows.append([label] + [f"{m['mean'][c]:.2f} ± {m['std'][c]:.2f}" for c in TYPES])
        md.append(table(["input", "VQA acc", "yes/no", "number", "other", "what color"], rows,
                        f"zeroing_{split}", tex_dir))

    # hypotheses and ablation verdicts: judged on val
    v = ev["val"]
    md.append("## Pre-registered criteria applied to val\n")
    pairs = [("H3: e vs d", "fusion_improved", "fusion_simple"), ("A1b: e vs e0 (attention)", "fusion_improved", "abl_e_nogrid_attn"),
             ("A1b: e0 vs d (product vs concat)", "abl_e_nogrid_attn", "fusion_simple"),
             ("H4: e (BCE) vs e + CE", "fusion_improved", "abl_e_ce"), ("A3: e + K=1000 vs e", "abl_e_k1000", "fusion_improved"),
             ("A4: e + BERT top-2 vs e", "abl_e_bert_ft2", "fusion_improved")]
    rows, gap_rows = [], []
    for label, hi, lo in pairs:
        eff = effect(v[hi], v[lo])
        out["verdicts"][label] = eff
        rows.append([label, f"{eff['mean_diff']:+.2f}", ", ".join(f"{x:+.2f}" for x in eff["per_seed"]),
                     "yes" if eff["same_sign"] else "no", "yes" if eff["larger_than_2std"] else "no", eff["verdict"]])
        g = gaps(v[hi], v[lo])
        out["verdicts"][label]["gaps_by_type"] = {c: g[c].tolist() for c in TYPES}
        for s, i in zip(SEEDS, range(3)):
            gap_rows.append([label, s] + [f"{g[c][i]:+.2f}" for c in TYPES])
    md.append(table(["comparison (a vs b)", "mean a − b", "per seed a − b", "same sign", "> 2 std", "verdict"], rows,
                    "verdicts", tex_dir))
    md.append("### Per-seed gaps by answer type (percentage points, first minus second)\n")
    md.append(table(["comparison", "seed", "overall", "yes/no", "number", "other", "what color"], gap_rows,
                    "gaps_val", tex_dir))

    g = gaps(v["fusion_improved"], v["fusion_simple"])
    h3 = {"all_seeds_positive": bool((g["vqa_acc"] > 0).all()),
          "other_gain_exceeds_yes_no_gain_on_every_seed": bool((g["vqa_acc_other"] > g["vqa_acc_yes/no"]).all()),
          "rule": out["verdicts"]["H3: e vs d"]["verdict"]}
    h3["status"] = ("supported" if h3["all_seeds_positive"] and h3["other_gain_exceeds_yes_no_gain_on_every_seed"]
                    and h3["rule"] != "no clear effect" else
                    "partly supported" if h3["all_seeds_positive"] or h3["other_gain_exceeds_yes_no_gain_on_every_seed"]
                    else "not supported")
    ce = effect(v["fusion_improved"], v["abl_e_ce"])
    h4 = {"all_seeds_positive": bool((per_seed(v["fusion_improved"]) > per_seed(v["abl_e_ce"])).all()), "rule": ce["verdict"]}
    h4["status"] = "supported" if h4["all_seeds_positive"] and ce["verdict"] != "no clear effect" else \
        "partly supported" if h4["all_seeds_positive"] else "not supported"
    k = abs(v["abl_e_k1000"]["mean"]["vqa_acc"] - v["fusion_improved"]["mean"]["vqa_acc"])
    a3 = {"abs_mean_diff": float(k), "less_than_1_point": bool(k < 1),
          "oracle_771": v["fusion_improved"]["oracle_vqa_acc"], "oracle_1000": v["abl_e_k1000"]["oracle_vqa_acc"]}
    out["hypotheses"] = {"H3": h3, "H4": h4, "A3": a3}
    md.append("## Hypotheses (val)\n\n" + "\n".join(f"- {k}: `{json.dumps(x)}`" for k, x in out["hypotheses"].items()) + "\n")

    # compute cost
    md.append("## Training and inference cost\n")
    rows = []
    names = [("unimodal_a", "c: image only"), ("unimodal_b", "b: text only"), ("fusion_simple", "d: concat fusion"),
             ("abl_e_nogrid_attn", "e0: product, mean grid"), ("fusion_improved", "e: attention fusion"),
             ("abl_e_ce", "e + CE"), ("abl_e_k1000", "e + K = 1000"), ("abl_e_bert_ft2", "e + BERT top-2")]
    out["cost"] = {}
    for key, label in names:
        logs = [json.loads((R / "logs" / f"{key}_s{s}.json").read_text()) for s in SEEDS]
        c = {"trainable_params": logs[0]["params"], "total_params": logs[0].get("params_total", logs[0]["params"]),
             "mean_epoch_seconds": float(np.mean([x["mean_epoch_seconds"] for x in logs])),
             "train_seconds_all_seeds": float(sum(x["train_seconds_total"] for x in logs)),
             "best_epochs": [x["best_epoch"] for x in logs],
             "inference_questions_per_s": meta["val"]["models"][key]["inference_questions_per_s"]}
        out["cost"][key] = c
        rows.append([label, f"{c['trainable_params']:,}", f"{c['total_params']:,}", f"{c['mean_epoch_seconds']:.2f}",
                     f"{c['train_seconds_all_seeds']:.0f}", ", ".join(map(str, c["best_epochs"])),
                     f"{c['inference_questions_per_s']:,.0f}"])
    md.append(table(["model", "trainable params", "total params", "s/epoch", "train s, 3 seeds",
                     "best epoch (261, 262, 263)", "inference questions/s (val, bs 1024)"], rows, "cost", tex_dir))
    (R / "m3_results.json").write_text(json.dumps(out, indent=1))
    (R / "m3_results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

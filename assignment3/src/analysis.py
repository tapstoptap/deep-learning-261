"""Support/conflict counts, error groups and attention figures for the M3 report (validation split).

Reads results/preds_val_m3.npz (written by evaluate_m3.py) and the e seed-261 checkpoint.
Writes results/analysis_m3.{json,md}, results/tables/*.tex and figures.
Committed figures contain no COCO photos (image redistribution is not allowed, see the proposal);
overlays on the photos go to results/figures/local/ (gitignored) for the video.

Usage: python src/analysis.py
"""
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from datasets.vqa import A3, DATA, coco_name, load_features, load_rows, load_vocab, soft_targets  # noqa: E402
from models import build_model, load_checkpoint_state  # noqa: E402
from report_tables_m3 import table  # noqa: E402

R = A3 / "results"
SEEDS = (261, 262, 263)
RNG = 261


def pick(idx, n=3):
    idx = np.flatnonzero(idx) if idx.dtype == bool else idx
    return np.sort(np.random.default_rng(RNG).choice(idx, min(n, len(idx)), replace=False))


def is_number(s):
    return s.isdigit()


def main():
    (R / "tables").mkdir(exist_ok=True)
    (R / "figures" / "local").mkdir(parents=True, exist_ok=True)
    rows = load_rows(["val"])["val"]
    vocab = load_vocab(771)
    answers_arr = np.array(vocab, dtype=object)
    targets = soft_targets(rows, vocab)
    preds = np.load(R / "preds_val_m3.npz")
    n = len(rows)
    score = {m: {s: targets[np.arange(n), preds[f"{m}_s{s}"].astype(int)] for s in SEEDS}
             for m in ("unimodal_b", "unimodal_a", "fusion_simple", "fusion_improved")}
    ans = {m: {s: answers_arr[preds[f"{m}_s{s}"].astype(int)] for s in SEEDS} for m in score}
    atype = rows.answer_type.to_numpy()
    out, md = {}, ["# M3 analysis (validation)\n"]

    # ---- support and conflict
    md.append("## Support and conflict: 2 × 2 counts of right (VQA accuracy 1) and wrong (0) answers\n")
    sc_rows, out["support_conflict"] = [], {}
    for other, olabel in (("unimodal_b", "text only (b)"), ("fusion_simple", "concat fusion (d)")):
        for s in SEEDS:
            e_r, o_r = score["fusion_improved"][s] >= 1, score[other][s] >= 1
            e_w, o_w = score["fusion_improved"][s] == 0, score[other][s] == 0
            c = {"both_right": int((e_r & o_r).sum()), "e_right_other_wrong": int((e_r & o_w).sum()),
                 "e_wrong_other_right": int((e_w & o_r).sum()), "both_wrong": int((e_w & o_w).sum())}
            out["support_conflict"][f"e_vs_{other}_s{s}"] = c
            sc_rows.append([f"e vs {olabel}", s] + [f"{c[k]:,}" for k in ("e_right_other_wrong", "e_wrong_other_right",
                                                                       "both_right", "both_wrong")])
    md.append(table(["pair", "seed", "e right, other wrong (support)", "e wrong, other right (conflict)",
                     "both right", "both wrong"], sc_rows, "support_conflict", R / "tables"))
    by_type = []
    for t in ("yes/no", "number", "other"):
        m = atype == t
        row = [t, f"{m.sum():,}"]
        for other in ("unimodal_b", "fusion_simple"):
            sup = np.mean([((score["fusion_improved"][s] >= 1) & (score[other][s] == 0) & m).sum() for s in SEEDS])
            con = np.mean([((score["fusion_improved"][s] == 0) & (score[other][s] >= 1) & m).sum() for s in SEEDS])
            row += [f"{sup:.0f}", f"{con:.0f}"]
        by_type.append(row)
    md.append("\nMean over 3 seeds, by answer type:\n")
    md.append(table(["answer type", "questions", "e vs b: support", "e vs b: conflict", "e vs d: support",
                     "e vs d: conflict"], by_type, "support_conflict_by_type", R / "tables"))

    # examples, seed 261
    ex_rows, out["examples"] = [], {}
    s = 261
    cats = {"support (e right, b wrong)": (score["fusion_improved"][s] >= 1) & (score["unimodal_b"][s] == 0),
            "conflict (b right, e wrong)": (score["unimodal_b"][s] >= 1) & (score["fusion_improved"][s] == 0),
            "failure (b, d, e all wrong)": (score["unimodal_b"][s] == 0) & (score["fusion_simple"][s] == 0)
            & (score["fusion_improved"][s] == 0),
            "partly right (e scores 0.3 to 0.6, annotators split)": (score["fusion_improved"][s] > 0) & (score["fusion_improved"][s] < 1)}
    chosen = {}
    for cat, mask in cats.items():
        ids = pick(mask, 5)
        chosen[cat] = ids
        out["examples"][cat] = {"count": int(mask.sum()), "question_ids": [int(rows.question_id[i]) for i in ids]}
        for i in ids:
            ex_rows.append([cat.split(" (")[0], int(rows.question_id[i]), int(rows.image_id[i]), rows.question[i],
                            rows.mc_answer[i], ans["unimodal_b"][s][i], ans["fusion_simple"][s][i],
                            ans["fusion_improved"][s][i], f"{score['fusion_improved'][s][i]:.1f}"])
    md.append("\n## Examples (seed 261; five random per group, image id = COCO train2014 id)\n")
    md.append("\n".join(f"- {c}: {v['count']:,} questions" for c, v in out["examples"].items()) + "\n")
    md.append(table(["group", "question_id", "image_id", "question", "majority answer", "b", "d", "e", "e score"],
                    ex_rows, "examples", R / "tables"))

    # ---- error groups (model e, errors = VQA accuracy 0), assigned in this order
    gt = rows.mc_answer.to_numpy()
    best = targets.max(1)
    oov = ~np.isin(gt, vocab)
    err_rows, out["error_groups"] = [], {}
    groups = {}
    for s in SEEDS:
        wrong = score["fusion_improved"][s] == 0
        left = wrong.copy()
        g = {}
        for name, m in (("answer outside vocabulary", oov), ("annotator disagreement", best < 1),
                        ("yes/no wrong", atype == "yes/no"), ("counting wrong", atype == "number"),
                        ("colour wrong", rows.question_type.str.startswith("what color").to_numpy()),
                        ("other object/scene/attribute wrong", np.ones(n, bool))):
            g[name] = left & m
            left = left & ~m
        groups[s] = g
    causes = {
        "answer outside vocabulary": ("the majority answer is not one of the 771 classes, so no output can match it",
                                      "larger K, or a generative answer head"),
        "annotator disagreement": ("annotators gave no answer that three of them share, so the best reachable score is below 1",
                                   "soft targets already help; a rater-agreement filter or label cleaning"),
        "yes/no wrong": ("answers are binary, so the prior is strong and the image must settle the case; pooled features lose detail",
                         "higher-resolution regions, a detector or CLIP features"),
        "counting wrong": ("one pooled or attended vector does not encode object count; the grid is only 7 × 7",
                           "object-level (detector) features and count-aware supervision"),
        "colour wrong": ("colour questions need the right region; attention may pick the wrong one or colours may be ambiguous",
                         "bottom-up region features, finer grid"),
        "other object/scene/attribute wrong": ("fine-grained recognition or reasoning beyond a frozen ImageNet encoder and a 20-epoch head",
                                               "fine-tune the image encoder, a stronger pretrained vision-language encoder"),
    }
    for name in groups[261]:
        counts = [int(groups[s][name].sum()) for s in SEEDS]
        wr = [int((score["fusion_improved"][s] == 0).sum()) for s in SEEDS]
        out["error_groups"][name] = {"counts_by_seed": counts, "mean_count": float(np.mean(counts)),
                                     "pct_of_errors": float(100 * np.mean([c / w for c, w in zip(counts, wr)])),
                                     "pct_of_val": float(100 * np.mean(counts) / n)}
        ex = pick(groups[261][name], 2) if groups[261][name].any() else []
        exs = "; ".join(f"“{rows.question[i]}” gt {gt[i]}, e {ans['fusion_improved'][261][i]}" for i in ex)
        err_rows.append([name, f"{np.mean(counts):.0f}", f"{out['error_groups'][name]['pct_of_errors']:.1f}",
                         f"{out['error_groups'][name]['pct_of_val']:.1f}", exs, causes[name][0], causes[name][1]])
    md.append("\n## Error groups of model e (errors = predicted answer scores 0; mean over 3 seeds)\n")
    md.append(f"Errors per seed: {[int((score['fusion_improved'][s] == 0).sum()) for s in SEEDS]} of {n:,} val questions.\n")
    md.append(table(["error group", "count", "% of errors", "% of val", "examples (seed 261)", "hypothesised cause",
                     "improvement idea"], err_rows, "error_groups", R / "tables"))

    table(["error group", "count", "% of errors", "% of val"], [r[:4] for r in err_rows], "error_groups_short", R / "tables")
    table(["group", "question", "majority", "b", "d", "e"], [[r[0], r[3], r[4], r[5], r[6], r[7]] for r in ex_rows],
          "examples_short", R / "tables", spec="lllllr"[:5] + "l")

    # extra statistics for the error discussion
    extra = {}
    yn = atype == "yes/no"
    for m in ("unimodal_b", "fusion_simple", "fusion_improved"):
        extra[f"{m}_pred_yes_rate_on_yes_no"] = float(np.mean([(ans[m][s][yn] == "yes").mean() for s in SEEDS]))
    extra["gt_yes_rate_on_yes_no"] = float((gt[yn] == "yes").mean())
    num = atype == "number"
    ew = {}
    for s in SEEDS:
        w = (score["fusion_improved"][s] == 0) & num
        p = ans["fusion_improved"][s]
        both = np.array([is_number(a) and is_number(b) for a, b in zip(p, gt)]) & w
        ew[s] = float(np.mean([abs(int(p[i]) - int(gt[i])) == 1 for i in np.flatnonzero(both)]))
    extra["counting_errors_off_by_one_share"] = float(np.mean(list(ew.values())))
    col = rows.question_type.str.startswith("what color").to_numpy()
    conf = Counter()
    for s in SEEDS:
        for i in np.flatnonzero(col & (score["fusion_improved"][s] == 0)):
            conf[(gt[i], ans["fusion_improved"][s][i])] += 1
    extra["colour_top_confusions_gt_to_pred_3seed_counts"] = [[a, b, c] for (a, b), c in conf.most_common(8)]
    out["extra"] = extra
    md.append("\n```json\n" + json.dumps(extra, indent=1) + "\n```\n")

    # ---- attention maps (model e, seed 261)
    cfg = yaml.safe_load(open(A3 / "configs" / "fusion_improved.yaml"))
    model = build_model(cfg, len(vocab)).to("cuda")
    ck = torch.load(A3 / "checkpoints" / "fusion_improved_s261.pt", map_location="cuda", weights_only=True)
    load_checkpoint_state(model, ck["state_dict"])
    model.eval()
    import pandas as pd
    ii = pd.read_csv(A3 / "features" / "image_index.csv")
    pos = pd.Series(np.arange(len(ii)), index=ii.image_id.where(ii.source == "train2014"))
    grid = np.load(A3 / "features" / "grid.npy", mmap_mode="r")
    sel_cats = {"support": 3, "partly right": 3, "conflict": 3, "failure": 3}
    panels = []
    for cat in sel_cats:
        key = next(k for k in chosen if k.startswith(cat))
        for i in chosen[key][:3]:
            panels.append((cat, i))
    sel = np.array([i for _, i in panels])
    sub = rows.iloc[sel].reset_index(drop=True)
    g = torch.from_numpy(np.stack([grid[int(pos.loc[x])] for x in sub.image_id])).to("cuda")
    t = torch.from_numpy(load_features(sub)[1]).to("cuda")
    with torch.no_grad():
        _, alpha = model(g, t, return_attention=True)
    alpha = alpha.cpu().numpy().reshape(-1, 7, 7)
    out["attention_entropy_mean_bits"] = None

    fig, axes = plt.subplots(4, 3, figsize=(12.5, 12.5))
    fig_local, axes_l = plt.subplots(4, 3, figsize=(12.5, 12.5))
    for k, ((cat, i), a) in enumerate(zip(panels, alpha)):
        r, c = divmod(k, 3)
        title = (f"{rows.question[i]}\ngt: {gt[i]} | b: {ans['unimodal_b'][261][i]} | d: {ans['fusion_simple'][261][i]} "
                 f"| e: {ans['fusion_improved'][261][i]}")
        ax = axes[r, c]
        ax.imshow(a, cmap="viridis", vmin=0, vmax=max(a.max(), 1e-6))
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(f"{cat} · image {int(rows.image_id[i])} · max weight {a.max():.2f}", fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
        axl = axes_l[r, c]
        img = Image.open(DATA / "images" / "train2014" / coco_name("train2014", int(rows.image_id[i]))).convert("RGB")
        axl.imshow(img)
        up = np.array(Image.fromarray((a / max(a.max(), 1e-6) * 255).astype(np.uint8)).resize(img.size, Image.BICUBIC))
        axl.imshow(up, cmap="jet", alpha=0.45, extent=(0, img.size[0], img.size[1], 0))
        axl.set_title(title, fontsize=8.5)
        axl.set_xlabel(f"{cat} · image {int(rows.image_id[i])}", fontsize=8)
        axl.set_xticks([]), axl.set_yticks([])
    fig.suptitle("Model e (seed 261): question-guided attention over the 7 × 7 grid, validation questions", fontsize=11)
    fig.tight_layout()
    fig.savefig(R / "figures" / "attention_grid.png", dpi=150)
    fig_local.tight_layout()
    fig_local.savefig(R / "figures" / "local" / "attention_overlay.png", dpi=110)
    ent = -(alpha.reshape(len(alpha), -1) * np.log2(alpha.reshape(len(alpha), -1) + 1e-12)).sum(1)
    out["attention_entropy_mean_bits"] = float(ent.mean())
    out["attention_entropy_uniform_bits"] = float(np.log2(49))

    (R / "analysis_m3.json").write_text(json.dumps(out, indent=1, default=str))
    (R / "analysis_m3.md").write_text("\n".join(md))
    print("\n".join(md)[:6000])


if __name__ == "__main__":
    main()

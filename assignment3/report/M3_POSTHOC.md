# Assignment 3 — M3 post-hoc tuning protocol (written before any tuning run)

Status: **exploratory, post-hoc.** It was added after the pre-registered M3 results (`M3_DESIGN.md`) were known, including the single test run, in which H3 (attention beats concatenation) and H4 (soft-score BCE beats cross-entropy) were not supported. The pre-registered verdicts stay as they are in every document. This protocol asks a different question: *does the verdict change if the models get a fair hyperparameter search?*

## Fixed before running
- Models searched with the **same grid and budget**: d (concat fusion), e (attention fusion, BCE) and e-CE (attention fusion, hard cross-entropy).
- Grid (6 settings per model, 40 epochs each, seed 261, **validation only**): learning rate ∈ {1e-4, 3e-4, 1e-3}, dropout ∈ {0.3, 0.5}. Everything else as in M3 (AdamW, weight decay 1e-4, batch 256, hidden 1024, bf16, best-val epoch kept).
- Selection rule: the setting with the highest best-epoch validation VQA accuracy on seed 261 (ties: lower learning rate, then higher dropout). No other criterion, no second round.
- The selected setting of each model is then trained with seeds 261, 262, 263 (40 epochs). Seed 261 is therefore used for selection and again in the final runs; the std over seeds is reported as before.
- Comparisons use the same decision rule as M3 (same sign on all three seeds and |mean difference| > 2 × the larger std):
  - H3′: tuned e vs tuned d. H4′: tuned e (BCE) vs tuned e-CE. Also each tuned model against its untuned M3 version.
- Test: each tuned 3-seed model is evaluated once on test, after the validation results are reviewed. The test scores of the untuned models were already seen before this protocol; the selection uses validation only.
- Results are reported whatever they show, as a separate section "post-hoc tuning". If tuned d beats tuned e, that is the result.
- Not searched (and therefore not concluded): other architectures, schedulers, weight decay, hidden size.

# Assignment 3 — M3 experimental design (fixed before the M3 training runs)

Committed with the M3 code, before any model e run. Data, splits, vocabulary (K = 771), metric and the M2 models b, c, d are unchanged (see [M1 proposal](../PROPOSAL.md) and [M2 draft](M2_DRAFT.md)). Seeds 261, 262, 263; every trained model uses the M2 optimiser settings (AdamW, lr 1e-3, weight decay 1e-4, batch 256, 20 epochs, hidden 1024, dropout 0.5), and the epoch with the best val VQA accuracy is kept. Nothing is tuned.

## Models
| id | model | input |
|---|---|---|
| e | question-guided attention over the ResNet-50 7 × 7 grid, then element-wise product with the question vector, MLP head | grid + question |
| e0 | control: the same product fusion on the plain mean of the grid (no attention) | grid + question |

## Decision rule for every comparison
A difference between two configurations counts as an effect only if it has the same sign on all 3 seeds and the absolute difference of the 3-seed means is larger than 2 × the larger of the two standard deviations. Otherwise it is reported as "no clear effect". Val chooses epochs and judges hypotheses; test is run once on the final checkpoints and changes no choice.

## Experiments
| | Hypothesis | Changed factor | Fixed factors | Metric | Supported if |
|---|---|---|---|---|---|
| H3 (fusion, ablation 1) | Question-guided attention (e) beats concatenation (d), mostly on "other" | fusion design: d concat on pooled feature vs e attention on grid | splits, vocabulary, loss, optimiser, epochs, seeds | val VQA accuracy overall and per answer type | e − d > 0 on every seed (decision rule), and the gain on "other" is larger than the gain on yes/no. Only one condition met: partly supported |
| A1b (control) | Part of any e − d gain comes from the product operation rather than from attention | e vs e0 (attention); e0 vs d (product vs concat) | as H3 | val VQA accuracy | decision rule, reported for each of the two differences |
| H4 (loss, ablation 2) | Soft-score BCE beats cross-entropy on the majority answer | loss on model e; CE ignores train questions whose majority answer is outside the vocabulary | everything else | val VQA accuracy | BCE − CE > 0 on every seed (decision rule) |
| A3 (vocabulary, ablation 3) | K = 1000 raises the oracle ceiling but changes VQA accuracy by less than 1 point, because the 229 extra answers are rare | K = 771 vs 1000 on model e (vocabulary extended with the next most frequent train answers, train rows only) | everything else | val VQA accuracy, and accuracy as a share of each run's oracle ceiling | \|mean difference\| < 1 point; the ceiling difference is reported as measured |
| A4 (encoder, ablation 4) | Fine-tuning the top 2 BERT layers improves model e, mostly on "other" | frozen BERT [CLS] vs top 2 layers trainable (lr 2e-5, rest of the model 1e-3) | everything else | val VQA accuracy overall and per type | e_ft − e > 0 on every seed (decision rule) |
| A5 (modality, ablation 5) | Zeroing the image at test time drops d and e to near the text-only level (b); zeroing the question drops them far below, to near the image-only level (c) or lower | one input set to zero at test time, no retraining | trained checkpoints d and e | val VQA accuracy overall and per type | descriptive: drops are reported next to b and c |

Support and conflict cases (handbook Sec. 30) are counted per seed as the 2 × 2 table of "right / wrong" (VQA accuracy 1 / 0) for e against b, and for e against d, with random examples (seed 261) and attention maps. Error groups are counted on val: majority answer outside the vocabulary, annotator disagreement (best soft score below 1), counting (off by one), yes/no bias, colour confusions.

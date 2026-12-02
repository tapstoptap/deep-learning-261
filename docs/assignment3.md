---
title: Assignment 3
---

# Assignment 3 — Multimodal Deep Learning: VQA on a VQA v2 subset
### Task: Visual Question Answering (image + question → answer)

**Status:** M1 Proposal submitted (18 Nov 2026). M2 Draft submitted (25 Nov 2026). M3 Final package published (02 Dec 2026).

**Group 99 - PTQ members:**
- Nguyen Minh Phuc (2453005)
- Nguyen Thanh The (2453191)
- Nguyen Minh Quang (2453052)
**Instructor:** Lê Thành Sách

## Milestones

| Milestone | Due | Status |
|---|---|---|
| M1 Proposal | 18 Nov 2026 | Submitted 18 Nov 2026 |
| M2 Draft | 25 Nov 2026 | Submitted 25 Nov 2026 |
| M3 Final | 02 Dec 2026 | Final package published 02 Dec 2026 |

---

## Problem Statement
Visual question answering: given a COCO photo and an English question about it, predict the answer. We frame it as **classification over the K = 771 most frequent training answers**.

## Dataset Description & EDA
- **Dataset:** VQA v2 (balanced real images) on MS COCO 2014 images.
- **Subset:** 15,000 images and 79,731 question–image pairs (after removing 12 train/val questions during cleaning).
- **Split:** by image, seed 261 — train 48,245 / val 5,265 / test 26,221 questions.
- **Proposal:** [assignment3/PROPOSAL.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/PROPOSAL.md) has the data source and license, pair-quality audit, split and leakage checks, the choice of K, planned models and metrics, and the measured compute estimate. Approval status: no formal decision received.

## Methodology
Frozen ResNet-50 (pooled 2048-d) and frozen BERT-base ([CLS], 768-d) features, each L2-normalised, followed by an MLP classifier over 771 answers trained with soft-score BCE. Compared: a question-type prior (a), image only (c), question only (b), concatenation fusion (d), and the improved fusion (e): question-guided attention over the 7×7 ResNet grid followed by an element-wise product with the question vector (7.6 M parameters). A control e0 uses the same product fusion on the mean of the grid, without attention.

## Experimental Setup
20 epochs of AdamW (lr 1e-3, weight decay 1e-4, batch 256), seeds 261, 262 and 263, best epoch chosen on val. Test was run once on the chosen checkpoints. Hypotheses, ablations and a decision rule (same sign on all seeds and a mean difference above 2× the larger std) were committed before the M3 runs ([M3_DESIGN.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/M3_DESIGN.md)). Hardware: RTX 4050 laptop GPU (6 GB); Python 3.14.4, PyTorch 2.15.0 + CUDA 13.2.

## Results
Official VQA accuracy in %, mean ± std over 3 seeds; models a–d are the M2 runs. All numbers are generated from `assignment3/results/*.json`.

**Test** (26,221 questions; oracle ceiling 87.10; evaluated once):

| model | VQA acc | yes/no | number | other | what color |
|---|---|---|---|---|---|
| a: question-type prior | 31.85 | 63.42 | 26.64 | 9.32 | 24.38 |
| c: image only | 24.29 ± 0.47 | 62.84 ± 1.30 | 0.41 ± 0.11 | 1.46 ± 0.16 | 0.46 ± 0.29 |
| b: text only | 38.59 ± 0.10 | 65.43 ± 0.15 | 28.70 ± 0.84 | 20.91 ± 0.36 | 32.07 ± 1.08 |
| d: concat fusion | 42.98 ± 0.22 | 66.21 ± 0.34 | 28.04 ± 0.24 | 29.37 ± 0.40 | 38.12 ± 0.89 |
| e0: product fusion, mean grid | 41.55 ± 0.27 | 65.83 ± 0.40 | 28.62 ± 0.83 | 26.61 ± 0.49 | 34.25 ± 0.85 |
| e: attention fusion | 41.05 ± 0.36 | 65.88 ± 0.19 | 27.68 ± 1.16 | 25.82 ± 0.67 | 33.84 ± 1.39 |
| e + BERT top-2 fine-tuned | **44.04 ± 0.05** | 65.98 ± 0.19 | 26.93 ± 1.03 | 32.00 ± 0.33 | 40.12 ± 2.32 |

**Validation** (5,265 questions; oracle 88.54): a 31.88 · c 25.55 ± 0.20 · b 39.19 ± 0.20 · d 43.88 ± 0.24 · e0 42.73 ± 0.50 · e 42.77 ± 0.06 · e + BERT top-2 44.92 ± 0.22. Full tables, per-seed gaps and cost: [m3_results.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/results/m3_results.md).

![Training curves](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/results/figures/training_curves_m3.png)

## Comparison and Discussion
- The image adds +4.7 points over the question alone (d vs b, val), mostly on open ("other") questions; text-only is far above image-only because of language priors.
- **H3 not supported:** attention fusion e is 1.12 below concatenation d on val (1.93 on test), with the same sign on all seeds. e and e0 are indistinguishable (+0.04), so the cause is the product fusion, not attention (e0 − d = −1.15). The product is better on counting and worse on "other".
- **H4 not supported:** soft-score BCE and cross-entropy show no clear effect.
- The most effective change is adapting the question encoder: fine-tuning the top 2 BERT layers gives +2.15 on val (+2.99 on test) over e, and +1.0 over d, the best result; the comparison is not like for like because d has frozen encoders.
- **Post-hoc tuning (exploratory, [protocol](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/M3_POSTHOC.md) committed before the runs):** d, e and e + cross-entropy got the same grid (learning rate {1e-4, 3e-4, 1e-3} × dropout {0.3, 0.5}, 40 epochs, seed 261, validation only). Tuned d 44.15 ± 0.28 vs tuned e 42.83 ± 0.54 on val (−1.33, all seeds); on test 43.55 vs 40.71. The pre-registered verdicts do not change: H3 and H4 remain unsupported (tuned BCE vs CE: +0.22 on val, no clear effect). Tuning moved no model by more than 0.6 points. Limits: the best settings sit on the edge of the grid and no second round was run.
- Not concluded: other attention designs or schedules, or a concat model with fine-tuned BERT, were not run; three seeds measure training noise only.

## Error Analysis
Model e makes about 2,650 errors on the 5,265 validation questions: answers outside the vocabulary 24.6% of errors, other object/scene/attribute 25.2%, yes/no 18.7%, counting 12.3% (36% of these off by one), colour 10.2% (black, brown and blue confused with "white"), annotator disagreement 8.9%. Each group has examples, a hypothesised cause and an improvement idea in the [report](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/CHOCO_A3_Report.pdf) (Sec. 3.6). **Support vs conflict:** against text only, the image corrects 580–636 questions and breaks 426–471 per seed; against d, e is right where d is wrong on about 380 questions and wrong where d is right on about 435. Attention maps and examples: [analysis_m3.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/results/analysis_m3.md).

## Ablation Study
Changes on model e (val, mean of 3 seeds): hard cross-entropy 42.64 (−0.13, no clear effect); K = 1000 42.68 (−0.08; oracle 88.54 → 89.54); BERT top-2 fine-tuned 44.92 (+2.15, all seeds). Modality zeroed at test time: without the image d falls to 36.56 and e to 32.16; without the question they collapse (12.57 and 9.01).

## Compute-Cost Analysis
Heads on cached features, RTX 4050 laptop: d 0.45 s/epoch (3.7 M parameters), e 3.78 s/epoch (7.6 M), e + BERT top-2 30.6 s/epoch (21.8 M trainable). Inference on val: d 1.17 M questions/s, e 30 k/s, e + BERT 2.6 k/s. The 15 M3 runs took about 50 minutes of GPU time. Grid features: 3.0 GB, extracted in 32 s.

## Limitations and Conclusion
Frozen ImageNet and BERT features (except one ablation), a 7×7 grid without object-level information, one fixed hyperparameter set in the pre-registered runs and a small post-hoc grid, three seeds, 15,000 images, and 12.4% of validation questions with an unreachable answer. Conclusion: language priors give most of the accuracy, the image adds a consistent +4.7, question-guided attention did not beat concatenation in this setup, and adapting the question encoder helped most (44.04 test).

## Links
- Dataset proposal: [GitHub](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/PROPOSAL.md)
- Source code: [GitHub](https://github.com/tapstoptap/deep-learning-261/tree/main/assignment3)
- Final report (PDF): [CHOCO_A3_Report.pdf](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/CHOCO_A3_Report.pdf)
- Slides (PDF): [CHOCO_A3_Slides.pdf](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/CHOCO_A3_Slides.pdf)
- Post-hoc tuning protocol: [M3_POSTHOC.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/M3_POSTHOC.md), results [posthoc_results.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/results/posthoc_results.md)
- M3 design (pre-registered): [M3_DESIGN.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/M3_DESIGN.md); earlier draft: [M2_DRAFT.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/report/M2_DRAFT.md)
- Reproduction instructions: [README.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/README.md)
- Checkpoints: [CHECKPOINTS.md](https://github.com/tapstoptap/deep-learning-261/blob/main/assignment3/CHECKPOINTS.md) (release assets, SHA-256 hashes, commands)
- YouTube presentation video: [https://youtu.be/Xk3MhGZ30Co](https://youtu.be/Xk3MhGZ30Co)

## AI Usage Disclosure (Assignment 3)
AI assistance (Claude Opus 5.5 and Claude Sonnet 5.5 via Claude Code) was used under the student's direction to plan, implement, run and draft the M3 experiments (including the post-hoc tuning the student requested), report, slides and this page. See [AI_USAGE.md](https://github.com/tapstoptap/deep-learning-261/blob/main/AI_USAGE.md) for the full log (entries #10–#17).

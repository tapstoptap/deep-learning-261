# Assignment 3 — Multimodal Deep Learning

## Task
Visual question answering on a VQA v2 subset, framed as classification over the 771 most frequent train answers.

## Documents
- Assignment page: https://tapstoptap.github.io/deep-learning-261/assignment3
- M1 proposal: [PROPOSAL.md](PROPOSAL.md). Approval status: no formal decision received.
- M2 draft: [report/M2_DRAFT.md](report/M2_DRAFT.md)
- M3 design (hypotheses and decision rule, fixed before training): [report/M3_DESIGN.md](report/M3_DESIGN.md)
- M3 final report and slides: [report/CHOCO_A3_Report.pdf](report/CHOCO_A3_Report.pdf), [report/CHOCO_A3_Slides.pdf](report/CHOCO_A3_Slides.pdf) (LaTeX sources in `report/final/`)
- Results: [results/m3_results.md](results/m3_results.md), [results/analysis_m3.md](results/analysis_m3.md)
- Checkpoints: [CHECKPOINTS.md](CHECKPOINTS.md)

## Setup
Python 3.14 with the packages in `eda/requirements-eda.txt`, plus torch, torchvision, transformers and pyyaml (versions in the M2 draft, Sec. 7).

## Data preparation
Download VQA v2 and the subset images into `eda/data/vqa_v2/` as described in `eda/PHASE3_GUIDE.md`. Split id lists are in `splits/`.

```bash
python src/extract_features.py     # pooled ResNet-50 + BERT [CLS]
python src/extract_grid.py         # 7x7x2048 grid for model e (3.0 GB, gitignored)
```

## Train
```bash
python src/train.py --config configs/unimodal_a.yaml     # image only
python src/train.py --config configs/unimodal_b.yaml     # question only
python src/train.py --config configs/fusion_simple.yaml  # concat fusion
python src/train.py --config configs/fusion_improved.yaml   # e: question-guided attention
# ablations on e: abl_e_nogrid_attn (e0), abl_e_ce, abl_e_k1000, abl_e_bert_ft2
```

## Evaluate
```bash
python src/evaluate.py --split val
python src/evaluate.py --split test   # once per final checkpoint
python src/report_tables.py
python src/plot_curves.py

# M3
python src/evaluate_m3.py --split val
python src/evaluate_m3.py --split test   # once
python src/report_tables_m3.py
python src/analysis.py
python src/plot_curves.py --m3
```

## Checkpoints
Not stored in git. All 24 checkpoints (models a–d from M2 and the M3 models e, e0 and the three ablations, seeds 261–263), their sha256 hashes and the commands that reproduce them are in [CHECKPOINTS.md](CHECKPOINTS.md); the files are release assets on tag `a3-m3`.

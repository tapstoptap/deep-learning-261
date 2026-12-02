# M3 results

All accuracies in %. Trained models: mean ± sample std over seeds 261, 262, 263; models a–d are the M2 runs (unchanged checkpoints).

## Main comparison, val (n = 5,265)

| model | VQA acc | exact match | yes/no | number | other | what color |
|---|---|---|---|---|---|---|
| a: question-type prior | 31.88 | 25.36 | 62.90 | 26.55 | 9.22 | 22.56 |
| c: image only | 25.55 ± 0.20 | 20.70 ± 0.32 | 65.22 ± 0.68 | 0.60 ± 0.07 | 1.52 ± 0.19 | 0.11 ± 0.15 |
| b: text only | 39.19 ± 0.20 | 30.90 ± 0.31 | 66.06 ± 0.15 | 28.62 ± 1.48 | 21.19 ± 0.20 | 27.62 ± 0.79 |
| d: concat fusion | 43.88 ± 0.24 | 35.11 ± 0.38 | 66.71 ± 0.18 | 27.72 ± 0.53 | 30.56 ± 0.46 | 34.61 ± 0.66 |
| e0: product fusion, mean grid | 42.73 ± 0.50 | 34.33 ± 0.63 | 65.94 ± 0.04 | 31.64 ± 1.14 | 27.71 ± 1.31 | 30.74 ± 2.38 |
| e: attention fusion | 42.77 ± 0.06 | 34.59 ± 0.35 | 67.34 ± 0.89 | 31.48 ± 0.39 | 26.75 ± 0.71 | 30.67 ± 2.40 |

## Ablations, val

| configuration | K | oracle | VQA acc | yes/no | number | other | what color | % of oracle |
|---|---|---|---|---|---|---|---|---|
| e: attention fusion (reference) | 771 | 88.54 | 42.77 ± 0.06 | 67.34 ± 0.89 | 31.48 ± 0.39 | 26.75 ± 0.71 | 30.67 ± 2.40 | 48.3 |
| e + hard cross-entropy | 771 | 88.54 | 42.64 ± 0.59 | 65.95 ± 0.79 | 29.89 ± 1.41 | 28.00 ± 0.38 | 32.15 ± 1.98 | 48.2 |
| e + K = 1000 | 1000 | 89.54 | 42.68 ± 0.48 | 66.43 ± 0.96 | 29.13 ± 1.52 | 27.93 ± 0.22 | 31.99 ± 1.05 | 47.7 |
| e + BERT top-2 fine-tuned | 771 | 88.54 | 44.92 ± 0.22 | 65.42 ± 0.72 | 28.89 ± 1.17 | 33.36 ± 0.58 | 38.44 ± 1.97 | 50.7 |

## Modality zeroed at test time, val

| input | VQA acc | yes/no | number | other | what color |
|---|---|---|---|---|---|
| d, image zeroed | 36.56 ± 0.69 | 65.14 ± 1.41 | 26.63 ± 0.50 | 17.05 ± 0.61 | 27.06 ± 1.36 |
| d, text zeroed | 12.57 ± 4.02 | 23.84 ± 13.45 | 2.33 ± 0.96 | 6.61 ± 2.37 | 0.65 ± 0.86 |
| d, intact | 43.88 ± 0.24 | 66.71 ± 0.18 | 27.72 ± 0.53 | 30.56 ± 0.46 | 34.61 ± 0.66 |
| e, image zeroed | 32.16 ± 0.78 | 62.00 ± 0.18 | 29.26 ± 2.16 | 9.76 ± 1.08 | 21.10 ± 3.86 |
| e, text zeroed | 9.01 ± 11.93 | 19.56 ± 33.58 | 8.45 ± 14.39 | 0.96 ± 0.58 | 0.11 ± 0.04 |
| e, intact | 42.77 ± 0.06 | 67.34 ± 0.89 | 31.48 ± 0.39 | 26.75 ± 0.71 | 30.67 ± 2.40 |
| b: text only (trained) | 39.19 ± 0.20 | 66.06 ± 0.15 | 28.62 ± 1.48 | 21.19 ± 0.20 | 27.62 ± 0.79 |
| c: image only (trained) | 25.55 ± 0.20 | 65.22 ± 0.68 | 0.60 ± 0.07 | 1.52 ± 0.19 | 0.11 ± 0.15 |

## Main comparison, test (n = 26,221)

| model | VQA acc | exact match | yes/no | number | other | what color |
|---|---|---|---|---|---|---|
| a: question-type prior | 31.85 | 25.46 | 63.42 | 26.64 | 9.32 | 24.38 |
| c: image only | 24.29 ± 0.47 | 19.14 ± 0.50 | 62.84 ± 1.30 | 0.41 ± 0.11 | 1.46 ± 0.16 | 0.46 ± 0.29 |
| b: text only | 38.59 ± 0.10 | 30.79 ± 0.23 | 65.43 ± 0.15 | 28.70 ± 0.84 | 20.91 ± 0.36 | 32.07 ± 1.08 |
| d: concat fusion | 42.98 ± 0.22 | 34.79 ± 0.19 | 66.21 ± 0.34 | 28.04 ± 0.24 | 29.37 ± 0.40 | 38.12 ± 0.89 |
| e0: product fusion, mean grid | 41.55 ± 0.27 | 33.55 ± 0.31 | 65.83 ± 0.40 | 28.62 ± 0.83 | 26.61 ± 0.49 | 34.25 ± 0.85 |
| e: attention fusion | 41.05 ± 0.36 | 32.98 ± 0.45 | 65.88 ± 0.19 | 27.68 ± 1.16 | 25.82 ± 0.67 | 33.84 ± 1.39 |

## Ablations, test

| configuration | K | oracle | VQA acc | yes/no | number | other | what color | % of oracle |
|---|---|---|---|---|---|---|---|---|
| e: attention fusion (reference) | 771 | 87.10 | 41.05 ± 0.36 | 65.88 ± 0.19 | 27.68 ± 1.16 | 25.82 ± 0.67 | 33.84 ± 1.39 | 47.1 |
| e + hard cross-entropy | 771 | 87.10 | 41.71 ± 0.29 | 66.25 ± 0.52 | 28.22 ± 1.21 | 26.71 ± 0.07 | 35.47 ± 0.71 | 47.9 |
| e + K = 1000 | 1000 | 88.09 | 41.05 ± 0.08 | 65.81 ± 0.47 | 27.37 ± 0.87 | 25.95 ± 0.33 | 33.21 ± 0.49 | 46.6 |
| e + BERT top-2 fine-tuned | 771 | 87.10 | 44.04 ± 0.05 | 65.98 ± 0.19 | 26.93 ± 1.03 | 32.00 ± 0.33 | 40.12 ± 2.32 | 50.6 |

## Modality zeroed at test time, test

| input | VQA acc | yes/no | number | other | what color |
|---|---|---|---|---|---|
| d, image zeroed | 36.14 ± 0.65 | 65.12 ± 0.78 | 25.92 ± 0.60 | 16.92 ± 0.80 | 31.26 ± 0.58 |
| d, text zeroed | 12.36 ± 3.66 | 23.45 ± 12.69 | 2.03 ± 0.16 | 6.72 ± 2.25 | 1.09 ± 0.28 |
| d, intact | 42.98 ± 0.22 | 66.21 ± 0.34 | 28.04 ± 0.24 | 29.37 ± 0.40 | 38.12 ± 0.89 |
| e, image zeroed | 32.12 ± 0.52 | 62.71 ± 0.23 | 27.90 ± 0.58 | 10.08 ± 0.81 | 21.86 ± 4.01 |
| e, text zeroed | 9.11 ± 11.92 | 20.19 ± 34.09 | 8.65 ± 14.67 | 0.85 ± 0.65 | 0.04 ± 0.06 |
| e, intact | 41.05 ± 0.36 | 65.88 ± 0.19 | 27.68 ± 1.16 | 25.82 ± 0.67 | 33.84 ± 1.39 |
| b: text only (trained) | 38.59 ± 0.10 | 65.43 ± 0.15 | 28.70 ± 0.84 | 20.91 ± 0.36 | 32.07 ± 1.08 |
| c: image only (trained) | 24.29 ± 0.47 | 62.84 ± 1.30 | 0.41 ± 0.11 | 1.46 ± 0.16 | 0.46 ± 0.29 |

## Pre-registered criteria applied to val

| comparison (a vs b) | mean a − b | per seed a − b | same sign | > 2 std | verdict |
|---|---|---|---|---|---|
| H3: e vs d | -1.12 | -1.44, -0.97, -0.94 | yes | yes | b>a |
| A1b: e vs e0 (attention) | +0.04 | -0.24, +0.67, -0.31 | no | no | no clear effect |
| A1b: e0 vs d (product vs concat) | -1.15 | -1.20, -1.64, -0.62 | yes | yes | b>a |
| H4: e (BCE) vs e + CE | +0.13 | +0.11, -0.41, +0.69 | no | no | no clear effect |
| A3: e + K=1000 vs e | -0.08 | +0.40, -0.05, -0.60 | no | no | no clear effect |
| A4: e + BERT top-2 vs e | +2.15 | +2.13, +1.91, +2.41 | yes | yes | a>b |

### Per-seed gaps by answer type (percentage points, first minus second)

| comparison | seed | overall | yes/no | number | other | what color |
|---|---|---|---|---|---|---|
| H3: e vs d | 261 | -1.44 | +0.18 | +3.92 | -4.15 | -4.11 |
| H3: e vs d | 262 | -0.97 | +1.67 | +4.47 | -4.51 | -5.81 |
| H3: e vs d | 263 | -0.94 | +0.06 | +2.90 | -2.76 | -1.89 |
| A1b: e vs e0 (attention) | 261 | -0.24 | +1.09 | -0.13 | -1.30 | -1.87 |
| A1b: e vs e0 (attention) | 262 | +0.67 | +2.43 | -0.96 | -0.25 | -0.15 |
| A1b: e vs e0 (attention) | 263 | -0.31 | +0.68 | +0.60 | -1.34 | +1.83 |
| A1b: e0 vs d (product vs concat) | 261 | -1.20 | -0.91 | +4.05 | -2.85 | -2.24 |
| A1b: e0 vs d (product vs concat) | 262 | -1.64 | -0.76 | +5.42 | -4.26 | -5.66 |
| A1b: e0 vs d (product vs concat) | 263 | -0.62 | -0.63 | +2.30 | -1.42 | -3.72 |
| H4: e (BCE) vs e + CE | 261 | +0.11 | +1.66 | +0.51 | -1.20 | +0.17 |
| H4: e (BCE) vs e + CE | 262 | -0.41 | +1.48 | +1.30 | -2.35 | -6.34 |
| H4: e (BCE) vs e + CE | 263 | +0.69 | +1.05 | +2.97 | -0.20 | +1.74 |
| A3: e + K=1000 vs e | 261 | +0.40 | -0.14 | -0.57 | +1.08 | +2.06 |
| A3: e + K=1000 vs e | 262 | -0.05 | -1.30 | -2.94 | +1.71 | +3.59 |
| A3: e + K=1000 vs e | 263 | -0.60 | -1.28 | -3.55 | +0.73 | -1.70 |
| A4: e + BERT top-2 vs e | 261 | +2.13 | -2.45 | -3.10 | +7.13 | +7.68 |
| A4: e + BERT top-2 vs e | 262 | +1.91 | -2.69 | -3.68 | +7.01 | +8.24 |
| A4: e + BERT top-2 vs e | 263 | +2.41 | -0.61 | -0.98 | +5.68 | +7.38 |

## Hypotheses (val)

- H3: `{"all_seeds_positive": false, "other_gain_exceeds_yes_no_gain_on_every_seed": false, "rule": "b>a", "status": "not supported"}`
- H4: `{"all_seeds_positive": false, "rule": "no clear effect", "status": "not supported"}`
- A3: `{"abs_mean_diff": 0.08357067902883131, "less_than_1_point": true, "oracle_771": 88.54131698608398, "oracle_1000": 89.54225778579712}`

## Training and inference cost

| model | trainable params | total params | s/epoch | train s, 3 seeds | best epoch (261, 262, 263) | inference questions/s (val, bs 1024) |
|---|---|---|---|---|---|---|
| c: image only | 2,892,547 | 2,892,547 | 0.36 | 22 | 20, 4, 16 | 1,579,387 |
| b: text only | 1,579,267 | 1,579,267 | 0.27 | 17 | 19, 18, 20 | 2,548,431 |
| d: concat fusion | 3,680,515 | 3,680,515 | 0.45 | 27 | 20, 17, 9 | 1,166,024 |
| e0: product, mean grid | 4,727,555 | 4,727,555 | 1.37 | 83 | 19, 15, 17 | 68,729 |
| e: attention fusion | 7,614,212 | 7,614,212 | 3.78 | 227 | 16, 11, 17 | 30,025 |
| e + CE | 7,614,212 | 7,614,212 | 3.77 | 226 | 8, 6, 8 | 30,031 |
| e + K = 1000 | 7,848,937 | 7,848,937 | 3.79 | 228 | 15, 18, 20 | 30,064 |
| e + BERT top-2 | 21,789,956 | 117,096,452 | 30.56 | 1834 | 15, 13, 13 | 2,556 |

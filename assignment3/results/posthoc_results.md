# Post-hoc tuning results (exploratory)

Protocol: `report/M3_POSTHOC.md`. Search on seed 261, validation only.

## Search (seed 261, 40 epochs, validation VQA accuracy)
| model | lr | dropout | best val | best epoch |  |
|---|---|---|---|---|---|
| d: concat fusion | 0.0001 | 0.3 | 43.99 | 39 |  |
| d: concat fusion | 0.0001 | 0.5 | 44.47 | 40 | selected |
| d: concat fusion | 0.0003 | 0.3 | 43.69 | 16 |  |
| d: concat fusion | 0.0003 | 0.5 | 44.16 | 32 |  |
| d: concat fusion | 0.001 | 0.3 | 43.59 | 30 |  |
| d: concat fusion | 0.001 | 0.5 | 44.15 | 20 |  |
| e: attention fusion (BCE) | 0.0001 | 0.3 | 41.42 | 30 |  |
| e: attention fusion (BCE) | 0.0001 | 0.5 | 41.53 | 26 |  |
| e: attention fusion (BCE) | 0.0003 | 0.3 | 42.30 | 15 |  |
| e: attention fusion (BCE) | 0.0003 | 0.5 | 42.30 | 15 |  |
| e: attention fusion (BCE) | 0.001 | 0.3 | 43.02 | 15 | selected |
| e: attention fusion (BCE) | 0.001 | 0.5 | 42.96 | 23 |  |
| e + hard cross-entropy | 0.0001 | 0.3 | 40.95 | 12 |  |
| e + hard cross-entropy | 0.0001 | 0.5 | 41.53 | 12 |  |
| e + hard cross-entropy | 0.0003 | 0.3 | 42.02 | 6 |  |
| e + hard cross-entropy | 0.0003 | 0.5 | 42.46 | 9 |  |
| e + hard cross-entropy | 0.001 | 0.3 | 43.08 | 5 | selected |
| e + hard cross-entropy | 0.001 | 0.5 | 42.60 | 8 |  |

## Tuned vs untuned, val
| model | VQA acc | yes/no | number | other | what color |
|---|---|---|---|---|---|
| d: concat fusion, untuned (20 ep) | 43.88 ± 0.24 | 66.71 ± 0.18 | 27.72 ± 0.53 | 30.56 ± 0.46 | 34.61 ± 0.66 |
| d: concat fusion, tuned (40 ep) | 44.15 ± 0.28 | 66.49 ± 0.58 | 28.74 ± 1.05 | 31.00 ± 0.64 | 35.73 ± 0.83 |
| e: attention fusion (BCE), untuned (20 ep) | 42.77 ± 0.06 | 67.34 ± 0.89 | 31.48 ± 0.39 | 26.75 ± 0.71 | 30.67 ± 2.40 |
| e: attention fusion (BCE), tuned (40 ep) | 42.83 ± 0.54 | 66.89 ± 0.59 | 29.57 ± 1.72 | 27.74 ± 0.88 | 32.34 ± 2.27 |
| e + hard cross-entropy, untuned (20 ep) | 42.64 ± 0.59 | 65.95 ± 0.79 | 29.89 ± 1.41 | 28.00 ± 0.38 | 32.15 ± 1.98 |
| e + hard cross-entropy, tuned (40 ep) | 42.61 ± 0.45 | 66.55 ± 0.79 | 28.61 ± 2.24 | 27.82 ± 0.79 | 32.01 ± 1.52 |

## Decision rule applied to validation (first minus second)
| comparison | mean diff | per seed | verdict |
|---|---|---|---|
| H3': tuned e vs tuned d | -1.33 | -1.45, -0.81, -1.72 | b>a |
| H4': tuned e (BCE) vs tuned e + CE | +0.22 | -0.07, +0.70, +0.02 | no clear effect |
| tuned d vs untuned d | +0.27 | +0.32, +0.25, +0.24 | no clear effect |
| tuned e vs untuned e | +0.06 | +0.30, +0.41, -0.55 | no clear effect |
| tuned e + CE vs untuned e + CE | -0.03 | +0.48, -0.70, +0.13 | no clear effect |

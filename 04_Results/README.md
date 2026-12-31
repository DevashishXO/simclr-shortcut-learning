# Experimental results

Start with the [three-seed scores](figures/three_seeds/scores.csv), [individual held-out runs](figures/three_seeds/final_runs.csv) and [paired differences by seed](figures/three_seeds/paired_seed_effects_pp.csv). The 18 SimCLR runs and two reference encoders use the same 2,000 held-out strokes.

## How to read the scores

The first two probes each learned from 2,000 training strokes rendered in all ten colors. One predicts digit identity and the other predicts palette identity. A third digit probe learned the original color associations. Its weights stayed fixed during recoloring and grayscale evaluation.

| Views | Temperature | Digit (%) | Palette (%) | Original (%) | Conflict (%) | Gray (%) |
|---|---:|---:|---:|---:|---:|---:|
| Preserved | 0.05 | 90.31 | 99.87 | 99.67 | 11.08 | 24.12 |
| Preserved | 0.2 | 80.72 | 99.91 | 99.82 | 1.60 | 23.38 |
| Preserved | 1.0 | 56.86 | 99.88 | 99.67 | 0.06 | 12.50 |
| Randomized | 0.05 | 95.18 | 73.21 | 94.32 | 92.39 | 92.60 |
| Randomized | 0.2 | 96.21 | 24.67 | 94.70 | 94.50 | 94.50 |
| Randomized | 1.0 | 96.44 | 31.10 | 94.33 | 94.26 | 94.40 |

Each row averages seeds 42, 137 and 271. The last three columns use the third probe. Conflict accuracy averages over nine alternative colors per stroke, giving 18,000 synthetic conflicts. The score file also contains the random and one-epoch supervised references (seed 42), sample standard deviations and the fraction of conflicts where predictions follow the substituted color.

![Predicted digits under conflicting recolorings at temperature 0.2](figures/three_seeds/confusion_tau02.png)

At temperature 0.2 the preserved model followed the substituted color on 96.92% of conflicts, compared with 0.64% for randomized views. High palette accuracy alone cannot establish reliance.

## Evidence and reproduction

| Location | Interpretation |
|---|---|
| [Three-seed figures and tables](figures/three_seeds/) | Main results. Run files use fractions, scores use percentages and paired effects use percentage points. |
| [Development and pilot summaries](summaries/) | Seed-42 comparisons, fixed split indices, bootstrap intervals and t-SNE coordinates. See also [multi-seed development](figures/three_seeds/dev_runs.csv). |
| [Development probes](probes/dev/) and [final predictions](probes/final/) | Fitted linear heads in development folders, metrics, per-stroke predictions and saved feature subsets for final models. |
| [Training records](checkpoints/) | Run settings and training histories. e1 denotes the pilot or a reference, e3 denotes three epochs. The unprefixed run records the interrupted initial schedule. Large encoder and optimizer binaries remain local. |
| [Dataset inspection](EDA/) | Distributions, overlap tests, palette recovery and sample grids. |
| [Seed-42 examples](figures/seed42/) and [t-SNE](figures/tsne_tau02.png) | Illustrations from one training seed. |
| [Timing trial](logs/benchmark.jsonl) | GPU memory and throughput estimates for the batch-size decision. |

The run name `invariant` denotes randomized views. The three-seed sample SD measures training variability on one split. The [paired bootstrap](summaries/paired_differences.csv) resamples strokes for seed 42 only. The two extra seeds were added after the initial held-out evaluation.

To check the main metrics from saved predictions, run `python 03_Code/scripts/presentation.py --all-seeds` from the repository root in a working copy. This regenerates the aggregate files. See the [code guide](../03_Code/) for dependencies.

# When Contrastive Encoders Take the Shortcut: Diagnosing Color Bias in SimCLR on Colored MNIST

**Devashish Nagpal (SM26MTECH14001)**  
Indian Institute of Technology Hyderabad · Foundations of Machine Learning · December 2026

[Report](05_Report/MAIN.pdf) · [Slides](06_Slides/FOML.pdf) · [Results](04_Results/) · [Reproduction guide](03_Code/)

Every training 3 was purple and every 7 was red. If a classifier calls a red 3 a 7, what did it learn from the handwriting? I studied whether contrastive temperature changes how readily a frozen SimCLR encoder reveals digit identity and foreground color.

![Digit accuracy at three temperatures with preserved and independently randomized colors](04_Results/figures/three_seeds/digit_temperature.png)

Raising temperature from 0.05 to 1.0 reduced digit decoding by **33.45 percentage points** when the two views shared color. With independently randomized colors it rose by **1.26 points**. These are paired means over three training seeds on one fixed split.

I measured shortcut reliance separately. At temperature 0.2, a digit classifier fitted on the original color associations reached 99.82% accuracy on familiar colors and 1.60% on conflicting colors after color-preserving pretraining. After randomized pretraining those scores were 94.70% and 94.50%. Each comparison holds the classifier and handwriting fixed.

## Repository guide

| Folder | Contents |
|---|---|
| [Literature](01_Literature/) | Eight papers, source links and BibTeX |
| [Dataset](02_Dataset/) | Download link, file verification and split protocol |
| [Code](03_Code/) | Python modules, scripts, configurations, tests and commands |
| [Results](04_Results/) | Scores, figures, run histories, fitted probes and individual predictions |
| [Report](05_Report/) | Six-page IEEE paper and LaTeX source |
| [Slides](06_Slides/) | Twelve slides in PDF and editable PowerPoint |

The study covers 18 three-epoch SimCLR runs and two single-seed references. The additional seeds were selected after evaluating seed 42 and used the same held-out strokes. The findings concern early training on a perfectly color-correlated dataset with synthetic conflicts. The [results guide](04_Results/) explains the metrics and uncertainty.

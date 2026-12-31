# SimCLR on Colored MNIST

Run commands from the project root in Windows PowerShell. The data file is `colored_mnist_data.pt` in the root. See [the dataset guide](../02_Dataset/) for its hash, the safe loader and palette recovery. The analysis uses the saved predictions directly. The GPU is needed for training and feature extraction.

| Folder | Contents |
|---|---|
| [src](src/) | Palette extraction, dataset preparation, augmentations, ResNet-18, NT-Xent and plotting utilities |
| [scripts](scripts/) | Audit, benchmark, training, probing, statistical analysis and publication figures |
| [configs](configs/) | Dependencies, pilot settings and three-seed replication plan |
| [tests](tests/) | Regression checks against the saved audit |

## Environment

The original runs used Windows 11, Python 3.12.4 and an RTX 3050 Laptop GPU (6 GiB). To create a clean reproduction environment on a CUDA-capable computer, run these commands in a fresh copy.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r 03_Code/configs/analysis-requirements.txt
& $py -m pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
```

## Check the main results without training

With the analysis dependencies installed, run the following in a working copy. This checks the saved predictions against the metrics and rebuilds the [three-seed results](../04_Results/figures/three_seeds/). It requires neither the image archive nor GPU inference.

~~~powershell
& $py 03_Code/scripts/presentation.py --all-seeds
~~~

## Other analyses

The first three commands use saved outputs. The example renderer also needs the original dataset. These commands write to the results tree.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py 03_Code/scripts/results.py
& $py 03_Code/scripts/embedding.py
& $py 03_Code/scripts/presentation.py
& $py 03_Code/scripts/examples.py
```

- `results.py` summarizes the seed-42 pilot and final runs. Its 3,000 paired bootstrap draws resample handwriting instances with all recolorings kept together. The intervals condition on fitted models.
- `embedding.py` plots two independent t-SNE maps at temperature 0.2. Compare digit and palette groupings within each map. The axes have no shared scale between maps.
- `presentation.py` checks paired sample IDs, targets and counts against raw predictions. It exports PDF and 300 DPI PNG figures, source CSVs and an IEEE two-column table fragment under `04_Results/figures/seed42`. Use the all-seeds command above for `04_Results/figures/three_seeds`.
- `examples.py` renders the first evaluated instance of each illustrated digit (0, 3, 8) at temperature 0.2, seed 42. The middle image uses the color associated with digit 7. Predictions are read from disk. Original indices and predicted classes are in `prediction_examples.csv`.

## Reproduce training in a fresh copy

Training requires Windows and a CUDA GPU for the full replication queue. Use an empty 04_Results directory in a separate copy. Training can take hours. The scripts reuse completed work in existing result directories. Keep the original results, and use a clean working copy to reproduce from scratch. Create the expected output folders first. The archive audit creates the palette metadata used by the reporting scripts.

```powershell
$py = '.\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force -Path 04_Results/logs,04_Results/checkpoints,04_Results/summaries,04_Results/figures
& $py 03_Code/scripts/audit.py
& $py 03_Code/scripts/train.py
$pilot = Get-ChildItem 04_Results/checkpoints -Directory -Filter 'e1_s42_*' | Select-Object -ExpandProperty Name
& $py 03_Code/scripts/probe.py @pilot
& $py 03_Code/scripts/train.py --extend
$models = Get-ChildItem 04_Results/checkpoints -Directory -Filter 'e3_s42_*' | Select-Object -ExpandProperty Name
& $py 03_Code/scripts/probe.py @models
& $py 03_Code/scripts/probe.py --final @models e1_s42_random e1_s42_supervised
```

Wait for each command to finish successfully. The original pilot has a 50-minute queue limit. On slower hardware rerun the pilot command to resume completed epochs. The original preserve 0.05 pilot came from a saved first epoch of an interrupted longer run. Its full checkpoint matched the pilot weights and learning rate. A fresh reproduction trains this first epoch directly. The extension restores model, optimizer and mixed-precision scaler, then completes two cosine-decay epochs. Each epoch uses 421 full batches of 128 source digits. Fixed seeds coordinate data order and transformations. Hardware and library differences can affect floating-point results.

## Fixed replication

`replicate.py` alone lists the planned runs. The explicit execution mode is `replicate.py --run`. It reads the primary settings and replication plan, trains the six SimCLR conditions for each additional seed, scores development then held-out data and builds the three-seed reports. Rerunning the same command resumes from saved epoch boundaries and skips completed models and metrics. The last success line ends with `Replication complete`. A Windows process lock prevents two replication queues from running concurrently.

Seed 42 was analyzed before adding 137 and 271. All use the same three-epoch schedule and split seed 2026. Each additional seed starts from fresh random weights. Only SimCLR varies across seeds. Random features and the one-epoch supervised encoder are fixed single-run references. The aggregate uses the arithmetic mean and sample SD across runs. Compare temperature endpoints within each seed. The same 2,000 evaluation strokes recur across seeds.

## Reading the results

- The two decorrelated probes each use 2,000 training strokes crossed with all ten palette entries. The aligned digit probe uses the original color for each training stroke. All probes use frozen encoder features, with standardization fitted on their training inputs. Final evaluation reloads those fitted heads.
- A prediction file contains source indices, digit labels, original colors, two-dimensional arrays of predictions indexed by stroke and palette ID, and grayscale predictions. For conflicts, exclude the original color and score the other nine. Cue match means the prediction equals the training digit associated with the new color.
- Run-level CSV files contain fractions. The display table uses percentages. Paired differences use percentage points. The endpoint contrast subtracts the low-temperature score from the high-temperature score. Single-run references have no between-seed SD.

## Report and presentation

For the report, compile `MAIN.tex` inside `05_Report` with Tectonic 0.17.0 or a standard LaTeX and BibTeX installation with IEEEtran.bst. All five figure PDFs are included. To regenerate the compact plots, run `paper_plots.py` after the reporting scripts. The report table groups the same scores by probe type and shows sample SD in parentheses.

Install the optional slide dependency with `& $py -m pip install python-pptx==1.0.2`. The editable presentation can be rebuilt with `python-pptx==1.0.2` and `slides.py` after the three-seed results and examples exist. PowerPoint exported the supplied slide PDF. The script expects the archive and figure data at their original relative paths.

The saved metrics in the repository can cause completed evaluations to be skipped during training. Keep the original results intact.

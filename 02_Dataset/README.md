# Colored MNIST

[Download the dataset from the original Google Drive folder](https://drive.google.com/drive/folders/1jH9NVWgvYq6dLWRjKNml1SYsfL5vCNxf?usp=sharing)

Save `colored_mnist_data.pt` at the repository root beside `03_Code`. This specific ten-class archive determines all saved sample indices. Other Colored MNIST variants can use different labels, correlations and ordering. The archive is hosted separately.

| File check | Expected value |
|---|---|
| Size | 983,682,177 bytes |
| SHA-256 | `312af08b949eb45c6cd03a057f90ea54ccc7d02bf2dfd8987604e0acf138c013` |

From the project root in PowerShell, run `Get-FileHash .\colored_mnist_data.pt -Algorithm SHA256`. The [loader](../03_Code/src/experiment.py) reads tensors on CPU with `weights_only=True`.

| Key | Entries | Use |
|---|---:|---|
| train | 60,000 | 54,000 for fitting and 6,000 for internal development |
| val | 10,000 | Original held-out colors |
| test | 10,000 | Grayscale versions of the same held-out strokes |

Each split contains float32 RGB images of shape N × 3 × 32 × 32 and int64 digit labels. Validation and test match at every stroke index after foreground recovery. I held them out together, selected 2,000 paired strokes for final evaluation and kept every rendering of each stroke in its own partition. Split seed 2026 fixes the indices.

## Reconstructing color

The archive has no color labels. After rescaling pixels with (x + 1) / 2, the channel maxima identify ten foreground vectors. The [palette routine](../03_Code/src/palette.py) uses training pixels without digit labels. Brightness distinguishes two pairs that would merge under unit-peak normalization. Each digit has exactly one original color.

![Original, grayscale, recovered and synthetically recolored digits](../04_Results/EDA/palette_pairs.png)

See the [palette](../04_Results/EDA/palette.csv), [split overlap](../04_Results/EDA/overlap.csv) and [audit measurements](../04_Results/EDA/audit.json). The saved predictions support the main quantitative analysis without downloading the dataset.

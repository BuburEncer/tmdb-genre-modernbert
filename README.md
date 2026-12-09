# TMDB Genre Classification with ModernBERT

Final project (UAS) for a Deep Learning course. The model predicts which of 18 genres a movie belongs to, using only its text: title, tagline, overview and keywords. A movie can have several genres, so this is multi-label classification.

- Data: [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata), 4771 movies after preprocessing
- Model: `answerdotai/ModernBERT-base` fine-tuned with 18 sigmoid outputs and BCE loss, with `pos_weight = sqrt(neg/pos)` per genre so rare genres weigh more
- Split: 70/15/15 with iterative stratification, seed 42 (3335 / 729 / 707 movies)
- Per-genre thresholds are tuned on the validation set only; genres with fewer than 25 positive validation examples share one threshold tuned on their pooled predictions

## Results

Test set, 707 movies. The final run is `modernbert-base-v3` from Kaggle kernel version 27, the last row of `results/results.csv`.

| Run | micro-F1 | macro-F1 | samples-F1 | mAP | Epochs trained (best) | GPU |
|---|---|---|---|---|---|---|
| `modernbert-base-v3` (final) | 0.6939 | 0.6594 | 0.6855 | 0.7068 | 7 (5) | Tesla T4 |
| `modernbert-base-v2` | 0.6748 | 0.6150 | 0.6638 | 0.6789 | 8 (6) | Tesla T4 |
| `modernbert-base-v1` | 0.6856 | 0.6439 | 0.6712 | 0.6905 | 7 (5) | Tesla T4 |

v3 adds `pos_weight` to the loss and a shared threshold for the three rare genres (Documentary, War, Western). Both were chosen on the validation set before the test set was touched: validation macro-F1 after threshold tuning went from 0.6307 (v2) to 0.6519 with the shared threshold alone and to 0.6838 with both. Those experiment runs (`modernbert-base-v3-expA`, `-expB`) are in `results/results.csv` with empty test columns and a `val_macro_f1_tuned` value.

v1 used a threshold fallback that still let Western, Documentary and War pick thresholds from 12 to 22 validation movies. v2 fixes that rule. The two runs also trained for a different number of epochs, because training is not fully deterministic on GPU. v2 kept that rule even though its test scores were lower, since choosing a run by its test score would be tuning on the test set. The v2 configuration was run six times with the same model, hyperparameters and seed (kernel versions 10, 13, 17, 19, 20 and 23) while the notebook was cleaned up; test macro-F1 ranged from 0.606 to 0.624 across those runs. Version 23 was the first run with `full_determinism=True`. Per-genre F1, error analysis and limitations are in [`docs/evaluation.md`](docs/evaluation.md) (in Indonesian).

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/eda/` | `01_eda.ipynb` and its Kaggle kernel metadata |
| `notebooks/modernbert/` | `02_modernbert.ipynb` (preprocessing, split, training, evaluation) and its Kaggle kernel metadata |
| `splits/split_v1.json` | Movie ids for each split, committed from the first full run |
| `results/results.csv` | One row per run: test metrics, config, seed, data and split hashes, library versions |
| `docs/` | PRD, design, evaluation report and tickets (in Indonesian) |
| `uas_genre_modernbert.pptx` | Presentation slides (in Indonesian) |

## Running the notebooks on Kaggle

The notebooks run on Kaggle only; there is no local Python package. Each notebook is self-contained and installs its extra packages in its first cell: `transformers>=5,<6` in both, plus `iterative-stratification==0.1.9` in the training notebook. You need the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) with your API token configured. The kernel ids in `kernel-metadata.json` belong to the original author and the kernels are private, so change `id` to your own username before pushing. In the commands below, replace `<username>` with that username.

Push a notebook. Kaggle starts the run right away:

```bash
kaggle kernels push -p notebooks/eda
kaggle kernels push -p notebooks/modernbert
```

Check the status of a run:

```bash
kaggle kernels status <username>/tmdb-genre-modernbert
```

Download the outputs when the status is `complete`:

```bash
kaggle kernels output <username>/tmdb-genre-eda -p outputs/eda
kaggle kernels output <username>/tmdb-genre-modernbert -p outputs/modernbert
```

The EDA run writes its figures to `figures/`. The training run writes `results_row.csv`, `split_v1.json`, `test_predictions.csv` and three figures in `figures/` (training curves, threshold effect, per-genre test F1), and a full run also saves the best model. Copy the row from `results_row.csv` into `results/results.csv` yourself. `outputs/` is gitignored.

The training notebook runs on whichever Kaggle GPU is available (T4 or P100) and logs its name. Set `CONFIG['smoke'] = True` for a quick check on 64 movies per split and 1 epoch before a full run; a smoke run does not save the model.

## Reproducibility

- Hyperparameters live in the `CONFIG` dict in `02_modernbert.ipynb`.
- The notebook rebuilds the split with seed 42 and asserts that its SHA-256 matches `CONFIG['split_sha256']`. That value must equal the hash of the committed split file:

  ```bash
  sha256sum splits/split_v1.json
  ```

- Checks live in `assert` cells. A run passes when every cell finishes and the kernel status is `complete`.
- Training uses `full_determinism=True` (set in `CONFIG`). A rerun on a Tesla T4 reproduced every per-epoch validation number exactly (kernels 23 and 25, and kernels 26 and 27). Earlier runs without it moved test macro-F1 by up to about 0.02. Results can still differ between GPU types.

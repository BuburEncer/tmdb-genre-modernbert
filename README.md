# TMDB Genre Classification with ModernBERT

Final project (UAS) for a Deep Learning course. The model predicts which of 18 genres a movie belongs to, using only its text: title, tagline, overview and keywords. A movie can have several genres, so this is multi-label classification.

**Live demo:** https://guess-the-film-genre.streamlit.app/ (after 12 hours without visitors the app sleeps; click the wake-up button and wait a minute or two)

- Data: [TMDB Movies v11](https://www.kaggle.com/datasets/ibnuqayyim/tmdb-movies-v11) (1,538,765 rows). This Kaggle dataset is private, so the link only works for its owner; the `data_sha256` column in `results/results.csv` pins the exact CSV file. After filtering, 76,689 movies remain: unique `id`, non-empty overview and genres, not adult, `vote_count >= 10`, and the `TV Movie` label dropped
- Model: `answerdotai/ModernBERT-base` fine-tuned with 18 sigmoid outputs and BCE loss, with `pos_weight = sqrt(neg/pos)` per genre so rare genres weigh more
- Split: 70/15/15 with iterative stratification, seed 42 (53,743 / 11,471 / 11,475 movies)
- Per-genre thresholds are tuned on the validation set only

## Results

Test set, 11,475 movies. The final run is `modernbert-base-v11` from Kaggle kernel version 31, the last row of `results/results.csv`.

| Run | micro-F1 | macro-F1 | samples-F1 | mAP | Epochs trained (best) | GPU |
|---|---|---|---|---|---|---|
| `modernbert-base-v11` | 0.6983 | 0.6775 | 0.7079 | 0.7216 | 5 (3) | Tesla T4 |

The full run took about 85 minutes on a T4. Validation loss rises after epoch 2 while validation macro-F1 stays flat around 0.67, so the checkpoint from epoch 3 is used. Earlier rows in `results/results.csv` come from the TMDB 5000 dataset; they use a different test set and are kept only as a log. Per-genre F1, error analysis and limitations are in [`docs/evaluation.md`](docs/evaluation.md) (in Indonesian).

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/eda/` | `01_eda.ipynb` and its Kaggle kernel metadata |
| `notebooks/modernbert/` | `02_modernbert.ipynb` (preprocessing, split, training, evaluation) and its Kaggle kernel metadata |
| `splits/split_v2.json` | Movie ids for each split, committed from the v11 smoke run |
| `results/results.csv` | One row per run: test metrics, config, seed, data and split hashes, library versions |
| `docs/evaluation.md` | Evaluation report (in Indonesian) |
| `demo/` | Streamlit demo, its tests and five example movies |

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

The EDA run writes its figures to `figures/`. The training run writes `results_row.csv`, `split_v2.json`, `test_predictions.csv` and three figures in `figures/` (training curves, threshold effect, per-genre test F1), and a full run also saves the best model. Copy the row from `results_row.csv` into `results/results.csv` yourself. `outputs/` is gitignored.

The training notebook runs on whichever Kaggle GPU is available (T4 or P100) and logs its name. Set `CONFIG['smoke'] = True` for a quick check on 1,024 movies per split and 1 epoch before a full run; a smoke run prints an estimate of the full run time and does not save the model. With `CONFIG['split_sha256'] = None`, only a smoke run is allowed: it writes the split file, which you commit before setting the hash for a full run.

## Running the demo

`demo/` holds a Streamlit app. Type a title, tagline, overview and keywords, or click one of five test-set movies, and it shows the predicted genres and the probability of all 18 genres next to each genre's threshold. It runs on CPU and needs [uv](https://docs.astral.sh/uv/). The same app runs online at https://guess-the-film-genre.streamlit.app/.

```bash
cd demo
uv run streamlit run app.py
```

The app loads the model from `outputs/modernbert/model` when that folder holds all four model files. Otherwise it downloads the same model from the Hugging Face model repo [`BuburEncer/tmdb-genre-modernbert`](https://huggingface.co/BuburEncer/tmdb-genre-modernbert), pinned to the commit of the `modernbert-base-v11` weights (about 600 MB, kept in the Hugging Face cache). Set `MODEL_DIR` to load the model from another folder.

Run the tests with `uv run pytest` inside `demo/`; the model tests are skipped when the model is not downloaded. The model was trained on English text, so an Indonesian synopsis still gets a prediction, but a much less reliable one.

To use the Kaggle output instead, download it from the repository root. `kaggle kernels output` always fetches the latest kernel version, and the demo's thresholds belong to the `modernbert-base-v11` run (kernel version 31), so download it while that is the latest full run:

```bash
kaggle kernels output <username>/tmdb-genre-modernbert -p outputs/modernbert
```

### Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repository with main file `demo/app.py`, and pick Python 3.13 under Advanced settings.
3. Community Cloud installs the packages from `demo/uv.lock`, and the app downloads the model from Hugging Face on its first start.

Free apps sleep after 12 hours without visitors; the next visitor wakes the app with one click. A wake-up or reboot starts with an empty cache, so the first prediction after it waits for the model download again.

## Reproducibility

- Hyperparameters live in the `CONFIG` dict in `02_modernbert.ipynb`.
- The notebook rebuilds the split with seed 42 and asserts that its SHA-256 matches `CONFIG['split_sha256']`. That value must equal the hash of the committed split file:

  ```bash
  sha256sum splits/split_v2.json
  ```

- Checks live in `assert` cells. A run passes when every cell finishes and the kernel status is `complete`.
- Training uses `full_determinism=True` (set in `CONFIG`). On the earlier TMDB 5000 runs, a rerun on a Tesla T4 reproduced every per-epoch validation number exactly. Results can still differ between GPU types.

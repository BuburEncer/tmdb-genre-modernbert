# UAS Deep Learning: TMDB genre classification

Multi-label genre classification (18 genres) on TMDB Movies v11 (Kaggle ibnuqayyim/tmdb-movies-v11, filtered to 76,689 films) with ModernBERT-base.
Docs: docs/PRD.md (what/why), docs/design.md (how), docs/superpowers/specs/ (design spec).

## Stack
- Kaggle notebooks only (any Kaggle GPU for training; the GPU name is logged); no local Python package
- transformers >=5.0,<6 and iterative-stratification 0.1.9 installed in the first notebook cell;
  torch, pandas, scikit-learn, matplotlib, seaborn from the Kaggle image
- Kaggle CLI locally to push and run notebooks

## Commands
- Run EDA: `kaggle kernels push -p notebooks/eda`
- Run training: `kaggle kernels push -p notebooks/modernbert`
- Status: `kaggle kernels status ibnuqayyim/tmdb-genre-modernbert`
- Fetch outputs: `kaggle kernels output ibnuqayyim/tmdb-genre-modernbert -p outputs/`

## Layout
- notebooks/eda/: 01_eda.ipynb + kernel-metadata.json
- notebooks/modernbert/: 02_modernbert.ipynb + kernel-metadata.json
- splits/split_v2.json: split ids from the v11 smoke run (committed)
- results/results.csv: one row per run (metrics, CONFIG, seed, data hash, split hash, lib versions)

## Rules
- Each notebook is self-contained; `kaggle kernels push` uploads only the notebook file.
- Checks live in `assert` cells in the notebooks (no pytest). A run passes when its Kaggle status is complete.
- Hyperparameters live in the `CONFIG` dict in the training notebook. Use `smoke=True` for a quick Kaggle check before a full run.
- Never commit CSVs from data/, checkpoints, model weights or outputs/.
- Seed 42 everywhere. The split hash printed by a run must match splits/split_v2.json.
- Tune thresholds on validation only; touch the test set once per final run.
- Docs in Indonesian, README in English, code/comments/commits in English.

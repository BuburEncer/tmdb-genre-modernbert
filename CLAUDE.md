# UAS Deep Learning: TMDB genre classification

Multi-label genre classification (18 genres) on TMDB Movies v11 (Kaggle ibnuqayyim/tmdb-movies-v11, filtered to 76,689 films) with ModernBERT-base.
Docs: docs/PRD.md (what/why), docs/design.md (how), docs/superpowers/specs/ (design spec).

## Stack
- Kaggle notebooks only (any Kaggle GPU for training; the GPU name is logged); no local Python package
- transformers >=5.0,<6 and iterative-stratification 0.1.9 installed in the first notebook cell;
  torch, pandas, scikit-learn, matplotlib, seaborn from the Kaggle image
- Kaggle CLI locally to push and run notebooks
- demo/: Streamlit app (uv venv in demo/.venv, CPU torch); the only code that runs outside Kaggle.
  Deployed on Streamlit Community Cloud (main file demo/app.py, deps from demo/uv.lock); without a local
  model it downloads the model from the public Hugging Face repo BuburEncer/tmdb-genre-modernbert

## Commands
- Run EDA: `kaggle kernels push -p notebooks/eda`
- Run training: `kaggle kernels push -p notebooks/modernbert`
- Status: `kaggle kernels status ibnuqayyim/tmdb-genre-modernbert`
- Fetch outputs: `kaggle kernels output ibnuqayyim/tmdb-genre-modernbert -p outputs/`
- Demo model (optional, else the Hub copy is used): `kaggle kernels output ibnuqayyim/tmdb-genre-modernbert -p outputs/modernbert` (the latest kernel version must be the v11 full run, kernel 31)
- Update the Hub model: `hf upload BuburEncer/tmdb-genre-modernbert outputs/modernbert/model . --include "config.json" --include "model.safetensors" --include "tokenizer*.json"`,
  then set HF_REVISION in demo/genre_model.py to the new commit (thresholds in results.csv must match the weights)
- Demo: `cd demo && uv run streamlit run app.py`
- Demo tests: `cd demo && uv run pytest`

## Layout
- notebooks/eda/: 01_eda.ipynb + kernel-metadata.json
- notebooks/modernbert/: 02_modernbert.ipynb + kernel-metadata.json
- splits/split_v2.json: split ids from the v11 smoke run (committed)
- results/results.csv: one row per run (metrics, CONFIG, seed, data hash, split hash, lib versions)

## Rules
- Each notebook is self-contained; `kaggle kernels push` uploads only the notebook file.
- Notebook checks live in `assert` cells; a run passes when its Kaggle status is complete. demo/ uses pytest.
- Hyperparameters live in the `CONFIG` dict in the training notebook. Use `smoke=True` for a quick Kaggle check before a full run.
- Never commit CSVs from data/, checkpoints, model weights or outputs/.
- Seed 42 everywhere. The split hash printed by a run must match splits/split_v2.json.
- Tune thresholds on validation only; touch the test set once per final run.
- Docs in Indonesian, README in English, code/comments/commits in English.

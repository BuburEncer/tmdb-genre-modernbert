# UAS Deep Learning: TMDB genre classification

Multi-label genre classification (18 genres) on TMDB 5000 with ModernBERT-base.
Docs: docs/PRD.md (what/why), docs/design.md (how), docs/superpowers/specs/ (design spec).

## Stack
- Python 3.13 locally, Kaggle image Python for training (GPU T4)
- PyTorch >=2.4, transformers >=5.0,<6 (HF Trainer), pandas, scikit-learn,
  iterative-stratification 0.1.9, PyYAML, matplotlib/seaborn, pytest
- Dependencies: pip + requirements.txt

## Commands
- Install: `pip install -r requirements.txt`
- Test: `pytest` (skip slow tokenizer tests: `pytest -m "not slow"`)

## Layout
- src/genre/: data.py, split.py, metrics.py, train_utils.py (all logic lives here)
- configs/: YAML hyperparameters; splits/split_v1.json: committed split indices
- notebooks/: 01_eda.ipynb, 02_modernbert.ipynb (thin: call src/, plot, log)
- results/results.csv: one row per run (metrics, config, seed, data hash, lib versions)
- tests/: pytest, small hand-made fixtures in tests/fixtures/

## Rules
- Raw data lives in data/ (gitignored); never commit CSVs, checkpoints or model weights.
- Seed 42 everywhere; never regenerate splits/split_v1.json once committed.
- Tune thresholds on validation only; touch the test set once per final run.
- Training runs on Kaggle only; local runs are tests and EDA.
- Docs in Indonesian, README in English, code/comments/commits in English.

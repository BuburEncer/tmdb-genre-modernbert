"""Genre prediction helpers for the Streamlit demo. No Streamlit imports here."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 224
RUN_NAME = 'modernbert-base-v11'
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = REPO_ROOT / 'results' / 'results.csv'
DEFAULT_MODEL_DIR = REPO_ROOT / 'outputs' / 'modernbert' / 'model'
MODEL_FILES = ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json']
# Same weights as outputs/modernbert/model, for hosts without the Kaggle outputs
HF_REPO_ID = 'BuburEncer/tmdb-genre-modernbert'
# Hub commit of the modernbert-base-v11 weights; the thresholds in results.csv belong to them
HF_REVISION = 'df4335a3355172c30abefe9ec8e82f247a4392d8'


class ThresholdError(ValueError):
    """Thresholds in results.csv are missing or do not fit the model labels."""


def split_list(text):
    # Comma-separated text -> list of names (same as the training notebook)
    if not isinstance(text, str):
        return []
    return [x.strip() for x in text.split(',') if x.strip()]


def build_text(title, tagline, overview, keywords):
    # Same rule as build_text in 02_modernbert.ipynb
    parts = [title, tagline, overview, ', '.join(split_list(keywords))]
    return '. '.join(p.strip().rstrip('.') for p in parts
                     if isinstance(p, str) and p.strip())


def load_thresholds(labels, results_csv=RESULTS_CSV, run_name=RUN_NAME):
    # Per-genre thresholds tuned on validation, logged by the training notebook
    # Wrap file and format errors so the app shows a threshold error, not a missing-model one
    try:
        with open(results_csv, encoding='utf-8', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['run_name'] == run_name]
        if not rows:
            raise ThresholdError(f'no row with run_name {run_name!r} in {results_csv}')
        thresholds = json.loads(rows[-1]['thresholds'])
    except FileNotFoundError:
        raise ThresholdError(f'{results_csv} not found') from None
    except KeyError as e:
        raise ThresholdError(f'column {e} missing in {results_csv}') from None
    except json.JSONDecodeError as e:
        raise ThresholdError(f'thresholds of {run_name!r} are not valid JSON: {e}') from None
    if set(thresholds) != set(labels):
        diff = sorted(set(thresholds) ^ set(labels))
        raise ThresholdError(f'threshold genres do not match model labels: {diff}')
    return np.array([thresholds[g] for g in labels])


def resolve_model_dir(model_dir, repo_id=HF_REPO_ID, revision=HF_REVISION, download=None):
    # A complete local model wins; otherwise fetch the model files from the Hub
    model_dir = Path(model_dir)
    if all((model_dir / f).exists() for f in MODEL_FILES):
        return model_dir
    try:
        if download is None:
            from huggingface_hub import snapshot_download as download
        return Path(download(repo_id=repo_id, revision=revision, allow_patterns=MODEL_FILES))
    # Hub and network errors are OSError subclasses; other errors are bugs and propagate
    except (ImportError, OSError) as e:
        raise FileNotFoundError(f'model not found in {model_dir} and download from {repo_id} failed: {e}') from e


def pick_genres(probs, thresholds, labels):
    # Same rule as the notebook: p >= threshold
    return [g for g, p, t in zip(labels, probs, thresholds) if p >= t]


class GenreModel:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        model_dir = Path(model_dir)
        if not (model_dir / 'config.json').exists():
            raise FileNotFoundError(f'model not found in {model_dir}')
        # A partial download fails deep inside transformers with unrelated errors
        missing = [f for f in MODEL_FILES if not (model_dir / f).exists()]
        if missing:
            raise FileNotFoundError(f'model files incomplete in {model_dir}, missing: {missing}')
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        id2label = self.model.config.id2label
        self.labels = [id2label[i] for i in range(len(id2label))]
        self.thresholds = load_thresholds(self.labels)

    @torch.no_grad()
    def predict(self, text):
        # Sigmoid per genre: each genre is a yes/no decision
        enc = self.tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
        return torch.sigmoid(self.model(**enc).logits[0]).numpy()

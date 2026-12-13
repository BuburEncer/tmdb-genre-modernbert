"""Genre prediction helpers for the Streamlit demo. No Streamlit imports here."""
from pathlib import Path

MAX_LENGTH = 224
RUN_NAME = 'modernbert-base-v11'
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = REPO_ROOT / 'results' / 'results.csv'
DEFAULT_MODEL_DIR = REPO_ROOT / 'outputs' / 'modernbert' / 'model'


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

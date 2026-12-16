import json
import os
from pathlib import Path

import numpy as np
import pytest

from genre_model import (DEFAULT_MODEL_DIR, HF_REPO_ID, HF_REVISION, MODEL_FILES, REPO_ROOT, GenreModel,
                         ThresholdError, build_text, load_thresholds, pick_genres,
                         resolve_model_dir)

EXAMPLES = json.loads((Path(__file__).parent.parent / 'examples.json').read_text(encoding='utf-8'))
MODEL_DIR = Path(os.environ.get('MODEL_DIR', DEFAULT_MODEL_DIR))
needs_model = pytest.mark.skipif(not (MODEL_DIR / 'config.json').exists(),
                                 reason='model not downloaded')

LABELS = ['Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Documentary',
          'Drama', 'Family', 'Fantasy', 'History', 'Horror', 'Music', 'Mystery',
          'Romance', 'Science Fiction', 'Thriller', 'War', 'Western']


def test_build_text_joins_all_parts():
    text = build_text('Se7en', 'Seven deadly sins.', 'Two detectives hunt a killer.',
                      'serial killer, detective ')
    assert text == 'Se7en. Seven deadly sins. Two detectives hunt a killer. serial killer, detective'


def test_build_text_skips_empty_parts_and_trims():
    assert build_text('Heat', '', '  A thief.  ', '') == 'Heat. A thief'


def test_build_text_cleans_keyword_commas():
    assert build_text('X', '', 'Plot', ' a ,, b ,') == 'X. Plot. a, b'


def test_build_text_accepts_none():
    assert build_text('X', None, 'Plot', None) == 'X. Plot'


def test_load_thresholds_reads_v11_row():
    t = load_thresholds(LABELS)
    assert t.shape == (18,)
    assert ((t >= 0.05) & (t <= 0.95)).all()
    assert t[LABELS.index('Mystery')] == pytest.approx(0.4)
    assert t[LABELS.index('Animation')] == pytest.approx(0.8)


def test_load_thresholds_unknown_run():
    with pytest.raises(ThresholdError, match='no row'):
        load_thresholds(LABELS, run_name='does-not-exist')


def test_load_thresholds_label_mismatch():
    with pytest.raises(ThresholdError, match='do not match'):
        load_thresholds(LABELS[:-1])


def test_load_thresholds_missing_csv(tmp_path):
    with pytest.raises(ThresholdError, match='not found'):
        load_thresholds(LABELS, results_csv=tmp_path / 'results.csv')


def test_load_thresholds_bad_json(tmp_path):
    csv_path = tmp_path / 'results.csv'
    csv_path.write_text('run_name,thresholds\nmodernbert-base-v11,{broken\n', encoding='utf-8')
    with pytest.raises(ThresholdError, match='not valid JSON'):
        load_thresholds(LABELS, results_csv=csv_path)


def test_load_thresholds_missing_column(tmp_path):
    csv_path = tmp_path / 'results.csv'
    csv_path.write_text('run_name\nmodernbert-base-v11\n', encoding='utf-8')
    with pytest.raises(ThresholdError, match='column'):
        load_thresholds(LABELS, results_csv=csv_path)


def test_pick_genres_threshold_is_inclusive():
    probs = np.array([0.5, 0.49, 0.9])
    thresholds = np.array([0.5, 0.5, 0.95])
    assert pick_genres(probs, thresholds, ['a', 'b', 'c']) == ['a']


def test_pick_genres_can_return_nothing():
    assert pick_genres(np.array([0.1, 0.2]), np.array([0.5, 0.5]), ['a', 'b']) == []


def test_examples_are_test_films():
    test_ids = set(json.loads((REPO_ROOT / 'splits' / 'split_v2.json').read_text())['test'])
    assert len(EXAMPLES) == 5
    for ex in EXAMPLES:
        assert ex['id'] in test_ids, ex['title']
        assert ex['overview'].strip() and ex['genres'] and ex['expected_pred']


def test_model_dir_without_model(tmp_path):
    with pytest.raises(FileNotFoundError, match='model not found'):
        GenreModel(tmp_path)


def test_resolve_model_dir_prefers_local(tmp_path):
    for name in MODEL_FILES:
        (tmp_path / name).write_text('{}', encoding='utf-8')

    def download(**kwargs):
        raise AssertionError('Hub must not be called when the model is local')

    assert resolve_model_dir(tmp_path, download=download) == tmp_path


def test_resolve_model_dir_downloads_when_missing(tmp_path):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / 'snapshot')

    assert resolve_model_dir(tmp_path / 'absent', download=download) == tmp_path / 'snapshot'
    # Pinned revision: the Hub weights must stay the v11 run the thresholds belong to
    assert calls == [{'repo_id': HF_REPO_ID, 'revision': HF_REVISION, 'allow_patterns': MODEL_FILES}]


def test_resolve_model_dir_downloads_when_local_is_partial(tmp_path):
    # An interrupted Kaggle download leaves config.json without the weights
    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    snapshot = tmp_path / 'snapshot'
    assert resolve_model_dir(tmp_path, download=lambda **kwargs: str(snapshot)) == snapshot


def test_resolve_model_dir_keeps_programming_errors(tmp_path):
    def download(**kwargs):
        raise TypeError('bad argument')

    with pytest.raises(TypeError):
        resolve_model_dir(tmp_path / 'absent', download=download)


def test_resolve_model_dir_download_failure(tmp_path):
    def download(**kwargs):
        raise OSError('no network')

    with pytest.raises(FileNotFoundError, match='download from .* failed: no network'):
        resolve_model_dir(tmp_path / 'absent', download=download)


@pytest.fixture(scope='module')
def model():
    return GenreModel(MODEL_DIR)


@needs_model
def test_model_labels(model):
    assert model.labels == LABELS
    assert model.thresholds.shape == (18,)


@needs_model
def test_examples_match_kaggle_predictions(model):
    for ex in EXAMPLES:
        text = build_text(ex['title'], ex['tagline'], ex['overview'], ex['keywords'])
        assert pick_genres(model.predict(text), model.thresholds, model.labels) == ex['expected_pred'], ex['title']


@needs_model
def test_long_and_non_english_text(model):
    long_text = 'A detective hunts a killer in a rainy city. ' * 200
    indo = 'Seorang detektif memburu pembunuh berantai di kota yang selalu hujan.'
    for text in (long_text, indo):
        probs = model.predict(text)
        assert probs.shape == (18,)
        assert ((probs >= 0) & (probs <= 1)).all()


@needs_model
def test_model_dir_with_config_only(tmp_path):
    # A partial download: config.json present, weights and tokenizer missing
    (tmp_path / 'config.json').write_text((MODEL_DIR / 'config.json').read_text(encoding='utf-8'), encoding='utf-8')
    with pytest.raises(FileNotFoundError, match='incomplete'):
        GenreModel(tmp_path)

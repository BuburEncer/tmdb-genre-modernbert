import numpy as np
import pytest

from genre_model import build_text, load_thresholds, pick_genres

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
    with pytest.raises(ValueError, match='no row'):
        load_thresholds(LABELS, run_name='does-not-exist')


def test_load_thresholds_label_mismatch():
    with pytest.raises(ValueError, match='do not match'):
        load_thresholds(LABELS[:-1])


def test_pick_genres_threshold_is_inclusive():
    probs = np.array([0.5, 0.49, 0.9])
    thresholds = np.array([0.5, 0.5, 0.95])
    assert pick_genres(probs, thresholds, ['a', 'b', 'c']) == ['a']


def test_pick_genres_can_return_nothing():
    assert pick_genres(np.array([0.1, 0.2]), np.array([0.5, 0.5]), ['a', 'b']) == []

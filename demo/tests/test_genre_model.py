from genre_model import build_text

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

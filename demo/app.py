"""Streamlit demo: guess movie genres with the fine-tuned ModernBERT-base (v11)."""
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from genre_model import (DEFAULT_MODEL_DIR, GenreModel, ThresholdError, build_text, pick_genres,
                         resolve_model_dir)

EXAMPLES = json.loads((Path(__file__).parent / 'examples.json').read_text(encoding='utf-8'))
FIELDS = ['title', 'tagline', 'overview', 'keywords']
DOWNLOAD_CMD = 'kaggle kernels output ibnuqayyim/tmdb-genre-modernbert -p outputs/modernbert'


@st.cache_resource
def load_model(model_dir):
    # Without a local model (e.g. Streamlit Community Cloud) the model comes from the Hub
    return GenreModel(resolve_model_dir(model_dir))


def fill_example(example):
    for field in FIELDS:
        st.session_state[field] = example[field]
    st.session_state['example'] = example
    st.session_state['run'] = True


def clear_example():
    # Typing by hand means the true genres no longer apply
    st.session_state['example'] = None


def prob_chart(labels, probs, thresholds, picked):
    df = pd.DataFrame({
        'genre': labels,
        'probabilitas': probs,
        'threshold': thresholds,
        'ditebak': ['ya' if g in picked else 'tidak' for g in labels],
    })
    order = df.sort_values('probabilitas', ascending=False)['genre'].tolist()
    # labelOverlap=False: show all 18 genre names, Vega hides every other one by default
    y = alt.Y('genre:N', sort=order, title=None, axis=alt.Axis(labelOverlap=False))
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X('probabilitas:Q', scale=alt.Scale(domain=[0, 1]), title='Probabilitas'),
        y=y,
        color=alt.Color('ditebak:N', legend=None,
                        scale=alt.Scale(domain=['ya', 'tidak'], range=['#2a78d6', '#b4b2ab'])),
        tooltip=['genre', alt.Tooltip('probabilitas:Q', format='.2f'), 'threshold'],
    )
    ticks = alt.Chart(df).mark_tick(color='#0b0b0b', thickness=2).encode(
        x=alt.X('threshold:Q', title='Probabilitas'), y=y)
    return (bars + ticks).properties(height=18 * 26)


st.set_page_config(page_title='Tebak Genre Film')
st.title('Tebak genre film')
st.write('ModernBERT-base yang dilatih pada film TMDB Movies v11. '
         'Macro-F1 di data uji: 0.6775.')

model_dir = Path(os.environ.get('MODEL_DIR', DEFAULT_MODEL_DIR))
try:
    model = load_model(str(model_dir))
except FileNotFoundError as e:
    st.error(f'Model tidak ditemukan atau tidak lengkap di `{model_dir}`, dan unduhan dari Hugging Face gagal. '
             f'Cek koneksi internet, atau unduh model dari root repo:\n\n`{DOWNLOAD_CMD}`\n\nDetail: {e}')
    st.stop()
except ThresholdError as e:
    st.error(f'Threshold tidak bisa dipakai (dibaca dari `results/results.csv`): {e}')
    st.stop()

st.subheader('Contoh dari data uji')
for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(example['title'], on_click=fill_example, args=(example,), width='stretch')

st.text_input('Judul', key='title', on_change=clear_example)
st.text_input('Tagline', key='tagline', on_change=clear_example)
st.text_area('Sinopsis (wajib)', key='overview', height=150, on_change=clear_example)
st.text_input('Keywords (opsional, pisahkan dengan koma)', key='keywords', on_change=clear_example,
              help='Boleh dikosongkan. Keywords bisa dilihat di halaman film di themoviedb.org.')

# Predict only on a button or example click; editing a field must not re-run the model
run = st.button('Tebak genre', type='primary') or st.session_state.pop('run', False)

if run:
    values = [st.session_state.get(field, '') for field in FIELDS]
    if not values[2].strip():
        st.warning('Isi sinopsis dulu.')
    else:
        probs = model.predict(build_text(*values))
        picked = pick_genres(probs, model.thresholds, model.labels)
        st.subheader('Hasil')
        if picked:
            st.markdown('**Genre tebakan:** ' + ', '.join(picked))
        else:
            st.info('Tidak ada genre yang melewati threshold.')
        example = st.session_state.get('example')
        if example:
            st.markdown('**Genre asli:** ' + ', '.join(example['genres']))
        st.altair_chart(prob_chart(model.labels, probs, model.thresholds, picked))
        st.caption('Batang biru: genre yang ditebak. Garis hitam: threshold genre itu.')

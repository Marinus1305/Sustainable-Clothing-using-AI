"""Garment upcycling web app (Streamlit). Upload front + back photos of a garment (A4 sheet in each),
get ranked upcycling ideas with reasons, 3D previews, cutting layouts and sewing guides."""
import os
import tempfile
import urllib.request
from pathlib import Path

import streamlit as st

from upcycle import run

HERE = Path(__file__).parent
CKPT = HERE / 'checkpoint_best_ema.pth'

st.set_page_config(page_title='Garment Upcycling Ideas', page_icon='♻️', layout='wide')


def _secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


@st.cache_resource(show_spinner='Downloading the segmentation model (first start only)…')
def get_checkpoint():
    """The 128 MB model is too big for a normal GitHub file: it is attached to a GitHub Release and
    downloaded once. Set CHECKPOINT_URL in the app's secrets (or keep the file next to this script)."""
    if CKPT.exists() and CKPT.stat().st_size > 1_000_000:
        return CKPT
    url = _secret('CHECKPOINT_URL')
    if not url:
        st.error('Model not found. Add CHECKPOINT_URL (link to checkpoint_best_ema.pth) in the app secrets.')
        st.stop()
    tmp = CKPT.with_suffix('.part')
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(CKPT)
    return CKPT


def _save(upload, folder, name):
    p = Path(folder) / f"{name}{Path(upload.name).suffix.lower() or '.jpg'}"
    p.write_bytes(upload.getvalue())
    return p


st.title('♻️ Garment Upcycling Ideas')
st.write('Upload a **front** and **back** photo of the garment lying flat, each with an **A4 sheet** next to it '
         '(for real-world size). The app finds the garment, stains/holes, how much clean fabric there is, '
         'and which items can really be cut from it.')

c1, c2 = st.columns(2)
front_up = c1.file_uploader('Front photo (with A4 sheet)', type=['jpg', 'jpeg', 'png', 'webp'])
back_up = c2.file_uploader('Back photo (optional, with A4 sheet)', type=['jpg', 'jpeg', 'png', 'webp'])
use_example = st.checkbox('Use the test pair instead (synthetic striped top with a stain, a hole and a bleach spot)',
                          value=front_up is None)
s1, s2, s3 = st.columns(3)
skill = s1.selectbox('Sewing skill', ['beginner', 'intermediate', 'advanced'])
stripes = s2.checkbox('Keep stripes/pattern direction', value=True)
n_ideas = s3.slider('Number of ideas', 3, 10, 8)

if st.button('Find upcycling ideas', type='primary'):
    tmp = tempfile.mkdtemp(prefix='uploads_')
    if use_example or front_up is None:
        front, back = HERE / 'examples/front.jpeg', HERE / 'examples/back.jpeg'
    else:
        front = _save(front_up, tmp, 'front')
        back = _save(back_up, tmp, 'back') if back_up else None
    ckpt = get_checkpoint()
    with st.spinner('Segmenting, measuring and checking every idea… (~10–40 s)'):
        st.session_state['result'] = run(front, back, checkpoint=ckpt,
                                         overrides=dict(sewing_skill=skill, respect_stripes=stripes, n_designs=n_ideas))

r = st.session_state.get('result')
if r:
    P, out = r['profile'], r['out_dir']
    st.subheader('What the system sees')
    st.markdown(f"**Garment:** {P['garment_type']} · **fabric:** {P['fabric_kind']} · **look:** {P['fabric_description']}  \n"
                f"**Reusable parts:** {', '.join(P['features']) or 'none'} · **usable fabric:** {P['usable_cm2']} cm² · "
                f"**scale confidence:** {P['scale_confidence']}  \n**Defect spots:** {P['defect_spots']}")
    if not P['back_photo']:
        st.warning('No back photo: the back was assumed to look like the front.')

    st.subheader('Ideas for this garment')
    st.dataframe([dict(rank=s['rank'], idea=s['product'], status=s['status'].replace('_', ' ').lower(),
                       why='; '.join(s['why']), note=s.get('note', '')) for s in r['selected']],
                 hide_index=True, width='stretch')
    if r['mix']:
        st.success(f"Best mix from this one garment: {' + '.join(r['mix']['products'])} → "
                   f"{r['mix']['utilisation_pct']}% of the usable fabric")

    t1, t2, t3, t4, t5 = st.tabs(['3D previews', 'Cutting layouts', 'Usable fabric', 'Sewing guides', 'Download / log'])
    with t1:
        cols = st.columns(4)
        for i, s in enumerate(r['selected']):
            cols[i % 4].image(str(out / s['preview']), caption=f"#{s['rank']} {s['product']}")
    with t2:
        for s in r['selected']:
            st.image(str(out / s['layout_image']), caption=f"#{s['rank']} {s['product']} – cutting layout (front | back)")
        if r['mix']:
            st.image(str(out / 'best_mix_layout.png'), caption='Best mix from one garment')
    with t3:
        st.image(str(out / 'usable_fabric.png'), caption='Green = usable outline, red = defects')
    with t4:
        for s in r['selected']:
            with st.expander(f"#{s['rank']} {s['product']}"):
                st.markdown((out / s['sewing_guide']).read_text(encoding='utf-8'))
    with t5:
        st.download_button('Download all results (ZIP)', r['zip'].read_bytes(), file_name='upcycling_results.zip')
        st.code(r['log'][-6000:])

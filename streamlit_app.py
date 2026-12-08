"""Garment upcycling web app (Streamlit). Upload front + back photos of a garment (A4 sheet in each),
get ranked upcycling ideas with reasons, 3D previews, cutting layouts and sewing guides."""
import hashlib
import importlib.util
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

# Keep the repo folder OFF the import path: a file called profile.py there would otherwise
# hide Python's built-in 'profile' module and break other libraries.
sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != HERE]


def _find(*names):
    """First existing file among names, looked up next to this script and in sub-folders."""
    for n in names:
        for c in (HERE / n, HERE / 'upcycle' / n, HERE / 'examples' / n, HERE / 'model_parts' / n):
            if c.is_file():
                return c
    return None


def _load_pipeline():
    path = _find('pipeline.py', 'upcycle.py')
    if path is None:
        st.error('pipeline.py not found in the repository. Upload pipeline.py next to streamlit_app.py.')
        st.stop()
    spec = importlib.util.spec_from_file_location('upcycle_pipeline', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run


run = _load_pipeline()
EX_FRONT = _find('example_front.jpeg', 'front.jpeg')
EX_BACK = _find('example_back.jpeg', 'back.jpeg')

st.set_page_config(page_title='Garment Upcycling Ideas', page_icon='♻️', layout='wide')


def _secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


def _writable_dir():
    try:
        t = HERE / '.write_test'
        t.write_text('x')
        t.unlink()
        return HERE
    except OSError:
        return Path(tempfile.gettempdir())


@st.cache_resource(show_spinner='Preparing the segmentation model (first start only)…')
def get_checkpoint():
    """The 128 MB model is too big for one GitHub file, so it is stored as parts
    (checkpoint_best_ema.pth.part_a, part_b, ...) and joined here once."""
    full = _find('checkpoint_best_ema.pth')
    if full and full.stat().st_size > 1_000_000:
        return full
    ckpt = _writable_dir() / 'checkpoint_best_ema.pth'
    if ckpt.exists() and ckpt.stat().st_size > 1_000_000:
        return ckpt
    parts = sorted({p for d in (HERE, HERE / 'model_parts', HERE / 'upcycle')
                    for p in d.glob('checkpoint_best_ema.pth.part_*')}, key=lambda p: p.name)
    if parts:
        tmp = ckpt.with_suffix('.tmp')
        h = hashlib.sha256()
        with open(tmp, 'wb') as dst:
            for p in parts:
                data = p.read_bytes()
                h.update(data)
                dst.write(data)
        sha_file = _find('model_sha256.txt', 'SHA256')
        expected = sha_file.read_text().strip() if sha_file else None
        if (expected and h.hexdigest() != expected) or tmp.stat().st_size < 100_000_000:
            tmp.unlink()
            st.error(f'The model parts are incomplete ({len(parts)} found: {[p.name for p in parts]}). '
                     'Upload ALL checkpoint_best_ema.pth.part_* files (and model_sha256.txt).')
            st.stop()
        tmp.replace(ckpt)
        return ckpt
    url = _secret('CHECKPOINT_URL')
    if not url:
        st.error('Model not found. Upload the checkpoint_best_ema.pth.part_a … part_g files to the repository.')
        st.stop()
    tmp = ckpt.with_suffix('.tmp')
    urllib.request.urlretrieve(url, tmp)
    if zipfile.is_zipfile(tmp):
        with zipfile.ZipFile(tmp) as z:
            name = next(n for n in z.namelist() if n.endswith('.pth'))
            with z.open(name) as src, open(ckpt, 'wb') as dst:
                shutil.copyfileobj(src, dst)
        tmp.unlink()
    else:
        tmp.replace(ckpt)
    return ckpt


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
                          value=front_up is None and EX_FRONT is not None, disabled=EX_FRONT is None)
s1, s2, s3 = st.columns(3)
skill = s1.selectbox('Sewing skill', ['beginner', 'intermediate', 'advanced'])
stripes = s2.checkbox('Keep stripes/pattern direction', value=True)
n_ideas = s3.slider('Number of ideas', 3, 10, 8)

if st.button('Find upcycling ideas', type='primary'):
    tmp = tempfile.mkdtemp(prefix='uploads_')
    if use_example or front_up is None:
        if EX_FRONT is None:
            st.error('Please upload a front photo.')
            st.stop()
        front, back = EX_FRONT, EX_BACK
    else:
        front = _save(front_up, tmp, 'front')
        back = _save(back_up, tmp, 'back') if back_up else None
    ckpt = get_checkpoint()
    with st.spinner('Segmenting, measuring and checking every idea… (~10–40 s)'):
        st.session_state['result'] = run(front, back, checkpoint=ckpt,
                                         overrides=dict(sewing_skill=skill, respect_stripes=stripes, n_designs=n_ideas))

r = st.session_state.get('result')
if r:
    P, out, F = r['profile'], r['out_dir'], r.get('fabric', {})
    st.subheader('What the system sees')
    st.markdown(f"**Garment:** {P['garment_type']} · **fabric:** {P['fabric_kind']} · **look:** {P['fabric_description']}  \n"
                f"**Reusable parts:** {', '.join(P['features']) or 'none'} · **scale confidence:** {P['scale_confidence']}")
    if not P['back_photo']:
        st.warning('No back photo: the back was assumed to look like the front.')

    # ---------------- feasibility in numbers ----------------
    st.subheader('Feasibility – how much fabric there is')
    garment = F.get('garment_cm2')
    defects = F.get('defects_cm2', sum(p['defects_cm2'] for p in P['panels'].values()))
    usable = P['usable_cm2']
    m = st.columns(5)
    m[0].metric('Total garment area', f"{garment:,.0f} cm²" if garment else '–')
    m[1].metric('Usable clean fabric', f"{usable:,.0f} cm²",
                f"{100 * usable / garment:.0f}% of the garment" if garment else None, delta_color='off')
    m[2].metric('Stains / holes', f"{sum(P['defect_spots'].values())} spots", f"{defects:,.0f} cm² avoided", delta_color='off')
    if P['sleeves']:
        m[3].metric('Sleeves', f"{len(P['sleeves'])} × {P['sleeves'][0]['length_cm']:.0f} cm",
                    f"{P['sleeves'][0]['width_flat_cm']:.0f} cm wide (flat)", delta_color='off')
    big = max(P['panels'].values(), key=lambda p: p['largest_clean_rect_cm'][0] * p['largest_clean_rect_cm'][1])
    m[4].metric('Largest clean rectangle', f"{big['largest_clean_rect_cm'][0]:.0f} × {big['largest_clean_rect_cm'][1]:.0f} cm")
    st.dataframe([{'panel': n + (' (assumed)' if p['assumed'] else ''), 'usable cm²': p['usable_cm2'],
                   'defects cm²': p['defects_cm2'], 'stain/hole spots': P['defect_spots'].get(n, 0),
                   'largest clean rectangle (cm)': f"{p['largest_clean_rect_cm'][0]} × {p['largest_clean_rect_cm'][1]}"}
                  for n, p in P['panels'].items()], hide_index=True, width='stretch')

    st.subheader('Ideas for this garment')
    st.dataframe([{'#': s['rank'], 'idea': s['product'], 'status': s['status'].replace('_', ' ').lower(),
                   'fabric needed (cm²)': round(s['fabric_used_cm2']),
                   '% of usable': s['utilisation_pct'], 'left over (cm²)': round(s['waste_cm2']),
                   'copies that fit': s['copies_fit'], 'size margin': f"{s['size_margin']:.2f}×",
                   'score': round(s.get('idea_score', 0)), 'why': '; '.join(s['why'])}
                  for s in r['selected']], hide_index=True, width='stretch',
                 column_config={'% of usable': st.column_config.ProgressColumn('% of usable', min_value=0, max_value=100,
                                                                               format='%.1f%%')})
    if r['mix']:
        mx = r['mix']
        st.success(f"**Best mix from this one garment:** {' + '.join(mx['products'])}  \n"
                   f"uses **{mx['fabric_used_cm2']:,.0f} cm²** of {usable:,.0f} cm² usable "
                   f"(**{mx['utilisation_pct']}%**) · **{mx['waste_cm2']:,.0f} cm²** left over for scrunchies / stuffing")

    t1, t2, t3, t4 = st.tabs(['✂️ Sewing sheets', '3D previews', 'Usable fabric', 'Download / log'])
    with t1:
        st.caption('Each sheet combines the cutting layout on your photos, the numbered pattern pieces to scale '
                   '(with sizes, seam lines and hem placement) and the sewing steps.')
        for s in r['selected']:
            with st.expander(f"#{s['rank']} {s['product']} – {s['fabric_used_cm2']:,.0f} cm² · "
                             f"{s['utilisation_pct']}% of usable fabric", expanded=s['rank'] == 1):
                sheet = out / s.get('sewing_sheet', '')
                if s.get('sewing_sheet') and sheet.exists():
                    st.image(str(sheet), width='stretch')
                    st.download_button('Download this sewing sheet (PNG)', sheet.read_bytes(), file_name=sheet.name,
                                       mime='image/png', key=f"dl_{s['rank']}")
                else:
                    st.image(str(out / s['layout_image']))
                    st.markdown((out / s['sewing_guide']).read_text(encoding='utf-8'))
        if r['mix']:
            st.image(str(out / 'best_mix_layout.png'), caption='Best mix from one garment – all pieces on one layout')
    with t2:
        cols = st.columns(4)
        for i, s in enumerate(r['selected']):
            cols[i % 4].image(str(out / s['preview']), caption=f"#{s['rank']} {s['product']}")
    with t3:
        st.image(str(out / 'usable_fabric.png'), caption='Green = usable outline, red = defects')
    with t4:
        st.download_button('Download all results (ZIP)', r['zip'].read_bytes(), file_name='upcycling_results.zip')
        st.code(r['log'][-6000:])

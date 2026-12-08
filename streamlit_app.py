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

st.set_page_config(page_title='ReDesign', page_icon='♻️', layout='wide', initial_sidebar_state='expanded')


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


from html import escape

st.markdown('''<style>
.stApp {background:#f7f8f3;color:#203c30;}
.block-container {max-width:1320px;padding-top:2rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#e9efe5;}
[data-testid="stSidebar"] .stMarkdown {color:#203c30;}
.hero {background:linear-gradient(120deg,#153e30,#32674f);border-radius:24px;padding:32px 36px;color:#fff;margin-bottom:22px;}
.hero h1 {font-size:clamp(2rem,4vw,3.3rem);color:#fff;margin:8px 0;font-weight:750;letter-spacing:-.045em;}
.hero p {color:#e2eee4;max-width:720px;margin:0;font-size:1.05rem;}
.eyebrow {font-size:.72rem;letter-spacing:.19em;font-weight:700;text-transform:uppercase;color:#bde1c8;}
.steps {display:flex;gap:12px;margin-top:22px;flex-wrap:wrap;}
.steps span {border:1px solid #ffffff44;border-radius:30px;padding:7px 13px;font-size:.82rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px!important;background:#fff;}
[data-testid="stMetric"] {background:#fff;border:1px solid #dce6da;border-radius:16px;padding:16px;}
[data-testid="stMetricValue"] {font-size:1.65rem;color:#214d38;}
.stButton button[kind="primary"] {background:#245c43;border:0;color:white;border-radius:12px;min-height:46px;font-weight:650;}
.stDownloadButton button {border-radius:12px;}
[data-baseweb="tab-list"] {gap:12px;border-bottom:1px solid #d6e2d4;}
[data-baseweb="tab"] {font-weight:600;padding:12px 8px;}
[data-testid="stImage"] img {border-radius:12px;}
.idea-label {font-size:.75rem;font-weight:700;color:#527961;letter-spacing:.08em;text-transform:uppercase;}
.idea-title {font-size:1.22rem;font-weight:750;color:#203c30;margin:6px 0;}
.bar-track {background:#e5ede3;height:8px;border-radius:10px;overflow:hidden;margin:8px 0;}
.bar-fill {background:#498761;height:100%;border-radius:10px;}
.small-note {font-size:.85rem;color:#526a59;}
</style>''', unsafe_allow_html=True)

st.markdown('''<div class="hero"><div class="eyebrow">Circular fashion · AI design studio</div><h1>ReDesign</h1><p>Give your garment a second life. Discover what can be made from the fabric you already own — with practical, defect-aware cutting plans.</p><div class="steps"><span>01 · Upload garment</span><span>02 · Analyse fabric</span><span>03 · Explore new designs</span></div></div>''', unsafe_allow_html=True)

with st.sidebar:
    st.header('Design studio')
    st.caption('01 / Garment input')
    front_up = st.file_uploader('Front photo · with A4 sheet', type=['jpg','jpeg','png','webp'])
    back_up = st.file_uploader('Back photo · optional, with A4 sheet', type=['jpg','jpeg','png','webp'])
    use_example = st.checkbox('Use example garment', value=front_up is None and EX_FRONT is not None, disabled=EX_FRONT is None)
    st.divider()
    st.caption('02 / Design preferences')
    skill = st.selectbox('Sewing skill', ['beginner','intermediate','advanced'])
    stripes = st.checkbox('Keep stripes / pattern direction', value=True)
    n_ideas = st.slider('Number of ideas', 3, 10, 8)
    run_now = st.button('Generate upcycling ideas', type='primary', width='stretch')
    st.caption('Place the garment flat beside an A4 sheet for real-world measurements.')

if run_now:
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
    with st.spinner('Analysing fabric, detecting defects and evaluating designs…'):
        st.session_state['result'] = run(front, back, checkpoint=ckpt, overrides=dict(sewing_skill=skill, respect_stripes=stripes, n_designs=n_ideas))
        st.session_state['analysed_photos'] = (str(front), str(back) if back else None)

r = st.session_state.get('result')

def show_image(path, caption=None):
    if path and Path(path).is_file():
        st.image(str(path), caption=caption, width='stretch')
    else:
        st.caption('Preview unavailable.')

def bar(value):
    v = max(0,min(100,float(value)))
    st.markdown(f'<div class="bar-track"><div class="bar-fill" style="width:{v:.2f}%"></div></div>', unsafe_allow_html=True)

def photos():
    st.subheader('Your garment')
    cols = st.columns(2)
    saved = st.session_state.get('analysed_photos') if r else None
    for i, (label, upload, example) in enumerate([('Front view',front_up,EX_FRONT),('Back view',back_up,EX_BACK)]):
        with cols[i], st.container(border=True):
            st.markdown(f'**{label}**')
            if saved:
                show_image(saved[i])
            elif use_example and example:
                show_image(example)
            elif upload:
                st.image(upload,width='stretch')
            else:
                st.caption('Add a photo in the sidebar.')

if not r:
    photos()
    st.info('Choose your photos or try the example garment, then generate your upcycling ideas.')
else:
    P, out, F = r['profile'], Path(r['out_dir']), r.get('fabric', {})
    garment = F.get('garment_cm2')
    defects = F.get('defects_cm2', sum(p['defects_cm2'] for p in P['panels'].values()))
    usable = P['usable_cm2']
    selected = r['selected']
    mx = r['mix']
    overview, gallery, sewing, fabric, details, export = st.tabs(['Overview','Design gallery','Sewing studio','Fabric analysis','Technical details','Export'])
    with overview:
        st.subheader('Your garment, reimagined')
        cols = st.columns(3)
        cols[0].metric('Reusable fabric',f'{usable:,.0f} cm²',f'{100*usable/garment:.0f}% of garment' if garment else None,delta_color='off')
        cols[1].metric('Design possibilities',len(selected))
        cols[2].metric('Defects detected',f"{sum(P['defect_spots'].values())} spots",f'{defects:,.0f} cm² avoided',delta_color='off')
        if not P['back_photo']:
            st.warning('No back photo: the back was assumed to look like the front.')
        left,right = st.columns([1,1])
        with left, st.container(border=True):
            st.markdown('**Garment intelligence**')
            st.subheader(str(P['garment_type']).title())
            st.write(f"**Material:** {P['fabric_kind']}")
            st.write(f"**Appearance:** {P['fabric_description']}")
            st.write(f"**Reusable parts:** {', '.join(P['features']) or 'None identified'}")
            st.write(f"**Scale confidence:** {P['scale_confidence']}")
            show_image(out/'usable_fabric.png','Green: usable outline · Red: defects')
        with right, st.container(border=True):
            st.markdown('**Top recommendation**')
            if selected:
                s=selected[0]
                st.subheader(s['product'])
                show_image(out/s['preview'])
                st.write(f"**{s['utilisation_pct']}%** of usable fabric · {s['status'].replace('_',' ').title()}")
                bar(s['utilisation_pct'])
                st.caption('Explore the design gallery for all recommendations.')
            else:
                st.caption('No designs returned for this garment.')
        if mx:
            with st.container(border=True):
                st.markdown('**Best multi-product combination**')
                st.subheader(' + '.join(mx['products']))
                a,b,c=st.columns(3)
                a.metric('Fabric utilisation',f"{mx['utilisation_pct']}%")
                b.metric('Fabric used',f"{mx['fabric_used_cm2']:,.0f} cm²")
                c.metric('Leftover fabric',f"{mx['waste_cm2']:,.0f} cm²")
                bar(mx['utilisation_pct'])
                st.caption('Leftovers may be reused for scrunchies or stuffing.')
        with st.expander('View analysed garment photos'):
            photos()
    with gallery:
        st.subheader('Discover your next creation')
        st.caption('Ranked designs based on available fabric and your sewing preferences.')
        for start in range(0,len(selected),3):
            cols=st.columns(3)
            for col,s in zip(cols,selected[start:start+3]):
                with col,st.container(border=True):
                    st.markdown(f'<div class="idea-label">Design {escape(str(s["rank"]))}</div><div class="idea-title">{escape(str(s["product"]))}</div>',unsafe_allow_html=True)
                    show_image(out/s['preview'])
                    st.caption(s['status'].replace('_',' ').title())
                    st.markdown(f"**{s['utilisation_pct']}%** fabric utilisation")
                    bar(s['utilisation_pct'])
                    st.write(f"{s['fabric_used_cm2']:,.0f} cm² needed · {s['copies_fit']} copies fit")
                    with st.expander('Why this design works'):
                        for reason in s['why']:
                            st.write('• '+str(reason))
                        st.write(f"Leftover: {s['waste_cm2']:,.0f} cm² · Size margin: {s['size_margin']:.2f}× · Score: {s.get('idea_score',0):.0f}")
    with sewing:
        st.subheader('From concept to creation')
        st.caption('Cutting layouts, scaled pattern pieces and sewing instructions.')
        if selected:
            idx=st.selectbox('Choose a design',range(len(selected)),format_func=lambda i:f"#{selected[i]['rank']} · {selected[i]['product']}")
            s=selected[idx]
            sheet=out/s.get('sewing_sheet','')
            if s.get('sewing_sheet') and sheet.is_file():
                show_image(sheet)
                st.download_button('Download sewing sheet (PNG)',sheet.read_bytes(),file_name=sheet.name,mime='image/png',key=f"dl_{s['rank']}")
            else:
                show_image(out/s['layout_image'])
                st.markdown((out/s['sewing_guide']).read_text(encoding='utf-8'))
        if mx:
            with st.expander('Best multi-product cutting layout'):
                show_image(out/'best_mix_layout.png')
    with fabric:
        st.subheader('Fabric feasibility')
        a,b=st.columns([1.4,1])
        with a:
            show_image(out/'usable_fabric.png','Green = usable outline · Red = defects')
        with b:
            st.metric('Total garment area',f'{garment:,.0f} cm²' if garment else '—')
            st.metric('Clean fabric',f'{usable:,.0f} cm²')
            if garment:
                bar(100*usable/garment)
            if P['panels']:
                big=max(P['panels'].values(),key=lambda p:p['largest_clean_rect_cm'][0]*p['largest_clean_rect_cm'][1])
                st.metric('Largest clean rectangle',f"{big['largest_clean_rect_cm'][0]:.0f} × {big['largest_clean_rect_cm'][1]:.0f} cm")
            if P['sleeves']:
                st.metric('Sleeves',f"{len(P['sleeves'])} × {P['sleeves'][0]['length_cm']:.0f} cm",f"{P['sleeves'][0]['width_flat_cm']:.0f} cm wide (flat)",delta_color='off')
    with details:
        st.subheader('Detailed measurements')
        with st.expander('Panel-wise measurements',expanded=True):
            st.dataframe([{'panel':n+(' (assumed)' if p['assumed'] else ''),'usable cm²':p['usable_cm2'],'defects cm²':p['defects_cm2'],'stain/hole spots':P['defect_spots'].get(n,0),'largest clean rectangle (cm)':f"{p['largest_clean_rect_cm'][0]} × {p['largest_clean_rect_cm'][1]}"} for n,p in P['panels'].items()],hide_index=True,width='stretch')
        with st.expander('Full design comparison'):
            st.dataframe([{'#':s['rank'],'idea':s['product'],'status':s['status'].replace('_',' ').lower(),'fabric needed (cm²)':round(s['fabric_used_cm2']),'% of usable':s['utilisation_pct'],'left over (cm²)':round(s['waste_cm2']),'copies that fit':s['copies_fit'],'size margin':f"{s['size_margin']:.2f}×",'score':round(s.get('idea_score',0)),'why':'; '.join(s['why'])} for s in selected],hide_index=True,width='stretch',column_config={'% of usable':st.column_config.ProgressColumn('% of usable',min_value=0,max_value=100,format='%.1f%%')})
        with st.expander('System log'):
            st.code(r['log'][-6000:])
    with export:
        st.subheader('Take your designs with you')
        st.write('Download all previews, cutting layouts and supporting files in one package.')
        st.download_button('Download all results (ZIP)',Path(r['zip']).read_bytes(),file_name='upcycling_results.zip',mime='application/zip')

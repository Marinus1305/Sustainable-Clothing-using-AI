"""Garment upcycling web app (Streamlit). Upload front + back photos of a garment (A4 sheet in each),
get ranked upcycling ideas with reasons, 3D previews, cutting layouts and sewing guides."""
import hashlib
from html import escape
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


st.set_page_config(page_title='ReDesign', page_icon='🌿', layout='wide')
run = _load_pipeline()
EX_FRONT = _find('example_front.jpeg', 'front.jpeg')
EX_BACK = _find('example_back.jpeg', 'back.jpeg')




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



# Editorial visual layer — no additional assets or packages required.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,400;0,500;1,400&display=swap');
:root {--paper:#f7f9df;--ink:#19271b;--forest:#172c20;--line:#ccd3b6;--muted:#53634e;}
.stApp,[data-testid="stAppViewContainer"] {background:var(--paper);color:var(--ink);}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1200px;padding:2rem 2.6rem 4rem;}
.stApp p,.stApp label,.stApp button,.stApp input,.stApp [data-testid="stMarkdownContainer"] {font-family:'DM Sans',Arial,sans-serif;}
h1,h2,h3 {font-family:'Playfair Display',Georgia,serif!important;font-weight:400!important;color:var(--ink)!important;letter-spacing:-.035em;}
.stApp p,.stApp label,.stApp [data-testid="stCaptionContainer"] {color:var(--ink);}
.rd-brand {display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);padding:0 0 1rem;margin-bottom:1rem;}
.rd-logo {font:500 32px 'Playfair Display',Georgia,serif;letter-spacing:-1.8px;}.rd-logo i{color:#687e47;}
.rd-kicker {font:600 10px 'DM Sans',sans-serif;letter-spacing:.2em;text-transform:uppercase;}
.rd-hero {background:radial-gradient(ellipse at 10% 0%,#71844d 0%,transparent 48%),radial-gradient(ellipse at 95% 100%,#536237 0%,transparent 45%),linear-gradient(115deg,#101d15,#263e29 60%,#122419);color:#f7f9df;padding:46px 40px;text-align:center;margin-bottom:22px;position:relative;overflow:hidden;}
.rd-hero:before {content:'';position:absolute;inset:0;opacity:.23;background:repeating-linear-gradient(125deg,transparent 0 35px,#9bad72 40px,transparent 75px);filter:blur(18px);pointer-events:none;}
.rd-hero>* {position:relative;}.rd-hero h1{color:#f7f9df!important;font-size:clamp(42px,6vw,76px);line-height:1.02;margin:15px 0;}.rd-hero p{color:#e4e9cb!important;max-width:580px;margin:0 auto;font-size:15px;}
.rd-section {margin:30px 0 12px;border-top:1px solid var(--line);padding-top:19px;}.rd-section h2{font-size:34px;margin:6px 0;}.rd-section p{color:var(--muted);margin:0;font-size:14px;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"][height] {border-color:var(--line);}
[data-testid="stFileUploaderDropzone"] {background:#edf0d6;border:1px dashed #87956e;border-radius:3px;}
[data-testid="stFileUploaderDropzone"] * {color:#233722!important;}
.stButton button[kind="primary"] {background:#192c20;color:#f7f9df;border:1px solid #192c20;border-radius:999px;min-height:54px;font-size:16px;font-weight:600;}
.stButton button[kind="primary"] p {color:#f7f9df!important;}.stButton button[kind="primary"]:hover {background:#354d30;border-color:#354d30;}
.stDownloadButton button,.stButton button[kind="secondary"] {border-radius:999px;border-color:#85916e;background:#f7f9df;color:#192c20;}
[data-testid="stMetric"] {background:#edf1d6;padding:16px;border-top:2px solid #87956e;min-height:105px;}
[data-testid="stMetricValue"] {font-family:'Playfair Display',Georgia,serif;font-size:27px;color:#192c20;}
[data-testid="stMetricLabel"] *,[data-testid="stMetricDelta"] * {color:#40543a!important;}
[data-testid="stExpander"] {border:1px solid var(--line);border-radius:3px;}
[data-testid="stImage"] img {border-radius:2px;}
.rd-mix {background:#192c20;color:#f7f9df;padding:26px 30px;margin:22px 0;}.rd-mix h3{color:#f7f9df!important;font-size:30px;margin:8px 0;}.rd-mix p{color:#e4e9cb!important;}
.rd-rank {font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:#53634e;font-weight:600;}.rd-card-title{font:400 27px 'Playfair Display',Georgia,serif;margin:6px 0;}.rd-bar{height:7px;background:#dce2c3;margin:8px 0 12px;}.rd-bar div{height:100%;background:#627c48;}.rd-footer{border-top:1px solid var(--line);margin-top:40px;padding-top:20px;text-align:center;color:#53634e;font-size:12px;letter-spacing:.08em;}
@media(max-width:650px){.block-container{padding:1rem 1rem 3rem;}.rd-hero{padding:32px 16px;}.rd-brand .rd-kicker{font-size:8px;}}
</style>
<div class="rd-brand"><div class="rd-logo">Re<i>Design</i></div><div class="rd-kicker">The circular fashion studio</div></div>
<div class="rd-hero"><div class="rd-kicker">A second life for every garment</div><h1>Reimagine what<br> <i>you already own.</i></h1><p>Turn pre-loved clothing into something new with AI-powered fabric analysis and practical, personalised upcycling designs.</p></div>
""", unsafe_allow_html=True)

def section(number, title, subtitle):
    st.markdown(f'<div class="rd-section"><div class="rd-kicker">{number}</div><h2>{title}</h2><p>{subtitle}</p></div>', unsafe_allow_html=True)

section('01 / The garment', 'Start with what you have.', 'Lay your garment flat and include an A4 sheet in each photograph for accurate measurements.')
c1, c2 = st.columns(2, gap='medium')
with c1:
    with st.container(border=True):
        st.markdown('### Front view')
        front_up = st.file_uploader('Front photo · with A4 sheet', type=['jpg','jpeg','png','webp'], key='front')
        if front_up: st.image(front_up, width=300)
        else: st.caption('Required for your own garment.')
with c2:
    with st.container(border=True):
        st.markdown('### Back view')
        back_up = st.file_uploader('Back photo · with A4 sheet (optional)', type=['jpg','jpeg','png','webp'], key='back')
        if back_up: st.image(back_up, width=300)
        else: st.caption('Add a back photo for a more accurate analysis.')
use_example = st.checkbox('Explore with the sample garment instead (striped top with a stain, hole and bleach spot)', value=front_up is None and EX_FRONT is not None, disabled=EX_FRONT is None)
if use_example and EX_FRONT:
    with st.expander('View sample photographs'):
        a,b=st.columns(2)
        a.image(str(EX_FRONT),caption='Sample front')
        if EX_BACK: b.image(str(EX_BACK),caption='Sample back')
with st.expander('Personalise your designs · sewing skill, pattern direction and number of ideas'):
    s1,s2,s3=st.columns(3)
    skill=s1.selectbox('Sewing skill',['beginner','intermediate','advanced'])
    stripes=s2.checkbox('Keep stripes/pattern direction',value=True)
    n_ideas=s3.slider('Number of ideas',3,10,8)

if st.button('Upcycle my garment', type='primary', width='stretch'):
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
    with st.spinner('Reading your fabric and exploring feasible new designs…'):
        st.session_state['result'] = run(front, back, checkpoint=ckpt,
                                         overrides=dict(sewing_skill=skill, respect_stripes=stripes, n_designs=n_ideas))

r=st.session_state.get('result')
if r:
    P,out,F=r['profile'],Path(r['out_dir']),r.get('fabric',{})
    usable=P['usable_cm2']
    garment=F.get('garment_cm2')
    defects=F.get('defects_cm2',sum(p['defects_cm2'] for p in P['panels'].values()))
    section('02 / The material','Every piece counts.','See the fabric analysis behind your recommendations.')
    a,b=st.columns([1,1],gap='large')
    with a:
        st.image(str(out/'usable_fabric.png'),caption='Green = usable outline · red = defects',width='stretch')
    with b:
        st.markdown(f"### {P['garment_type']} · {P['fabric_kind']}")
        st.write(P['fabric_description'])
        st.write(f"**Reusable parts:** {', '.join(P['features']) or 'none'}")
        st.write(f"**Scale confidence:** {P['scale_confidence']}")
        if not P['back_photo']: st.warning('No back photo: the back was assumed to look like the front.')
        m=st.columns(2)
        m[0].metric('Total garment area',f'{garment:,.0f} cm²' if garment else '–')
        m[1].metric('Usable clean fabric',f'{usable:,.0f} cm²',f'{100*usable/garment:.0f}% of garment' if garment else None,delta_color='off')
        m=st.columns(2)
        m[0].metric('Stains / holes',f"{sum(P['defect_spots'].values())} spots",f'{defects:,.0f} cm² avoided',delta_color='off')
        big=max(P['panels'].values(),key=lambda p:p['largest_clean_rect_cm'][0]*p['largest_clean_rect_cm'][1])
        m[1].metric('Largest clean rectangle',f"{big['largest_clean_rect_cm'][0]:.0f} × {big['largest_clean_rect_cm'][1]:.0f} cm")
        if P['sleeves']:
            st.metric('Sleeves',f"{len(P['sleeves'])} × {P['sleeves'][0]['length_cm']:.0f} cm",f"{P['sleeves'][0]['width_flat_cm']:.0f} cm wide (flat)",delta_color='off')
    with st.expander('Detailed panel measurements'):
        st.dataframe([{'panel':n+(' (assumed)' if p['assumed'] else ''),'usable cm²':p['usable_cm2'],'defects cm²':p['defects_cm2'],'stain/hole spots':P['defect_spots'].get(n,0),'largest clean rectangle (cm)':f"{p['largest_clean_rect_cm'][0]} × {p['largest_clean_rect_cm'][1]}"} for n,p in P['panels'].items()],hide_index=True,width='stretch')
    section('03 / The making','From idea to something real.','Cutting layouts, numbered pattern pieces, measurements, seam lines, hems and sewing instructions.')
    for s in r['selected']:
        with st.expander(f"{s['rank']:02d}  /  {s['product']} · {s['fabric_used_cm2']:,.0f} cm² · {s['utilisation_pct']}% of usable fabric",expanded=s['rank']==1):
            sheet=out/s.get('sewing_sheet','')
            if s.get('sewing_sheet') and sheet.exists():
                st.image(str(sheet),width='stretch')
                st.download_button('Download sewing sheet (PNG)',sheet.read_bytes(),file_name=sheet.name,mime='image/png',key=f"dl_{s['rank']}")
            else:
                st.image(str(out/s['layout_image']))
                st.markdown((out/s['sewing_guide']).read_text(encoding='utf-8'))
    if r['mix']:
        with st.expander('Best combination · full cutting layout'):
            st.image(str(out/'best_mix_layout.png'),caption='All pieces on one layout')
    section('04 / The collection','Made possible by your fabric.','Explore your ranked designs, with real fabric requirements and feasibility checks.')
    if r['mix']:
        mx=r['mix']
        st.markdown(f"<div class='rd-mix'><div class='rd-kicker'>Best combination · one garment</div><h3>{escape(' + '.join(mx['products']))}</h3><p>{mx['fabric_used_cm2']:,.0f} cm² used of {usable:,.0f} cm² available · {mx['utilisation_pct']}% utilisation · {mx['waste_cm2']:,.0f} cm² remaining for scrunchies / stuffing</p></div>",unsafe_allow_html=True)
    for start in range(0,len(r['selected']),3):
        cols=st.columns(3,gap='medium')
        for col,s in zip(cols,r['selected'][start:start+3]):
            with col:
                with st.container(border=True):
                    st.markdown(f"<div class='rd-rank'>Design {s['rank']:02d} · {escape(s['status'].replace('_',' '))}</div><div class='rd-card-title'>{escape(s['product'])}</div>",unsafe_allow_html=True)
                    st.image(str(out/s['preview']),width='stretch')
                    pct=float(s['utilisation_pct'])
                    st.markdown(f"**{pct:g}% fabric utilisation**")
                    st.markdown(f"<div class='rd-bar'><div style='width:{max(0,min(100,pct))}%'></div></div>",unsafe_allow_html=True)
                    st.write(f"{s['fabric_used_cm2']:,.0f} cm² needed · {s['copies_fit']} copies fit")
                    with st.expander('Why this works'):
                        for reason in s['why']: st.write('• '+str(reason))
                        st.write(f"Remaining: {s['waste_cm2']:,.0f} cm²  ·  Size margin: {s['size_margin']:.2f}×  ·  Score: {round(s.get('idea_score',0))}")
    with st.expander('Compare all designs in detail'):
        st.dataframe([{'#':s['rank'],'idea':s['product'],'status':s['status'].replace('_',' ').lower(),'fabric needed (cm²)':round(s['fabric_used_cm2']),'% of usable':s['utilisation_pct'],'left over (cm²)':round(s['waste_cm2']),'copies that fit':s['copies_fit'],'size margin':f"{s['size_margin']:.2f}×",'score':round(s.get('idea_score',0)),'why':'; '.join(s['why'])} for s in r['selected']],hide_index=True,width='stretch',column_config={'% of usable':st.column_config.ProgressColumn('% of usable',min_value=0,max_value=100,format='%.1f%%')})
    section('05 / Take it with you','Your next creation awaits.','Save your designs, cutting layouts and sewing instructions together.')
    st.download_button('Download all results (ZIP)',Path(r['zip']).read_bytes(),file_name='upcycling_results.zip',width='stretch')
    with st.expander('Technical processing log'):
        st.code(r['log'][-6000:])
st.markdown('<div class="rd-footer">ReDesign &nbsp; / &nbsp; Made for a more circular wardrobe.</div>',unsafe_allow_html=True)

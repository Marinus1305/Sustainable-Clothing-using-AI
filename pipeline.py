"""Run the whole upcycling pipeline (same code as the Kaggle notebook) for one front/back photo pair.

Each stage file (segment.py, previews.py, ...) is one notebook cell; they run in order in a shared namespace,
exactly like a notebook kernel, inside a fresh working folder per request.
"""
import contextlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

STAGES = ['segment', 'previews', 'fabric', 'profile', 'ideas', 'run']
HERE = Path(__file__).resolve().parent


def stage_file(name):
    """Find a stage file in any layout: stages/segment.py, segment.py or stage_segment.py
    (next to this file, in a stages/ or upcycle/stages/ folder)."""
    for d in (HERE / 'stages', HERE, HERE / 'upcycle' / 'stages', HERE.parent / 'stages'):
        for fn in (f'{name}.py', f'stage_{name}.py'):
            if (d / fn).is_file():
                return d / fn
    raise FileNotFoundError(f"Stage file '{name}.py' not found next to pipeline.py. Upload all stage files: "
                            + ', '.join(f'{s}.py' for s in STAGES))
_MODEL_CACHE = {}                      # RF-DETR is loaded once and reused across requests
MAX_SIDE = 2000                        # photos are downscaled to this (scale is measured per photo, so sizes stay correct)


def run(front, back=None, checkpoint='checkpoint_best_ema.pth', overrides=None, workdir=None):
    """front/back: image paths (back optional). Returns a dict with the results and output paths."""
    root = Path(workdir or tempfile.mkdtemp(prefix='upcycle_'))
    seg = root / 'segmentation_run'
    seg.mkdir(parents=True, exist_ok=True)
    views = {'front': Path(front)}
    if back:
        views['back'] = Path(back)
    for view, p in views.items():
        im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)   # keeps RAM low on free hosting
        im.save(seg / f'{view}.jpeg', quality=95)

    ns = dict(__name__='__upcycle__', ROOT=root, SEG=seg, VIEWS=views, CKPT=Path(checkpoint).resolve(),
              USER_OVERRIDES=dict(overrides or {}), _MODEL_CACHE=_MODEL_CACHE, display=lambda *a, **k: None)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        if 'back' not in views:
            print('WARNING: no back photo -> back panel ASSUMED identical to the front.')
        for name in STAGES:
            code = stage_file(name).read_text(encoding='utf-8')
            exec(compile(code, f'stage_{name}', 'exec'), ns)

    out = ns['OUT']
    archive = root / 'upcycling_results.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file():
                z.write(p, arcname=str(p.relative_to(out)))
    try:
        report = json.loads((out / 'feasibility_report.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        report = {}
    return dict(profile=ns['PROFILE'], results=ns['RESULTS'], selected=ns['SELECTED'], mix=ns['MIX'],
                fabric=report.get('fabric', {}), out_dir=out, zip=archive, log=log.getvalue(), workdir=root)


def cleanup(result):
    shutil.rmtree(result['workdir'], ignore_errors=True)

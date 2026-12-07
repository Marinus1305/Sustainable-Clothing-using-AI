# Generated from the notebook cell of the same stage. Runs inside upcycle.pipeline.run().
"""Generate + check every idea for THIS garment, rank them, and write the outputs:
cutting layouts on the front/back photos, sewing guides with the reasons, previews, report JSON.
"""
import json
import time
import numpy as np
import cv2
from PIL import Image, ImageDraw

PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
           (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (127, 127, 127)]


def _panel_base(sh):
    base = sh['rgb']
    up = lambda a: cv2.resize(a.astype(np.uint8), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    im = base.copy()
    im[~up(sh['garment'])] = 235
    im = (im * 0.55 + 255 * 0.45).astype(np.uint8)
    cs = cv2.findContours(up(sh['usable']).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(im, cs, -1, (60, 60, 60), 2)
    im[up(sh['defect'])] = (230, 30, 30)
    return im, up


def draw_layout(r_or_layout, title, path, highlight=None):
    """Front + back panels with usable outline, defects (red) and the placed pieces to scale.
    highlight='sleeves' | 'all' for sleeve-reuse / yarn ideas."""
    layout = r_or_layout if isinstance(r_or_layout, dict) and 'placed' in r_or_layout else None
    g = FABRIC['grid_cm']
    panels = []
    for si, sh in enumerate(FABRIC['sheet_info']):
        im, up = _panel_base(sh)
        ppc = im.shape[1] / sh['usable'].shape[1]
        if highlight:
            hm = up(sh['sleeve_grid'] & sh['garment']) if highlight == 'sleeves' else up(sh['usable'])
            im[hm] = (im[hm] * 0.4 + np.array([44, 160, 44]) * 0.6).astype(np.uint8)
        pil = Image.fromarray(im).convert('RGBA')
        ov = Image.new('RGBA', pil.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        groups = {}
        for pl in (layout['placed'] if layout else []):
            if pl['sheet'] != si:
                continue
            grp = pl['label'].split(':')[0] if ':' in pl['label'] else pl['label'].rstrip('0123456789ab').rstrip('_LR')
            col = PALETTE[groups.setdefault(grp, len(groups)) % len(PALETTE)]
            geom = to_shapely(pl)
            pts = [(x / g * ppc, y / g * ppc) for x, y in geom.exterior.coords]
            d.polygon(pts, fill=col + (150,), outline=col + (255,), width=2)
            inner = geom.buffer(-SA)
            if not inner.is_empty and inner.geom_type == 'Polygon':
                d.line([(x / g * ppc, y / g * ppc) for x, y in inner.exterior.coords], fill=(255, 255, 255, 200), width=1)
            bx = geom.bounds
            d.text((bx[0] / g * ppc + 4, bx[1] / g * ppc + 3), pl['label'].split(':')[-1], fill=(0, 0, 0, 255))
        pil = Image.alpha_composite(pil, ov).convert('RGB')
        ImageDraw.Draw(pil).text((4, pil.height - 14), sh['name'], fill=(0, 0, 0))
        panels.append((pil, ppc))
    W_ = max(420, sum(p.width for p, _ in panels) + 10 * (len(panels) - 1))
    canvas = Image.new('RGB', (W_, max(p.height for p, _ in panels) + 46), (255, 255, 255))
    x = 0
    for p, _ in panels:
        canvas.paste(p, (x, 46))
        x += p.width + 10
    d = ImageDraw.Draw(canvas)
    d.text((6, 4), title, fill=(0, 0, 0))
    bar = 10 / g * panels[0][1]
    d.line((6, 32, 6 + bar, 32), fill=(0, 0, 0), width=3)
    d.text((10 + bar, 25), '10 cm   grey = usable edge, red = defect, white = sewing line, green = reused part', fill=(0, 0, 0))
    canvas.save(path)
    return canvas


def sewing_guide(r):
    idea = IDEAS[r['product_id']]
    lines = [f"# {idea['name']} - {r['status']}", '', f"**Idea:** {idea['pitch']}.",
             '**Why for this garment:** ' + '; '.join(r.get('why', [])) + '.', '',
             f"Scale {r['scale']:.2f}x, seam allowance {SA} cm, skill: {r['skill']}", '', '## Cut list']
    for p in r['spec']['pieces']:
        lines.append(f"- {p['label']}: {p['shape']} {p['cut_bbox_cm'][0]} x {p['cut_bbox_cm'][1]} cm cut "
                     f"(finished {p['finished_cm']})")
    lines += ['', '## Steps'] + [f'{i}. {t}' for i, t in enumerate(idea['steps'], 1)]
    if r['revision_log']:
        lines += ['', '## Design revisions'] + [f'- {l}' for l in r['revision_log']]
    lines += ['', '## Waste report', f"- Fabric used {r['fabric_used_cm2']} cm2 of {r['usable_cm2']} cm2 usable "
              f"({r['utilisation_pct']}%). Offcuts: coasters, scrunchies or cushion stuffing."]
    return '\n'.join(lines)


t0 = time.time()
RESULTS = [score_idea(evaluate(pid)) for pid in PRODUCTS]
SELECTED = select_diverse(RESULTS, USER_INPUT['n_designs'])
MIX = best_mix(RESULTS)
print(f"Checked {len(RESULTS)} ideas in {time.time() - t0:.1f}s for: {PROFILE['fabric_description']} "
      f"{PROFILE['garment_type']} (front{' + back' if PROFILE['back_photo'] else ' only, back ASSUMED'})\n")

RESULTS.sort(key=lambda r: -r.get('idea_score', 0))
print(f"{'idea':22s} {'status':17s} {'mode':6s} {'scale':>5s} {'used':>6s} {'copies':>6s} {'fit':>5s} {'suit':>5s} {'score':>6s}")
for r in RESULTS:
    if r['status'] == 'INFEASIBLE':
        print(f"{r['product']:22s} {r['status']:17s} -> {r['revision_log'][-1] if r['revision_log'] else ''}")
        continue
    print(f"{r['product']:22s} {r['status']:17s} {r['mode']:6s} {r['scale']:5.2f} {r['fabric_used_cm2']:6.0f} "
          f"{r['copies_fit']:6d} {r['fit_score']:5.1f} {r['suitability']:5.2f} {r['idea_score']:6.1f}"
          + (f"   ({r['note']})" if r.get('note') else ''))
    if not r['verification']['ok']:
        print('   WARNING shapely verification:', r['verification'])

patch = get_fabric_patch(SOURCE, avoid=FABRIC.get('defect_full'))
print('\nTOP IDEAS FOR THIS GARMENT')
for i, r in enumerate(SELECTED, 1):
    pid = r['product_id']
    lay_path = OUT / f'idea_{i:02d}_{pid}_layout.png'
    title = f"#{i} {r['product']} - {r['status']} - {r['utilisation_pct']}% of usable fabric"
    if r['mode'] == 'nest':
        draw_layout(r['layout'], title, lay_path)
    else:
        draw_layout({}, title + ' (reuses sleeves)', lay_path,
                    highlight='sleeves' if r['mode'] == 'sleeve' else 'all')
    guide_path = OUT / f'idea_{i:02d}_{pid}_sewing_guide.md'
    guide_path.write_text(sewing_guide(r), encoding='utf-8')
    im, _ = draw_product(pid, patch)
    prev = f'idea_{i:02d}_{pid}.png'
    im.save(OUT / prev)
    r.update(rank=i, preview=prev, layout_image=lay_path.name, sewing_guide=guide_path.name)
    print(f"#{i} {r['product']} (score {r['idea_score']}) - {r['pitch']}")
    print('    why: ' + '; '.join(r['why']))
    for l in r['revision_log']:
        print('    revision: ' + l)

if MIX:
    draw_layout(MIX['layout'], 'Best mix from one garment: ' + ' + '.join(MIX['products']) + f" - {MIX['utilisation_pct']}% used",
                OUT / 'best_mix_layout.png', highlight='sleeves' if MIX['sleeves_reused'] else None)
    print(f"\nBest mix from one garment: {' + '.join(MIX['products'])} -> {MIX['utilisation_pct']}% of usable fabric, "
          f"{MIX['waste_cm2']} cm2 left (offcuts: coasters/scrunchies/stuffing)")

clean = lambda r: {k: v for k, v in r.items() if k != 'layout'}
report = dict(
    method='vision profile -> idea catalogue -> parametric pattern pieces -> raster 2D nesting (0.5 cm) on front+back + Shapely verification -> ranking',
    profile=PROFILE, scale=FABRIC['scale'],
    fabric=dict(source=FABRIC['source'], back_assumed=FABRIC['back_assumed'], garment_cm2=round(FABRIC['garment_area_cm2']),
                defects_cm2=round(FABRIC['defect_area_cm2']), usable_cm2=round(FABRIC['usable_area_cm2'])),
    user_input={k: v for k, v in USER_INPUT.items()},
    top_ideas=[clean(r) for r in SELECTED], all_ideas=[clean(r) for r in RESULTS],
    best_mix=({k: v for k, v in MIX.items() if k != 'layout'} if MIX else None))
(OUT / 'feasibility_report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
print('\nSaved:', OUT / 'feasibility_report.json')

display(Image.open(OUT / 'usable_fabric.png'))
for r in SELECTED:
    print(f"#{r['rank']} {r['product']}")
    lay = Image.open(OUT / r['layout_image'])
    lay.thumbnail((1100, 600))
    display(lay)
    display(Image.open(OUT / r['preview']).resize((300, 300)))
if MIX:
    m = Image.open(OUT / 'best_mix_layout.png')
    m.thumbnail((1100, 600))
    display(m)

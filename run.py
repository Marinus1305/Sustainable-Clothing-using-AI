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


def draw_layout(r_or_layout, title, path, highlight=None, numbers=None):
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
            if numbers and pl['label'] in numbers:                     # numbered like the pattern pieces
                c = geom.centroid
                _badge(d, (c.x / g * ppc, c.y / g * ppc), numbers[pl['label']], r=13)
            else:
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


# ------------------------------ sewing sheet (layout + pattern pieces + steps) ------------------------------
import re
import textwrap
from PIL import ImageFont


def _font(size, bold=False):
    for name in (('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), ('Arial Bold.ttf' if bold else 'Arial.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _base_name(label):
    label = label.split(':')[-1]
    return re.sub(r'(_[LR])?\d*[ab]?$', '', label)


def piece_groups(r):
    """Identical pieces grouped: [(number, base_name, geom(normalised), count, labels, anchor)]."""
    groups = {}
    for pl in r['layout']['placed']:
        key = (_base_name(pl['label']), round(pl['geom'].area))
        g = groups.setdefault(key, dict(name=key[0], geom=pl['geom'], labels=[], anchor=pl.get('anchor'),
                                        finished=pl.get('finished', '')))
        g['labels'].append(pl['label'])
    out = []
    for i, g in enumerate(sorted(groups.values(), key=lambda g: -g['geom'].area), 1):
        g['num'] = i
        out.append(g)
    return out


def _dashed(d, pts, fill, width=2, dash=10, gap=7):
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = max(1e-6, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        n = int(L // (dash + gap)) + 1
        for k in range(n):
            a, b = k * (dash + gap) / L, min(1, (k * (dash + gap) + dash) / L)
            d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=fill, width=width)


def _arrow(d, p0, p1, fill, width=2, head=9):
    d.line([p0, p1], fill=fill, width=width)
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    L = max(1e-6, (vx * vx + vy * vy) ** 0.5)
    ux, uy = vx / L, vy / L
    for (ex, ey), (sx, sy) in (((p1[0], p1[1]), (-ux, -uy)), ((p0[0], p0[1]), (ux, uy))):
        d.polygon([(ex, ey), (ex + sx * head - sy * head * 0.5, ey + sy * head + sx * head * 0.5),
                   (ex + sx * head + sy * head * 0.5, ey + sy * head - sx * head * 0.5)], fill=fill)


def _badge(d, xy, num, r=17):
    x, y = xy
    d.ellipse((x - r, y - r, x + r, y + r), fill=(25, 25, 25), outline=(255, 255, 255), width=2)
    f = _font(int(r * 1.15), bold=True)
    d.text((x, y), str(num), fill=(255, 255, 255), font=f, anchor='mm')


def _wrap(d, xy, text, font, width_px, fill=(30, 30, 30), line_gap=6):
    x, y = xy
    avg = max(6, font.getlength('abcdefghijklmnopqrstuvwxyz') / 26)
    for line in textwrap.wrap(text, max(10, int(width_px / avg))):
        d.text((x, y), line, fill=fill, font=font)
        y += font.size + line_gap
    return y


def draw_sewing_sheet(r, patch, path, Wd=1800):
    idea = IDEAS[r['product_id']]
    M = 40
    ink, sub, accent = (25, 25, 25), (95, 95, 95), (200, 40, 90)
    blocks = []                                    # (height, draw_fn)

    # ---- header + numbers ----
    def header(d, y, canvas):
        d.rectangle((0, y, Wd, y + 120), fill=(32, 34, 40))
        d.text((M, y + 18), f"#{r.get('rank', '')}  {idea['name'].upper()}  —  SEWING SHEET", fill=(255, 255, 255), font=_font(40, True))
        d.text((M, y + 72), f"{r['status'].replace('_', ' ').title()}  ·  skill: {r['skill']}  ·  scale {r['scale']:.2f}x  ·  "
                            f"seam allowance {SA:g} cm included in cut sizes  ·  {PROFILE['fabric_description']}",
               fill=(210, 210, 210), font=_font(22))
    blocks.append((120, header))

    nums = [(f"{r['usable_cm2']:.0f} cm²", 'usable clean fabric (front + back)'),
            (f"{r['fabric_used_cm2']:.0f} cm²", 'this idea needs (incl. seams)'),
            (f"{r['utilisation_pct']:.1f} %", 'of the usable fabric used'),
            (f"{r['waste_cm2']:.0f} cm²", 'left over for other items'),
            (f"{r['copies_fit']}", 'copies fit in this garment'),
            (f"{r['size_margin']:.2f}x", 'size margin (largest scale that fits)')]

    def numbers(d, y, canvas):
        bw = (Wd - 2 * M - 5 * 14) / 6
        for i, (v, lab) in enumerate(nums):
            x = M + i * (bw + 14)
            d.rounded_rectangle((x, y + 18, x + bw, y + 128), radius=14, fill=(244, 244, 246), outline=(220, 220, 225))
            d.text((x + 18, y + 30), v, fill=accent, font=_font(34, True))
            _wrap(d, (x + 18, y + 78), lab, _font(17), bw - 30, fill=sub, line_gap=2)
    blocks.append((146, numbers))

    def section(title):
        def fn(d, y, canvas):
            d.text((M, y + 14), title, fill=ink, font=_font(28, True))
            d.line((M, y + 54, Wd - M, y + 54), fill=(210, 210, 210), width=2)
        return (64, fn)

    # ---- 1. cutting layout ----
    blocks.append(section('1  CUTTING LAYOUT  —  where to cut on the garment'))
    if r['mode'] == 'nest':
        groups = piece_groups(r)
        numbers_map = {lab: g['num'] for g in groups for lab in g['labels']}
        lay = draw_layout(r['layout'], '', OUT / '_tmp_layout.png', numbers=numbers_map)
    else:
        groups = []
        lay = draw_layout({}, '', OUT / '_tmp_layout.png', highlight='sleeves')
    lay = lay.crop((0, 46, lay.width, lay.height))
    s = (Wd - 2 * M) / lay.width
    lay = lay.resize((int(lay.width * s), int(lay.height * s)), Image.Resampling.LANCZOS)

    def layout_block(d, y, canvas):
        canvas.paste(lay, (M, y + 6))
        d.text((M, y + lay.height + 14), 'Front photo (left) and back photo (right). Numbered = pattern pieces below · '
               'grey outline = usable edge · red = stain/hole (avoid) · white line = sewing line'
               + (' · green = sleeves reused as they are' if r['mode'] == 'sleeve' else ''), fill=sub, font=_font(18))
    blocks.append((lay.height + 44, layout_block))

    # ---- 2. pattern pieces ----
    blocks.append(section('2  PATTERN PIECES  —  to scale, real fabric (solid = cut line, dashed = sewing line)'))
    tex = repeat_fabric(patch, size=(1400, 1400), tile=200)
    if r['mode'] == 'nest':
        items = []
        for g in groups:
            geom = g['geom']
            b = geom.bounds
            items.append(dict(g=g, w=b[2] - b[0], h=b[3] - b[1]))
    else:
        cut = r.get('sleeve_cut_cm', 32)
        items = [dict(g=dict(num=i + 1, name=p['label'], labels=[p['label']], anchor=None, geom=None, finished=p['finished_cm']),
                      w=float(p['cut_bbox_cm'][0]), h=float(cut)) for i, p in enumerate(r['spec']['pieces'])]
    avail_w = Wd - 2 * M - 150 * len(items)
    ppc = max(3.0, min(380 / max(it['h'] for it in items), avail_w / max(1e-6, sum(it['w'] for it in items)), 14))
    row_h = int(max(it['h'] for it in items) * ppc) + 150

    def pieces_block(d, y, canvas):
        x = M + 30
        top = y + 30
        for it in items:
            g, pw, ph = it['g'], it['w'] * ppc, it['h'] * ppc
            ox, oy = x, top + 10
            if g['geom'] is not None:
                pts = [(ox + px * ppc, oy + py * ppc) for px, py in g['geom'].exterior.coords]
                inner = g['geom'].buffer(-SA)
                inner_pts = ([(ox + px * ppc, oy + py * ppc) for px, py in inner.exterior.coords]
                             if not inner.is_empty and inner.geom_type == 'Polygon' else None)
            else:                                                          # reused sleeve tube
                pts = [(ox, oy), (ox + pw, oy), (ox + pw, oy + ph), (ox, oy + ph), (ox, oy)]
                inner_pts = None
            m = Image.new('L', canvas.size, 0)
            ImageDraw.Draw(m).polygon(pts, fill=255)
            fab = Image.blend(tex, Image.new('RGB', tex.size, (255, 255, 255)), 0.35)
            layer = Image.new('RGB', canvas.size, (255, 255, 255))
            layer.paste(fab.crop((0, 0, min(fab.width, int(pw) + 2), min(fab.height, int(ph) + 2))), (int(ox), int(oy)))
            canvas.paste(layer, (0, 0), m)
            d.line(pts, fill=ink, width=3)
            if inner_pts:
                _dashed(d, inner_pts, (255, 255, 255), 2)
                _dashed(d, [(p[0] + 1, p[1] + 1) for p in inner_pts], (40, 40, 40), 1)
            if g['geom'] is None:                                         # sleeve: cuff + cut line
                d.rectangle((ox, oy + ph - 3 * ppc, ox + pw, oy + ph), fill=(90, 30, 60))
                _dashed(d, [(ox - 8, oy), (ox + pw + 8, oy)], accent, 3)
                d.text((ox, oy - 30), f"✂ cut {it['h']:.0f} cm from cuff", fill=accent, font=_font(16, True))
                d.text((ox + pw + 16, oy + ph - 22), 'original cuff', fill=sub, font=_font(16))
            if g.get('anchor') == 'hem':
                d.line((ox, oy + ph + 2, ox + pw, oy + ph + 2), fill=accent, width=6)
                d.text((ox, oy + ph + 8), 'place on hem', fill=accent, font=_font(15, True))
            # dimensions
            _arrow(d, (ox, oy + ph + 34), (ox + pw, oy + ph + 34), sub)
            d.text((ox + pw / 2, oy + ph + 48), f"{it['w']:.1f} cm", fill=ink, font=_font(17), anchor='mt')
            _arrow(d, (ox + pw + 14, oy), (ox + pw + 14, oy + ph), sub)
            d.text((ox + pw + 20, oy + ph / 2), f"{it['h']:.1f}", fill=ink, font=_font(17), anchor='lm')
            # stripe / grain direction
            cx, cy = ox + pw / 2, oy + ph / 2
            if USER_INPUT['respect_stripes'] and pw > 60:
                _arrow(d, (cx - min(60, pw * 0.3), cy + 26), (cx + min(60, pw * 0.3), cy + 26), (255, 255, 255), 3)
                d.text((cx, cy + 36), 'stripes', fill=(255, 255, 255), font=_font(14), anchor='mt')
            _badge(d, (cx, cy - 8), g['num'])
            n = len(g['labels'])
            mirrored = any(l.split(':')[-1].startswith(g['name'] + '_R') for l in g['labels'])
            cap = f"{g['name'].replace('_', ' ')} — cut {n}" + (' (1 + 1 mirrored)' if mirrored else '')
            d.text((ox, oy + ph + 76), cap, fill=ink, font=_font(18, True))
            d.text((ox, oy + ph + 100), f"finished {g['finished']}", fill=sub, font=_font(15))
            x += max(pw + 150, 230)
        sb = 10 * ppc
        d.line((Wd - M - sb, y + 8, Wd - M, y + 8), fill=ink, width=4)
        d.text((Wd - M - sb, y + 14), '10 cm', fill=ink, font=_font(15))
    blocks.append((row_h + 40, pieces_block))

    # ---- 3. steps ----
    blocks.append(section('3  HOW TO SEW'))
    steps = idea['steps']
    fs = _font(21)

    def steps_block(d, y, canvas):
        yy = y + 10
        for i, t in enumerate(steps, 1):
            _badge(d, (M + 18, yy + 13), i, r=15)
            yy = _wrap(d, (M + 50, yy), t, fs, Wd - 2 * M - 60) + 14
        yy = _wrap(d, (M, yy + 6), 'Why this idea: ' + '; '.join(r.get('why', [])) + '.', _font(18), Wd - 2 * M, fill=sub)
        if r['revision_log']:
            _wrap(d, (M, yy + 6), 'Design revisions: ' + ' | '.join(r['revision_log']), _font(17), Wd - 2 * M, fill=sub)
    est = sum(max(1, len(t) // 120 + 1) for t in steps) * 34 + len(steps) * 14 + 150
    blocks.append((est, steps_block))

    H_ = sum(h for h, _ in blocks) + 30
    canvas = Image.new('RGB', (Wd, H_), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    y = 0
    for h, fn in blocks:
        fn(d, y, canvas)
        d = ImageDraw.Draw(canvas)
        y += h
    canvas.save(path)
    try:
        (OUT / '_tmp_layout.png').unlink()
    except OSError:
        pass
    return canvas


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
    r['rank'] = i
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
    sheet_path = OUT / f'idea_{i:02d}_{pid}_sewing_sheet.png'
    draw_sewing_sheet(r, patch, sheet_path)
    r.update(rank=i, preview=prev, layout_image=lay_path.name, sewing_guide=guide_path.name,
             sewing_sheet=sheet_path.name)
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

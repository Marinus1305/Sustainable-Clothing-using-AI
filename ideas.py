# Generated from the notebook cell of the same stage. Runs inside upcycle.pipeline.run().
"""Stages: idea catalogue -> GarmentCode-style parametric pattern pieces (real shapes, not just rectangles)
-> Shapely + 2D nesting on FRONT + BACK panels -> Feasible? -> revise design -> idea ranking from the
garment profile (fabric fit, reuse of finished edges/sleeves, value) with a reason for every idea.
Pure geometry, CPU only. Requires FABRIC and PROFILE.
"""
import itertools
import numpy as np
import cv2
from shapely.geometry import Polygon, Point, box as shp_box
from shapely import affinity

SA = USER_INPUT['seam_allowance_cm']
SKILL_LEVEL = {'beginner': 1, 'intermediate': 2, 'advanced': 3}


# ------------------------- parametric pattern pieces (finished cm, scale s) -------------------------
def R(name, w, h, qty=1, **kw):
    return dict(name=name, shape='rect', w=w, h=h, qty=qty, **kw)


def C(name, d, qty=1):
    return dict(name=name, shape='circle', d=d, qty=qty)


def Pg(name, pts, qty=1, mirror=False, **kw):
    return dict(name=name, shape='poly', pts=pts, qty=qty, mirror=mirror, **kw)


def ellipse_arc(cx, cy, rx, ry, a0, a1, n=10):
    return [(cx + rx * np.cos(np.radians(a)), cy + ry * np.sin(np.radians(a))) for a in np.linspace(a0, a1, n)]


def t_kids_beanie(s):              # age ~4-8 at s=1: head 52 cm, knit negative ease -> 47 cm round
    w, h, dome = 23.5 * s, 13 * s, 8 * s
    pts = [(0, dome + h), (0, dome)] + ellipse_arc(w / 2, dome, w / 2, dome, 180, 360) + [(w, dome + h)]
    return [Pg('crown', pts, qty=2, anchor='hem')]


def t_kids_shorts(s):              # age ~5 at s=1; +3 cm elastic casing at the waist
    def leg(a, rise, ext, inseam):
        a, rise, ext, inseam = a * s, rise * s + 3, ext * s, inseam * s
        return [(0, 0), (a, 0), (a, rise - 5 * s), (a + ext * 0.35, rise - 1.5 * s), (a + ext, rise),
                (a + ext - 1 * s, rise + inseam), (0, rise + inseam)]
    return [Pg('front', leg(17, 19, 4.5, 7), qty=1, mirror=True, anchor='hem'),
            Pg('back', leg(18, 21, 7, 7), qty=1, mirror=True, anchor='hem')]


def t_crop_top(s):                 # women XS cropped at s=1 (s 0.75 = kids 8-10)
    def body(neck_depth):
        Wd, L = 40 * s, 34 * s
        pts = [(0, L), (0, 17 * s)] + ellipse_arc(0, 3 * s, 7 * s, 14 * s, 90, 0, 6)[1:]
        pts += [(7 * s, 1 * s), (12 * s, 0)]
        pts += ellipse_arc(Wd / 2, 0, Wd / 2 - 12 * s, neck_depth * s, 180, 0, 9)[1:-1]
        pts += [(Wd - 12 * s, 0), (Wd - 7 * s, 1 * s)]
        pts += ellipse_arc(Wd, 3 * s, 7 * s, 14 * s, 180, 90, 6)[1:]
        pts += [(Wd, 17 * s), (Wd, L)]
        return pts
    return [Pg('front', body(9), anchor='hem'), Pg('back', body(2.5), anchor='hem')]


def t_pillow_case(s):              # envelope cover for a 35 cm cushion at s=1
    q = 35 * s
    return [R('front', q, q), R('back_flap', q, 0.62 * q + 2, qty=2, anchor='hem')]


def t_phone_sleeve(s):
    return [R('panel', 9 * s, 17 * s + 2, qty=2)]


def t_fabric_coaster(s):
    return [R('square', 10 * s, 10 * s, qty=4)]


def t_arm_warmers(s):              # fallback when sleeves can't be reused: cut from flat fabric
    return [R('tube', 18 * s, 32 * s, qty=2)]


def t_drawstring_pouch(s):
    return [R('body', 18 * s, 22 * s + 3, qty=2)]


def t_mini_tote(s):
    return [R('body', 26 * s, 28 * s + 3, qty=2), R('strap', 10, 45 * max(s, .8), qty=2, splittable=True)]


def t_fabric_headband(s):
    return [R('band', 14 * s, 44, splittable=True)]


def t_scrunchie(s):
    return [R('tube', 10 * s, 50 * s, splittable=True)]


def t_pencil_case(s):
    return [R('panel', 22 * s, 10 * s, qty=2)]


def t_bottle_sleeve(s):
    return [R('wrap', 24 * s, 22 * s), C('base', 7.6 * s)]


# ----------------------------------- idea catalogue -----------------------------------
# mode: nest = cut pieces from the panels; sleeve = reuse the sleeve tubes (fallback: nest); area = t-shirt yarn
IDEAS = {
    'kids_beanie': dict(name="Kids' Beanie", cat='wearable', tpl=t_kids_beanie, smin=0.85, smax=1.15, skill='beginner',
        fabric='knit', uses=['hem_rib'], value=0.8, shows_pattern=True,
        pitch='a snug kids beanie whose brim is the garment\'s own finished hem',
        steps=['Place both crown pieces with their straight lower edge ON the original hem (the hem becomes the brim).',
               'Sew the two pieces right sides together around the curved crown with a stretch stitch.',
               'Turn right side out. Optionally gather the top and add a small knot or pompom from offcuts.']),
    'kids_shorts': dict(name="Kids' Shorts", cat='wearable', tpl=t_kids_shorts, smin=0.8, smax=1.3, skill='intermediate',
        fabric='knit', uses=['hem_rib'], value=0.85, shows_pattern=True,
        pitch='pull-on kids shorts (elastic waist) - knit is comfortable and needs no closures',
        steps=['Sew each front to its back along the inseam, then sew the two legs together along the crotch seam.',
               'Sew the side seams. Use the existing hem as the leg hem if the pieces were placed on it, else hem 1.5 cm.',
               'Fold the top 3 cm down for the casing, stitch, and thread ~2.5 cm elastic (child waist minus 10%).']),
    'crop_top': dict(name='Crop Top', cat='wearable', tpl=t_crop_top, smin=0.75, smax=1.1, skill='intermediate',
        fabric='knit', uses=['hem_rib', 'neckband'], value=0.85, shows_pattern=True,
        pitch='a fitted cropped tank: front from the front panel, back from the back panel',
        steps=['Sew shoulder and side seams with a stretch stitch.',
               'Bind the neckline and armholes with 3 cm strips cut from the sleeves (or reuse the old neckband).',
               'Keep the original hem as the crop hem if the pieces were placed on it, else turn up 1.5 cm.']),
    'pillow_case': dict(name='Envelope Pillow Cover', cat='home', tpl=t_pillow_case, smin=0.7, smax=1.3, skill='beginner',
        fabric='any', uses=['hem_rib'], value=0.8, shows_pattern=True,
        pitch='an envelope cushion cover - no zip; the overlapping back flaps can use the existing hem',
        steps=['Hem one long edge of each back flap (or cut the flaps along the original hem: no hemming).',
               'Lay the front right side up, both flaps right side down on top, hemmed edges overlapping in the middle.',
               'Sew all around, clip corners, turn through the envelope opening and insert the cushion.']),
    'phone_sleeve': dict(name='Phone Sleeve', cat='accessory', tpl=t_phone_sleeve, smin=0.95, smax=1.2, skill='beginner',
        fabric='any', uses=[], value=0.5, shows_pattern=False,
        pitch='a soft padded phone sleeve',
        steps=['Optionally fuse interfacing (knit) or add batting for padding.', 'Sew panels right sides together on three sides.',
               'Fold the opening down 1 cm twice and topstitch. Turn and press.']),
    'fabric_coaster': dict(name='Fabric Coasters', cat='home', tpl=t_fabric_coaster, smin=0.8, smax=1.4, skill='beginner',
        fabric='any', uses=[], value=0.45, shows_pattern=True,
        pitch='a set of coasters (a good use of small clean areas)',
        steps=['Pair squares right sides together (knit: add interfacing so the edges do not curl).',
               'Sew around leaving a 4 cm gap, turn, press, topstitch 0.5 cm from the edge.']),
    'arm_warmers': dict(name='Arm Warmers', cat='wearable', tpl=t_arm_warmers, smin=0.9, smax=1.1, skill='beginner',
        fabric='knit', uses=['sleeves', 'cuffs'], value=0.65, shows_pattern=True, mode='sleeve',
        sleeve_need=dict(n=2, length=32, width=8),
        pitch='arm warmers made straight from the sleeves - the original cuffs stay, almost no sewing',
        steps=['Cut each sleeve 32 cm up from the cuff.', 'Turn the cut edge under 2 cm and zig-zag (or leave raw: knit does not fray).',
               'Optional: cut a thumb hole 3 cm from the cuff.']),
    'drawstring_pouch': dict(name='Drawstring Pouch', cat='accessory', tpl=t_drawstring_pouch, smin=0.6, smax=1.6, skill='beginner',
        fabric='any', uses=[], value=0.5, shows_pattern=True, pitch='a drawstring pouch',
        steps=['Sew the two body panels on sides and bottom; stop 4 cm below the top.',
               'Fold the top 3 cm down twice for the casing, topstitch, thread two cords.']),
    'mini_tote': dict(name='Mini Tote Bag', cat='accessory', tpl=t_mini_tote, smin=0.6, smax=1.5, skill='beginner',
        fabric='woven', uses=['pocket'], value=0.65, shows_pattern=True, pitch='a small tote bag (knit: add interfacing)',
        steps=['Fold straps lengthwise in quarters and edge-stitch.', 'Sew the body panels on sides and bottom.',
               'Fold the top hem, tuck strap ends under it 5 cm from each side seam, topstitch and box-stitch.']),
    'fabric_headband': dict(name='Fabric Headband', cat='wearable', tpl=t_fabric_headband, smin=0.8, smax=1.3, skill='beginner',
        fabric='knit', uses=[], value=0.45, shows_pattern=True, pitch='a soft headband',
        steps=['Sew the band into a tube, turn, and join the ends (or insert 15 cm of elastic).']),
    'scrunchie': dict(name='Scrunchie', cat='accessory', tpl=t_scrunchie, smin=0.8, smax=1.3, skill='beginner',
        fabric='any', uses=[], value=0.4, shows_pattern=True, pitch='a scrunchie',
        steps=['Sew the tube, turn it, thread ~20 cm elastic, close.']),
    'pencil_case': dict(name='Pencil Case', cat='accessory', tpl=t_pencil_case, smin=0.8, smax=1.5, skill='intermediate',
        fabric='woven', uses=['zipper'], value=0.5, shows_pattern=False, pitch='a zipped pencil case',
        steps=['Sew a zip between the top edges.', 'Sew the remaining sides, turn through the zip.']),
    'bottle_sleeve': dict(name='Bottle Sleeve', cat='accessory', tpl=t_bottle_sleeve, smin=0.95, smax=1.2, skill='intermediate',
        fabric='any', uses=[], value=0.45, shows_pattern=False, pitch='an insulating bottle sleeve',
        steps=['Sew the wrap into a tube, set in the round base, hem the top.']),
}
PRODUCTS = list(IDEAS)


# ----------------------------------- pieces & geometry -----------------------------------
def _norm(geom):
    minx, miny, _, _ = geom.bounds
    return affinity.translate(geom, -minx, -miny)


def expand_pieces(raw, split=False):
    """qty, mirrored copies, optional splitting, seam allowance -> pieces with cut geometry (cm)."""
    out = []
    for p in raw:
        copies = [(p, False)] * p.get('qty', 1)
        if p.get('mirror'):
            copies += [(p, True)] * p.get('qty', 1)
        for q, (pp, mir) in enumerate(copies):
            parts = [pp]
            if split and pp.get('splittable') and pp['shape'] == 'rect':
                parts = [dict(pp, h=pp['h'] / 2 + SA), dict(pp, h=pp['h'] / 2 + SA)]
            for j, part in enumerate(parts):
                tag = f"{pp['name']}{'_L' if pp.get('mirror') and not mir else ('_R' if mir else '')}{q + 1 if not pp.get('mirror') else ''}" \
                      + (f"{'ab'[j]}" if len(parts) > 1 else '')
                if part['shape'] == 'rect':
                    fin = shp_box(0, 0, part['w'], part['h'])
                    dims = f"{part['w']:.1f} x {part['h']:.1f}"
                elif part['shape'] == 'circle':
                    fin = Point(part['d'] / 2, part['d'] / 2).buffer(part['d'] / 2, 32)
                    dims = f"d {part['d']:.1f}"
                else:
                    fin = Polygon(part['pts']).buffer(0)
                    if mir:
                        fin = affinity.scale(fin, xfact=-1, origin=(0, 0))
                    b = fin.bounds
                    dims = f"{b[2] - b[0]:.1f} x {b[3] - b[1]:.1f} (shaped)"
                cut = _norm(fin.buffer(SA, join_style=2, mitre_limit=2.0))
                out.append(dict(label=tag, shape=part['shape'], geom=cut, area=cut.area, finished=dims,
                                anchor=pp.get('anchor'), w=cut.bounds[2], h=cut.bounds[3]))
    return out


def design_spec(pid, s, split=False):
    idea = IDEAS[pid]
    pieces = expand_pieces(idea['tpl'](s), split)
    return dict(product_id=pid, product=idea['name'], scale=round(s, 3), split_long_pieces=split,
                seam_allowance_cm=SA, skill=idea['skill'],
                pieces=[dict(label=p['label'], shape=p['shape'], cut_bbox_cm=(round(p['w'], 1), round(p['h'], 1)),
                             finished_cm=p['finished']) for p in pieces],
                fabric_needed_cm2=round(sum(p['area'] for p in pieces), 1), _pieces=pieces)


_KCACHE = {}


def piece_kernel(p, rot):
    key = (p['geom'].wkb, rot)
    if key in _KCACHE:
        return _KCACHE[key]
    g = FABRIC['grid_cm']
    geom = _norm(affinity.rotate(p['geom'], rot, origin=(0, 0)))
    ss = 4                                                   # supersample -> conservative raster
    _, _, mx, my = geom.bounds
    kw, kh = int(np.ceil(mx / g - 1e-6)), int(np.ceil(my / g - 1e-6))
    hi = np.zeros((kh * ss, kw * ss), np.uint8)
    polys = [geom] if geom.geom_type == 'Polygon' else list(geom.geoms)
    for pg in polys:
        cv2.fillPoly(hi, [np.round(np.array(pg.exterior.coords) / g * ss).astype(np.int32)], 1)
    k = hi.reshape(kh, ss, kw, ss).max(axis=(1, 3)).astype(np.uint8)
    _KCACHE[key] = k
    return k


def allowed_rotations(p):
    if p['shape'] == 'circle' or p.get('anchor') == 'hem':     # hem-anchored pieces keep their hem edge down
        return [0]
    rots = [0, 180] if USER_INPUT['respect_stripes'] else [0, 90, 180, 270]
    return [r for r in rots if not (p['shape'] == 'rect' and r in (180, 270))]


def best_position(free, k, prefer_bottom=False, hem_y=None):
    if k.shape[0] > free.shape[0] or k.shape[1] > free.shape[1]:
        return None
    valid = cv2.erode(free, k, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if prefer_bottom and hem_y is not None:                   # never push a hem piece below the hem (onto a cuff)
        valid[max(0, hem_y - k.shape[0] + 2):] = 0       # piece bottom must not go below the hem row
    ys, xs = np.nonzero(valid)
    if len(ys) == 0:
        return None
    blocked = np.pad(1 - free, 1, constant_values=1).astype(np.float32)
    ring = cv2.dilate(np.pad(k, 1), np.ones((3, 3), np.uint8)) - np.pad(k, 1)
    contact = cv2.filter2D(blocked, -1, ring.astype(np.float32), anchor=(0, 0),
                           borderType=cv2.BORDER_CONSTANT)[:free.shape[0], :free.shape[1]]
    score = contact[ys, xs] * 1000 + ys * (50.0 if prefer_bottom else 1.0) - xs * 0.01
    i = int(np.argmax(score))
    return int(xs[i]), int(ys[i])


def nest(pieces, sheets=None):
    """Greedy placement over FRONT + BACK panels, several orderings; best layout wins.
    Pieces anchored to the hem are pushed to the bottom edge (where the finished hem is)."""
    sheets = sheets if sheets is not None else FABRIC['sheets']
    orders = [sorted(pieces, key=lambda p: -p['area']),
              sorted(pieces, key=lambda p: -max(p['w'], p['h'])),
              sorted(pieces, key=lambda p: -min(p['w'], p['h']))]
    best = None
    for order in orders:
        free = [s.copy() for s in sheets]
        placed, failed = [], []
        for p in order:
            spot = None
            for si, f in enumerate(free):
                cands = []
                for rot in allowed_rotations(p):
                    k = piece_kernel(p, rot)
                    pos = best_position(f, k, prefer_bottom=p.get('anchor') == 'hem',
                                        hem_y=FABRIC['sheet_info'][si].get('hem_y'))
                    if pos:
                        cands.append((pos[1] if p.get('anchor') == 'hem' else 0, si, rot, k, pos))
                if cands:
                    spot = max(cands, key=lambda c: c[0])[1:]
                    break
            if spot is None:
                failed.append(p)
                continue
            si, rot, k, (x, y) = spot
            free[si][y:y + k.shape[0], x:x + k.shape[1]][k > 0] = 0
            placed.append(dict(p, sheet=si, rot=rot, x=x, y=y, kh=k.shape[0], kw=k.shape[1]))
        res = dict(placed=placed, failed=failed, free=free)
        if best is None or len(failed) < len(best['failed']):
            best = res
        if not failed:
            break
    return best


def to_shapely(pl):
    g = FABRIC['grid_cm']
    geom = _norm(affinity.rotate(pl['geom'], pl['rot'], origin=(0, 0)))
    return affinity.translate(geom, pl['x'] * g, pl['y'] * g)


def verify_layout(layout, sheets_info=None):
    sheets_info = sheets_info or FABRIC['sheet_info']
    usable = [s['poly'].buffer(FABRIC['grid_cm']) for s in sheets_info]
    polys = [(pl['sheet'], to_shapely(pl)) for pl in layout['placed']]
    outside = sum(p.difference(usable[si]).area for si, p in polys)
    overlap = sum(a.intersection(b).area for (sa, a), (sb, b) in itertools.combinations(polys, 2) if sa == sb)
    return dict(outside_cm2=round(outside, 2), overlap_cm2=round(overlap, 2), ok=outside < 1.0 and overlap < 0.5)


# ----------------------------------- feasibility -----------------------------------
def on_hem(layout):
    """True if most hem-anchored pieces really sit on the finished hem (within 2.5 cm)."""
    anch = [pl for pl in layout['placed'] if pl.get('anchor') == 'hem']
    if not anch:
        return False
    hits = [pl for pl in anch if pl['y'] + pl['kh'] >= FABRIC['sheet_info'][pl['sheet']]['hem_y'] - 5]
    return len(hits) >= len(anch) / 2


def check(pid, s, split=False):
    spec = design_spec(pid, s, split)
    pieces = spec['_pieces']
    cap = FABRIC['usable_area_cm2']
    reasons = []
    need = sum(p['area'] for p in pieces)
    if need > cap:
        reasons.append(f'needs {need:.0f} cm2 but only {cap:.0f} cm2 usable')
    seen = set()
    for p in pieces:
        if p['geom'].wkb in seen:
            continue
        seen.add(p['geom'].wkb)
        if not any(best_position(sh, piece_kernel(p, r)) for sh in FABRIC['sheets'] for r in allowed_rotations(p)):
            reasons.append(f"piece '{p['label']}' ({p['w']:.0f}x{p['h']:.0f} cm incl. seam) fits nowhere in the clean fabric")
    layout = None
    if not reasons:
        layout = nest(pieces)
        if layout['failed']:
            reasons.append('pieces fit individually but not together: ' + ', '.join(p['label'] for p in layout['failed']) + ' left over')
    return dict(ok=not reasons, spec=spec, layout=layout if not reasons else None, reasons=reasons, need_cm2=need)


def max_feasible_scale(pid, lo, hi, split, iters=6):
    if not check(pid, lo, split)['ok']:
        return None
    for _ in range(iters):
        mid = (lo + hi) / 2
        if check(pid, mid, split)['ok']:
            lo = mid
        else:
            hi = mid
    return lo


def evaluate_nest(pid):
    idea = IDEAS[pid]
    log = []
    r = check(pid, 1.0)
    status, s, split = 'FEASIBLE', 1.0, False
    if not r['ok']:
        log.append('as designed (scale 1.0): ' + '; '.join(r['reasons']))
        s_fit = max_feasible_scale(pid, idea['smin'], 1.0, False)
        if s_fit is not None:
            s, status = s_fit, 'FEASIBLE_REVISED'
            log.append(f'revision 1: scaled to {s:.2f}x -> fits')
        else:
            log.append(f"revision 1: even the minimum size ({idea['smin']:.2f}x) does not fit")
            if any(p.get('splittable') for p in idea['tpl'](1.0)):
                s_fit = max_feasible_scale(pid, idea['smin'], 1.0, True)
                if s_fit is not None:
                    s, split, status = s_fit, True, 'FEASIBLE_REVISED'
                    log.append(f'revision 2: long pieces split in two (+seam) at {s:.2f}x -> fits')
                else:
                    log.append('revision 2: splitting long pieces does not help')
            if status != 'FEASIBLE_REVISED':
                status = 'INFEASIBLE'
        if status != 'INFEASIBLE':
            r = check(pid, s, split)
    res = dict(product_id=pid, product=idea['name'], mode='nest', status=status, skill=idea['skill'], revision_log=log,
               scale=round(s, 3), split_long_pieces=split, reasons=r['reasons'])
    if status == 'INFEASIBLE':
        res['spec'] = {k: v for k, v in design_spec(pid, 1.0).items() if not k.startswith('_')}
        return res
    spec, layout = r['spec'], r['layout']
    used = sum(p['area'] for p in spec['_pieces'])
    cap = FABRIC['usable_area_cm2']
    s_max = max_feasible_scale(pid, s, idea['smax'], split, iters=4) or s
    copies = 1
    while copies < 8 and not nest(spec['_pieces'] * (copies + 1))['failed']:
        copies += 1
    res.update(spec={k: v for k, v in spec.items() if not k.startswith('_')}, layout=layout,
               verification=verify_layout(layout), fabric_used_cm2=round(used, 1), usable_cm2=round(cap, 1),
               utilisation_pct=round(100 * used / cap, 1), waste_cm2=round(cap - used, 1),
               size_margin=round(s_max / s, 2), copies_fit=copies,
               on_hem=on_hem(layout))
    res['fit_score'] = round(50 * min(s, 1.0) * (0.9 if split else 1.0)
                             + 25 * float(np.clip((res['size_margin'] - 1) / 0.3, 0, 1))
                             + 25 * min(1.0, 2 * used / cap), 1)
    return res


def evaluate_sleeve(pid):
    idea = IDEAS[pid]
    need = idea['sleeve_need']
    sl = sorted(FABRIC['sleeves'], key=lambda x: -x['length_cm'])
    ok_sl = [x for x in sl if x['length_cm'] >= need['length'] and x['width_flat_cm'] >= need['width']]
    total_ok = sum(x['length_cm'] for x in ok_sl[:need['n']]) >= need.get('total_length', 0)
    if len(ok_sl) >= need['n'] and total_ok:
        used_len = need.get('total_length') or need['length'] * need['n']
        cap = FABRIC['usable_area_cm2']
        used = sum(2 * x['width_flat_cm'] * min(x['length_cm'], need.get('total_length', need['length']) / need['n'])
                   for x in ok_sl[:need['n']])
        margin = min(x['length_cm'] for x in ok_sl[:need['n']]) / (used_len / need['n'])
        res = dict(product_id=pid, product=idea['name'], mode='sleeve', status='FEASIBLE', skill=idea['skill'],
                   revision_log=[], scale=1.0, split_long_pieces=False, reasons=[],
                   sleeves_used=need['n'], sleeve_cut_cm=round(used_len / need['n'], 1),
                   spec=dict(product_id=pid, product=idea['name'], pieces=[
                       dict(label=f'sleeve{i + 1}', shape='tube', cut_bbox_cm=(x['width_flat_cm'], round(used_len / need['n'], 1)),
                            finished_cm='reuse sleeve tube') for i, x in enumerate(ok_sl[:need['n']])]),
                   fabric_used_cm2=round(used, 1), usable_cm2=round(cap, 1), utilisation_pct=round(100 * used / cap, 1),
                   waste_cm2=round(cap - used, 1), size_margin=round(margin, 2), copies_fit=len(ok_sl) // need['n'],
                   verification=dict(ok=True, note='sleeve reuse (no nesting needed)'))
        res['fit_score'] = round(50 + 25 * float(np.clip((margin - 1) / 0.3, 0, 1)) + 25 * min(1.0, 2 * used / cap), 1)
        return res
    why = (f"needs {need['n']} sleeve(s) >= {need['length']} cm long, {need['width']} cm wide"
           + (f", {need['total_length']} cm in total" if need.get('total_length') else '') + f"; found {[(x['length_cm'], x['width_flat_cm']) for x in sl]}")
    res = evaluate_nest(pid)                       # fallback: cut it from flat fabric
    res['revision_log'].insert(0, f'sleeve reuse not possible ({why}) -> cut from flat fabric instead')
    res['uses_override'] = [u for u in IDEAS[pid]['uses'] if u not in ('sleeves', 'cuffs')]
    return res


def evaluate_area(pid):
    idea = IDEAS[pid]
    cap = FABRIC['usable_area_cm2']
    ok = cap >= idea['area_need']
    res = dict(product_id=pid, product=idea['name'], mode='area', status='FEASIBLE' if ok else 'INFEASIBLE',
               skill=idea['skill'], revision_log=[] if ok else [f"needs ~{idea['area_need']} cm2 of fabric, have {cap:.0f}"],
               scale=1.0, split_long_pieces=False, reasons=[],
               yarn_m=round(cap / 2.0 / 100, 1))
    if ok:
        res.update(spec=dict(product_id=pid, product=idea['name'], pieces=[dict(label='continuous strip', shape='strip',
                   cut_bbox_cm=(2.0, round(cap / 2.0)), finished_cm=f"~{cap / 200:.0f} m of t-shirt yarn")]),
                   fabric_used_cm2=round(cap * 0.92, 1), usable_cm2=round(cap, 1), utilisation_pct=92.0,
                   waste_cm2=round(cap * 0.08, 1), size_margin=round(cap / idea['area_need'], 2), copies_fit=int(cap // idea['area_need']),
                   verification=dict(ok=True, note='area check (yarn)'), fit_score=round(50 + 15 * min(1, cap / idea['area_need'] - 1), 1))
    return res


def evaluate(pid):
    mode = IDEAS[pid].get('mode', 'nest')
    return evaluate_sleeve(pid) if mode == 'sleeve' else (evaluate_area(pid) if mode == 'area' else evaluate_nest(pid))


# ------------------------------ idea generation from the profile ------------------------------
def suitability(pid, res):
    """How well the idea suits THIS garment (0-1) + human-readable reasons."""
    idea, P = IDEAS[pid], PROFILE
    reasons, s = [], 0.0
    fk = P['fabric_kind']
    if idea['fabric'] == 'any':
        s += 0.85
    elif fk == 'unknown':
        s += 0.7
    elif idea['fabric'] == fk:
        s += 1.0
        reasons.append(f"{fk} fabric suits it ({'stretch, soft, no fraying' if fk == 'knit' else 'stable, holds shape'})")
    else:
        s += 0.4
        reasons.append(f"made for {idea['fabric']} fabric - {fk} will need interfacing/stabiliser")
    uses = res.get('uses_override', idea['uses'])
    reused = [u for u in uses if u in P['features'] or u == 'offcuts']
    if res.get('mode') == 'nest' and 'hem_rib' in reused and not res.get('on_hem'):
        reused.remove('hem_rib')                    # only claim the hem if the layout really puts pieces on it
    if 'neckband' in reused and res.get('mode') == 'nest':
        reused.remove('neckband')                   # neckband reuse is optional in the steps, not proven by the layout
    labels = dict(hem_rib='the finished hem', cuffs='the cuffs', sleeves='the sleeve tubes', neckband='the neckband',
                  pocket='the existing pocket', zipper='the existing zipper', offcuts='the offcuts')
    if reused:
        reasons.append('reuses ' + ', '.join(labels[u] for u in reused) + ' (less sewing, less waste)')
    reuse = len(reused) / max(1, len(uses)) if uses else 0.3
    if idea['shows_pattern'] and P['pattern'] != 'solid':
        reasons.append(f"shows off the {P['pattern']}")
        s += 0.1
    if res.get('mode') == 'nest' and res['status'] != 'INFEASIBLE':
        sheets = {pl['sheet'] for pl in res['layout']['placed']}
        if len(sheets) > 1:
            reasons.append('uses both front and back panels')
        if res['copies_fit'] > 1:
            reasons.append(f"{res['copies_fit']} can be made from this garment")
    if res.get('mode') == 'sleeve' and res['status'] != 'INFEASIBLE' and not res['revision_log']:
        reasons.append(f"sleeves are {min(x['length_cm'] for x in FABRIC['sleeves']):.0f} cm long - enough")
    if res.get('mode') == 'area' and res['status'] != 'INFEASIBLE':
        reasons.append(f"about {res['yarn_m']} m of yarn from {P['usable_cm2']} cm2 - stains/holes just get cut around")
    return min(1.0, s), reuse, reasons


def score_idea(res):
    pid = res['product_id']
    if res['status'] == 'INFEASIBLE':
        res.update(idea_score=0.0, why=[])
        return res
    suit, reuse, why = suitability(pid, res)
    sc = 35 * res['fit_score'] / 100 + 30 * suit + 20 * IDEAS[pid]['value'] + 15 * reuse
    if pid in USER_INPUT['preferred_products']:
        sc += 10
    if SKILL_LEVEL[res['skill']] > SKILL_LEVEL[USER_INPUT['sewing_skill']]:
        sc -= 6
        res['note'] = f"needs {res['skill']} skill (you: {USER_INPUT['sewing_skill']})"
    res.update(idea_score=round(sc, 1), suitability=round(suit, 2), reuse=round(reuse, 2), why=why,
               pitch=IDEAS[pid]['pitch'], category=IDEAS[pid]['cat'])
    return res


def select_diverse(results, n):
    """Best ideas, max 4 per category so the suggestions differ (wearable / home / accessory)."""
    out, per_cat = [], {}
    for r in sorted([r for r in results if r['status'] != 'INFEASIBLE'], key=lambda r: -r['idea_score']):
        c = r['category']
        if per_cat.get(c, 0) < 4:
            out.append(r)
            per_cat[c] = per_cat.get(c, 0) + 1
        if len(out) == n:
            break
    return out


def best_mix(results, max_products=5):
    """Several different products from this ONE garment: take ideas in ranking order and keep each one
    whose pieces still nest together with the ones already chosen. At most one sleeve-reuse idea;
    if one is chosen, the sleeves are removed from the cutting panels."""
    ranked = sorted([r for r in results if r['status'] != 'INFEASIBLE' and r['mode'] in ('nest', 'sleeve')],
                    key=lambda r: -r['idea_score'])
    cap = FABRIC['usable_area_cm2']
    chosen, pieces, lay, sleeve = [], [], None, False
    for r in ranked:
        if len(chosen) == max_products:
            break
        if r['mode'] == 'sleeve':
            if sleeve:
                continue
            sheets = [s_['usable'] & (1 - s_['sleeve_grid']) for s_ in FABRIC['sheet_info']]
            trial = nest(pieces, sheets) if pieces else dict(placed=[], failed=[])
            if not trial['failed']:
                chosen.append(r); sleeve = True; lay = trial
            continue
        new = [dict(p, label=f"{r['product_id'][:6]}:{p['label']}")
               for p in design_spec(r['product_id'], r['scale'], r['split_long_pieces'])['_pieces']]
        sheets = [s_['usable'] & (1 - s_['sleeve_grid']) for s_ in FABRIC['sheet_info']] if sleeve else FABRIC['sheets']
        trial = nest(pieces + new, sheets)
        if not trial['failed']:
            chosen.append(r); pieces += new; lay = trial
    if not chosen:
        return None
    area = sum(r['fabric_used_cm2'] for r in chosen)
    lay = lay or dict(placed=[], failed=[])
    return dict(products=[r['product'] for r in chosen], product_ids=[r['product_id'] for r in chosen],
                fabric_used_cm2=round(area, 1), utilisation_pct=round(100 * area / cap, 1),
                waste_cm2=round(cap - area, 1), leftover_yarn_m=round((cap - area) / 200, 1),
                sleeves_reused=sleeve, layout=lay, verification=verify_layout(lay) if lay['placed'] else dict(ok=True))


print(f'{len(IDEAS)} ideas in the catalogue:', ', '.join(IDEAS))

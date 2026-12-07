# Generated from the notebook cell of the same stage. Runs inside upcycle.pipeline.run().
"""Stage: user input -> per-photo real-world scale -> usable-fabric map for FRONT and BACK (defect-conscious).
Inputs : segmentation_run/{view}.jpeg + {view}_mask.png (segmentation cell)
Outputs: FABRIC (used by the next cells) + upcycling_shape_guided/usable_fabric.png
Every photo gets its own scale (A4 sheet in each photo), so front and back may be shot at different distances.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import cv2
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

OUT = ROOT / 'upcycling_shape_guided'
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------- USER INPUT -----------------------------
USER_INPUT = {
    'seam_allowance_cm': 1.0,       # added around every finished pattern piece
    'edge_margin_cm': 1.0,          # keep cuts away from the segmentation boundary
    'respect_stripes': True,        # striped/directional fabric: no 90-degree piece rotation
    'fabric_kind': 'auto',          # auto (from garment type) | knit | woven
    'sewing_skill': 'beginner',     # beginner | intermediate | advanced
    'preferred_products': [],       # e.g. ['kids_beanie']; ranking bonus
    'n_designs': 8,                 # how many ideas to output
    # Known defects in ORIGINAL image pixels per view: {'front': [(x, y, radius_px)], 'back': [...]}
    'known_defects': {},
    'auto_defects': True,           # colour outliers + pattern breaks + holes in the mask
    # Scale fallbacks (only used if automatic A4 detection fails), per view: {'front': [(x,y)*4]}
    'manual_a4_corners': {},
    'assumed_garment_width_cm': 50, # last resort when no reference is available at all
    # 'photo' = what the photos show; 'measurements' = flat garment measured with a tape
    'fabric_source': 'photo',
    'garment_measurements_cm': None, # e.g. {'chest_flat': 46, 'body_length': 62, 'sleeve_length': 58, 'sleeve_top_flat': 17, 'cuff_flat': 9}
    'known_defects_cm': [],          # measurement mode: (panel, x_cm, y_cm, radius_cm)
}
USER_INPUT.update(USER_OVERRIDES)            # settings from the web app
GRID_CM = 0.5                        # nesting resolution: 1 grid cell = 0.5 cm
A4_LONG_CM, A4_SHORT_CM = 29.7, 21.0
# ----------------------------------------------------------------------


def _scale_from_sides(long_px, short_px):
    """Tilt-aware: a tilted sheet foreshortens one side; the smaller cm/px is the un-foreshortened one."""
    s_long, s_short = A4_LONG_CM / long_px, A4_SHORT_CM / short_px
    scale = min(s_long, s_short)
    return scale, abs(s_long - s_short) / scale


def detect_a4_scale(rgb, exclude_mask=None):
    """Two detectors: (1) Otsu + 4-corner polygon (as in measure.py), (2) white low-texture blob with
    A4-like aspect (tolerates tilt and fingers over an edge). The garment is excluded from the search."""
    h, w = rgb.shape[:2]
    excl = None if exclude_mask is None else cv2.dilate(exclude_mask.astype(np.uint8), np.ones((31, 31), np.uint8))
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (7, 7), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if excl is not None:
        th[excl > 0] = 0
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    best = None
    for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if not (0.005 * h * w < area < 0.6 * h * w):
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2).astype(float)
        sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
        L, S = max((sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2), min((sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2)
        if not (1.15 < L / S < 1.65) or area / (L * S) < 0.85:
            continue
        if best is None or area > best['area']:
            best = dict(area=area, L=L, S=S, box=pts, method='auto_a4_polygon')
    if best is None:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3)
        k = max(15, int(min(h, w) * 0.012) | 1)
        mu = cv2.blur(g, (k, k))
        std = np.sqrt(np.clip(cv2.blur(g * g, (k, k)) - mu * mu, 0, None))
        for vmin, smax, stdmax in [(150, 30, 6), (130, 40, 8), (170, 25, 5)]:
            m = ((hsv[..., 1] < smax) & (hsv[..., 2] > vmin) & (std < stdmax)).astype(np.uint8) * 255
            if excl is not None:
                m[excl > 0] = 0
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
            for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                area = cv2.contourArea(c)
                if not (0.005 * h * w < area < 0.6 * h * w):
                    continue
                (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
                L, S = max(rw, rh), min(rw, rh)
                if S < 1 or not (1.15 < L / S < 1.65) or area / (rw * rh) < 0.85:
                    continue
                if best is None or area > best['area']:
                    best = dict(area=area, L=L, S=S, box=cv2.boxPoints(((cx, cy), (rw, rh), ang)), method='auto_a4_blob')
            if best:
                break
    if best is None:
        return None
    scale, spread = _scale_from_sides(best['L'], best['S'])
    return dict(cm_per_px=scale, method=best['method'], spread=spread, corners=np.asarray(best['box']).tolist(),
                aspect=best['L'] / best['S'])


def get_scale(view, rgb, garment_mask):
    """Priority: manual corners -> automatic A4 -> assumed garment width."""
    corners = USER_INPUT['manual_a4_corners'].get(view)
    if corners:
        p = np.array(corners, np.float32)
        sides = [np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]
        a, b = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
        s, spread = _scale_from_sides(max(a, b), min(a, b))
        return dict(cm_per_px=s, method='manual_a4', spread=spread, corners=p.tolist())
    det = detect_a4_scale(rgb, garment_mask)
    if det:
        return det
    xs = np.where(garment_mask.any(0))[0]
    print(f'WARNING {view}: no A4 sheet found -> assuming garment width '
          f"{USER_INPUT['assumed_garment_width_cm']} cm (LOW confidence). Set USER_INPUT['manual_a4_corners'].")
    return dict(cm_per_px=USER_INPUT['assumed_garment_width_cm'] / max(1, xs.max() - xs.min()),
                method='assumed_width', spread=1.0, corners=None)


def scale_confidence(sc):
    if sc['method'] == 'assumed_width':
        return 'LOW'
    return 'HIGH' if sc['spread'] < 0.05 else ('MEDIUM' if sc['spread'] < 0.15 else 'LOW')


def detect_colour_defects(rs, ms_in):
    """Pixels far from every DOMINANT fabric colour (k-means in Lab): stains, bleach spots, holes on light fabric."""
    lab = cv2.cvtColor(rs, cv2.COLOR_RGB2LAB).astype(np.float32)
    px = lab[ms_in]
    if len(px) < 500:
        return np.zeros(ms_in.shape, np.uint8)
    K = 6
    _, labels, centres = cv2.kmeans(px, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                                    3, cv2.KMEANS_PP_CENTERS)
    # a small cluster is a stain, not a fabric colour: keep clusters covering >= 2% of the garment
    centres = centres[np.bincount(labels.ravel(), minlength=K) >= 0.02 * len(px)]
    d = np.min(np.linalg.norm(lab[..., None, :] - centres[None, None], axis=-1), axis=-1)
    thr = max(18.0, float(np.percentile(d[ms_in], 99.5)))
    return ((d > thr) & ms_in).astype(np.uint8)


def detect_pattern_breaks(rs, ms_in):
    """Holes/tears/missing print on repeating patterns (stripes): each pixel should match the pixel one
    pattern period away. Uses a locally-normalised residual so regions where the period differs
    (e.g. rotated stripes on sleeves) do not fire."""
    g = cv2.cvtColor(rs, cv2.COLOR_RGB2LAB).astype(np.float32)
    ys, xs = np.nonzero(ms_in)
    if len(ys) < 2000:
        return np.zeros(ms_in.shape, np.uint8)
    out = np.zeros(ms_in.shape, np.uint8)
    for axis in (0, 1):                                    # horizontal stripes -> shift in y; vertical -> x
        lum = np.where(ms_in, g[..., 0], np.nan)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            line = np.nanmean(lum, axis=1 - axis)
        line = line[~np.isnan(line)]
        if len(line) < 40:
            continue
        line = line - line.mean()
        ac = np.correlate(line, line, 'full')[len(line) - 1:]
        ac /= ac[0] + 1e-6
        lo = 4
        if len(ac) <= lo + 2:
            continue
        p = lo + int(np.argmax(ac[lo:len(ac) // 3]))
        if ac[p] < 0.4:                                    # no clear repetition along this axis
            continue
        res = []
        for sgn in (1, -1):
            sh = np.roll(g, sgn * p, axis=axis)
            okm = np.roll(ms_in, sgn * p, axis=axis) & ms_in
            r = np.linalg.norm(g - sh, axis=-1)
            r[~okm] = np.inf
            res.append(r)
        r = np.minimum(*res)
        valid = np.isfinite(r).astype(np.float32)
        r[valid == 0] = 0
        # typical residual around each pixel, averaged over valid garment pixels only
        local = cv2.blur(r, (61, 61)) / (cv2.blur(valid, (61, 61)) + 1e-6) + 3.0
        # only where the period really describes the fabric (low typical residual vs pattern contrast);
        # excludes e.g. sleeves whose stripes run at an angle
        L = g[..., 0]
        mu = cv2.blur(L, (61, 61))
        contrast = np.sqrt(np.clip(cv2.blur(L * L, (61, 61)) - mu * mu, 0, None)) + 1.0
        fits = local < 0.5 * contrast + 3.0
        fits = cv2.erode(fits.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        out |= ((r > 4.0 * local) & (r > 25) & (valid > 0) & fits & ms_in).astype(np.uint8)
    # a hole/tear is a compact blob; thin lines along edges/seams are pattern-direction changes
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    keep = np.zeros_like(out)
    for i in range(1, n):
        comp = (lbl == i).astype(np.uint8)
        cs = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        (_, _), (rw, rh), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea))
        if min(rw, rh) >= 5 and max(rw, rh) <= 4 * min(rw, rh) and st[i, cv2.CC_STAT_AREA] >= 0.4 * rw * rh:
            keep |= comp
    return keep


def detect_defects(rgb, mask, cm_per_px):
    small = 900 / max(rgb.shape[:2])
    rs = cv2.resize(rgb, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mask.astype(np.uint8), (rs.shape[1], rs.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ms_in = cv2.erode(ms.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    pat = detect_pattern_breaks(rs, ms_in)
    if pat.any():   # pattern breaks right at the outline are seams / direction changes (e.g. underarm), not holes
        edge_px = 2.0 / (cm_per_px / small)
        dist = cv2.distanceTransform(ms.astype(np.uint8), cv2.DIST_L2, 5)
        n, lbl, _, cen = cv2.connectedComponentsWithStats(pat)
        for i in range(1, n):
            cx, cy = cen[i]
            if dist[int(cy), int(cx)] < edge_px:
                pat[lbl == i] = 0
    out = detect_colour_defects(rs, ms_in) | pat
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(out)
    cm2_px = (cm_per_px / small) ** 2
    keep = np.zeros_like(out)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] * cm2_px >= 0.5:
            keep[lbl == i] = 1
    keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))   # safety ring
    return cv2.resize(keep, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)


def raster_to_polygon(binary, cell_cm):
    cs, hier = cv2.findContours(binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return Polygon()
    polys = []
    for i, c in enumerate(cs):
        if hier[0][i][3] != -1 or len(c) < 3:
            continue
        holes = [cs[j].reshape(-1, 2) * cell_cm for j in range(len(cs)) if hier[0][j][3] == i and len(cs[j]) >= 3]
        p = Polygon(c.reshape(-1, 2) * cell_cm, holes).buffer(0)
        if p.area > 0:
            polys.append(p)
    return unary_union(polys) if polys else Polygon()


def clean_mask(mask, cmpp):
    """Drop islands (< 25 cm2). Small holes INSIDE the garment (< 20 cm2) are filled for the garment
    outline but returned as defects: a hole in the mask is usually a real hole in the fabric."""
    px_cm2 = 1 / cmpp ** 2
    holes = np.zeros_like(mask)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(1 - mask)
    for i in range(1, n):
        x, y, w_, h_, a = st[i]
        touches_border = x == 0 or y == 0 or x + w_ >= mask.shape[1] or y + h_ >= mask.shape[0]
        if not touches_border and a < 20 * px_cm2:
            mask[lbl == i] = 1
            if a >= 0.3 * px_cm2:
                holes[lbl == i] = 1
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 25 * px_cm2:
            mask[lbl == i] = 0
    return mask, holes


def finish_sheet(name, g_mask, g_def, rgb, view, assumed=False):
    m_cells = max(1, int(round(USER_INPUT['edge_margin_cm'] / GRID_CM)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m_cells + 1, 2 * m_cells + 1))
    usable = cv2.erode(g_mask.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    usable[g_def > 0] = 0
    return dict(name=name, view=view, assumed=assumed, garment=g_mask.astype(np.uint8),
                defect=(g_def & g_mask).astype(np.uint8), usable=usable.astype(np.uint8), rgb=rgb,
                poly=raster_to_polygon(usable, GRID_CM))


def sleeve_measurements(view, cmpp):
    out = []
    for p in SEG_INFO.get(view, {}).get('parts', []):
        if p.get('mask'):
            m = (np.array(Image.open(SEG / p['mask']).convert('L')) > 127).astype(np.uint8)
            cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if not cs:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea))
            out.append(dict(length_cm=round(max(rw, rh) * cmpp, 1), width_flat_cm=round(min(rw, rh) * cmpp, 1),
                            mask=p['mask']))
    return out


def process_view(view):
    rgb = np.array(Image.open(SEG / f'{view}.jpeg').convert('RGB'))
    mask = (np.array(Image.open(SEG / f'{view}_mask.png').convert('L')) > 127).astype(np.uint8)
    if mask.shape != rgb.shape[:2]:
        mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    sc = get_scale(view, rgb, mask)
    cmpp = sc['cm_per_px']
    mask, holes = clean_mask(mask, cmpp)
    defects = holes.copy()
    if USER_INPUT['auto_defects']:
        defects |= detect_defects(rgb, mask, cmpp)
    for (x, y, r) in USER_INPUT['known_defects'].get(view, []):
        cv2.circle(defects, (int(x), int(y)), int(r), 1, -1)
    defects &= mask
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    f = cmpp / GRID_CM
    gw, gh = max(1, round((x1 - x0) * f)), max(1, round((y1 - y0) * f))
    g_mask = cv2.resize(mask[y0:y1, x0:x1].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.999
    g_def = cv2.resize(defects[y0:y1, x0:x1].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0
    img = cv2.resize(rgb[y0:y1, x0:x1], (gw * 6, gh * 6), interpolation=cv2.INTER_AREA)
    sheet = finish_sheet(view, g_mask.astype(np.uint8), g_def.astype(np.uint8), img, view)
    sl = np.zeros_like(mask)
    for p in SEG_INFO.get(view, {}).get('parts', []):
        if p.get('mask'):
            m = (np.array(Image.open(SEG / p['mask']).convert('L')) > 127).astype(np.uint8)
            sl |= cv2.resize(m, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    sheet['sleeve_grid'] = (cv2.resize(sl[y0:y1, x0:x1].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.01).astype(np.uint8)
    body = sheet['garment'] & (1 - sheet['sleeve_grid'])
    rows = np.nonzero(body.any(1))[0]
    sheet['hem_y'] = int(rows.max()) if len(rows) else gh - 1          # bottom of the body = the hem
    n_def = cv2.connectedComponents(g_def.astype(np.uint8))[0] - 1
    return dict(view=view, scale=sc, confidence=scale_confidence(sc), cm_per_px=cmpp, sheet=sheet,
                defects_full=defects, n_defects=n_def, sleeves=sleeve_measurements(view, cmpp),
                visible_cm2=float(g_mask.sum() * GRID_CM ** 2))


def sheets_from_measurements(meas, texture=None):
    """Simplified flat panels of a cut-open top (front/back + two opened-out sleeves) from tape measurements."""
    def grid(w_cm, h_cm):
        return np.zeros((int(np.ceil(h_cm / GRID_CM)), int(np.ceil(w_cm / GRID_CM))), np.uint8)
    c = lambda v: int(round(v / GRID_CM))
    Wd, L = meas['chest_flat'], meas['body_length']
    out = []
    for name, neck_depth in [('front', 8.0), ('back', 2.5)]:
        g = grid(Wd, L)
        g[:] = 1
        cv2.ellipse(g, (c(Wd / 2), 0), (c(Wd * 0.18), c(neck_depth)), 0, 0, 360, 0, -1)
        for x in (0, c(Wd)):
            cv2.ellipse(g, (x, 0), (c(4), c(20)), 0, 0, 360, 0, -1)
        out.append((name, g))
    if meas.get('sleeve_length'):
        top, cuff, sl = 2 * meas['sleeve_top_flat'], 2 * meas.get('cuff_flat', meas['sleeve_top_flat'] * 0.6), meas['sleeve_length']
        for name in ('sleeve_l', 'sleeve_r'):
            g = grid(top, sl)
            pts = np.array([[0, 0], [c(top), 0], [c((top + cuff) / 2), c(sl)], [c((top - cuff) / 2), c(sl)]], np.int32)
            cv2.fillPoly(g, [pts], 1)
            out.append((name, g))
    sheets = []
    for name, g in out:
        d = np.zeros_like(g)
        for (pn, x, y, r) in USER_INPUT['known_defects_cm']:
            if pn == name:
                cv2.circle(d, (c(x), c(y)), max(1, c(r)), 1, -1)
        h, w = g.shape
        tex = np.array(texture.resize((w * 6, h * 6))) if texture is not None else np.full((h * 6, w * 6, 3), 170, np.uint8)
        sh_ = finish_sheet(name, g, d, tex, name)
        sh_['sleeve_grid'] = np.full_like(g, 1 if name.startswith('sleeve') else 0)
        sh_['hem_y'] = g.shape[0] - 1
        sheets.append(sh_)
    return sheets


def build_fabric():
    views = {v: process_view(v) for v in VIEWS}
    if 'back' not in views:                                   # single photo: assume back == front
        f = views['front']
        views['back'] = dict(f, view='back', sheet=dict(f['sheet'], name='back (assumed = front)', view='back', assumed=True))
    source = USER_INPUT['fabric_source']
    if source == 'measurements':
        meas = USER_INPUT['garment_measurements_cm']
        assert meas, "fabric_source='measurements' needs USER_INPUT['garment_measurements_cm']"
        tex = repeat_fabric(get_fabric_patch(SOURCE)) if 'repeat_fabric' in globals() else None
        sheets = sheets_from_measurements(meas, tex)
        confidence = 'USER_MEASURED'
    else:
        sheets = [views[v]['sheet'] for v in ('front', 'back')]
        confidence = min((views[v]['confidence'] for v in ('front', 'back')), key=['LOW', 'MEDIUM', 'HIGH'].index)
    sleeves = views['front']['sleeves'] or views['back']['sleeves']
    fabric = dict(
        source=source, views=views, scale_confidence=confidence, grid_cm=GRID_CM,
        scale={v: dict(cm_per_px=views[v]['cm_per_px'], method=views[v]['scale']['method'],
                       spread=round(views[v]['scale']['spread'], 3), confidence=views[v]['confidence']) for v in views},
        sheet_info=sheets, sheets=[s['usable'] for s in sheets], panels=len(sheets),
        back_assumed=views['back']['sheet'].get('assumed', False),
        sleeves=sleeves,
        garment_area_cm2=float(sum(s['garment'].sum() for s in sheets) * GRID_CM ** 2),
        defect_area_cm2=float(sum(s['defect'].sum() for s in sheets) * GRID_CM ** 2),
        usable_area_cm2=float(sum(s['usable'].sum() for s in sheets) * GRID_CM ** 2),
        defect_full=views['front']['defects_full'],     # for picking a clean texture patch from the front cutout
    )
    tiles = []
    for s in sheets:
        vis = s['rgb'].copy()
        up = lambda a: cv2.resize(a.astype(np.uint8), (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        vis[~up(s['garment'])] = (vis[~up(s['garment'])] * 0.25 + 190).astype(np.uint8)
        cs = cv2.findContours(up(s['usable']).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(vis, cs, -1, (40, 200, 90), 3)
        vis[up(s['defect'])] = (255, 40, 40)
        t = Image.fromarray(vis)
        t.thumbnail((900, 900))
        tiles.append(t)
    canvas = Image.new('RGB', (sum(t.width for t in tiles) + 10 * (len(tiles) - 1), max(t.height for t in tiles)), 'white')
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width + 10
    canvas.save(OUT / 'usable_fabric.png')
    return fabric


FABRIC = build_fabric()
print(f"Fabric source: {FABRIC['source']}   overall scale confidence: {FABRIC['scale_confidence']}")
for v, info in FABRIC['views'].items():
    s = info['scale']
    print(f"  {v:5s}: {info['cm_per_px']:.4f} cm/px via {s['method']} (A4 side disagreement {s['spread']*100:.1f}%)"
          f"{'  [ASSUMED = front]' if info['sheet'].get('assumed') else ''}")
for s in FABRIC['sheet_info']:
    print(f"  panel {s['name']:24s} garment {s['garment'].sum() * GRID_CM**2:6.0f} cm2   usable {s['usable'].sum() * GRID_CM**2:6.0f} cm2"
          f"   defects {s['defect'].sum() * GRID_CM**2:4.0f} cm2")
print(f"Sleeves detected: {[(sl['length_cm'], sl['width_flat_cm']) for sl in FABRIC['sleeves']]} (length, flat width cm)")
print(f"Total usable fabric: {FABRIC['usable_area_cm2']:.0f} cm2")
display(Image.open(OUT / 'usable_fabric.png'))

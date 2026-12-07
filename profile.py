# Generated from the notebook cell of the same stage. Runs inside upcycle.pipeline.run().
"""Stage: SEE THE GARMENT -> garment profile (what the vision stages found), used to generate ideas.
Garment type + parts come from RF-DETR; fabric kind from the garment type (override in USER_INPUT);
colours/pattern from a clean fabric patch; sizes, sleeves and defects from the scaled masks.
"""
import json
import numpy as np
import cv2

KNIT_CLASSES = {1, 2, 3}          # top/t-shirt/sweatshirt, sweater, cardigan
WOVEN_CLASSES = {0, 4, 6, 8, 9}   # shirt/blouse, jacket, pants, skirt, coat

NAMED = {'black': (25, 25, 25), 'charcoal': (55, 50, 58), 'grey': (128, 128, 128), 'white': (240, 240, 240),
         'cream': (238, 228, 200), 'beige': (205, 185, 150), 'brown': (110, 70, 40), 'red': (200, 30, 40),
         'magenta': (215, 30, 120), 'pink': (240, 140, 180), 'orange': (240, 130, 30), 'yellow': (240, 215, 50),
         'green': (50, 140, 60), 'olive': (110, 115, 50), 'teal': (20, 130, 130), 'light blue': (140, 190, 235),
         'blue': (40, 80, 190), 'navy': (25, 35, 80), 'denim blue': (70, 95, 135), 'purple': (110, 50, 140),
         'burgundy': (110, 25, 45)}
_named_lab = {k: cv2.cvtColor(np.uint8([[v]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float) for k, v in NAMED.items()}


def describe_fabric(patch_img):
    a = np.asarray(patch_img.convert('RGB').resize((128, 128)))
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    _, lbl, cen = cv2.kmeans(lab, 2, None, (3, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(-np.bincount(lbl.ravel(), minlength=2))
    colours = []
    for c in cen[order]:
        n = min(_named_lab, key=lambda k: np.linalg.norm(_named_lab[k] - c))
        if n not in colours:
            colours.append(n)
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(float)
    rows, cols = g.mean(1).std(), g.mean(0).std()
    if max(rows, cols) > 12:
        pattern = 'horizontal stripes' if rows > 1.5 * cols else ('vertical stripes' if cols > 1.5 * rows else 'print')
    elif g.std() > 18:
        pattern = 'print'
    else:
        pattern = 'solid'
    return dict(colours=colours, pattern=pattern)


def largest_rectangle(binary):
    """Largest axis-aligned all-ones rectangle (histogram method). Returns (w_cells, h_cells)."""
    h, w = binary.shape
    heights = np.zeros(w, int)
    best = (0, 0, 0)
    for y in range(h):
        heights = np.where(binary[y] > 0, heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                start, hh = stack.pop()
                area = hh * (x - start)
                if area > best[0]:
                    best = (area, x - start, hh)
            stack.append((start, cur))
    return best[1], best[2]


def build_profile():
    info = SEG_INFO['front']
    gclass = info['garment_class']
    kind = USER_INPUT['fabric_kind']
    if kind == 'auto':
        kind = 'knit' if gclass in KNIT_CLASSES else ('woven' if gclass in WOVEN_CLASSES else 'unknown')
    parts = {p['name'] for v in SEG_INFO.values() for p in v['parts']}
    sleeves = FABRIC['sleeves']
    long_sleeves = bool(sleeves) and np.mean([s['length_cm'] for s in sleeves]) >= 40
    features = []
    if gclass in KNIT_CLASSES:
        features.append('hem_rib')              # knit tops: finished (often ribbed) hem
    if long_sleeves:
        features.append('cuffs')
    if sleeves:
        features.append('sleeves')
    if 'neckline' in parts:
        features.append('neckband')
    if 'pocket' in parts:
        features.append('pocket')
    if 'zipper' in parts:
        features.append('zipper')
    patch = get_fabric_patch(SOURCE, avoid=FABRIC.get('defect_full'))
    look = describe_fabric(patch)
    panels = {}
    for s in FABRIC['sheet_info']:
        wc, hc = largest_rectangle(s['usable'] & (1 - s['sleeve_grid']))
        panels[s['name']] = dict(usable_cm2=round(float(s['usable'].sum()) * GRID_CM ** 2),
                                 largest_clean_rect_cm=(round(wc * GRID_CM, 1), round(hc * GRID_CM, 1)),
                                 defects_cm2=round(float(s['defect'].sum()) * GRID_CM ** 2),
                                 assumed=s.get('assumed', False))
    defects = {v: FABRIC['views'][v]['n_defects'] for v in VIEWS}
    return dict(garment_type=info['garment_type'], garment_conf=info['garment_conf'], fabric_kind=kind,
                colours=look['colours'], pattern=look['pattern'],
                fabric_description=f"{' and '.join(look['colours'])} {look['pattern'].replace('stripes', 'striped')} "
                                   f"{'knit' if kind == 'knit' else ('woven' if kind == 'woven' else '')}".replace('  ', ' ').strip(),
                parts_detected=sorted(parts), features=features,
                sleeves=[dict(length_cm=float(s['length_cm']), width_flat_cm=float(s['width_flat_cm'])) for s in sleeves],
                panels=panels, defect_spots=defects, back_photo=('back' in VIEWS),
                usable_cm2=round(FABRIC['usable_area_cm2']), scale_confidence=FABRIC['scale_confidence'])


PROFILE = build_profile()
(OUT / 'garment_profile.json').write_text(json.dumps(PROFILE, indent=2), encoding='utf-8')
print('WHAT THE SYSTEM SEES')
print(f"  garment      : {PROFILE['garment_type']} (conf {PROFILE['garment_conf']:.2f}) -> fabric: {PROFILE['fabric_kind']}")
print(f"  look         : {PROFILE['fabric_description']}")
print(f"  parts        : {', '.join(PROFILE['parts_detected']) or 'none'}")
print(f"  reusable     : {', '.join(PROFILE['features']) or 'none'}")
for sl in PROFILE['sleeves']:
    print(f"  sleeve       : {sl['length_cm']:.0f} cm long, {sl['width_flat_cm']:.0f} cm flat")
for n, p in PROFILE['panels'].items():
    print(f"  panel {n:7s}: usable {p['usable_cm2']} cm2, largest clean rectangle {p['largest_clean_rect_cm'][0]} x "
          f"{p['largest_clean_rect_cm'][1]} cm, defects {p['defects_cm2']} cm2{'  [assumed]' if p['assumed'] else ''}")
print(f"  defect spots : {PROFILE['defect_spots']}")

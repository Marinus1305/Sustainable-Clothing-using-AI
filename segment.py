# Generated from the notebook cell of the same stage. Runs inside upcycle.pipeline.run().
"""Segment the garment in every view with the fine-tuned RF-DETR (Fashionpedia classes) and
record what the model sees: garment type and parts (sleeves, neckline, pockets, zipper ...).
Outputs per view: {view}_mask.png, {view}_cutout.png, {view}_sleeve_k.png, seg_info.json
"""
import gc
import json
import numpy as np
import cv2
import torch
from PIL import Image
from rfdetr import RFDETRSegSmall

FASHIONPEDIA = ['shirt/blouse', 'top/t-shirt/sweatshirt', 'sweater', 'cardigan', 'jacket', 'vest', 'pants',
                'shorts', 'skirt', 'coat', 'dress', 'jumpsuit', 'cape', 'glasses', 'hat', 'headband',
                'tie', 'glove', 'watch', 'belt', 'leg warmer', 'tights/stockings', 'sock', 'shoe',
                'bag/wallet', 'scarf', 'umbrella', 'hood', 'collar', 'lapel', 'epaulette', 'sleeve',
                'pocket', 'neckline', 'buckle', 'zipper', 'applique', 'bead', 'bow', 'flower', 'fringe',
                'ribbon', 'rivet', 'ruffle', 'sequin', 'tassel']
GARMENT_MAX_ID, SLEEVE_ID = 12, 31
cname = lambda c: FASHIONPEDIA[c] if 0 <= c < len(FASHIONPEDIA) else str(c)

seg_model = _MODEL_CACHE.get('seg') or _MODEL_CACHE.setdefault('seg', RFDETRSegSmall(pretrain_weights=str(CKPT)))  # load once
SEG_INFO = {}
overlays = []
for view in VIEWS:
    pil = Image.open(SEG / f'{view}.jpeg').convert('RGB')
    w, h = pil.size
    det = seg_model.predict(pil, threshold=0.4)
    assert det.mask is not None and len(det.class_id), f'Nothing detected in the {view} photo.'
    masks = [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) if m.shape != (h, w)
             else m.astype(np.uint8) for m in det.mask]
    cids = [int(c) for c in det.class_id]
    confs = [float(c) for c in det.confidence]
    g_idx = [i for i, c in enumerate(cids) if c <= GARMENT_MAX_ID]
    if not g_idx:
        print(f'WARNING {view}: no main-garment class detected, using the largest mask.')
        g_idx = list(range(len(cids)))
    best = max(g_idx, key=lambda i: confs[i] * np.sqrt(masks[i].sum()))     # confident AND large
    garment = masks[best].copy()
    near = cv2.dilate(garment, np.ones((25, 25), np.uint8))
    parts, k = [], 0
    for i, c in enumerate(cids):
        if i == best or c <= GARMENT_MAX_ID or masks[i].sum() == 0:
            continue
        if (masks[i] & near).sum() / masks[i].sum() < 0.5:                  # not on this garment
            continue
        part = dict(class_id=c, name=cname(c), conf=round(confs[i], 3))
        if c == SLEEVE_ID:
            garment |= masks[i]                                               # sleeves are fabric too
            k += 1
            part['mask'] = f'{view}_sleeve_{k}.png'
            Image.fromarray(masks[i] * 255).save(SEG / part['mask'])
        parts.append(part)
    Image.fromarray(garment * 255).save(SEG / f'{view}_mask.png')
    Image.fromarray(np.dstack([np.array(pil), garment * 255])).save(SEG / f'{view}_cutout.png')
    SEG_INFO[view] = dict(image=f'{view}.jpeg', garment_class=cids[best], garment_type=cname(cids[best]),
                          garment_conf=round(confs[best], 3), parts=parts,
                          all_detections=[(cname(c), round(p, 2)) for c, p in zip(cids, confs)])
    print(f"{view}: {cname(cids[best])} ({confs[best]:.2f}); parts: "
          + (', '.join(f"{p['name']} {p['conf']:.2f}" for p in parts) or 'none'))
    ov = np.array(pil).copy()
    ov[garment > 0] = (ov[garment > 0] * 0.5 + np.array([40, 200, 90]) * 0.5).astype(np.uint8)
    t = Image.fromarray(ov)
    t.thumbnail((480, 480))
    overlays.append(t)

(SEG / 'seg_info.json').write_text(json.dumps(SEG_INFO, indent=2))
# the preview/texture code uses the FRONT cutout
Image.open(SEG / 'front_cutout.png').save(SEG / 'garment_cutout.png')
Image.open(SEG / 'front_mask.png').save(SEG / 'garment_mask.png')

strip = Image.new('RGB', (sum(t.width for t in overlays) + 10 * (len(overlays) - 1), max(t.height for t in overlays)), 'white')
x = 0
for t in overlays:
    strip.paste(t, (x, 0))
    x += t.width + 10
display(strip)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

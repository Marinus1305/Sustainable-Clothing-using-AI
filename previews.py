# Generated from the notebook cell of the same stage. Runs inside upcycle.pipeline.run().
"""3D-shaded product previews from the real garment fabric.
Each product = silhouette + DEPTH map (puffy pillow, round beanie, tube-like arm warmers, flat coasters),
with seams/ribbing/cords as grooves and ridges. The fabric patch is wrapped over the depth (texture
compression at the edges) and lit (diffuse + soft specular + ambient occlusion + contact shadow).
The same depth map later drives SDXL ControlNet-depth for photoreal results.
Deterministic rendering (not GenAI, not a cutting proof).
"""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageOps

SOURCE = SEG / 'garment_cutout.png'          # FRONT cutout from the segmentation cell
OUT = ROOT / 'upcycling_shape_guided'
OUT.mkdir(parents=True, exist_ok=True)
W = H = 640


def get_fabric_patch(cutout_path, avoid=None):
    """Largest clean square of fabric inside the garment; `avoid` = full-res defect mask."""
    rgba = Image.open(cutout_path).convert('RGBA')
    rgba.thumbnail((1024, 1024))
    valid = (np.array(rgba.getchannel('A')) > 245).astype('uint8')
    if avoid is not None and np.any(avoid):
        av = cv2.resize(np.asarray(avoid).astype('uint8'), (valid.shape[1], valid.shape[0]), interpolation=cv2.INTER_NEAREST)
        valid[cv2.dilate(av, np.ones((25, 25), np.uint8)) > 0] = 0
    dist = cv2.distanceTransform(valid, cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
    radius = int(dist[cy, cx] * 0.67)
    if radius < 14:
        raise ValueError('No sufficiently large opaque fabric region found. Check garment_cutout.png')
    radius = max(14, min(radius, 120))
    return rgba.crop((cx - radius, cy - radius, cx + radius, cy + radius)).convert('RGB')


def repeat_fabric(patch, size=(W, H), tile=160):
    p = patch.resize((tile, tile), Image.Resampling.BICUBIC)
    out = Image.new('RGB', size)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            im = p
            if (x // tile) % 2:
                im = ImageOps.mirror(im)
            if (y // tile) % 2:
                im = ImageOps.flip(im)
            out.paste(im, (x, y))
    return out


# ------------------------------ geometry: silhouette + depth ------------------------------
# puff = how rounded the cross-section is (px); tube = cylinder-like cross-section
STYLE = {'kids_beanie': dict(puff=95), 'kids_shorts': dict(puff=28), 'crop_top': dict(puff=24),
         'pillow_case': dict(puff=120), 'phone_sleeve': dict(puff=30), 'fabric_coaster': dict(puff=7),
         'arm_warmers': dict(tube=True), 'drawstring_pouch': dict(puff=70), 'mini_tote': dict(puff=22),
         'fabric_headband': dict(tube=True), 'scrunchie': dict(tube=True), 'pencil_case': dict(puff=45),
         'bottle_sleeve': dict(tube=True)}


def _layers(kind):
    """Returns list of (mask, z_offset) parts (later parts sit on top) and a feature drawer."""
    def new():
        return Image.new('L', (W, H), 0)
    parts = []
    if kind == 'kids_beanie':
        m = new(); d = ImageDraw.Draw(m)
        d.pieslice((160, 110, 480, 430), 180, 360, fill=255); d.rectangle((160, 268, 480, 430), fill=255)
        parts.append((m, 0))
        b = new(); ImageDraw.Draw(b).rounded_rectangle((150, 410, 490, 478), radius=16, fill=255)   # folded rib brim
        parts.append((b, 10))
    elif kind == 'kids_shorts':
        m = new(); d = ImageDraw.Draw(m)
        d.polygon([(178, 196), (462, 196), (492, 478), (340, 492), (320, 340), (300, 492), (148, 478)], fill=255)
        parts.append((m, 0))
        wb = new(); ImageDraw.Draw(wb).rounded_rectangle((172, 140, 468, 200), radius=10, fill=255)
        parts.append((wb, 8))
    elif kind == 'crop_top':
        m = new()
        ImageDraw.Draw(m).polygon([(215, 95), (262, 95), (290, 150), (320, 165), (350, 150), (378, 95), (425, 95),
                                   (440, 160), (480, 225), (490, 440), (150, 440), (160, 225), (200, 160)], fill=255)
        parts.append((m, 0))
    elif kind == 'pillow_case':
        m = new(); ImageDraw.Draw(m).rounded_rectangle((120, 130, 520, 510), radius=70, fill=255)
        parts.append((m, 0))
    elif kind == 'phone_sleeve':
        m = new(); ImageDraw.Draw(m).rounded_rectangle((215, 115, 425, 535), radius=34, fill=255)
        parts.append((m, 0))
    elif kind == 'fabric_coaster':
        for i, box in enumerate([(120, 140, 350, 370), (290, 270, 520, 500)]):
            m = new(); ImageDraw.Draw(m).rounded_rectangle(box, radius=26, fill=255)
            parts.append((m, 6 * i))
    elif kind == 'arm_warmers':
        for dx in (0, 200):
            m = new(); ImageDraw.Draw(m).polygon([(150 + dx, 95), (290 + dx, 95), (268 + dx, 545), (178 + dx, 545)], fill=255)
            parts.append((m, 0))
    elif kind == 'drawstring_pouch':
        m = new(); d = ImageDraw.Draw(m)
        d.rounded_rectangle((165, 215, 475, 535), radius=60, fill=255)
        d.polygon([(185, 225), (215, 170), (425, 170), (455, 225)], fill=255)                   # gathered top
        parts.append((m, 0))
    elif kind == 'mini_tote':
        h1 = new(); d = ImageDraw.Draw(h1)
        d.arc((200, 80, 350, 300), 185, 355, fill=255, width=34); d.arc((290, 80, 440, 300), 185, 355, fill=255, width=34)
        parts.append((h1, 0))
        m = new(); ImageDraw.Draw(m).rounded_rectangle((140, 205, 500, 535), radius=14, fill=255)
        parts.append((m, 6))
    elif kind == 'fabric_headband':
        m = new(); ImageDraw.Draw(m).arc((130, 120, 510, 500), 195, 345, fill=255, width=78)
        parts.append((m, 0))
    elif kind == 'scrunchie':
        m = new(); d = ImageDraw.Draw(m)
        d.ellipse((150, 150, 490, 490), fill=255); d.ellipse((265, 265, 375, 375), fill=0)
        parts.append((m, 0))
    elif kind == 'pencil_case':
        m = new(); ImageDraw.Draw(m).rounded_rectangle((95, 235, 545, 425), radius=60, fill=255)
        parts.append((m, 0))
    elif kind == 'bottle_sleeve':
        m = new(); ImageDraw.Draw(m).rounded_rectangle((235, 110, 405, 535), radius=70, fill=255)
        parts.append((m, 0))
    else:
        raise ValueError('Unsupported preview shape: ' + kind)
    return parts


def _profile(mask_np, style):
    """Cross-section height from the distance to the outline."""
    m = (mask_np > 0).astype(np.uint8)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    R = float(d.max()) if style.get('tube') else float(style.get('puff', 30))
    # smooth away the medial-axis ridges of the distance transform (no 'pyramid' creases)
    sig = max(3.0, min(R, d.max()) * 0.35)
    d = cv2.GaussianBlur(d, (0, 0), sig) * m
    t = np.clip(d / max(R, 1), 0, 1)
    return np.sqrt(1 - (1 - t) ** 2) * min(R, 90)                     # rounded edge -> flat-ish top


def product_mask(kind):
    m = np.zeros((H, W), np.uint8)
    for pm, _ in _layers(kind):
        m |= (np.array(pm) > 0).astype(np.uint8) * 255
    return Image.fromarray(m)


def product_depth(kind, seed=0):
    """Height map (px) incl. seams, ribbing, gathers and gentle fabric folds."""
    style = STYLE[kind]
    depth = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(seed)
    for pm, z in _layers(kind):
        pm = np.array(pm)
        h = _profile(pm, style if not (kind in ('kids_beanie', 'kids_shorts') and z > 0) else dict(puff=18)) + z
        depth = np.where(pm > 0, np.maximum(depth * (z == 0), h) if z == 0 else h, depth)
    inside = depth > 0
    # soft folds/wrinkles (low frequency), stronger for soft items
    n = cv2.GaussianBlur(rng.normal(0, 1, (H // 8, W // 8)).astype(np.float32), (0, 0), 2.0)
    n = cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
    depth += inside * n * (3.0 if kind not in ('fabric_coaster', 'pencil_case', 'phone_sleeve') else 1.2)

    def groove(pts, width=4, amount=4.0, closed=False):
        g = Image.new('L', (W, H), 0)
        dg = ImageDraw.Draw(g)
        dg.line(pts + ([pts[0]] if closed else []), fill=255, width=width)
        gm = cv2.GaussianBlur(np.array(g).astype(np.float32) / 255, (0, 0), 1.5)
        return gm * amount

    def ridge(pts, width=8, amount=6.0):
        return -groove(pts, width, amount)

    feat = np.zeros_like(depth)
    if kind == 'kids_beanie':
        for x in range(160, 490, 11):
            feat += groove([(x, 412), (x, 476)], 3, 3.0)                    # rib knit brim
    elif kind == 'kids_shorts':
        for y in (155, 185):
            feat += groove([(176, y), (464, y)], 3, 3.0)                    # elastic casing stitching
        feat += groove([(320, 200), (320, 338)], 3, 3.5)                    # centre seam
        feat += ridge([(300, 165), (288, 238)], 7, 5.0) + ridge([(340, 165), (352, 238)], 7, 5.0)   # drawcord
        feat += groove([(152, 462), (318, 474)], 3, 2.5) + groove([(322, 474), (488, 462)], 3, 2.5)  # leg hems
    elif kind == 'crop_top':
        feat += groove([(152, 425), (488, 425)], 3, 3.0)
        feat += groove([(262, 99), (290, 152), (320, 167), (350, 152), (378, 99)], 6, 3.0)        # neck binding
    elif kind == 'pillow_case':
        feat += groove([(128, 138), (512, 138), (512, 502), (128, 502)], 4, 5.0, closed=True)
        for c in [(140, 150), (500, 150), (140, 490), (500, 490)]:             # pinched corners
            yy, xx = np.ogrid[:H, :W]
            feat += 6 * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * 30 ** 2)).astype(np.float32)
    elif kind == 'phone_sleeve':
        feat += groove([(222, 150), (418, 150)], 3, 3.0)
        feat += groove([(222, 122), (222, 528), (418, 528), (418, 122)], 3, 2.0)
    elif kind == 'fabric_coaster':
        for b in [(132, 152, 338, 358), (302, 282, 508, 488)]:
            feat += groove([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])], 3, 2.5, closed=True)
    elif kind == 'arm_warmers':
        for dx in (0, 200):
            for x in range(182 + dx, 268 + dx, 9):
                feat += groove([(x, 505), (x, 545)], 3, 2.5)                  # original cuffs
    elif kind == 'drawstring_pouch':
        feat += groove([(190, 240), (450, 240)], 4, 4.0)
        for x in range(200, 440, 18):                                         # gathers under the cord
            feat += groove([(x, 175), (x + 8, 238)], 5, 3.5)
        feat += ridge([(170, 240), (130, 300), (140, 360)], 7, 6.0) + ridge([(470, 240), (505, 300), (495, 355)], 7, 6.0)
    elif kind == 'mini_tote':
        feat += groove([(146, 240), (494, 240)], 3, 3.0)
        for x in (215, 425):
            feat += groove([(x - 15, 212), (x + 15, 212), (x + 15, 236), (x - 15, 236)], 2, 2.0, closed=True)  # box stitch
    elif kind == 'scrunchie':
        yy, xx = np.ogrid[:H, :W]
        ang = np.arctan2(yy - 320, xx - 320)
        feat += (np.sin(ang * 14) * 4.0).astype(np.float32)                  # ruffles
    elif kind == 'pencil_case':
        feat += ridge([(120, 258), (520, 258)], 10, 4.0)                      # zip
        feat += groove([(120, 252), (520, 252)], 2, 2.0) + groove([(120, 264), (520, 264)], 2, 2.0)
    elif kind == 'bottle_sleeve':
        feat += groove([(240, 145), (400, 145)], 4, 3.0)
    elif kind == 'fabric_headband':
        feat += groove([(320, 120), (320, 200)], 6, 4.0)                      # gathered knot at the top
    depth = np.where(inside, np.maximum(depth - feat, 0.5), 0).astype(np.float32)
    return depth


def depth_to_control(depth):
    """Depth map for ControlNet (white = near), 8-bit RGB."""
    d = depth / max(depth.max(), 1e-6)
    d = np.where(depth > 0, 0.35 + 0.65 * d, 0)
    return Image.fromarray((d * 255).astype(np.uint8)).convert('RGB')


def render_3d(kind, patch, seed=0):
    depth = product_depth(kind, seed)
    inside = depth > 0
    # wrap texture over the shape: compress it where the surface turns away
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=5) / 32
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=5) / 32
    tex = np.array(repeat_fabric(patch)).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tex = cv2.remap(tex, xx - gx * 3, yy - gy * 3, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # lighting
    n = np.dstack([-gx, -gy, np.ones_like(depth)])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    L = np.array([-0.45, -0.6, 0.66], np.float32); L /= np.linalg.norm(L)
    diff = np.clip((n * L).sum(-1), 0, 1)
    Hv = L + np.array([0, 0, 1], np.float32); Hv /= np.linalg.norm(Hv)
    spec = np.clip((n * Hv).sum(-1), 0, 1) ** 40 * 0.12
    blur = cv2.GaussianBlur(depth, (0, 0), 9)
    ao = np.clip(1 - np.clip(blur - depth, 0, None) / 8, 0.65, 1)            # creases/grooves darker
    shade = (0.38 + 0.72 * diff) * ao
    lit = np.clip(tex * shade[..., None] + spec[..., None] * 255, 0, 255)
    # background: soft studio sweep + contact shadow + drop shadow
    bg = np.dstack([np.full((H, W), v, np.float32) for v in (243, 241, 237)])
    bg *= (1 - 0.06 * (yy / H))[..., None]
    m = inside.astype(np.float32)
    contact = cv2.GaussianBlur(np.roll(m, (6, 4), (0, 1)), (0, 0), 6)
    drop = cv2.GaussianBlur(np.roll(m, (22, 16), (0, 1)), (0, 0), 22)
    bg *= (1 - 0.32 * contact - 0.22 * drop)[..., None]
    alpha = cv2.GaussianBlur(m, (0, 0), 0.8)[..., None]
    img = bg * (1 - alpha) + lit * alpha
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), Image.fromarray((m * 255).astype(np.uint8)), depth


def draw_product(kind, patch, guides=True):
    """3D-shaded preview. Returns (image, mask). `guides` kept for compatibility (details are always 3D now)."""
    im, mask, _ = render_3d(kind, patch)
    return im, mask

print('3D preview renderer ready; source cutout:', SOURCE, SOURCE.exists())

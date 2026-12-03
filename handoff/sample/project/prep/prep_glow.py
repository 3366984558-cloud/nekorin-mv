"""prep_glow — where each polaroid lights up when it wakes.

For every card this writes into prep/out/:
  <n>_glow.png    the colour each painted pixel glows with (black = no glow).  Bright paint glows in its
                  own colour; black ink glows with the card's tint, so her handwriting lights up too.
  <n>_order.png   R: order 0..1 along the card's own path (the fuse, the marquee, the ticker),
                  G: group (0 / 0.5 / 1: left and right flashes, title), B: one random value per blob
                  (twinkle).  scene.py turns these into the waking, chasing and twinkling.
  glow_check.jpg  all sixteen cards dimmed, with their glow on top.

Faces, hands and dates are never in a mask: each card lists boxes kept dark.

  python3 prep/prep_glow.py          (needs numpy + opencv-python)
"""
import math
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PHOTOS = os.path.join(REPO, "taki", "photos")
OUT = os.path.join(HERE, "out")


def hsv_of(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2HSV)


def red(h, s, v, smin=110, vmin=120):
    return ((h <= 12) | (h >= 165)) & (s > smin) & (v > vmin)


def orange(h, s, v, smin=110, vmin=130):
    return (h >= 4) & (h <= 24) & (s > smin) & (v > vmin)


def gold(h, s, v):
    return (h >= 16) & (h <= 38) & (s > 90) & (v > 140)


def white(h, s, v, vmin=195, smax=50):
    return (v > vmin) & (s < smax)


def black(h, s, v, vmax=70):
    return v < vmax


def box(shape, *bs):
    m = np.zeros(shape[:2], bool)
    for x0, y0, x1, y1 in bs:
        m[y0:y1, x0:x1] = True
    return m


def ring(shape, cx, cy, r0, r1):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    return (d >= r0) & (d <= r1)


def order_map(kind, H, W):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "x":
        return xx / W
    if kind == "y_up":
        return 1 - yy / H
    if kind == "radial":
        d = np.hypot((xx - W / 2) / W, (yy - H / 2) / H)
        return d / d.max()
    # "angle": clockwise from the top centre
    a = np.arctan2(xx - W / 2, -(yy - H / 2))
    return (a % (2 * math.pi)) / (2 * math.pi)


def blob_random(mask, seed):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    rng = np.random.default_rng(seed)
    vals = rng.uniform(0, 1, n).astype(np.float32)
    vals[0] = 0
    return vals[lab]


# ------------------------------------------------------------------ per-card choices
# mask(h, s, v, shape) -> bool; keep: boxes never lit (faces, hands, dates); order kind;
# group(shape) -> float map; tint for dark ink
def cards():
    C = {}
    C[78] = dict(mask=lambda h, s, v, sh: orange(h, s, v, 80, 120) | red(h, s, v, 70, 90),
                 keep=[(110, 370, 400, 760), (500, 380, 740, 760), (90, 940, 760, 1080),     # faces, his arm and hands
                       (60, 1260, 640, 1420)], order="y_up")                                  # the date
    # gold only: her red curtain runs into the face and hair, which never glow
    C[69] = dict(mask=lambda h, s, v, sh: gold(h, s, v),
                 keep=[(620, 260, 860, 520), (380, 260, 620, 560)], order="angle",
                 group=lambda h, s, v, sh: (red(h, s, v, 60, 60)).astype(np.float32))
    C[73] = dict(mask=lambda h, s, v, sh: (red(h, s, v, 140, 150) & ~box(sh, (150, 200, 660, 880)))
                 | (black(h, s, v, 60) & box(sh, (0, 0, 1436, 40), (1150, 0, 1436, 888))),
                 keep=[(640, 220, 960, 470), (950, 340, 1070, 430)], order="angle", tint=(0.95, 0.85, 0.75))
    C[76] = dict(mask=lambda h, s, v, sh: ((orange(h, s, v, 90, 100) | red(h, s, v, 90, 100) | ((s < 60) & (v > 35) & (v < 112) & ~box(sh, (95, 50, 1190, 640))))
                                           & box(sh, (0, 0, 300, 944), (1185, 0, 1491, 944)))
                 | ((orange(h, s, v, 90, 100) | red(h, s, v, 90, 100)) & box(sh, (440, 20, 920, 260))),
                 keep=[], order="radial", tint=(1.0, 0.5, 0.22),
                 group=lambda h, s, v, sh: np.where(box(sh, (440, 20, 920, 260)), 0.5,
                                                    (np.mgrid[0:sh[0], 0:sh[1]][1] > sh[1] / 2).astype(np.float32)))
    C[71] = dict(mask=lambda h, s, v, sh: (black(h, s, v, 80) & box(sh, (0, 10, 868, 200)))
                 | red(h, s, v, 100, 110),
                 keep=[(130, 200, 330, 560), (300, 160, 470, 300), (60, 1180, 840, 1378)], order="x",
                 tint=(1.0, 0.92, 0.78),
                 group=lambda h, s, v, sh: red(h, s, v, 100, 110).astype(np.float32))
    # 77's sparkles: four white stars drawn over the photo (boxes, so the lace and the apron they touch stay
    # out) plus the loose white dots; the photo's top edge is not hers
    stars77 = [(170, 150, 240, 225), (80, 850, 215, 1000), (800, 360, 892, 500), (755, 1075, 886, 1182)]
    grown77 = [(x0 - 4, y0 - 4, x1 + 4, y1 + 4) for x0, y0, x1, y1 in stars77]
    C[77] = dict(mask=lambda h, s, v, sh: white(h, s, v, 175, 60) & box(sh, (70, 160, 915, 1270)) & ~box(sh, *grown77),
                 extra=lambda h, s, v, sh: (white(h, s, v, 160, 70) & box(sh, *stars77[:3]))
                 | (white(h, s, v, 118, 70) & box(sh, stars77[3])),       # the lower star sits in shadow
                 keep=[(470, 270, 690, 470), (190, 400, 430, 720), (490, 420, 730, 720), (300, 700, 760, 900),
                       (760, 880, 900, 1010)], order="angle", small=2500)
    C[82] = dict(mask=lambda h, s, v, sh: (v > 165) & (s < 70),
                 keep=[(110, 440, 300, 1110), (250, 680, 480, 1280)], order="angle", small=None)
    C[75] = dict(mask=lambda h, s, v, sh: ((orange(h, s, v, 110, 110) | red(h, s, v, 110, 110))
                                           & ~box(sh, (140, 110, 900, 880)))
                 | ((orange(h, s, v, 60, 70) | red(h, s, v, 60, 70)) & box(sh, (225, 0, 650, 72))),
                 keep=[(600, 110, 1150, 880)], order="x",                  # her face, lips and hands
                 group=lambda h, s, v, sh: (~box(sh, (225, 0, 650, 72))).astype(np.float32))
    C[80] = dict(mask=lambda h, s, v, sh: black(h, s, v, 75) & (~box(sh, (60, 105, 762, 1250)) | box(sh, (60, 240, 262, 1010), (560, 105, 762, 560)))
                 & ~box(sh, (0, 1250, 960, 1491)),
                 keep=[(290, 300, 640, 700), (560, 560, 762, 1212)], order="angle", tint=(0.82, 0.88, 1.0),
                 group=lambda h, s, v, sh: (blob_random(black(h, s, v, 75), 80) > 0.5).astype(np.float32))
    C[74] = dict(mask=lambda h, s, v, sh: red(h, s, v, 45, 70) & box(sh, (20, 10, 880, 160), (20, 1080, 880, 1215)),
                 keep=[], order="x",
                 group=lambda h, s, v, sh: box(sh, (0, 1000, 923, 1448)).astype(np.float32))
    C[67] = dict(mask=lambda h, s, v, sh: (v > 150) & (s < 70) & (ring(sh, 238, 290, 50, 92) | ring(sh, 650, 343, 100, 160)
                                                                  | ring(sh, 818, 152, 20, 46) | ring(sh, 771, 551, 16, 40)),
                 keep=[(560, 380, 700, 560)], order="angle", small=None)
    C[68] = dict(ids=True, order="angle")
    C[70] = dict(ids=True, order="x")
    C[72] = dict(ids=True, order="y_up", colour=lambda h, s, v, sh: red(h, s, v, 60, 80))
    C[81] = dict(ids=True, order="angle", tint=(0.92, 0.92, 0.95))
    C[79] = dict(mask=lambda h, s, v, sh: (red(h, s, v, 90, 100) | orange(h, s, v, 90, 100)) & box(sh, (0, 0, 1019, 260)),
                 keep=[], order="x")
    return C


def build(n, cfg):
    im = cv2.imread(os.path.join(PHOTOS, f"{n}.jpg"))
    hsv = hsv_of(im)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    H, W = h.shape
    if cfg.get("ids"):
        ids = cv2.imread(os.path.join(OUT, f"{n}_ids.png"), 0)
        m = cv2.erode((ids > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        m &= (v > 150) & (s < 80) | (v < 70) | red(h, s, v, 60, 80)
    else:
        m = cfg["mask"](h, s, v, (H, W))
    m &= ~box((H, W), *cfg.get("keep", []))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if cfg.get("small"):
        n_, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        ok = (st[:, cv2.CC_STAT_AREA] < cfg["small"]) & (st[:, cv2.CC_STAT_AREA] > 12)
        ok[0] = False
        m = ok[lab]
    if cfg.get("extra"):
        m |= cfg["extra"](h, s, v, (H, W))
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)
    col = im.astype(np.float32) / 255.0
    tint = np.array(cfg.get("tint", (1.0, 0.95, 0.85)), np.float32)[::-1]   # BGR
    dark = (v < 90)[..., None]
    c = np.where(dark, tint, col)
    # paint glows a little more saturated than it photographs
    mx = c.max(2, keepdims=True) + 1e-6
    c = np.clip(c / mx, 0, 1) ** 1.3 * 0.9
    glow = (c * soft[..., None] * 255).astype(np.uint8)
    od = order_map(cfg.get("order", "angle"), H, W)
    grp = cfg["group"](h, s, v, (H, W)) if "group" in cfg else np.zeros((H, W), np.float32)
    rnd = blob_random(m, n)
    order = np.stack([rnd, grp, od], 2)       # BGR on disk = (R order, G group, B random)
    order = (np.clip(order, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, f"{n}_glow.png"), glow)
    cv2.imwrite(os.path.join(OUT, f"{n}_order.png"), order)
    chk = (im.astype(np.float32) * 0.35 + glow.astype(np.float32) * 1.4).clip(0, 255).astype(np.uint8)
    return chk


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tiles = []
    for n, cfg in sorted(cards().items()):
        chk = build(n, cfg)
        s = 420 / chk.shape[0]
        t = cv2.resize(chk, None, fx=s, fy=s)
        cv2.putText(t, str(n), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(t)
    rows = [tiles[i:i + 6] for i in range(0, len(tiles), 6)]
    W = max(sum(t.shape[1] for t in r) for r in rows)
    sheet = np.zeros((420 * len(rows), W, 3), np.uint8)
    for k, r in enumerate(rows):
        x = 0
        for t in r:
            sheet[k * 420:(k + 1) * 420, x:x + t.shape[1]] = t
            x += t.shape[1]
    cv2.imwrite(os.path.join(OUT, "glow_check.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("glow maps for", sorted(cards()))


# ------------------------------------------------------------------ the window plate without its sun
SUN_PX = (942, 492, 30)        # the sun in A01 (pixels of the 1672 x 941 plate) and its radius


def window():
    """textures/window_nosun.png: A01 with the sun painted out (the sky behind it kept), so the sun can
    rise in scene.py only after the bubble is home; textures/window_glass.png: where the sky shows."""
    src = os.path.join(REPO, "handoff", "assets", "A01-knit-room-dawn.png")
    im = cv2.imread(src)
    H, W = im.shape[:2]
    cx, cy, r = SUN_PX
    # the sun sits in the lower left pane; the lower right pane shows the same misty trees, so the
    # sun and its glow are replaced by that pane mirrored about the centre mullion (x 981)
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - cx, yy - cy)
    m = ((d < r * 3.2) & (xx < 954)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 9)[..., None]
    src = im[:, np.clip(2 * 981 - np.arange(W), 0, W - 1)]      # src[y, x] = im[y, 2*981 - x]
    clean = (im.astype(np.float32) * (1 - m) + src.astype(np.float32) * m).astype(np.uint8)
    tex = os.path.join(HERE, "..", "textures")
    cv2.imwrite(os.path.join(tex, "window_nosun.png"), clean)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    glass = np.zeros((H, W), np.uint8)
    glass[150:725, 858:1135] = (g[150:725, 858:1135] > 115) * 255
    glass = cv2.morphologyEx(glass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    glass = cv2.GaussianBlur(glass, (0, 0), 2.0)
    cv2.imwrite(os.path.join(tex, "window_glass.png"), glass)
    side = np.concatenate([im[100:760, 760:1240], clean[100:760, 760:1240],
                           cv2.cvtColor(glass[100:760, 760:1240], cv2.COLOR_GRAY2BGR)], 1)
    cv2.imwrite(os.path.join(OUT, "check_window.jpg"), side, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    window()

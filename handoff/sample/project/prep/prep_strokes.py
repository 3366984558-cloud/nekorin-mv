"""prep_strokes — read Taki's hand-drawn strokes off the polaroid JPGs.

For each card the sample animates, this writes into prep/out/:
  <n>_clean.png   the photo with the strokes that will leave the card painted out (cv2 inpaint)
  <n>_ids.png     which pixel belongs to which stroke (grey level = stroke index + 1, 0 = none);
                  the card shader swaps original -> clean per stroke at the moment it lifts off
  <n>.json        stroke centrelines in card pixels (x right, y down), ready for scene.py
  check_<n>.jpg   the strokes drawn over the photo, to eyeball the fit

Only the strokes that become yarn are painted out; faces, hands, dates and the rest of the
writing stay exactly as photographed.

  python3 prep/prep_strokes.py          (needs numpy + opencv-python)
The outputs are committed, so re-rendering the sample needs only Blender.
"""
import json
import math
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PHOTOS = os.path.join(REPO, "taki", "photos")
OUT = os.path.join(HERE, "out")


def load(n):
    im = cv2.imread(os.path.join(PHOTOS, f"{n}.jpg"))
    return im, cv2.cvtColor(im, cv2.COLOR_BGR2HSV)


def red_mask(hsv, smin=85, vmin=110):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (((h <= 14) | (h >= 160)) & (s > smin) & (v > vmin))


def white_mask(hsv, vmin=185, smax=55):
    return (hsv[..., 2] > vmin) & (hsv[..., 1] < smax)


def column_line(mask, x0, x1, y0, y1, step=6, smooth=3):
    """A stroke that runs left to right: mean y of the mask in each column."""
    pts = []
    for x in range(x0, x1, step):
        ys = np.nonzero(mask[y0:y1, x:x + step].any(axis=1))[0]
        if len(ys):
            pts.append((x + step / 2, y0 + ys.mean()))
    P = np.array(pts, float)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        P[:, 1] = np.convolve(np.pad(P[:, 1], smooth // 2, mode="edge"), k, mode="valid")
    return P


def fit_circle(mask, cx, cy, r, lo=0.72, hi=1.3, iters=4):
    ys, xs = np.nonzero(mask)
    for _ in range(iters):
        d = np.hypot(xs - cx, ys - cy)
        sel = (d > lo * r) & (d < hi * r)
        if sel.sum() < 20:
            break
        x, y = xs[sel].astype(float), ys[sel].astype(float)
        A = np.stack([x, y, np.ones_like(x)], 1)
        b = -(x * x + y * y)
        (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = -D / 2, -E / 2
        r = math.sqrt(max(cx * cx + cy * cy - F, 1.0))
        lo, hi = max(lo, 0.8), min(hi, 1.22)
    return cx, cy, r


def save(n, im, clean, ids, data, draw):
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, f"{n}_clean.png"), clean)
    cv2.imwrite(os.path.join(OUT, f"{n}_ids.png"), ids)
    with open(os.path.join(OUT, f"{n}.json"), "w") as f:
        json.dump(data, f, indent=1)
    chk = im.copy()
    draw(chk)
    side = np.concatenate([chk, clean], axis=1)
    s = 1400 / side.shape[1]
    cv2.imwrite(os.path.join(OUT, f"check_{n}.jpg"), cv2.resize(side, None, fx=s, fy=s),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def paint_out(im, ids, radius=7):
    return cv2.inpaint(im, (ids > 0).astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)


# ------------------------------------------------------------------ 74: mountains and a lake
def card74():
    im, hsv = load(74)
    red = red_mask(hsv)
    mountains = column_line(red, 72, 566, 22, 150, step=5, smooth=3)
    lake = column_line(red, 30, 866, 1092, 1205, step=6, smooth=3)
    loose = red_mask(hsv, 45, 70)
    ids = np.zeros(im.shape[:2], np.uint8)
    reg = np.zeros_like(red)
    reg[18:156, 60:574] = True
    ids[cv2.dilate((loose & reg).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 1
    reg[:] = False
    reg[1086:1212, 20:876] = True
    ids[cv2.dilate((loose & reg).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 2
    clean = paint_out(im, ids, radius=13)

    def draw(c):
        for P, col in ((mountains, (255, 255, 0)), (lake, (0, 255, 255))):
            cv2.polylines(c, [P.astype(np.int32)], False, col, 3)
    save(74, im, clean, ids, {"size": [im.shape[1], im.shape[0]],
                             "mountains": mountains.tolist(), "lake": lake.tolist()}, draw)


# ------------------------------------------------------------------ 67: the bubbles ("做梦")
LIFT_ORDER = [1, 0]            # the big bubble (in front of her finger) leaves first; the small one on the
                               # left goes later, to be the skeleton's head, and is home again first


def card67():
    im, hsv = load(67)
    wh = white_mask(hsv, 175, 60)
    guesses = [  # (cx, cy, r) by eye on the grid
        (238, 290, 70), (650, 343, 128), (818, 152, 34), (771, 551, 29)]
    wh = (hsv[..., 2] > 115) & (hsv[..., 1] < 85)
    keep_out = np.zeros(wh.shape, bool)
    keep_out[380:520, 560:665] = True        # her raised finger and hand stay
    keep_out[440:560, 560:700] &= True
    rings = []
    ids = np.zeros(im.shape[:2], np.uint8)
    yy, xx = np.mgrid[0:wh.shape[0], 0:wh.shape[1]]
    for k, (cx, cy, r) in enumerate(guesses):
        if k not in LIFT_ORDER:
            rings.append([cx, cy, r])
            continue
        d = np.hypot(xx - cx, yy - cy)
        m = wh & (d < 1.25 * r + 6) & ~keep_out
        m = cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        ids[m & (ids == 0)] = LIFT_ORDER.index(k) + 1      # ids count up in the order they lift off
        rings.append([cx, cy, r])
    clean = paint_out(im, ids, radius=15)

    def draw(c):
        for cx, cy, r in rings:
            cv2.circle(c, (int(cx), int(cy)), int(r), (0, 200, 255), 2)
    save(67, im, clean, ids, {"size": [im.shape[1], im.shape[0]], "rings": rings}, draw)


# ------------------------------------------------------------------ 79: the omamori bow
def card79():
    im, hsv = load(79)
    red = red_mask(hsv)
    wh = white_mask(hsv, 228, 40)
    paint = red | wh
    # the bow: two loops and the heart knot, everything above the roof lines
    bow = np.zeros(red.shape, np.uint8)
    cv2.ellipse(bow, (200, 128), (205, 118), -4, 0, 360, 1, -1)       # left loop
    cv2.ellipse(bow, (800, 100), (215, 105), 6, 0, 360, 1, -1)        # right loop
    cv2.ellipse(bow, (490, 100), (128, 100), 0, 0, 360, 1, -1)        # heart knot
    roof = np.zeros(red.shape, np.uint8)  # the roof lines start under the knot and must stay
    cv2.line(roof, (440, 190), (60, 520), 1, 70)
    cv2.line(roof, (545, 190), (960, 500), 1, 70)
    yy = np.mgrid[0:red.shape[0], 0:red.shape[1]][0]
    m = (bow > 0) & ~((roof > 0) & (yy > 200))
    ids = np.zeros(im.shape[:2], np.uint8)
    ids[m] = 1
    # frame (outside the photo window x 76-944, y 142-1310): the whole top band of the frame is
    # bow, so it is refilled with the frame's own white (sampled from the clean side margins) and the
    # card's fine texture borrowed from the left margin
    win = np.zeros(red.shape, bool)
    win[142:1310, 76:944] = True
    H, W = red.shape
    top = np.zeros(red.shape, bool)
    top[:150] = True
    fm = ((m | (top & (red | wh | (hsv[..., 1] > 60)))) & ~win)
    fm = cv2.dilate(fm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~win
    m = m | fm
    ids[m] = 1
    lm = im[320:1280, 6:58].reshape(-1, 3).astype(np.float32)
    rm = im[320:1280, 962:1012].reshape(-1, 3).astype(np.float32)
    cl, cr = np.median(lm, 0), np.median(rm, 0)
    ramp = np.linspace(0, 1, W)[None, :, None]
    base = (cl * (1 - ramp) + cr * ramp) * np.ones((H, 1, 1), np.float32)
    patch = im[300:1300, 4:62].astype(np.float32)
    detail = patch - cv2.GaussianBlur(patch, (0, 0), 6)
    tile = np.tile(detail, (1, int(np.ceil(W / patch.shape[1])) + 1, 1))[:, :W]
    fill = np.clip(base[:300] + tile[:300], 0, 255).astype(np.uint8)
    clean = im.copy()
    clean[:300][fm[:300]] = fill[fm[:300]]
    # photo window part: paint out from the curtain around it
    clean = cv2.inpaint(clean, ((m & win) * 255).astype(np.uint8), 21, cv2.INPAINT_TELEA)
    # hand-traced centrelines (card pixels), checked on check_79.jpg
    left = [(430, 120), (380, 72), (300, 38), (190, 26), (90, 32), (30, 70), (22, 140), (55, 205),
            (150, 238), (270, 225), (360, 182), (430, 140)]
    right = [(555, 112), (620, 70), (720, 34), (840, 16), (950, 28), (1000, 80), (985, 150), (920, 185),
             (800, 182), (690, 160), (610, 135), (555, 128)]
    heart = {"c": [490, 98], "w": 205, "h": 160}

    def draw(c):
        for P in (left, right):
            cv2.polylines(c, [np.array(P, np.int32)], True, (255, 255, 0), 3)
        cx, cy = heart["c"]
        hp = heart_curve(cx, cy, heart["w"], heart["h"])
        cv2.polylines(c, [hp.astype(np.int32)], True, (0, 255, 255), 3)
    save(79, im, clean, ids, {"size": [im.shape[1], im.shape[0]], "loop_left": left, "loop_right": right,
                             "heart": heart}, draw)


def heart_curve(cx, cy, w, h, n=80):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    x = x / 32 * w + cx
    y = (y + 2.5) / 30 * h + cy
    return np.stack([x, y], 1)


# ------------------------------------------------------------------ 80: where the cracks set out
def card80():
    im, hsv = load(80)
    # stroke ends on the frame edge (card pixels) and the direction the crack runs outward (degrees,
    # 0 = right, 90 = down).  Picked on the grid by eye: each sits on the end of one of her strokes.
    starts = [
        {"p": [925, 12], "dir": -62, "len": 1100},
        {"p": [948, 335], "dir": -8, "len": 1250},
        {"p": [945, 640], "dir": 22, "len": 900},
        {"p": [22, 98], "dir": 196, "len": 1150},
        {"p": [28, 535], "dir": 168, "len": 1000},
        {"p": [52, 1205], "dir": 118, "len": 1050},
        {"p": [330, 1232], "dir": 96, "len": 700},
    ]
    ids = np.zeros(im.shape[:2], np.uint8)

    def draw(c):
        for s in starts:
            x, y = s["p"]
            a = math.radians(s["dir"])
            cv2.arrowedLine(c, (x, y), (int(x + 140 * math.cos(a)), int(y + 140 * math.sin(a))), (0, 255, 255), 4)
    save(80, im, im.copy(), ids, {"size": [im.shape[1], im.shape[0]], "cracks": starts}, draw)


# ------------------------------------------------------------------ the party guests (story sample)
def blob_outline(mask, cx, cy, win):
    """Closed outline (card pixels) of the painted blob nearest (cx, cy) inside a window."""
    x0, y0 = max(0, int(cx - win)), max(0, int(cy - win))
    sub = mask[y0:int(cy + win), x0:int(cx + win)].astype(np.uint8)
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = min(cs, key=lambda c: -cv2.contourArea(c) / (1 + np.hypot(*(c[:, 0].mean(0) + (x0, y0) - (cx, cy))) / win))
    P = best[:, 0].astype(float) + (x0, y0)
    P = P[:: max(1, len(P) // 90)]
    return P


def guests(n, specs, im, hsv, mask_fn, kind):
    """Elements that leave card n for the night: outlines or strokes, ids in landing order
    (element 0 lands first, so it carries the highest id), and the card with them painted out."""
    H, W = hsv.shape[:2]
    ids = np.zeros((H, W), np.uint8)
    out = []
    m = len(specs)
    for k, sp in enumerate(specs):
        reg = np.zeros((H, W), np.uint8)
        if kind == "blob":
            P = blob_outline(mask_fn(hsv), sp[0], sp[1], sp[2])
            cv2.fillPoly(reg, [P.astype(np.int32)], 1)
            reg = cv2.dilate(reg, np.ones((15, 15), np.uint8))
            out.append({"outline": P.tolist()})
        elif kind == "x":
            cx, cy, a = sp
            cv2.circle(reg, (int(cx), int(cy)), int(a * 1.35), 1, -1)
            reg = reg & cv2.dilate(mask_fn(hsv).astype(np.uint8), np.ones((13, 13), np.uint8))
            out.append({"strokes": [[[cx - a, cy - a], [cx + a, cy + a]], [[cx + a, cy - a], [cx - a, cy + a]]]})
        elif kind == "heart":
            cx, cy, w, h = sp
            cv2.ellipse(reg, (int(cx), int(cy)), (int(w * 0.62), int(h * 0.62)), 0, 0, 360, 1, -1)
            out.append({"heart": [cx, cy, w, h]})
        ids[(reg > 0) & (ids == 0)] = m - k
    clean = paint_out(im, ids, radius=13)

    def draw(c):
        for e in out:
            if "outline" in e:
                cv2.polylines(c, [np.array(e["outline"], np.int32)], True, (0, 255, 255), 3)
            if "strokes" in e:
                for a_, b_ in e["strokes"]:
                    cv2.line(c, tuple(map(int, a_)), tuple(map(int, b_)), (0, 255, 255), 3)
            if "heart" in e:
                cx, cy, w, h = e["heart"]
                cv2.polylines(c, [heart_curve(cx, cy, w, h).astype(np.int32)], True, (0, 255, 255), 3)
    save(n, im, clean, ids, {"size": [W, H], "kind": kind, "guests": out}, draw)


def card68():      # bone-white bones around the frame (the bone pyjamas and the skeleton dance)
    im, hsv = load(68)
    bones = [(739, 103, 62), (895, 139, 62), (971, 140, 62), (998, 263, 64), (1002, 412, 82),
             (977, 1087, 62), (790, 1222, 85), (615, 1317, 118), (297, 1374, 82)]
    guests(68, bones, im, hsv, lambda h: (h[..., 2] > 135) & (h[..., 1] < 45), "blob")


def card70():      # the two clouds in her painted blue sky; their black outlines stay behind
    im, hsv = load(70)
    H, W = hsv.shape[:2]
    white = ((hsv[..., 2] > 150) & (hsv[..., 1] < 80)).astype(np.uint8)
    blue = ((hsv[..., 0] > 95) & (hsv[..., 0] < 125) & (hsv[..., 1] > 90)).astype(np.uint8)
    out, ids = [], np.zeros((H, W), np.uint8)
    boxes = [(355, 25, 975, 235), (0, 0, 255, 128)]
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        m = np.zeros((H, W), np.uint8)
        m[y0:y1, x0:x1] = white[y0:y1, x0:x1]
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        P = c[:, 0].astype(float)
        out.append({"outline": P[:: max(1, len(P) // 110)].tolist()})
        reg = np.zeros((H, W), np.uint8)
        cv2.fillPoly(reg, [c], 1)
        reg = cv2.erode(reg, np.ones((5, 5), np.uint8))
        ids[(reg > 0) & (ids == 0)] = len(boxes) - k
    # refill with her own sky: median blue plus the brush texture of a clear patch of sky
    patch = im[250:340, 60:330].astype(np.float32)
    detail = patch - cv2.GaussianBlur(patch, (0, 0), 5)
    tile = np.tile(detail, (int(np.ceil(H / patch.shape[0])) + 1, int(np.ceil(W / patch.shape[1])) + 1, 1))[:H, :W]
    sky = np.median(patch.reshape(-1, 3), 0)
    fill = np.clip(sky + tile, 0, 255).astype(np.uint8)
    clean = im.copy()
    clean[ids > 0] = fill[ids > 0]

    def draw(c):
        for e in out:
            cv2.polylines(c, [np.array(e["outline"], np.int32)], True, (0, 255, 255), 3)
    save(70, im, clean, ids, {"size": [W, H], "kind": "blob", "guests": out}, draw)


def card72():      # the red crosses down both sides
    im, hsv = load(72)
    xs = [(887, 462, 44), (880, 563, 44), (880, 862, 44), (893, 1045, 44), (72, 893, 40), (70, 985, 38),
          (115, 1352, 72)]
    guests(72, xs, im, hsv, lambda h: red_mask(h, 60, 80) | (h[..., 2] < 70), "x")


def card81():      # the black hearts with white rims
    im, hsv = load(81)
    hearts = [(1195, 112, 215, 190), (215, 205, 130, 115), (1110, 510, 120, 110), (95, 705, 130, 105)]
    guests(81, hearts, im, hsv, None, "heart")


def capsule_ids(im, hsv, lines, paint, width, grow=9):
    """ids for strokes given as hand-picked polylines: the painted pixels within `width` of each line.
    Element 0 returns first, so it carries the highest id."""
    H, W = hsv.shape[:2]
    ids = np.zeros((H, W), np.uint8)
    m = len(lines)
    for k, P in enumerate(lines):
        reg = np.zeros((H, W), np.uint8)
        cv2.polylines(reg, [np.array(P, np.int32)], False, 1, width)
        reg = cv2.dilate((reg > 0) & paint, np.ones((grow, grow), np.uint8))
        ids[(reg > 0) & (ids == 0)] = m - k
    return ids


def card78():      # three of the orange "!" dashes: the sparks that wake the table
    im, hsv = load(78)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    paint = red_mask(hsv, 70, 90) | ((h >= 4) & (h <= 26) & (s > 80) & (v > 120))
    sparks = [[(903, 68), (874, 126), (845, 184)], [(950, 166), (950, 253), (950, 340)],
              [(938, 478), (935, 542), (931, 606)]]
    ids = capsule_ids(im, hsv, sparks, paint, 40)
    # the orange dashes beside them stay; take them out of the inpaint source too, so the gap fills
    # with frame white and photo grey instead of orange
    near = cv2.dilate((ids > 0).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    bg = paint_out(im, ((ids > 0) | (near & paint)).astype(np.uint8), radius=9)
    clean = im.copy()
    clean[ids > 0] = bg[ids > 0]

    def draw(c):
        for P in sparks:
            cv2.polylines(c, [np.array(P, np.int32)], False, (0, 255, 255), 3)
    save(78, im, clean, ids, {"size": [im.shape[1], im.shape[0]], "kind": "strokes",
                             "guests": [{"strokes": [P]} for P in sparks]}, draw)


def card73():      # the little white arrow "↖" by 装傻ing
    im, hsv = load(73)
    paint = (hsv[..., 2] > 150) & (hsv[..., 1] < 70)
    arrow = [[(1035, 372), (1000, 365), (1000, 400)], [(1004, 372), (1050, 412)]]
    ids = capsule_ids(im, hsv, [[(1035, 372), (1000, 365), (1000, 400), (1004, 372), (1050, 412)]],
                      paint, 34, grow=11)
    clean = paint_out(im, ids, radius=9)

    def draw(c):
        for P in arrow:
            cv2.polylines(c, [np.array(P, np.int32)], False, (0, 255, 255), 2)
    save(73, im, clean, ids, {"size": [im.shape[1], im.shape[0]], "kind": "strokes",
                             "guests": [{"strokes": arrow}]}, draw)


if __name__ == "__main__":
    card78()
    card73()
    card74()
    card67()
    card79()
    card80()
    card68()
    card70()
    card72()
    card81()
    print("wrote", sorted(os.listdir(OUT)))

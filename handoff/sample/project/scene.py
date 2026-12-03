"""Taki x The Kiss of Venus — 《天亮之前》, the whole film: song time 0.00-80.00 (1920 frames at 24 fps).

Night at the museum on a knitted tablecloth: at midnight Taki's drawings climb out of the sixteen
polaroids and party on the cloth.  The rule: light makes them paint again, so be back in your card
before the sun comes up.

   0.00- 7.80  intro              the desk lamp is on; the knitted clock ticks to twelve, the lamp goes off.
                                   78's "!" begins to peel up — the lamp flickers on and it snaps flat (the
                                   rule); dark again.
   7.80-13.36  "维纳斯这么一吻"    78 wakes: its orange marks light up like a fuse, three "!" sparks hop to
                                   69; 69's gold frame runs like theatre lights; on "go" it flashes.
  13.36-19.68  "天才蒙蒙亮……"      73's little white arrow lifts off and shoots into 76 on "bullseye"; 76's
                                   speed lines flash; the wake runs across the table, every card lights up
                                   and 72's crosses, 81's hearts, 70's clouds and 68's bones pop out.
  19.68-25.30  "今天的报纸"        everyone crowds in front of 71: its handwriting runs like a news ticker.
  25.30-35.56  "站哪边"            76's 決闘: hearts and bones face the crosses down the middle aisle; they
                                   lunge on "side", shove, and on "take" tumble into one heap.
  35.56-42.84  "你想走吗？"        67's big bubble lifts off and drifts away toward the window; 77's
                                   sparkles go dark as it passes ("有些事我也可以当没看见").
  42.84-52.50  chorus             68's bones make a skeleton, 67's small bubble flies in as its head, and
                                   it dances; 75's HELLOWEEN lights letter by letter, 80's zigzags flash,
                                   82's dots twinkle.
  52.50-59.00  "……正中我心" / gap  74's lake glimmers; everyone lies down beside their cards; the clock
                                   spins through the night to 5:57.
  59.00-61.40  "湖面映着群山"     67's big bubble, the dreamer, hovers at the window: the sky is turning pink.
  61.40-65.10  "……承受得住吗？"   the others doze on the cloth beside their cards in the moonlight: 68's bones,
                                   70's clouds, 72's red crosses, 81's hearts.  67 has an empty bubble.
  65.10-68.70  "做梦，还是醒着？"  the knitted alarm clock ticks to six and rings on "awake"; everyone jumps.
  68.70-72.65  "世界摇晃"         the cloth jolts on "if / world / to / shake"; on each jolt one card's drawings
                                   hop home and are paint again.
  72.65-74.95  "碎掉吗？"         67 is still empty; the bubble races back, too far; on "break" it holds.
  74.95-77.40  "我们依然醒着？"   79's omamori bow throws its loop, catches the bubble and swings it home on
                                   "awake".  Only then does the sun come over the trees and flood the table.
  77.40-80.00                     morning; everything is in place.  The painted bubble hops once: still awake.

Every frame is a pure function of song time t.  Blender 4.5:
  blender -b --factory-startup -P scene.py -- --out <dir> [--twos] [--preview] [--spp 48]
          [--only 0,120] [--frames 0-1919] [--skip-existing]
Frame f is song time T_IN + f / 24.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import yarnkit as yk  # noqa: E402
import looks as lk  # noqa: E402

FPS = 24
T_IN = 0.0
N_FRAMES = 1920
PHOTOS = os.path.join(REPO, "taki", "photos")
PREP = os.path.join(HERE, "prep", "out")
# snaps that are animated on ones; everything else moves on twos like hand-posed stop motion
ONES = [(6.90, 7.50), (14.70, 15.05), (33.30, 33.70), (66.55, 66.80), (72.10, 72.45), (75.10, 75.80),
        (77.05, 77.50)]
# the beat grid of venus-80s.wav (librosa, about 89 BPM)
BEATS = [0.26, 1.02, 1.72, 2.37, 3.0, 3.69, 4.37, 5.04, 5.71, 6.36, 7.01, 7.66, 8.31, 8.94, 9.64, 10.26,
         10.89, 11.61, 12.33, 13.03, 13.68, 14.3, 15.0, 15.65, 16.3, 17.0, 17.67, 18.32, 18.99, 19.62, 20.25,
         20.92, 21.57, 22.24, 22.92, 23.59, 24.26, 24.92, 25.57, 26.24, 26.91, 27.59, 28.26, 28.93, 29.58,
         30.26, 30.93, 31.6, 32.25, 32.93, 33.6, 34.25, 34.95, 35.6, 36.25, 36.92, 37.59, 38.27, 38.94,
         39.59, 40.26, 40.91, 41.59, 42.24, 42.89, 43.56, 44.26, 44.93, 45.58, 46.25, 46.93, 47.58, 48.25,
         48.92, 49.6, 50.27, 50.94, 51.59, 52.27, 52.92, 53.59, 54.27, 54.92, 55.57, 56.26, 56.94, 57.61,
         58.28, 58.93, 59.61, 60.28, 60.93, 61.6, 62.25, 62.93, 63.6, 64.25, 64.92, 65.62, 66.27, 66.94,
         67.62, 68.29, 68.92, 69.61, 70.29, 70.96, 71.59, 72.4, 73.21, 73.91, 74.61, 75.23, 75.88, 76.58,
         77.25, 77.93, 78.58]


def beats_in(a, b):
    return [x for x in BEATS if a <= x < b]

KNIT_TOP = 0.20          # height of the knitted cloth surface (cm)
CARD_TH = 0.09           # polaroid thickness
CARD_Z = KNIT_TOP - 0.02


# ------------------------------------------------------------------ time helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp(x)
    return x ** 3


def linear(x):
    return clamp(x)


def seg(t, t0, t1, fn=smooth):
    return fn((t - t0) / (t1 - t0)) if t1 > t0 else float(t >= t0)


def spring(t, t0, dur=0.35, freq=2.2, damp=4.2):
    """0 -> 1 with an overshoot and a settle (about 3 x dur)."""
    if t <= t0:
        return 0.0
    x = (t - t0) / dur
    if x >= 3:
        return 1.0
    return 1 - math.exp(-damp * x) * math.cos(freq * math.pi * x)


def bump(t, t0, up=0.08, down=0.22):
    if t < t0 or t > t0 + up + down:
        return 0.0
    if t < t0 + up:
        return ease_out((t - t0) / up)
    return 1 - smooth((t - t0 - up) / down)


def wobble(t, t0, amp, freq=6.0, decay=5.0):
    if t < t0:
        return 0.0
    x = t - t0
    return amp * math.exp(-decay * x) * math.sin(2 * math.pi * freq * x)


def track(t, keys, fn=smooth):
    if t <= keys[0][0]:
        return np.asarray(keys[0][1], float)
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            x = seg(t, t0, t1, fn)
            return np.asarray(v0, float) * (1 - x) + np.asarray(v1, float) * x
    return np.asarray(keys[-1][1], float)


def frame_time(f, twos=True):
    """Song time for sample frame f, held on twos outside the ONES ranges."""
    t = T_IN + f / FPS
    if not twos or any(a <= t < b for a, b in ONES):
        return t
    return T_IN + (f - f % 2) / FPS


def hand_jitter(step, n, amp, seed):
    """Tiny pose-to-pose differences of hand placement: smooth along the strand, new every pose."""
    rng = np.random.default_rng(seed * 100003 + step)
    k = rng.normal(0, amp, (6, 3))
    u = np.linspace(0, 1, n)[:, None]
    return k[0] + k[1] * np.sin(math.pi * u) + k[2] * np.sin(2 * math.pi * u + k[3, 0] * 10) * 0.6


# ------------------------------------------------------------------ geometry helpers
def resample_n(P, n, closed=False):
    P = np.asarray(P, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    L = yk.arclen(P)
    s = np.linspace(0, L[-1], n)
    return np.stack([np.interp(s, L, P[:, i]) for i in range(3)], 1)


def catmull(P, per=8, closed=False):
    """Smooth a hand-traced polyline (Catmull-Rom)."""
    P = np.asarray(P, float)
    if closed:
        Q = np.concatenate([P[-1:], P, P[:2]])
        m = len(P)
    else:
        Q = np.concatenate([P[:1], P, P[-1:]])
        m = len(P) - 1
    out = []
    for i in range(m):
        p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        for s in np.linspace(0, 1, per, endpoint=False):
            s2, s3 = s * s, s * s * s
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * s3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def truncate(P, length):
    """The first `length` cm of polyline P."""
    L = yk.arclen(P)
    length = clamp(length, 1e-3, L[-1])
    k = np.searchsorted(L, length)
    k = max(1, min(k, len(P) - 1))
    f = (length - L[k - 1]) / (L[k] - L[k - 1] + 1e-12)
    tip = P[k - 1] * (1 - f) + P[k] * f
    return np.concatenate([P[:k], tip[None]])


# ------------------------------------------------------------------ the cards
# Four rows of polaroids; the window and the clock are at the far (+y) end.
#   far   78  69  73  76
#         71  81  72  82      <- 81, 72 and
#         75  68  70  77      <- 68, 70 are the cluster whose drawings spend the night on the cloth
#   near  74  67  79  80      <- 67's bubble is the dreamer; 79's bow is the lasso
CARDS = {  # number: (centre x, centre y, rotation deg) on the cloth, cm
    74: (0.0, 0.0, -3.0), 67: (10.2, 0.6, 3.0), 79: (20.6, 0.3, 2.5), 80: (30.6, -0.2, -2.0),
    75: (0.4, 10.8, -4.0), 68: (10.6, 10.6, -3.0), 70: (20.6, 10.9, 4.0), 77: (30.4, 10.4, 6.0),
    71: (0.2, 21.4, 3.0), 81: (10.6, 21.0, -4.0), 72: (20.8, 21.6, -2.0), 82: (30.6, 21.8, 5.0),
    78: (0.2, 32.2, 4.0), 69: (10.4, 32.0, -5.0), 73: (20.4, 32.4, 3.0), 76: (30.6, 32.0, -4.0),
}
SWAP = (67, 68, 70, 72, 73, 78, 79, 81)       # cards whose drawings leave them
GLOW_PROPS = ("glow", "front", "chase", "phase", "alt", "twk")
GLOW_K = 2.6                                     # emission of a fully awake stroke
LAMP_E = 16000.0                                 # the desk lamp, watts


def jpg_size(n):
    img = bpy.data.images.load(os.path.join(PHOTOS, f"{n}.jpg"), check_existing=True)
    return img.size[0], img.size[1]


def photo_swap_material(n, swap):
    """The real photo; with swap, a stroke (ids == k) shows the painted-out version once the card's
    'lift' property reaches k — the moment that stroke has become yarn."""
    m = bpy.data.materials.new(f"photo{n}")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    orig = nt.nodes.new("ShaderNodeTexImage")
    orig.image = bpy.data.images.load(os.path.join(PHOTOS, f"{n}.jpg"), check_existing=True)
    orig.interpolation = 'Cubic'
    col = orig.outputs["Color"]
    if swap:
        clean = nt.nodes.new("ShaderNodeTexImage")
        clean.image = bpy.data.images.load(os.path.join(PREP, f"{n}_clean.png"))
        clean.interpolation = 'Cubic'
        ids = nt.nodes.new("ShaderNodeTexImage")
        ids.image = bpy.data.images.load(os.path.join(PREP, f"{n}_ids.png"))
        ids.image.colorspace_settings.name = 'Non-Color'
        ids.interpolation = 'Closest'
        k = nt.nodes.new("ShaderNodeMath")
        k.operation = 'MULTIPLY'
        k.inputs[1].default_value = 255.0
        nt.links.new(ids.outputs["Color"], k.inputs[0])
        att = nt.nodes.new("ShaderNodeAttribute")
        att.attribute_type = 'OBJECT'
        att.attribute_name = "lift"
        le = nt.nodes.new("ShaderNodeMath")
        le.operation = 'LESS_THAN'
        nt.links.new(k.outputs[0], le.inputs[0])
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = 'ADD'
        add.inputs[1].default_value = 0.5
        nt.links.new(att.outputs["Fac"], add.inputs[0])
        nt.links.new(add.outputs[0], le.inputs[1])
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = 'GREATER_THAN'
        gt.inputs[1].default_value = 0.5
        nt.links.new(k.outputs[0], gt.inputs[0])
        both = nt.nodes.new("ShaderNodeMath")
        both.operation = 'MULTIPLY'
        nt.links.new(le.outputs[0], both.inputs[0])
        nt.links.new(gt.outputs[0], both.inputs[1])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        nt.links.new(both.outputs[0], mix.inputs["Factor"])
        nt.links.new(orig.outputs["Color"], mix.inputs[6])
        nt.links.new(clean.outputs["Color"], mix.inputs[7])
        col = mix.outputs[2]
    nt.links.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Coat Weight"].default_value = 0.05      # a little film gloss; more would mirror the moon and sun
    bsdf.inputs["Specular IOR Level"].default_value = 0.18
    bsdf.inputs["Coat Roughness"].default_value = 0.3
    gpath = os.path.join(PREP, f"{n}_glow.png")
    if os.path.exists(gpath):
        add_glow(nt, bsdf, gpath, os.path.join(PREP, f"{n}_order.png"), both.outputs[0] if swap else None)
    return m


def add_glow(nt, bsdf, gpath, opath, swapped):
    """Her strokes light up when the card is awake.  Object properties drive it:
    glow (strength), front (a fuse running along the card's order map, 0..1.1), chase/phase (lights
    running round like a marquee), alt (-1..1: left or right group, title in the middle), twk (twinkle)."""
    def tex(path, data):
        t_ = nt.nodes.new("ShaderNodeTexImage")
        t_.image = bpy.data.images.load(path)
        if data:
            t_.image.colorspace_settings.name = 'Non-Color'
        t_.interpolation = 'Linear'
        return t_

    def prop(name):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = 'OBJECT'
        a.attribute_name = name
        return a.outputs["Fac"]

    def op(o, a, b=None, clamp=False):
        n_ = nt.nodes.new("ShaderNodeMath")
        n_.operation = o
        n_.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n_.inputs[i].default_value = v
            else:
                nt.links.new(v, n_.inputs[i])
        return n_.outputs[0]
    gt = tex(gpath, False)
    ot = tex(opath, True)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(ot.outputs["Color"], sep.inputs[0])
    R, G, B = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    fuse = op('ADD', op('MULTIPLY', op('SUBTRACT', prop("front"), R), 14.0), 1.0, clamp=True)
    tau = 2 * math.pi
    run = op('SINE', op('MULTIPLY', op('SUBTRACT', op('MULTIPLY', R, 10.0), prop("phase")), tau))
    wave = op('SUBTRACT', 1.0, op('MULTIPLY', prop("chase"), op('ADD', op('MULTIPLY', run, 0.5), 0.5)))
    altf = op('MAXIMUM', op('ADD', op('MULTIPLY', op('SUBTRACT', op('MULTIPLY', G, 2.0), 1.0), prop("alt")), 1.0), 0.0)
    tw_s = op('SINE', op('MULTIPLY', op('ADD', B, prop("phase")), tau))
    tw = op('SUBTRACT', 1.0, op('MULTIPLY', prop("twk"), op('ADD', op('MULTIPLY', tw_s, 0.5), 0.5)))
    s = op('MULTIPLY', op('MULTIPLY', op('MULTIPLY', prop("glow"), fuse), op('MULTIPLY', wave, altf)), tw)
    s = op('MULTIPLY', s, GLOW_K)
    if swapped is not None:
        s = op('MULTIPLY', s, op('SUBTRACT', 1.0, swapped))
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(gt.outputs["Color"], em.inputs["Color"])
    nt.links.new(s, em.inputs["Strength"])
    out = [n_ for n_ in nt.nodes if n_.bl_idname == "ShaderNodeOutputMaterial"][0]
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(bsdf.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])


class Card:
    def __init__(self, n, edge_mat):
        self.n = n
        W, H = jpg_size(n)
        self.W, self.H = W, H
        if W < H:
            self.cw, self.ch = 5.4, 5.4 * H / W
        else:
            self.cw, self.ch = 8.6, 8.6 * H / W
        self.s = self.cw / W
        w, h, th = self.cw / 2, self.ch / 2, CARD_TH
        me = bpy.data.meshes.new(f"card{n}")
        V = [(-w, -h, th), (w, -h, th), (w, h, th), (-w, h, th),
             (-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)]
        F = [(0, 1, 2, 3), (7, 6, 5, 4), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)]
        me.from_pydata(V, [], F)
        uv = me.uv_layers.new(name="UVMap")
        for p in me.polygons:
            for k, li in enumerate(p.loop_indices):
                uv.data[li].uv = [(0, 0), (1, 0), (1, 1), (0, 1)][k] if p.index == 0 else (0.01, 0.01)
            p.material_index = 0 if p.index == 0 else 1
        me.materials.append(photo_swap_material(n, n in SWAP))
        me.materials.append(edge_mat)
        self.ob = bpy.data.objects.new(f"card{n}", me)
        bpy.context.scene.collection.objects.link(self.ob)
        self.ob["lift"] = 0.0
        for p in GLOW_PROPS:
            self.ob[p] = 0.0
        x, y, r = CARDS[n]
        self.base = Matrix.Translation((x, y, CARD_Z)) @ Matrix.Rotation(math.radians(r), 4, 'Z')
        self.ob.matrix_world = self.base

    def local(self, px, py, z=0.0):
        """Card pixel (x right, y down) -> card-local cm, z above the photo surface."""
        return np.array([(px / self.W - 0.5) * self.cw, (0.5 - py / self.H) * self.ch, CARD_TH + z])

    def localv(self, P, z=0.0):
        P = np.asarray(P, float)
        return np.stack([(P[:, 0] / self.W - 0.5) * self.cw, (0.5 - P[:, 1] / self.H) * self.ch,
                         np.full(len(P), CARD_TH + z)], 1)

    def contains(self, x, y, margin=0.0):
        inv = self.base.inverted()
        p = inv @ Vector((x, y, 0))
        return abs(p.x) <= self.cw / 2 + margin and abs(p.y) <= self.ch / 2 + margin


# ------------------------------------------------------------------ a yarn strand
class Strand:
    """One piece of plied yarn with its own fuzz; the centreline is rewritten every pose."""

    def __init__(self, name, n, ry, color, length_hint, parent=None, plies=3, twist=2.2, sheen=0.85,
                 fuzz_per_cm=150, fuzz_len=0.09, fuzz_col=None, ply_col=None, preview=False, seed=0,
                 sheen_tint=None):
        self.n, self.ry = n, ry
        P0 = np.stack([np.linspace(0, length_hint, n), np.zeros(n), np.full(n, -80.0)], 1)
        self.plies_k, self.twist = plies, twist
        plies_p, self.pr = yk.ply_paths(P0, ry, plies=plies, twist_per_cm=twist)
        mat = lk.yarn_material(f"{name}_yarn", color, ply_freq=55, plies=1, bump=0.35, sheen=sheen)
        if sheen_tint is not None:
            b = [n_ for n_ in mat.node_tree.nodes if n_.bl_idname == "ShaderNodeBsdfPrincipled"][0]
            b.inputs["Sheen Tint"].default_value = (*sheen_tint, 1)
            b.inputs["Roughness"].default_value = 0.55
            b.inputs["Specular IOR Level"].default_value = 0.7
        self.ob = yk.tube_mesh(name, plies_p, self.pr, sides=7, mat=mat)
        self.extra = None
        if ply_col is not None:      # one ply of another colour (silver in 80's black strokes)
            m2 = lk.yarn_material(f"{name}_ply", ply_col, ply_freq=55, plies=1, bump=0.35, sheen=0.9)
            self.ob.data.materials.append(m2)
            npoly = len(self.ob.data.polygons) // plies
            mi = np.zeros(len(self.ob.data.polygons), np.int32)
            mi[:npoly] = 1
            self.ob.data.polygons.foreach_set("material_index", mi)
        per = fuzz_per_cm * (0.4 if preview else 1.0)
        self.fz = yk.StrandFuzz(f"{name}_fuzz", n, ry, per_cm=per, length_cm=length_hint, length=fuzz_len,
                                radius=0.0014, seed=seed + 7,
                                mat=lk.fuzz_material(f"{name}_fuzzm", fuzz_col or color, alpha=0.6))
        if parent is not None:
            self.ob.parent = parent
            self.fz.ob.parent = parent
        self.phase = (seed * 0.37) % 1.0

    def set(self, P, closed=False):
        P = resample_n(P, self.n, closed=closed)
        plies, _ = yk.ply_paths(P, self.ry, plies=self.plies_k, twist_per_cm=self.twist,
                                phase=self.phase * 2 * math.pi)
        yk.update_tube_mesh(self.ob, plies, self.pr, sides=7)
        self.fz.update(P)

    def show(self, on):
        self.ob.hide_render = not on
        self.fz.ob.hide_render = not on


class Glow:
    """A flat ribbon of light lying under a crack: it shows on both sides of the black yarn."""

    def __init__(self, name, n, mat):
        self.n = n
        me = bpy.data.meshes.new(name)
        V = np.zeros((2 * n, 3))
        V[:, 2] = -80
        F = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n - 1)]
        me.from_pydata(V.tolist(), [], F)
        me.materials.append(mat)
        self.ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(self.ob)
        self.ob.visible_shadow = False

    def set(self, P, width=0.09):
        P = resample_n(P, self.n)
        T = np.gradient(P[:, :2], axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        Nrm = np.stack([-T[:, 1], T[:, 0], np.zeros(len(P))], 1)
        u = np.linspace(0, 1, len(P))[:, None]
        w = width * np.clip(np.minimum(u, 1 - u) * 12, 0.2, 1.0)    # tapered ends
        V = np.empty((2 * self.n, 3))
        V[0::2] = P + Nrm * w
        V[1::2] = P - Nrm * w
        self.ob.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
        self.ob.data.update()

    def show(self, on):
        self.ob.hide_render = not on


def glow_material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m, em.inputs["Strength"]


# ------------------------------------------------------------------ the set

# ------------------------------------------------------------------ small shapes
def heart_px(cx, cy, w, h, n=80):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([x / 32 * w + cx, (y + 2.5) / 30 * h + cy], 1)


def ring_points(c, r, n=96, phase=0.0):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + phase
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, c[2])], 1)


def rot_z(P, c, th):
    cs, sn = math.cos(th), math.sin(th)
    Q = P - c
    return np.stack([Q[:, 0] * cs - Q[:, 1] * sn, Q[:, 0] * sn + Q[:, 1] * cs, Q[:, 2]], 1) + c


def add_rest(ob):
    me = ob.data
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3) * np.array(ob.scale, np.float32)
    a = me.attributes.new("rest", 'FLOAT_VECTOR', 'POINT')
    a.data.foreach_set("vector", V.ravel())


def glow_yarn(mat, color):
    nt = mat.node_tree
    out = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"][0]
    src = out.inputs["Surface"].links[0].from_socket
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(src, add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return em.inputs["Strength"]


# ------------------------------------------------------------------ a guest: one drawing out for the night
DZ_CLOTH = KNIT_TOP + 0.04 - CARD_Z - CARD_TH    # from its painted height down onto the cloth


class Guest:
    """One of Taki's drawings, out for the night.  Its strands are kept in the card's space; home is
    exactly where it is painted.  keys = [(t, state)], state None = home (paint on the card) or
    (x, y, rot, dz[, hop]) in world cm, rot in degrees relative to the drawing as painted, hop = the arc of
    the move into this state (default: little walking hops; leaving and coming home are one big hop)."""

    def __init__(self, card, homes, strands, seed, floating=False, grow=1.0):
        self.card, self.homes, self.strands = card, homes, strands
        self.c = np.mean(np.concatenate([h for h, _ in homes]), 0)
        self.inv = card.base.inverted()
        w = card.base @ Vector((float(self.c[0]), float(self.c[1]), float(self.c[2])))
        self.home_xy = np.array([w.x, w.y])
        P = np.concatenate([h for h, _ in homes])[:, :2] - self.c[:2]
        _, evec = np.linalg.eigh(P.T @ P)
        v = evec[:, 1]
        self.axis = math.degrees(math.atan2(v[1], v[0])) + CARDS[card.n][2]   # long axis, world degrees
        self.length = 2 * float(np.max(np.abs(P @ v)))
        self.floating, self.grow = floating, grow
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0, 6.28)
        self.spin = rng.normal(0, 0.5)
        self.keys = []
        self.fx = None                   # t, guest -> (dz, rot, dx, dy) on top of the keys
        self.t_ret = self.t_land = 1e9   # the dawn hop home (set by the plan)
        self.team = ""
        self.world = False               # strands parented to the card (False) or in world space (True)

    def _v(self, s):
        if s is None:
            return np.array([self.home_xy[0], self.home_xy[1], 0.0, 0.0]), None
        return np.array(s[:4], float), (s[4] if len(s) > 4 else None)

    def at(self, t):
        """None when home; else (x, y, rot, dz, arc, grow 0..1)."""
        K = self.keys
        if not K:
            return None
        if t < K[0][0]:
            s = K[0][1]
            return None if s is None else (*self._v(s)[0], 0.0, 1.0)
        for (t0, s0), (t1, s1) in zip(K, K[1:]):
            if t0 <= t < t1:
                break
        else:
            s = K[-1][1]
            return None if s is None else (*self._v(s)[0], 0.0, 1.0)
        if s0 is None and s1 is None:
            return None
        (v0, _), (v1, hop) = self._v(s0), self._v(s1)
        f = seg(t, t0, t1)
        v = v0 * (1 - f) + v1 * f
        dist = float(np.linalg.norm(v1[:2] - v0[:2]))
        if s0 is None or s1 is None:            # off the card or back onto it: one hop
            arc = (hop if hop is not None else 1.0 + 0.18 * dist) * math.sin(math.pi * f)
            return (*v, arc, f if s0 is None else 1 - f)
        if hop is not None:
            arc = hop * math.sin(math.pi * f)
        elif self.floating or dist < 0.05:
            arc = 0.0
        else:                                    # little hops, at most four a second
            n = max(1, min(round(dist / 1.1), round((t1 - t0) * 4)))
            arc = 0.28 * abs(math.sin(math.pi * n * f))
        return (*v, arc, 1.0)

    def home(self, t):
        return self.at(t) is None

    def pose(self, t, step):
        st = self.at(t)
        on = st is not None
        for s in self.strands:
            s.show(on)
        if not on:
            return
        x, y, rot, dz, arc, gf = st
        ddz, drot, dx, dy = self.fx(t, self) if self.fx else (0.0, 0.0, 0.0, 0.0)
        o = self.inv @ Vector((x + dx, y + dy, CARD_Z))
        off = np.array([o.x - self.c[0], o.y - self.c[1], 0.0])
        th = math.radians(rot + drot)
        sc = 1 + (self.grow - 1) * gf
        for (H, closed), s in zip(self.homes, self.strands):
            Q = H.copy()
            Q[:, :2] = self.c[:2] + (Q[:, :2] - self.c[:2]) * sc
            P = rot_z(Q, self.c, th) + off
            P[:, 2] += dz + arc + ddz
            P = P + hand_jitter(step, len(P), 0.004, int(self.ph * 100))
            if self.world:                       # card-rest coordinates -> world
                M = np.array(self.card.base)
                P = P @ M[:3, :3].T + M[:3, 3]
            s.set(P, closed=closed)


# ------------------------------------------------------------------ the set
CLOCK = np.array([4.5, 42.0])            # the alarm clock stands at the far end, in front of the window
WINDOW_SPOT = np.array([16.5, 47.5, 8.0])  # where the bubble hovers, looking out at the dawn


class Set:
    def __init__(self, preview=False):
        self.preview = preview
        sc = bpy.context.scene
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        sc.unit_settings.scale_length = 0.01
        sc.render.fps = FPS
        self.cloth_col = (0.052, 0.020, 0.030)          # plum-black knit: Taki's gothic
        self._table()
        edge = lk.plain_material("card_edge", (0.80, 0.79, 0.76), rough=0.5)
        self.cards = {n: Card(n, edge) for n in CARDS}
        self._wall()
        self._clock()
        self._guests()
        self._messengers()
        self._bubble()
        self._charm()
        self._lights()
        self._camera()
        choreograph(self)
        w = sc.world or bpy.data.worlds.new("w")
        sc.world = w
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.002, 0.002, 0.004, 1)

    # -- knitted cloth: real stitches where the story happens, the knit map beyond
    def _table(self):
        W, Hh, ry = 0.42, 0.32, 0.095
        x0, x1, y0, y1 = -9.0, 39.0, -9.5, 27.5
        cols, rows = int((x1 - x0) / W), int((y1 - y0) / Hh)
        legs = yk.knit_legs(cols, rows, W, Hh, ry, seed=3, origin=(x0, y0, 0.0))
        mat = lk.yarn_material("cloth", self.cloth_col, ply_freq=22, sheen=0.85, color_var=0.16)
        self.table = yk.tube_mesh("cloth", legs, ry, sides=6, mat=mat)
        R, N = yk.fuzz_points_on_paths(legs, ry, per_cm=11 if not self.preview else 4, seed=4)
        yk.fuzz_curves("cloth_fuzz", R, N, length=0.10, radius=0.0018, seed=5,
                       mat=lk.fuzz_material("cloth_fuzzm", (0.16, 0.06, 0.08), alpha=0.5))
        H = os.path.join(HERE, "textures", "knit_height.png")
        bpy.ops.mesh.primitive_plane_add(size=1, location=(15.0, 4.5, 0.12))
        far = bpy.context.object
        far.scale = (140, 113, 1)
        far.data.materials.append(lk.knit_mesh_material("far_cloth", self.cloth_col, H, stitch_cm=0.42, sheen=0.8))
        add_rest(far)

    # -- the far wall of the room (Codex plate A01 with its sun painted out), always out of focus.
    #    One disc rides in the window glass: the moon at night, the sun only once the bubble is home.
    def _wall(self):
        img = os.path.join(HERE, "textures", "window_nosun.png")
        bpy.ops.mesh.primitive_plane_add(size=1, location=(17.0, 62.0, 13.0), rotation=(math.radians(90), 0, 0))
        wall = bpy.context.object
        wall.scale = (96, 54.0, 1)
        m = bpy.data.materials.new("wall")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(img)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(tex.outputs["Color"], mix.inputs[6])
        self.wall_tint = mix.inputs[7]
        nt.links.new(mix.outputs[2], em.inputs["Color"])
        self.wall_glow = em.inputs["Strength"]
        # the disc: distance in plate pixels from a centre that moves
        uv = nt.nodes.new("ShaderNodeTexCoord")
        cen = nt.nodes.new("ShaderNodeCombineXYZ")
        self.disc_u, self.disc_v = cen.inputs[0], cen.inputs[1]
        d = nt.nodes.new("ShaderNodeVectorMath")
        d.operation = 'SUBTRACT'
        nt.links.new(uv.outputs["UV"], d.inputs[0])
        nt.links.new(cen.outputs[0], d.inputs[1])
        sc = nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = 'MULTIPLY'
        sc.inputs[1].default_value = (1672.0, 941.0, 0.0)
        nt.links.new(d.outputs[0], sc.inputs[0])
        ln = nt.nodes.new("ShaderNodeVectorMath")
        ln.operation = 'LENGTH'
        nt.links.new(sc.outputs[0], ln.inputs[0])
        core = nt.nodes.new("ShaderNodeMapRange")
        nt.links.new(ln.outputs["Value"], core.inputs["Value"])
        self.disc_r0, self.disc_r1 = core.inputs["From Min"], core.inputs["From Max"]
        halo = nt.nodes.new("ShaderNodeMapRange")
        nt.links.new(ln.outputs["Value"], halo.inputs["Value"])
        self.halo_r0, self.halo_r1 = halo.inputs["From Min"], halo.inputs["From Max"]
        h2 = nt.nodes.new("ShaderNodeMath")
        h2.operation = 'MULTIPLY'
        nt.links.new(halo.outputs[0], h2.inputs[0])
        nt.links.new(halo.outputs[0], h2.inputs[1])
        h3 = nt.nodes.new("ShaderNodeMath")
        h3.operation = 'MULTIPLY_ADD'
        nt.links.new(h2.outputs[0], h3.inputs[0])
        h3.inputs[1].default_value = 0.35
        nt.links.new(core.outputs[0], h3.inputs[2])
        glass = nt.nodes.new("ShaderNodeTexImage")
        glass.image = bpy.data.images.load(os.path.join(HERE, "textures", "window_glass.png"))
        glass.image.colorspace_settings.name = 'Non-Color'
        gm = nt.nodes.new("ShaderNodeMath")
        gm.operation = 'MULTIPLY'
        nt.links.new(h3.outputs[0], gm.inputs[0])
        nt.links.new(glass.outputs["Color"], gm.inputs[1])
        st = nt.nodes.new("ShaderNodeMath")
        st.operation = 'MULTIPLY'
        nt.links.new(gm.outputs[0], st.inputs[0])
        self.disc_strength = st.inputs[1]
        dem = nt.nodes.new("ShaderNodeEmission")
        self.disc_color = dem.inputs["Color"]
        nt.links.new(st.outputs[0], dem.inputs["Strength"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(em.outputs[0], add.inputs[0])
        nt.links.new(dem.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out.inputs["Surface"])
        wall.data.materials.append(m)
        wall.visible_shadow = False
        wall.visible_diffuse = False
        wall.visible_glossy = False

    def set_disc(self, px, py, r, color, strength):
        """The moon or the sun at plate pixel (px, py), radius r."""
        self.disc_u.default_value = px / 1672.0
        self.disc_v.default_value = 1.0 - py / 941.0
        self.disc_r0.default_value = r
        self.disc_r1.default_value = r * 0.82
        self.halo_r0.default_value = r * 4.0
        self.halo_r1.default_value = r
        self.disc_color.default_value = (*color, 1.0)
        self.disc_strength.default_value = strength

    # -- a knitted alarm clock: plum body, bone-white face, two bells and a hammer
    def _clock(self):
        H = os.path.join(HERE, "textures", "knit_height.png")
        self.clock = bpy.data.objects.new("clock", None)
        bpy.context.scene.collection.objects.link(self.clock)
        self.clock.location = (CLOCK[0], CLOCK[1], KNIT_TOP)
        self.clock_cz = 3.75

        def part(ob, mat, rest=True):
            if rest:
                add_rest(ob)
            ob.data.materials.append(mat)
            ob.parent = self.clock
            ob.data.polygons.foreach_set("use_smooth", np.ones(len(ob.data.polygons), dtype=bool))
            return ob
        body_m = lk.knit_mesh_material("clock_body", (0.10, 0.02, 0.035), H, stitch_cm=0.24, sheen=0.9)
        bell_m = lk.knit_mesh_material("clock_bell", (0.42, 0.05, 0.04), H, stitch_cm=0.18, sheen=0.9)
        face_m = lk.knit_mesh_material("clock_face", (0.80, 0.76, 0.68), H, stitch_cm=0.12, sheen=0.6)
        ink = lk.plain_material("clock_ink", (0.015, 0.012, 0.015), rough=0.8)
        cz = self.clock_cz
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=3.0, depth=1.6, location=(0, 0, cz),
                                            rotation=(math.radians(90), 0, 0))
        part(bpy.context.object, body_m)
        bpy.ops.mesh.primitive_torus_add(major_radius=2.92, minor_radius=0.32, location=(0, -0.8, cz),
                                         rotation=(math.radians(90), 0, 0), major_segments=64, minor_segments=12)
        part(bpy.context.object, body_m)
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=2.62, depth=0.1, location=(0, -0.78, cz),
                                            rotation=(math.radians(90), 0, 0))
        part(bpy.context.object, face_m)
        for k in range(12):
            a = k * math.pi / 6
            rr = 2.15 if k % 3 else 2.05
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.13 if k % 3 else 0.2, segments=12, ring_count=8,
                                                 location=(rr * math.sin(a), -0.86, cz + rr * math.cos(a)))
            part(bpy.context.object, ink, rest=False)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(0, -0.95, cz))
        part(bpy.context.object, ink, rest=False)
        self.bells = []
        for sx in (-1, 1):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=1.15, segments=32, ring_count=16,
                                                 location=(sx * 1.85, 0.0, cz + 2.75))
            b = part(bpy.context.object, bell_m)
            b.scale = (1, 1, 0.8)
            b.rotation_euler = (0, math.radians(-sx * 30), 0)
            self.bells.append((b, sx))
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.12, depth=1.4, location=(0, 0, cz + 3.3))
        stem = part(bpy.context.object, body_m)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.32, location=(0, 0, cz + 4.0))
        knob = part(bpy.context.object, bell_m)
        self.hammer = (stem, knob)
        for sx in (-1, 1):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.55, location=(sx * 1.9, 0.0, 0.55))
            part(bpy.context.object, body_m)
        pv = self.preview
        self.hand_h = Strand("clock_hour", 60, 0.11, (0.02, 0.018, 0.02), 1.4, parent=self.clock, preview=pv,
                             seed=90, fuzz_per_cm=80)
        self.hand_m = Strand("clock_min", 80, 0.085, (0.02, 0.018, 0.02), 2.0, parent=self.clock, preview=pv,
                             seed=91, fuzz_per_cm=80)

    def clock_hands(self, minutes):
        """minutes after midnight (12-hour dial); hands lie on the face (clock space, face toward -y)."""
        cz = self.clock_cz
        for s, L, ang, y in ((self.hand_h, 1.35, ((minutes / 60) % 12) * math.pi / 6, -0.98),
                             (self.hand_m, 2.0, (minutes % 60) * math.pi / 30, -1.10)):
            u = np.linspace(-0.18, 1, s.n)[:, None]
            d = np.array([math.sin(ang), 0, math.cos(ang)])
            P = np.array([0, y, cz]) + u * L * d
            s.set(P)

    # -- the four cards whose drawings spend the night on the cloth (cluster in the middle)
    def _guests(self):
        self.guests = {}
        # (card, landing jolt at dawn, stagger, where each one sleeps (world x, y, rot), floating)
        plan = {
            81: (69.94, 0.05, [(4.0, 22.9, 20), (5.2, 20.9, -35), (4.1, 19.2, 60), (5.4, 24.4, -10)], False),
            72: (70.76, 0.04, [(24.7, 25.0, 30), (26.5, 24.0, -20), (25.2, 22.5, 55), (27.0, 21.3, 10),
                               (24.8, 20.3, -40), (26.3, 18.9, 25), (25.1, 17.8, -15)], False),
            70: (71.64, 0.08, [(15.6, 12.8, -8), (16.1, 8.9, 12)], True),
            68: (72.18, 0.035, [(6.4, 13.9, 70), (5.9, 12.9, -25), (6.9, 12.1, 40), (5.7, 11.2, -70),
                                (6.5, 10.5, 15), (6.0, 9.6, 85), (7.0, 8.9, -35), (5.9, 8.0, 50),
                                (6.7, 7.2, -10)], False),
        }
        for n, (tg, dt, spots, floating) in plan.items():
            c = self.cards[n]
            d = json.load(open(os.path.join(PREP, f"{n}.json")))
            lst = []
            for k, (e, (ox, oy, orot)) in enumerate(zip(d["guests"], spots)):
                g = self._guest(c, n, k, e, floating)
                g.sleep = (ox, oy, orot, 1.2 if floating else DZ_CLOTH + 0.05 * (k % 3))
                g.t_ret = tg + dt * k
                g.t_land = g.t_ret + 0.42
                lst.append(g)
            self.guests[n] = (lst, floating)
        # 67's small bubble: the skeleton's head for the dance; sleeps above the bones, home on "shake"
        c = self.cards[67]
        d = json.load(open(os.path.join(PREP, "67.json")))
        self.noggin = self._guest(c, 67, 9, {"ring": d["rings"][0]}, False, ry=0.08, grow=1.3)
        self.noggin.r = d["rings"][0][2] * c.s * 1.3
        self.noggin.sleep = (5.6, 15.2, 0.0, DZ_CLOTH)
        self.noggin.t_ret, self.noggin.t_land = 72.30, 72.72

    # -- 78's three "!" sparks and 73's little arrow: the messengers that wake the table
    def _messengers(self):
        for n, col, ry, grow in ((78, (0.80, 0.17, 0.05), 0.085, 1.0), (73, (0.92, 0.92, 0.90), 0.075, 2.4)):
            c = self.cards[n]
            d = json.load(open(os.path.join(PREP, f"{n}.json")))
            lst = [self._guest(c, n, k, e, False, color=col, ry=ry, grow=grow) for k, e in enumerate(d["guests"])]
            for g in lst:
                for s in g.strands:            # they carry a little light of their own across the dark table
                    glow_yarn(s.ob.data.materials[0], col).default_value = 0.9 if n == 78 else 0.6
            self.guests[n] = (lst, False)

    def _guest(self, c, n, k, e, floating, color=None, ry=0.085, grow=1.0):
        pv = self.preview
        bone = (0.86, 0.83, 0.76)
        cloud = (0.90, 0.92, 0.95)
        red = (0.62, 0.05, 0.035)
        black = (0.02, 0.018, 0.022)
        rim = (0.88, 0.88, 0.86)
        homes, strands = [], []
        seed = n * 100 + k
        if "outline" in e:
            O = c.localv(np.array(e["outline"], float))
            O = resample_n(O, 90, closed=True)[:-1]
            cen = O.mean(0)
            col, ry = (bone, 0.065) if n == 68 else (cloud, 0.08)
            scales = (1.0, 0.55) if n == 68 else (1.0, 0.70, 0.42)
            for j, sc_ in enumerate(scales):
                Hp = cen + (O - cen) * np.array([sc_, sc_, 1])
                Hp[:, 2] = CARD_TH + ry
                L = yk.arclen(np.concatenate([Hp, Hp[:1]]))[-1]
                homes.append((Hp, True))
                strands.append(Strand(f"g{n}_{k}_{j}", max(60, int(L * 45)), ry, col, L, parent=c.ob,
                                      preview=pv, seed=seed + j, fuzz_per_cm=130))
        elif "strokes" in e:
            for j, P in enumerate(e["strokes"]):
                Hp = resample_n(c.localv(np.array(P, float)), 40)
                Hp[:, 2] = CARD_TH + ry + (0.05 if j else 0.0)
                L = yk.arclen(Hp)[-1]
                homes.append((Hp, False))
                strands.append(Strand(f"g{n}_{k}_{j}", 40, ry, color or red, max(L, 1.0), parent=c.ob,
                                      preview=pv, seed=seed + j, fuzz_per_cm=130))
        elif "ring" in e:                  # a drawn bubble: one round strand
            cx, cy, r = e["ring"]
            a = np.linspace(0, 2 * math.pi, 72, endpoint=False)
            Hp = c.localv(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1), ry)
            L = yk.arclen(np.concatenate([Hp, Hp[:1]]))[-1]
            homes.append((Hp, True))
            strands.append(Strand(f"g{n}_{k}_0", max(60, int(L * 45)), ry, color or (0.92, 0.93, 0.95), L,
                                  parent=None, preview=pv, seed=seed, twist=2.8))
        elif "heart" in e:
            cx, cy, w, h = e["heart"]
            sp = np.concatenate([heart_px(cx, cy + 4, w * s_ * 0.8, h * s_ * 0.8, 60)
                                 for s_ in (1.0, 0.74, 0.5, 0.26)])
            Hs = c.localv(sp, 0.0)
            Hs[:, 2] = CARD_TH + 0.075
            Ho = c.localv(heart_px(cx, cy + 4, w * 1.0, h * 1.0, 80), 0.0)
            Ho[:, 2] = CARD_TH + 0.09
            for j, (Hp, col, ry_, closed) in enumerate(((Hs, black, 0.075, False), (Ho, rim, 0.06, True))):
                L = yk.arclen(Hp)[-1]
                homes.append((Hp, closed))
                strands.append(Strand(f"g{n}_{k}_{j}", max(80, int(L * 40)), ry_, col, L, parent=c.ob,
                                      preview=pv, seed=seed + j, fuzz_per_cm=130))
        g = Guest(c, homes, strands, seed, floating=floating, grow=grow)
        g.world = "ring" in e            # its strands live in world space, not on the card
        return g

    # -- the dreamer: 67's big bubble, out at the window
    def _bubble(self):
        c = self.cards[67]
        d = json.load(open(os.path.join(PREP, "67.json")))
        cx, cy, r = d["rings"][1]
        self.b_home = np.array(c.base @ Vector(c.local(cx, cy, 0.085)))
        self.b_r = r * c.s
        self.bubble = Strand("dreamer", 150, 0.085, (0.92, 0.93, 0.95), 2 * math.pi * self.b_r, preview=self.preview,
                             seed=70, twist=2.8)
        # a dream glows a little in the dark, so it can be followed across the night table
        self.bubble_glow = glow_yarn(self.bubble.ob.data.materials[0], (0.80, 0.88, 1.0))

    # -- 79's omamori bow: the left loop becomes a lasso
    def _charm(self):
        pv = self.preview
        red = (0.72, 0.045, 0.035)
        c = self.cards[79]
        d = json.load(open(os.path.join(PREP, "79.json")))
        self.knot = c.local(*d["heart"]["c"])
        self.loopL0 = c.localv(catmull(np.array(d["loop_left"], float), 10, closed=True), 0.0)
        self.loopR0 = c.localv(catmull(np.array(d["loop_right"], float), 10, closed=True), 0.0)
        self.loopL = Strand("bowL79", 200, 0.10, red, 7.0, parent=c.ob, preview=pv, seed=60)
        self.loopR = Strand("bowR79", 200, 0.10, red, 7.0, parent=c.ob, preview=pv, seed=61)
        hc = d["heart"]
        sp = np.concatenate([heart_px(hc["c"][0], hc["c"][1] + 6, hc["w"] * s_ * 1.05, hc["h"] * s_ * 1.05, 70)
                             for s_ in np.linspace(1.0, 0.22, 5)])
        self.heart0 = c.localv(sp, 0.0)
        self.heartw0 = c.localv(heart_px(hc["c"][0], hc["c"][1] + 6, hc["w"] * 1.22, hc["h"] * 1.22, 90), 0.0)
        self.heart = Strand("heart79", 460, 0.085, red, 13.0, parent=c.ob, preview=pv, seed=62)
        self.heart_w = Strand("heartw79", 170, 0.065, (0.86, 0.85, 0.82), 4.0, parent=c.ob, preview=pv, seed=63)
        self.lasso = Strand("lasso79", 320, 0.10, red, 18.0, preview=pv, seed=64)

    def _lights(self):
        sc = bpy.context.scene

        def area(name, loc, target, size, energy, color):
            ld = bpy.data.lights.new(name, 'AREA')
            ld.size = size
            ld.energy = energy
            ld.color = color
            ob = bpy.data.objects.new(name, ld)
            sc.collection.objects.link(ob)
            ob.location = loc
            ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
            return ob

        def sun(name, toward_light, energy, color, angle):
            ld = bpy.data.lights.new(name, 'SUN')
            ld.energy = energy
            ld.angle = math.radians(angle)
            ld.color = color
            ob = bpy.data.objects.new(name, ld)
            sc.collection.objects.link(ob)
            ob.rotation_euler = Vector(toward_light).to_track_quat('Z', 'Y').to_euler()
            return ob
        # night: moonlight through the window, cool and low
        self.moon = sun("moon", (-0.45, 0.70, 0.95), 0.85, (0.55, 0.66, 1.0), 1.5)
        self.fill = area("fill", (15, -60, 40), (15, 10, 0), 40.0, 2600, (0.55, 0.62, 1.0))
        self.rim = area("rim", (15, 58, 14), (15, 0, 0), 30.0, 2600, (0.6, 0.65, 1.0))
        self.clock_fill = area("clock_fill", (CLOCK[0] + 4, CLOCK[1] - 16, 9), (CLOCK[0], CLOCK[1], 4), 8.0, 900,
                               (0.70, 0.76, 1.0))
        # the desk lamp, off screen above the near left corner: on until midnight
        self.lamp = area("lamp", (-12, -6, 40), (14, 18, 0), 14.0, 0.0, (1.0, 0.66, 0.36))
        # dawn: a low warm sun from the window; a hidden blocker over the table makes its edge sweep
        self.dawn = sun("dawn", (0.55, 0.62, 0.85), 0.0, (1.0, 0.70, 0.42), 1.2)   # its glare misses the camera
        bpy.ops.mesh.primitive_plane_add(size=1, location=(15, -150, 14.0))
        self.blocker = bpy.context.object
        self.blocker.scale = (220, 300, 1)
        for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                     "visible_volume_scatter"):
            setattr(self.blocker, attr, False)
        bc = bpy.data.collections.new("dawn_only_blocker")
        bc.objects.link(self.blocker)
        for L in (self.moon, self.fill, self.rim, self.clock_fill):
            L.light_linking.blocker_collection = bc
        for item in bc.collection_objects:
            item.light_linking.link_state = 'EXCLUDE'

    def set_dawn_edge(self, y_edge):
        """Sunlight reaches the cloth for y > y_edge."""
        tan_e = 0.85 / 0.62                  # rise per cm travelled toward the window (+y)
        yb = y_edge + 14.0 / tan_e
        self.blocker.location.y = yb - 150.0

    def _camera(self):
        sc = bpy.context.scene
        cd = bpy.data.cameras.new("cam")
        cd.lens = 50
        cd.sensor_width = 36
        cd.dof.use_dof = True
        self.cam = bpy.data.objects.new("cam", cd)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam

    def look(self, eye, target, focus=None, fstop=8.0, lens=50.0):
        self.cam.location = Vector(eye)
        d = Vector(target) - Vector(eye)
        self.cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        self.cam.data.lens = lens
        f = Vector(focus) if focus is not None else Vector(target)
        self.cam.data.dof.focus_distance = float((f - Vector(eye)).length)
        self.cam.data.dof.aperture_fstop = fstop


# ------------------------------------------------------------------ the story (song time t)
JOLTS = [(68.90, 0.25), (69.94, 0.40), (70.76, 0.55), (71.64, 0.70), (72.18, 1.30)]   # And / if / world / to / shake
RING = (66.58, 72.60)            # the alarm rings from "awake" until everyone is home
LAND = 77.14                     # "awake": the bubble is home
WINK = 79.35
MIDNIGHT = 5.71                  # the clock reaches twelve and the lamp goes off
FLICKER = (6.95, 7.45)           # the lamp comes on once more: the lifting "!" snaps back to paint
LEAVE = 36.25                    # the bubble lifts off 67
SUNRISE = 77.42                  # the sun clears the trees only after the bubble is home
HIT = 14.93                      # 73's arrow lands in 76 ("bullseye" 14.76)
SKEL = (15.6, 16.0)              # where the skeleton dances, in the middle aisle


def t_wave(n):
    """The wake runs out from 76 (where the arrow hit) across the whole table."""
    if n == 76:
        return HIT
    x, y, _ = CARDS[n]
    return 15.65 + 0.06 * math.hypot(x - CARDS[76][0], y - CARDS[76][1])


def shake_amount(t):
    return sum(a * bump(t, tj, 0.04, 0.26) for tj, a in JOLTS)


WAKE_HOPS = {78: [(7.80, 0.25)], 69: [(10.26, 0.2), (13.14, 0.35)], 73: [(13.68, 0.2)], 76: [(HIT, 0.45)],
             71: [(20.25, 0.15)], 75: [(48.92, 0.2)], 80: [(48.92, 0.2)], 74: [(52.6, 0.15)]}


def card_hop(n, t):
    rng = np.random.default_rng(n * 31)
    ph = rng.uniform(0, 0.05)
    tx, ty = rng.normal(0, 0.12), rng.normal(0, 0.12)
    ev = WAKE_HOPS.get(n, []) + [(t_wave(n), 0.22)]
    # the chorus: the whole table dances, a few cards on each beat
    ev += [(b, 0.12) for i, b in enumerate(beats_in(42.84, 52.5)) if (i + n) % 4 == 0]
    dz = sum(a * bump(t, tj + ph, 0.06, 0.24) for tj, a in ev)
    dz += sum(a * (0.10 if a < 1 else 0.30) * bump(t, tj + ph, 0.05, 0.22) for tj, a in JOLTS)
    if dz < 1e-4:
        return 0.0, 0.0, 0.0
    return dz, dz * tx, dz * ty


def clock_minutes(t):
    """11:58 at the start, twelve at MIDNIGHT; the night spins by to 5:57; then on beats to 6:00 on "awake"."""
    if t < 55.4:
        return 718 + spring(t, 5.04, 0.10, 2.6, 6.0) + spring(t, MIDNIGHT, 0.10, 2.6, 6.0)
    if t < 59.0:
        return 720 + 357 * seg(t, 55.4, 58.6)
    m = 1077.0
    for tj in (63.599, 64.923, 66.58):
        m += spring(t, tj, 0.10, 2.6, 6.0)
    return m


def lamp_on(t):
    return t < MIDNIGHT or FLICKER[0] <= t < FLICKER[1]


def bubble_state(S, t):
    """(centre, tilt 0..1 (0 = facing the window, 1 = lying flat)) of the dreamer."""
    W = WINDOW_SPOT + np.array([0.10 * math.sin(1.7 * t), 0.0, 0.16 * math.sin(2 * math.pi * 0.45 * t)])
    home = S.b_home
    if t < LEAVE:
        return home, 1.0
    if t < 42.6:            # up off the card, past 77, over the far rows to the window
        keys = [(LEAVE, home), (36.85, home + np.array([0, 0, 1.5])), (37.52, home + np.array([0.4, 0.3, 1.9])),
                (38.40, (27.4, 6.4, 2.8)), (38.95, (29.4, 9.6, 2.5)), (39.60, (27.6, 20.0, 4.6)), (41.00, (21.0, 38.0, 7.2)), (42.60, W)]
        c = track(t, keys)
        c[2] += 0.12 * math.sin(2 * math.pi * 0.9 * t) * seg(t, 36.85, 37.3)
        return c, 1 - seg(t, LEAVE, 36.85)
    if t < 72.65:
        return W, 0.0
    if t < 75.55:
        keys = [(72.65, W), (73.25, (15.5, 33.0, 7.8)), (73.95, (14.2, 19.0, 6.6)), (74.65, (13.2, 9.8, 5.4)),
                (74.95, (13.1, 9.4, 5.35)), (75.55, (12.6, 7.2, 4.9))]
        return track(t, keys, linear), 0.0
    keys = [(75.94, (12.6, 7.2, 4.9)), (76.40, (12.0, 4.4, 4.2)), (76.90, home + np.array([0.4, 1.0, 1.4])),
            (LAND, home)]
    c = track(t, keys)
    c[2] += 0.12 * bump(t, 75.55, 0.05, 0.25)         # caught: a little jerk
    return c, seg(t, 76.2, 76.95)


# ------------------------------------------------------------------ the night's choreography
def out(x, y, rot=0.0, dz=DZ_CLOTH, hop=None):
    return (x, y, rot, dz) if hop is None else (x, y, rot, dz, hop)


def skeleton_head(bones, which, sway, r):
    """Where the skeleton's borrowed head (67's small bubble, radius r) sits above its neck."""
    spine = max(b.length for b in bones) * 0.9
    lean = (-0.18 if which == 0 else 0.18)
    return SKEL[0] + sway + lean, SKEL[1] + spine / 2 + 0.25 + r + 0.12


def skeleton_pose(bones, which, sway):
    """Nine bones as a little dancing skeleton lying on the cloth, head toward the window (+y).
    which 0 / 1: the two poses it swaps between on the beat.  Returns one out() per bone."""
    order = sorted(range(len(bones)), key=lambda i: -bones[i].length)
    roles = ["spine", "thighL", "thighR", "armL", "armR", "shinL", "shinR", "foreL", "foreR"]
    L = {roles[j]: bones[i].length * 0.9 for j, i in enumerate(order)}
    cx, cy = SKEL[0] + sway, SKEL[1]
    neck = np.array([cx, cy + L["spine"] / 2 + 0.25])
    hip = np.array([cx, cy - L["spine"] / 2 + 0.25])
    A = {  # joint angles, degrees (0 = +x, 90 = toward the window)
        0: dict(armL=150, foreL=105, armR=30, foreR=75, thighL=255, shinL=265, thighR=285, shinR=275),
        1: dict(armL=200, foreL=245, armR=-20, foreR=-65, thighL=225, shinL=200, thighR=280, shinR=272),
    }[which]
    P = {"spine": ((neck + hip) / 2, 90.0)}
    for side, sx in (("L", -1), ("R", 1)):
        sh = neck + np.array([0.25 * sx, -0.15])
        a1, a2 = A["arm" + side], A["fore" + side]
        d1 = np.array([math.cos(math.radians(a1)), math.sin(math.radians(a1))])
        d2 = np.array([math.cos(math.radians(a2)), math.sin(math.radians(a2))])
        el = sh + d1 * L["arm" + side]
        P["arm" + side] = (sh + d1 * L["arm" + side] / 2, a1)
        P["fore" + side] = (el + d2 * L["fore" + side] / 2, a2)
        hp = hip + np.array([0.22 * sx, 0.0])
        a3, a4 = A["thigh" + side], A["shin" + side]
        d3 = np.array([math.cos(math.radians(a3)), math.sin(math.radians(a3))])
        d4 = np.array([math.cos(math.radians(a4)), math.sin(math.radians(a4))])
        kn = hp + d3 * L["thigh" + side]
        P["thigh" + side] = (hp + d3 * L["thigh" + side] / 2, a3)
        P["shin" + side] = (kn + d4 * L["shin" + side] / 2, a4)
    res = [None] * len(bones)
    for j, i in enumerate(order):
        (x, y), ang = P[roles[j]]
        res[i] = out(float(x), float(y), ang - bones[i].axis, DZ_CLOTH + 0.02 * (j % 2))
    return res


def choreograph(S):
    """Who is where all night.  Guests leave their cards when the wake reaches them."""
    H, X, C, B = (S.guests[n][0] for n in (81, 72, 70, 68))
    rng = np.random.default_rng(7)
    # popping out where the wake reaches them
    pop = {81: [(7.8, 16.6), (9.6, 16.2), (11.4, 16.7), (13.0, 16.3)],
           72: [(16.4, 24.8), (17.2, 23.4), (15.6, 22.6), (16.9, 21.4), (15.5, 20.2), (16.8, 19.0), (15.9, 17.8)],
           70: [(15.8, 12.2), (25.4, 12.0)],
           68: [(14.2, 13.8), (15.6, 14.2), (17.0, 13.6), (14.4, 12.0), (15.8, 11.6), (17.2, 12.2), (14.6, 10.0),
                (16.0, 9.6), (17.0, 8.4)]}
    # crowding in front of 71 to read its headline
    front = sorted([(x, y) for y in (16.7, 15.6, 14.5) for x in (-2.8, -1.4, 0.0, 1.4, 2.8, 4.2)]
                   + [(4.5, 18.4), (4.7, 19.8)], key=lambda p: math.hypot(p[0] - 0.6, p[1] - 17.6))
    gather = {}
    it = iter(front)
    for g in H + X + B:
        gather[id(g)] = next(it)
    # 決闘: hearts and bones to the north of the aisle, crosses to the south, clouds above the crosses
    north = sorted([(x, y) for y in (18.8, 20.2, 21.6, 23.0, 24.4) for x in (14.3, 15.6, 16.9)],
                   key=lambda p: (p[1], abs(p[0] - 15.6)))
    south = sorted([(x, y) for y in (13.4, 12.0, 10.6) for x in (14.3, 15.6, 16.9)],
                   key=lambda p: (-p[1], abs(p[0] - 15.6)))
    duel = {}
    for g, p in zip(H + B, north):
        duel[id(g)] = p
        g.team = "N"
    for g, p in zip(X, south):
        duel[id(g)] = p
        g.team = "S"
    # the ring round the skeleton
    ring = {}
    for i, g in enumerate(H + X):
        a = 2 * math.pi * i / len(H + X) + 0.3
        ring[id(g)] = (SKEL[0] + 3.3 * math.cos(a), SKEL[1] + 0.3 + 3.9 * math.sin(a))
    sk = [skeleton_pose(B, k % 2, 0.25 * (1 if k % 2 else -1)) for k in range(2)]
    dance_beats = beats_in(42.84, 52.6)

    def walk_keys(g, i, p_pop, p_gather, p_duel, p_push, p_heap, p_party, rot0, floating):
        dz = 1.4 if floating else DZ_CLOTH + 0.05 * (i % 3)
        r = lambda: float(rng.uniform(-30, 30))
        K = [(19.70 + 0.04 * i, out(*p_pop, rot0, dz)), (20.90 + 0.04 * i, out(*p_gather, rot0 + r(), dz)),
             (25.30 + 0.02 * i, out(*p_gather, rot0 + r(), dz)), (26.15, out(*p_duel, r(), dz)),
             (30.22, out(*p_duel, r(), dz)), (32.90, out(*p_push, r(), dz)), (33.38, out(*p_push, r(), dz)),
             (33.95, out(*p_heap, float(rng.uniform(-180, 180)), dz, hop=0.0 if floating else 2.0 + rng.uniform(0, 1.2))),
             (41.30 + 0.03 * i, out(*p_heap, 0.0, dz))]
        K[-1] = (K[-1][0], out(*p_heap, K[-2][1][2], dz))
        K.append((42.60, p_party if isinstance(p_party, tuple) and len(p_party) > 2 else out(*p_party, r(), dz)))
        return K

    groups = ((H, 81, False), (X, 72, False), (C, 70, True), (B, 68, False))
    for lst, n, floating in groups:
        m = len(lst)
        for k, g in enumerate(lst):
            t_pop = t_wave(n) + 0.07 * (m - 1 - k)
            rot0 = float(rng.uniform(-25, 25))
            p_pop = pop[n][k]
            if n == 70:            # the clouds hover over the crowd and the aisle instead of standing
                p_gather = [(4.9, 23.4), (-4.4, 22.8)][k]
                p_duel = [(11.2, 13.6), (20.0, 13.6)][k]
                p_push, p_heap = p_duel, (p_duel[0] + [-1.0, 1.0][k], p_duel[1] + 3.0)
                p_party = out(*[(13.2, 19.8), (18.0, 19.8)][k], [60.0, 120.0][k], 2.6)
                dzc = [2.2, 2.4][k]
                K = [(t_pop, None), (t_pop + 0.6, out(*p_pop, 90.0, 1.4, hop=0.6)),
                     (19.70, out(*p_pop, 90.0, 1.4)), (20.90, out(*p_gather, 90.0, dzc)),
                     (25.30, out(*p_gather, 95.0, dzc)), (26.15, out(*p_duel, 0.0, dzc + 0.6)),
                     (33.38, out(*p_duel, 5.0, dzc + 0.6)), (33.95, out(*p_heap, 70.0 + 40 * k, dzc)),
                     (41.30, out(*p_heap, 70.0 + 40 * k, dzc)), (42.60, p_party)]
            else:
                p_gather = gather[id(g)]
                p_duel = duel[id(g)]
                sgn = -1 if g.team == "N" else 1
                p_push = (p_duel[0], p_duel[1] + 1.9 * sgn)
                rr, aa = 2.4 * math.sqrt(rng.uniform(0, 1)), rng.uniform(0, 2 * math.pi)
                p_heap = (SKEL[0] + rr * math.cos(aa), SKEL[1] + 1.2 * rr * math.sin(aa))
                p_party = sk[0][B.index(g)] if n == 68 else ring[id(g)]
                K = [(t_pop, None), (t_pop + 0.42, out(*p_pop, rot0))]
                K += walk_keys(g, k + 3 * (n % 5), p_pop, p_gather, p_duel, p_push, p_heap, p_party, rot0, False)
            if n == 68:            # the skeleton: swap poses on every beat
                for i, b in enumerate(dance_beats):
                    K.append((b, sk[i % 2][k]))
                    K.append((b + 0.14, out(*sk[(i + 1) % 2][k][:4], hop=0.12)))
            last = K[-1][1]
            K.append((53.60 + 0.05 * k, last))
            ox, oy, orot, odz = g.sleep
            K.append((56.10 + 0.04 * k, out(ox, oy, orot, odz)))
            K.append((g.t_ret, out(ox, oy, orot, odz)))
            K.append((g.t_land, None))
            g.keys = K
            g.fx = party_fx
    # 78's sparks: one peels up before midnight is over and snaps back when the lamp flickers on;
    # then all three hop over to wake 69 and come home on "go"
    sp = S.guests[78][0]
    on69 = [(11.6, 35.2), (10.1, 35.5), (8.7, 35.3)]
    for k, g in enumerate(sp):
        hx, hy = g.home_xy
        t_l = [9.64, 8.94, 8.31][k]
        K = []
        if k == 2:
            K += [(6.50, None), (6.88, out(hx, hy, 8.0, 0.55)), (FLICKER[0] - 0.001, out(hx, hy, 8.0, 0.55)),
                  (FLICKER[0], None)]
        K += [(t_l, None), (t_l + 0.33, out(4.6, 31.2 + 0.9 * k, float(rng.uniform(-60, 60)))),
              (t_l + 0.62, out(*on69[k], float(rng.uniform(-50, 50)), 0.0, hop=0.9)),
              (13.14 + 0.06 * k, out(*on69[k], float(rng.uniform(-50, 50)), 0.0)), (13.14 + 0.06 * k + 0.45, None)]
        g.keys = K
        g.fx = spark_fx
    # 73's arrow: up, turns to aim at 76, draws back, flies on "bullseye", quivers there, flies home
    ar = S.guests[73][0][0]
    hx, hy = ar.home_xy
    aim = -ar.axis + 180.0 if math.cos(math.radians(ar.axis)) > 0 else -ar.axis
    aim = ((aim + 180) % 360) - 180
    ar.keys = [(13.68, None), (14.05, out(hx - 0.2, hy - 0.6, aim, 1.3, hop=0.6)), (14.40, out(hx - 0.2, hy - 0.6, aim, 1.3)),
               (14.70, out(hx - 0.9, hy - 0.6, aim, 1.4)), (14.76, out(hx - 0.9, hy - 0.6, aim, 1.4)),
               (HIT, out(26.1, 31.9, aim + 4, 0.45, hop=0.15)), (19.0, out(26.1, 31.9, aim + 4, 0.45)), (19.45, None)]
    ar.fx = arrow_fx
    # 67's small bubble: slips off while everyone watches the big one at the window, waits below the
    # dance floor, and on the second beat of the dance flies in and lands on the skeleton's neck as its head
    hd = S.noggin
    heads = [skeleton_head(B, k % 2, 0.25 * (1 if k % 2 else -1), hd.r) for k in range(2)]
    b0, b1 = dance_beats[0], dance_beats[1]
    K = [(41.40, None), (41.85, out(12.2, 8.6, 0.0)), (b0 + 0.08, out(12.4, 8.8, 0.0)),
         (b1, out(*heads[1], 0.0, DZ_CLOTH + 0.04, hop=2.4))]
    for i, b in enumerate(dance_beats[1:], start=1):
        K.append((b, out(*heads[i % 2], 0.0, DZ_CLOTH + 0.04)))
        K.append((b + 0.14, out(*heads[(i + 1) % 2], 0.0, DZ_CLOTH + 0.04, hop=0.12)))
    K.append((53.60, K[-1][1]))
    K.append((56.10, out(*hd.sleep)))
    K.append((hd.t_ret, out(*hd.sleep)))
    K.append((hd.t_land, None))
    hd.keys = K
    hd.fx = party_fx
    S.all_guests = [g for lst, _ in S.guests.values() for g in lst] + [hd]


DANCE = [(23.55, 25.30, 0.30), (33.95, 35.50, 0.22), (42.84, 52.50, 0.32)]
LUNGES = [(26.91, 0.5), (27.59, 0.5), (28.74, 1.5), (29.58, 0.6), (30.93, 0.35), (31.6, 0.35), (32.25, 0.35),
          (32.93, 0.35)]


def party_fx(t, g):
    dz = drot = dy = 0.0
    q = g.ph % 1
    if t < g.t_ret:
        if g.floating:
            dz += 0.12 * math.sin(2 * math.pi * 0.5 * t + g.ph) * (t > 18.0)
        skeleton = g.card.n in (68, 67) and 42.6 <= t < 53.6     # the bones and their bubble head
        for a, b, amp in DANCE:
            if a <= t < b and not g.floating and not skeleton:
                beats = beats_in(a - 0.3, b) if amp > 0.25 else [x + h for x in beats_in(a - 0.3, b) for h in (0, 0.33)]
                dz += sum(amp * bump(t, x + 0.04 * q, 0.07, 0.2) for x in beats)
                drot += 12 * sum(bump(t, x + 0.04 * q, 0.07, 0.2) for x in beats) * (1 if q > 0.5 else -1)
        if g.team and 26.2 <= t < 33.38:
            sgn = -1 if g.team == "N" else 1
            lunge = sum(a * bump(t, tb + 0.03 * q, 0.10, 0.32) for tb, a in LUNGES)
            dy += sgn * lunge
            dz += 0.15 * lunge
        if t >= 56.2:              # asleep on the cloth: slow breathing (clouds drift a little)
            dz += (0.04 if not g.floating else 0.18) * math.sin(2 * math.pi * 0.42 * t + g.ph)
        # the alarm: everyone jumps awake, then hops about with the jolts
        dz += 0.55 * bump(t, 66.62 + 0.03 * q, 0.07, 0.28)
        dz += 0.35 * bump(t, 67.62 + 0.04 * q, 0.06, 0.24)
        dz += 0.30 * bump(t, 68.90 + 0.05 * q, 0.06, 0.24)
        drot += math.degrees(0.25 * bump(t, 66.62, 0.07, 0.28) * g.spin)
    return dz, drot, 0.0, dy


def spark_fx(t, g):
    """On 69 the sparks jump on the beat while its theatre lights run."""
    dz = sum(0.45 * bump(t, b + 0.05 * (g.ph % 1), 0.07, 0.22) for b in (10.89, 11.61, 12.33, 13.03))
    return dz, 20 * dz * (1 if g.ph > 3 else -1), 0.0, 0.0


def arrow_fx(t, g):
    return 0.0, wobble(t, HIT, 14.0, 11.0, 3.5), 0.0, 0.0


# ------------------------------------------------------------------ the cards waking
def glow_state(n, t):
    """glow, front, chase, phase, alt, twk for card n at t (see add_glow)."""
    tw = t_wave(n)
    awake = seg(t, tw, tw + 0.5) * (1 - seg(t, 54.5, 57.5))
    g = max(0.18 * awake, 1.0 * bump(t, tw, 0.1, 0.9))
    front, chase, phase, alt, twk = 1.1, 0.0, 0.0, 0.0, 0.0
    if n == 78:
        if t < FLICKER[0]:
            g = 0.45 * seg(t, 6.40, 6.70)
        elif t < FLICKER[1]:
            g = 0.0
        elif t < 7.80:
            g = 0.35 * seg(t, FLICKER[1], 7.7)
        else:
            g = max(g, 1.2 * (1 - 0.8 * seg(t, 10.0, 11.5)))
            front = 0.05 + 1.05 * seg(t, 7.80, 8.90, linear)
    elif n == 69 and t >= 10.26:
        g = max(g, (1.1 + 1.3 * bump(t, 13.14, 0.06, 0.6)) * (1 - 0.8 * seg(t, 13.6, 15.0)))
        front = 1.1 * seg(t, 10.26, 11.6, linear)
        chase = 0.7 * seg(t, 11.6, 11.9) * (1 - seg(t, 13.1, 13.3))
        phase = (t - 11.6) * 1.4
    elif n == 73 and t >= 13.36:
        g = max(g, 1.0 * (1 - 0.8 * seg(t, 15.0, 16.0)))
        front = 1.1 * seg(t, 13.36, 14.2, linear)
    elif n == 76 and t >= HIT:
        g = max(g, (1.0 + 0.8 * bump(t, HIT, 0.05, 0.5)) * (1 - 0.7 * seg(t, 18.0, 19.0)))
        bs = beats_in(15.6, 18.4)
        if bs and bs[0] <= t < 18.4:
            alt = 1.0 if sum(1 for b in bs if b <= t) % 2 else -1.0
        if 25.30 <= t < 33.4:                        # 決闘: the duel's poster
            g = max(g, 1.2 if t < 26.2 else 0.6)
            bs = beats_in(25.3, 33.4)
            alt = 0.8 if sum(1 for b in bs if b <= t) % 2 else -0.8
    elif n == 71 and 19.68 <= t < 26.0:
        g = max(g, 1.1 * (1 - seg(t, 25.3, 26.0)))
        front = 0.02 + 1.08 * seg(t, 20.25, 23.6, linear)
    elif n == 77:
        twk, phase = 0.85, t * 1.6
        if 35.56 <= t < 38.62:
            g = max(g, 1.8)
        elif 38.62 <= t < 39.30:                     # looks the other way: every sparkle goes dark at once
            g = 0.0
        elif 39.30 <= t < 42.0:                      # the bubble has gone by
            g = max(g, 1.3 * seg(t, 39.30, 39.42))
        else:
            g = max(g, 0.55 * awake)
    elif n == 75 and 48.80 <= t < 53.5:
        g = max(g, 1.3 * (1 - seg(t, 52.5, 53.5)))
        front = 0.05 + 1.05 * seg(t, 48.92, 50.40, linear)
        alt = -1.0 * (1 - seg(t, 50.5, 50.8))
        chase, phase = 0.5 * seg(t, 50.7, 51.0), t * 1.2
    elif n == 80 and 50.60 <= t < 53.0:
        bs = beats_in(50.6, 53.0)
        k = sum(1 for b in bs if b <= t)
        g = max(g, (0.5 + 0.9 * max((bump(t, b, 0.04, 0.4) for b in bs), default=0)) * (1 - seg(t, 52.5, 53.0)))
        alt = 1.0 if k % 2 else -1.0
    elif n == 82 and 50.60 <= t < 55.5:
        g = max(g, 1.0 * (1 - seg(t, 54.5, 55.5)))
        twk, phase = 0.9, t * 1.2
    elif n == 74 and 52.40 <= t < 56.0:
        g = max(g, 1.0 * (1 - seg(t, 55.0, 56.0)))
        alt, chase, phase = 1.0, 0.7, t * 0.9
    elif n == 67:
        twk, phase = 0.5, t * 0.6
        g = max(g, 0.55 * seg(t, 30.0, 31.0) * (1 - seg(t, 54.5, 57.5)))
    elif n == 79 and 48.80 <= t < 52.5:
        g = max(g, 0.6)
    # the peak of the party: every card glows
    g = max(g, 0.55 * seg(t, 50.6, 50.9) * (1 - seg(t, 52.3, 53.2)))
    if t >= 58.0:
        g = 0.0
    return dict(glow=g, front=front, chase=chase, phase=phase, alt=alt, twk=twk)


def lasso_shape(S, t, K, bc):
    """Cord from the knot K up and over to a loop around the bubble centre bc (world)."""
    if t < 75.55:
        f = seg(t, 75.15, 75.55, ease_out)
        rl = 1.05
    else:
        f = 1.0
        rl = 1.05 - 0.20 * seg(t, 75.55, 75.75, ease_out) + 0.35 * seg(t, LAND, LAND + 0.2)
    lc = K + (bc - K) * f
    lc = lc + np.array([0, 0, 2.2 * math.sin(math.pi * f)]) * (1 if t < 75.55 else 0)
    ent = lc + rl * np.array([*(K[:2] - lc[:2]) / (np.linalg.norm(K[:2] - lc[:2]) + 1e-9), 0.0])
    mid = (K + ent) / 2
    taut = seg(t, 75.55, 75.9)
    ctrl = mid + np.array([0, 0, (1.4 + 0.25 * np.linalg.norm(ent - K)) * (1 - taut) + 0.4 * taut])
    s = np.linspace(0, 1, 120)[:, None]
    cord = (1 - s) ** 2 * K + 2 * (1 - s) * s * ctrl + s * s * ent
    a0 = math.atan2(ent[1] - lc[1], ent[0] - lc[0])
    a = a0 + np.linspace(0, 2 * math.pi * 1.05, 120)
    loop = np.stack([lc[0] + rl * np.cos(a), lc[1] + rl * np.sin(a), np.full(120, lc[2])], 1)
    return np.concatenate([cord, loop[1:]])


def apply(S, t, step):
    # ---- the table shakes with the alarm
    for n, c in S.cards.items():
        dz, tx, ty = card_hop(n, t)
        M = c.base
        if dz:
            M = Matrix.Translation((0, 0, dz)) @ M @ Matrix.Rotation(tx, 4, 'X') @ Matrix.Rotation(ty, 4, 'Y')
        c.ob.matrix_world = M
        for k_, v_ in glow_state(n, t).items():
            c.ob[k_] = float(v_)
    # ---- the clock
    S.clock_hands(clock_minutes(t))
    ringing = RING[0] <= t < RING[1]
    k = int(round(t * FPS))
    wob = (1 if k % 2 else -1) if ringing else 0
    stem, knob = S.hammer
    stem.rotation_euler = (0, math.radians(22 * wob), 0)
    knob.location = (math.sin(math.radians(22 * wob)) * 0.7, 0, S.clock_cz + 4.0)
    rng = np.random.default_rng(k)
    jit = rng.normal(0, 0.06, 2) if ringing else np.zeros(2)
    hop = 0.35 * bump(t, 66.58, 0.04, 0.2) + (0.25 * shake_amount(t) if ringing else 0.0)
    hop += 0.18 * bump(t, MIDNIGHT, 0.04, 0.2)        # twelve: one small ding
    S.clock.location = (CLOCK[0] + jit[0], CLOCK[1], KNIT_TOP + hop + abs(jit[1]) * 0.5)
    S.clock.rotation_euler = (0, math.radians(3.0 * wob), 0)
    # ---- the guests
    for n, (lst, floating) in S.guests.items():
        for g in lst:
            g.pose(t, step)
        S.cards[n].ob["lift"] = float(sum(1 for g in lst if not g.home(t)))
    # ---- the dreamer and the charm
    pose_bubble(S, t, step)
    pose_charm(S, t, step)
    # ---- light: the desk lamp until midnight; moonlight all night; the sky pales before dawn;
    #      the sun comes over the trees only after the bubble is home and floods the table
    S.lamp.data.energy = LAMP_E if lamp_on(t) else 0.0
    dawn = seg(t, SUNRISE, SUNRISE + 0.35)
    S.dawn.data.energy = 4.6 * dawn
    S.set_dawn_edge(52.0 - 66.0 * seg(t, SUNRISE, SUNRISE + 1.25, linear))
    morning = seg(t, SUNRISE + 0.10, SUNRISE + 1.40)
    S.moon.data.energy = 0.85 * (1 - 0.6 * morning)
    pre = seg(t, 57.0, 77.3, linear)            # the sky before sunrise: lavender, then pink
    S.fill.data.energy = 2000 + 1500 * seg(t, 60.0, 77.3, linear) + 3000 * morning
    fill_c = np.array((0.55, 0.62, 1.0)) * (1 - pre) + np.array((0.80, 0.70, 0.95)) * pre
    S.fill.data.color = tuple(fill_c * (1 - morning) + np.array((1.0, 0.86, 0.74)) * morning)
    rim_c = np.array((0.6, 0.65, 1.0)) * (1 - pre) + np.array((0.86, 0.70, 0.95)) * pre
    S.rim.data.energy = 2600 + 1200 * pre + 4800 * morning
    S.rim.data.color = tuple(rim_c * (1 - morning) + np.array((1.0, 0.62, 0.35)) * morning)
    # the plate is a sunrise; at night most of its red is taken out, before dawn it comes back as pink
    night_tint, pink = np.array((0.08, 0.16, 0.75)), np.array((0.62, 0.36, 0.66))
    tint = night_tint * (1 - pre) + pink * pre
    sun_up = seg(t, SUNRISE, SUNRISE + 0.8)
    tint = tint * (1 - sun_up) + np.ones(3) * sun_up
    S.wall_tint.default_value = (*tint, 1.0)
    S.wall_glow.default_value = (1.6 - 0.3 * pre) * (1 - sun_up) + 1.25 * sun_up
    if t < SUNRISE:          # the moon in the upper right pane, setting as the night ends
        S.set_disc(1045.0, 290.0 + 60.0 * seg(t, 55.0, 59.0), 20.0, (0.75, 0.82, 1.0),
                   5.0 * (1 - seg(t, 56.5, 59.0)))
    else:                    # the sun rises behind the trees in the lower left pane
        rise = seg(t, SUNRISE, SUNRISE + 0.9, ease_out)
        S.set_disc(942.0, 590.0 - 105.0 * rise, 30.0, (1.0, 0.86, 0.62), 9.0 * seg(t, SUNRISE, SUNRISE + 0.3))
    # ---- camera
    eye, tgt, focus, fstop = cam_state(S, t)
    S.look(eye, tgt, focus=focus, fstop=fstop)


def pose_bubble(S, t, step):
    c67 = S.cards[67]
    wink = WINK <= t < WINK + 0.45
    away = LEAVE < t < LAND
    S.noggin.pose(t, step)        # out only while the big bubble is out too: ids 1 (big), 2 (small)
    c67.ob["lift"] = (1.0 if (away or wink) else 0.0) + (0.0 if S.noggin.home(t) else 1.0)
    s = S.bubble
    S.bubble_glow.default_value = (0.9 * seg(t, LEAVE, 36.8) * (1 - seg(t, 76.6, LAND))
                                   + 0.5 * bump(t, WINK, 0.1, 0.3))
    s.show(away or wink)
    if not (away or wink):
        return
    if wink:                                # "still awake": the painted bubble hops once and lies back down
        cen = S.b_home + np.array([0, 0, 0.45 * bump(t, WINK, 0.10, 0.30)])
        P = ring_points(np.zeros(3), S.b_r, 96)
        P[:, 0] *= 1 + 0.08 * bump(t, WINK + 0.12, 0.06, 0.2)
        s.set(P + cen, closed=True)
        return
    cen, flat = bubble_state(S, t)
    r = S.b_r * (1.12 - 0.12 * flat)
    br = 1 + 0.06 * math.sin(2 * math.pi * 1.3 * t)
    P = ring_points(np.zeros(3), r, 96)
    P[:, 0] *= br
    P[:, 1] /= br
    tilt = math.radians(90) * (1 - flat)
    R = np.array(Matrix.Rotation(tilt, 4, 'X'))[:3, :3]
    P = P @ R.T + cen
    s.set(P + hand_jitter(step, len(P), 0.004, 70), closed=True)


def pose_charm(S, t, step):
    c = S.cards[79]
    on = 74.95 <= t < 77.50
    c.ob["lift"] = 1.0 if on else 0.0
    for s in (S.loopL, S.loopR, S.heart, S.heart_w, S.lasso):
        s.show(on)
    if not on:
        return
    k = S.knot
    lasso_on = 75.15 <= t < 77.40
    S.loopL.show(not lasso_on)
    S.lasso.show(lasso_on)
    perk = spring(t, 74.98, 0.12, 2.0, 5.0) * (1 - seg(t, 77.38, 77.48))
    for loop0, s, sgn in ((S.loopL0, S.loopL, -1), (S.loopR0, S.loopR, 1)):
        if s is S.loopL and lasso_on:
            continue
        P = loop0.copy()
        d = P - k
        a = math.radians(55) * perk * (1.0 if s is S.loopL else 0.4)
        r = np.abs(d[:, 0])
        P1 = np.stack([k[0] + np.sign(d[:, 0]) * r * math.cos(a), k[1] + d[:, 1], k[2] + s.ry + r * math.sin(a)], 1)
        s.set(P1 + hand_jitter(step, len(P1), 0.005, 60 + sgn), closed=True)
    for s, P0, closed in ((S.heart, S.heart0, False), (S.heart_w, S.heartw0, True)):
        P = P0.copy()
        P[:, 2] = k[2] + s.ry + (0.05 if s is S.heart_w else 0.0)
        s.set(P, closed=closed)
    if lasso_on:
        K = np.array(c.ob.matrix_world @ Vector((k[0], k[1], k[2] + 0.15)))
        bc, _ = bubble_state(S, t)
        if t >= LAND:                       # let go: the cord whips back to the bow
            back = seg(t, LAND, 77.40, ease_in)
            bc = bc + (K - bc) * back
        S.lasso.set(lasso_shape(S, t, K, bc))


def cam_state(S, t):
    def at(center, dist, el, az=0.0, dz=0.0):
        tgt = np.array([center[0], center[1], CARD_Z + dz])
        e, a = math.radians(el), math.radians(az)
        eye = tgt + dist * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        return np.concatenate([eye, tgt])

    cluster = (15.4, 15.8)
    near = (14.5, 4.5)
    win_eye = WINDOW_SPOT + np.array([-0.5, -8.7, -1.1])
    clock_t = np.array([CLOCK[0], CLOCK[1], KNIT_TOP + S.clock_cz])

    def E(eye, tgt):
        return np.concatenate([np.asarray(eye, float), np.asarray(tgt, float)])

    def clock_shot(a, b):
        return [(a, E(clock_t + np.array([0.5, -18.5, 2.8]), clock_t + np.array([0, 0, 0.9]))),
                (b, E(clock_t + np.array([0.3, -16.2, 2.4]), clock_t + np.array([0, 0, 0.9])))]
    bub = lambda: bubble_state(S, t)[0]
    shots = [  # (start, end, keys, focus, fstop)
        # the table under the desk lamp
        (0.00, 4.37, [(0.00, E((13.0, -48.0, 38.0), (13.5, 26.0, 4.0))), (4.37, E((13.5, -44.0, 35.0), (13.5, 26.0, 4.0)))],
         lambda: np.array([14.0, 14.0, 0.3]), 8.0),
        # the clock ticks to twelve; the lamp goes off
        (4.37, 6.36, clock_shot(4.37, 6.36), lambda: clock_t + np.array([0, -1.0, 0]), 4.0),
        # 78 wakes, its sparks hop to 69, 69's lights run, "go"
        (6.36, 13.36, [(6.36, E((3.2, 19.5, 11.8), (2.0, 31.8, 0.3))), (8.90, E((3.9, 18.8, 12.2), (3.8, 32.0, 0.3))),
                       (10.30, E((6.8, 18.2, 13.0), (7.2, 32.2, 0.3))), (13.36, E((8.4, 18.6, 12.6), (8.9, 32.2, 0.3)))],
         None, 5.6),
        # 73's arrow, aimed at 76
        (13.36, 15.60, [(13.36, E((24.4, 15.2, 13.2), (24.6, 32.3, 0.3))), (15.60, E((25.8, 14.6, 13.6), (26.4, 32.3, 0.3)))],
         None, 6.3),
        # the wake runs across the table: crane up and back to see all of it
        (15.60, 19.68, [(15.60, E((25.8, 14.6, 13.6), (26.4, 32.3, 0.3))), (17.00, E((15.5, -24.0, 30.0), (15.5, 16.5, 0.0))),
                        (19.68, E((15.0, -25.5, 30.5), (15.0, 16.0, 0.0)))], None, 8.0),
        # everyone in front of 71 reading the headline
        (19.68, 25.30, [(19.68, E((9.6, 3.0, 10.6), (1.4, 18.2, 0.4))), (25.30, E((8.8, 4.4, 9.6), (1.2, 18.8, 0.4)))],
         lambda: np.array([1.4, 16.4, 0.4]), 5.6),
        # 決闘
        (25.30, 26.20, [(25.30, E((30.6, 21.6, 10.6), (30.6, 31.9, 0.3))), (26.20, E((30.6, 22.6, 9.9), (30.6, 31.9, 0.3)))],
         None, 5.6),
        (26.20, 33.38, [(26.20, E((15.6, -6.0, 8.2), (15.6, 16.0, 0.6))), (33.38, E((15.6, -0.5, 6.9), (15.6, 16.0, 0.6)))],
         lambda: np.array([15.6, 14.6, 0.4]), 7.0),
        # the heap
        (33.38, 35.56, [(33.38, E((15.6, 3.2, 15.6), (15.6, 15.6, 0.2))), (35.56, E((15.6, 4.0, 15.0), (15.6, 15.8, 0.2)))],
         None, 6.3),
        # 67's bubble lifts off
        (35.56, 38.20, [(35.56, E((10.4, -10.5, 7.0), (10.4, 1.6, 1.0))), (37.50, E((10.8, -10.0, 7.4), (11.0, 1.8, 1.8))),
                        (38.20, E((12.0, -9.6, 7.8), (14.0, 2.4, 2.2)))], bub, 4.5),
        # past 77, whose sparkles look the other way
        (38.20, 40.00, [(38.20, E((29.6, -3.0, 11.0), (29.6, 9.4, 0.8))), (40.00, E((29.4, -2.2, 11.4), (29.2, 10.4, 1.4)))],
         lambda: np.array([29.8, 10.2, 0.6]), 5.6),
        # over the far rows to the window
        (40.00, 42.84, [(40.00, E((19.0, 12.0, 11.5), (17.5, 47.5, 8.0))), (42.84, E((17.6, 22.0, 10.5), (16.6, 47.5, 8.0)))],
         bub, 4.5),
        # the skeleton dance
        (42.84, 48.80, [(42.84, E((15.6, 5.2, 13.4), (15.6, 16.3, 0.2))), (48.80, E((14.0, 6.6, 12.6), (15.6, 16.5, 0.2)))],
         lambda: np.array([15.6, 16.2, 0.3]), 6.3),
        # the whole table lit up: HELLOWEEN, 80's zigzags, 82's dots
        (48.80, 50.60, [(48.80, E((0.6, 1.2, 9.6), (0.4, 11.4, 0.3))), (50.60, E((0.9, 2.2, 9.0), (0.4, 11.6, 0.3)))],
         None, 5.6),
        (50.60, 52.50, [(50.60, E((15.0, -26.0, 26.0), (15.0, 12.5, 0.0))), (52.50, E((15.0, -23.5, 23.5), (15.0, 13.0, 0.0)))],
         None, 8.0),
        # 74's lake glimmers; the party winds down
        (52.50, 55.40, [(52.50, E((2.4, -12.5, 8.4), (0.3, 0.2, 0.3))), (55.40, E((1.6, -11.4, 7.8), (0.3, -0.2, 0.3)))],
         None, 5.6),
        # the night spins by on the clock
        (55.40, 59.00, clock_shot(55.40, 59.00), lambda: clock_t + np.array([0, -1.0, 0]), 4.0),
        (59.00, 61.40, [(59.00, np.concatenate([win_eye, WINDOW_SPOT])),
                        (61.40, np.concatenate([win_eye + np.array([0.2, 1.4, 0.2]), WINDOW_SPOT]))],
         lambda: WINDOW_SPOT, 4.0),
        (61.40, 65.10, [(61.40, at(cluster, 34.0, 62, -8, 0.5)), (63.70, at(cluster, 32.5, 62, -4, 0.5)),
                        (65.10, at((10.4, 1.9), 21.0, 58, -2, 0.2))],
         None, 8.0),
        (65.10, 67.25, [(65.10, np.concatenate([clock_t + np.array([0.4, -17.5, 2.6]), clock_t + np.array([0, 0, 0.9])])),
                        (67.25, np.concatenate([clock_t + np.array([0.3, -15.8, 2.2]), clock_t + np.array([0, 0, 0.9])]))],
         lambda: clock_t + np.array([0, -1.0, 0]), 4.0),
        (67.25, 72.65, [(67.25, at(cluster, 32.0, 60, -4, 0.5)), (72.65, at(cluster, 30.0, 63, 0, 0.5))],
         None, 8.0),
        (72.65, 77.40, [(72.65, np.concatenate([[15.2, -20.0, 17.0], [15.2, 3.4, 0.8]])),
                        (74.95, np.concatenate([[15.0, -18.6, 15.6], [15.0, 2.8, 1.0]])),
                        (77.40, np.concatenate([[14.8, -17.0, 14.2], [14.8, 2.2, 1.0]]))],
         lambda: np.array([12.8, 2.2, 0.8]), 7.0),
        # the bubble is home: only now does the sun come over the trees
        (77.40, 78.30, [(77.40, np.concatenate([win_eye + np.array([0.6, -1.5, 0.4]), WINDOW_SPOT + np.array([0.6, 0, 0.4])])),
                        (78.30, np.concatenate([win_eye + np.array([0.6, -0.6, 0.3]), WINDOW_SPOT + np.array([0.6, 0, 0.3])]))],
         lambda: WINDOW_SPOT + np.array([0, 14.0, 0]), 4.0),
        # and the light comes across the table onto 67
        (78.30, 80.01, [(78.30, np.concatenate([[14.8, -17.0, 14.2], [14.8, 2.2, 1.0]])),
                        (80.00, np.concatenate([[15.0, -21.0, 23.0], [15.0, 6.0, 0.3]]))],
         lambda: np.array([13.0, 1.5, 0.3]), 8.0),
    ]
    for t0, t1, keys, focus, fstop in shots:
        if t0 <= t < t1:
            v = track(t, keys)
            eye, tgt = v[:3], v[3:]
            f = focus() if focus else tgt
            break
    sh = shake_amount(t)
    if sh > 0.01:
        rng = np.random.default_rng(int(t * FPS))
        eye = eye + rng.normal(0, 0.10 * sh, 3)
        tgt = tgt + rng.normal(0, 0.04 * sh, 3)
    return eye, tgt, f, fstop


# ------------------------------------------------------------------ render
def setup_render(preview, spp):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    sc.cycles.device = 'GPU'
    sc.cycles.samples = spp
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 24
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.render.resolution_x = 960 if preview else 1920
    sc.render.resolution_y = 540 if preview else 1080
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '8'
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = 0.6
    sc.render.film_transparent = False


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=f"0-{N_FRAMES - 1}")
    ap.add_argument("--only", default="")
    ap.add_argument("--twos", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--spp", type=int, default=48)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    S = Set(preview=a.preview)
    setup_render(a.preview, a.spp if not a.preview else min(a.spp, 24))
    if a.only:
        frames = [int(x) for x in a.only.split(",")]
    else:
        f0, f1 = (int(x) for x in a.frames.split("-"))
        frames = list(range(f0, f1 + 1))
    if a.twos and not a.only:
        # a frame is rendered only when its pose differs from the frame before
        frames = [f for f in frames if f == frames[0] or frame_time(f) != frame_time(f - 1)]
    sc = bpy.context.scene
    for f in frames:
        path = os.path.join(a.out, f"f{f:04d}.png")
        if a.skip_existing and os.path.exists(path):
            continue
        t = frame_time(f, twos=a.twos or bool(a.only))
        step = int(round((t - T_IN) * FPS)) // 2
        t0 = time.time()
        apply(S, t, step)
        bpy.context.view_layer.update()
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"[taki] f{f:04d} t={t:.3f} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

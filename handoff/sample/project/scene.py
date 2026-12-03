"""Taki x The Kiss of Venus — 《天亮之前》 story sample, song time 59.00-80.00 (504 frames at 24 fps).

Night at the museum on a knitted tablecloth: at midnight Taki's drawings climbed out of the sixteen
polaroids and partied on the cloth.  The rule is the old one — be back in your card before the sun
touches it.  This sample is the last 21 seconds of the night:

  59.00-61.40  "湖面映着群山"     67's big bubble, the dreamer, hovers at the window watching the dawn come.
  61.40-65.10  "……承受得住吗？"   the others doze on the cloth beside their cards in the moonlight: 68's bones,
                                   70's clouds, 72's red crosses, 81's hearts.  67 has an empty bubble.
  65.10-68.70  "做梦，还是醒着？"  the knitted alarm clock ticks to six and rings on "awake"; everyone jumps.
  68.70-72.65  "世界摇晃"         the cloth jolts on "if / world / to / shake"; on each jolt one card's drawings
                                   hop home and are paint again; the sunlight edge sweeps in from the window.
  72.65-74.95  "碎掉吗？"         the light creeps toward 67; the bubble races back, too far; on "break" it holds.
  74.95-77.40  "我们依然醒着？"   79's omamori bow throws its loop, catches the bubble and swings it home on
                                   "awake" as the sun reaches the card.
  77.40-80.00                     morning; everything is in place.  The painted bubble hops once: still awake.

Every frame is a pure function of song time t.  Blender 4.5:
  blender -b --factory-startup -P scene.py -- --out <dir> [--twos] [--preview] [--spp 48]
          [--only 0,120] [--frames 0-503] [--skip-existing]
Frame f of the sample is song time T_IN + f / 24.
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
T_IN = 59.0
N_FRAMES = 504
PHOTOS = os.path.join(REPO, "taki", "photos")
PREP = os.path.join(HERE, "prep", "out")
# snaps that are animated on ones; everything else moves on twos like hand-posed stop motion
ONES = [(66.55, 66.80), (72.10, 72.45), (75.10, 75.80), (77.05, 77.50)]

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
SWAP = (67, 68, 70, 72, 79, 81)       # cards whose drawings leave them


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
    return m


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
class Guest:
    """One of Taki's drawings that spent the night on the cloth.  Its strands are kept in the card's
    space; home is exactly where it is painted.  It hops home at t_ret and is paint again on landing."""

    def __init__(self, card, homes, strands, out_xy, out_dz, out_rot, t_ret, seed):
        self.card, self.homes, self.strands = card, homes, strands
        self.c = np.mean(np.concatenate([h for h, _ in homes]), 0)
        inv = card.base.inverted()
        o = inv @ Vector((out_xy[0], out_xy[1], CARD_Z))
        self.off = np.array([o.x - self.c[0], o.y - self.c[1], out_dz])
        self.rot = math.radians(out_rot)
        self.t_ret = t_ret
        self.t_land = t_ret + 0.42
        rng = np.random.default_rng(seed)
        self.ph = rng.uniform(0, 6.28)
        self.spin = rng.normal(0, 0.5)

    def home(self, t):
        return t >= self.t_land + 0.04

    def pose(self, t, step, floating=False):
        on = not self.home(t)
        for s in self.strands:
            s.show(on)
        if not on:
            return
        f = seg(t, self.t_ret, self.t_land, smooth)
        away = 1 - f
        off = self.off * away
        dz = 0.0
        # asleep on the cloth: slow breathing (clouds drift a little)
        dz += away * (0.04 if not floating else 0.18) * math.sin(2 * math.pi * 0.42 * t + self.ph)
        # the alarm: everyone jumps awake, then hops about with the jolts
        dz += away * 0.55 * bump(t, 66.62 + 0.03 * (self.ph % 1), 0.07, 0.28)
        dz += away * 0.35 * bump(t, 67.62 + 0.04 * (self.ph % 1), 0.06, 0.24)
        dz += away * 0.30 * bump(t, 68.90 + 0.05 * (self.ph % 1), 0.06, 0.24)
        th = self.rot * away + away * 0.25 * bump(t, 66.62, 0.07, 0.28) * self.spin
        dist = float(np.linalg.norm(self.off[:2]))
        arc = (1.0 + 0.18 * dist) * math.sin(math.pi * f)
        for (H, closed), s in zip(self.homes, self.strands):
            P = rot_z(H, self.c, th) + off
            P[:, 2] += dz + arc
            P = P + hand_jitter(step, len(P), 0.004, int(self.ph * 100))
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
        self._bubble()
        self._charm()
        self._lights()
        self._camera()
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

    # -- the far wall of the room (Codex plate A01), always out of focus
    def _wall(self):
        img = os.path.join(REPO, "handoff", "assets", "A01-knit-room-dawn.png")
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
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        wall.data.materials.append(m)
        wall.visible_shadow = False
        wall.visible_diffuse = False
        wall.visible_glossy = False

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
        """minutes after 5:00; hands lie on the face (clock space, face toward -y)."""
        cz = self.clock_cz
        for s, L, ang, y in ((self.hand_h, 1.35, (5 + minutes / 60) * math.pi / 6, -0.98),
                             (self.hand_m, 2.0, minutes * math.pi / 30, -1.10)):
            u = np.linspace(-0.18, 1, s.n)[:, None]
            d = np.array([math.sin(ang), 0, math.cos(ang)])
            P = np.array([0, y, cz]) + u * L * d
            s.set(P)

    # -- the four cards whose drawings spent the night on the cloth (cluster in the middle)
    def _guests(self):
        pv = self.preview
        bone = (0.86, 0.83, 0.76)
        cloud = (0.90, 0.92, 0.95)
        red = (0.62, 0.05, 0.035)
        black = (0.02, 0.018, 0.022)
        rim = (0.88, 0.88, 0.86)
        self.guests = {}
        # (card, landing jolt, stagger, out spots (world x, y, rot), floating)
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
                    for j, (a_, b_) in enumerate(e["strokes"]):
                        Hp = c.localv(np.array([a_, b_], float))
                        Hp = resample_n(Hp, 40)
                        Hp[:, 2] = CARD_TH + 0.085 + (0.05 if j else 0.0)
                        homes.append((Hp, False))
                        strands.append(Strand(f"g{n}_{k}_{j}", 40, 0.085, red, 1.0, parent=c.ob, preview=pv,
                                              seed=seed + j, fuzz_per_cm=130))
                elif "heart" in e:
                    cx, cy, w, h = e["heart"]
                    sp = np.concatenate([heart_px(cx, cy + 4, w * s_ * 0.8, h * s_ * 0.8, 60)
                                         for s_ in (1.0, 0.74, 0.5, 0.26)])
                    Hs = c.localv(sp, 0.0)
                    Hs[:, 2] = CARD_TH + 0.075
                    Ho = c.localv(heart_px(cx, cy + 4, w * 1.0, h * 1.0, 80), 0.0)
                    Ho[:, 2] = CARD_TH + 0.09
                    for j, (Hp, col, ry, closed) in enumerate(((Hs, black, 0.075, False), (Ho, rim, 0.06, True))):
                        L = yk.arclen(Hp)[-1]
                        homes.append((Hp, closed))
                        strands.append(Strand(f"g{n}_{k}_{j}", max(80, int(L * 40)), ry, col, L, parent=c.ob,
                                              preview=pv, seed=seed + j, fuzz_per_cm=130))
                out_dz = 1.2 if floating else (KNIT_TOP + 0.04 - CARD_Z - CARD_TH) + 0.05 * (k % 3)
                lst.append(Guest(c, homes, strands, (ox, oy), out_dz, orot, tg + dt * k, seed))
            self.guests[n] = (lst, floating)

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

DAWN_EDGE = [(69.80, 52.0), (70.50, 38.0), (71.45, 25.9), (72.20, 19.0), (72.95, 15.2), (73.60, 8.5),
             (74.65, 4.9), (74.72, 4.8), (77.10, 3.6), (77.35, 1.0), (77.90, -14.0)]


def shake_amount(t):
    return sum(a * bump(t, tj, 0.04, 0.26) for tj, a in JOLTS)


def card_hop(n, t):
    if shake_amount(t) < 1e-3:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(n * 31)
    ph = rng.uniform(0, 0.05)
    dz = sum(a * (0.10 if a < 1 else 0.30) * bump(t, tj + ph, 0.05, 0.22) for tj, a in JOLTS)
    return dz, dz * rng.normal(0, 0.12), dz * rng.normal(0, 0.12)


def clock_minutes(t):
    """5:57 at the start; the minute hand jumps on beats to 6:00 on "awake"."""
    m = 57.0
    for tj in (63.599, 64.923, 66.58):
        m += spring(t, tj, 0.10, 2.6, 6.0)
    return m


def bubble_state(S, t):
    """(centre, tilt 0..1 (0 = facing the window, 1 = lying flat), visible) of the dreamer."""
    W = WINDOW_SPOT + np.array([0.10 * math.sin(1.7 * t), 0.0, 0.16 * math.sin(2 * math.pi * 0.45 * t)])
    home = S.b_home
    if t < 72.65:
        return W, 0.0
    if t < 75.55:
        keys = [(72.65, W), (73.25, (15.5, 33.0, 7.8)), (73.95, (14.2, 19.0, 6.6)), (74.65, (13.2, 9.8, 5.4)),
                (74.95, (13.1, 9.4, 5.35)), (75.55, (12.6, 7.2, 4.9))]
        return track(t, keys, lambda x: x), 0.0
    keys = [(75.94, (12.6, 7.2, 4.9)), (76.40, (12.0, 4.4, 4.2)), (76.90, home + np.array([0.4, 1.0, 1.4])),
            (LAND, home)]
    c = track(t, keys)
    c[2] += 0.12 * bump(t, 75.55, 0.05, 0.25)         # caught: a little jerk
    return c, seg(t, 76.2, 76.95)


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
    S.clock.location = (CLOCK[0] + jit[0], CLOCK[1], KNIT_TOP + hop + abs(jit[1]) * 0.5)
    S.clock.rotation_euler = (0, math.radians(3.0 * wob), 0)
    # ---- the guests
    for n, (lst, floating) in S.guests.items():
        for g in lst:
            g.pose(t, step, floating)
        S.cards[n].ob["lift"] = float(sum(1 for g in lst if not g.home(t)))
    # ---- the dreamer and the charm
    pose_bubble(S, t, step)
    pose_charm(S, t, step)
    # ---- light: moonlit night, then the sun comes in from the window and sweeps the table
    dawn = seg(t, 69.6, 70.4)
    S.dawn.data.energy = 4.6 * dawn
    S.set_dawn_edge(float(track(t, DAWN_EDGE, lambda x: x)))
    morning = seg(t, 77.1, 78.2)
    S.moon.data.energy = 0.85 * (1 - 0.6 * morning)
    S.fill.data.energy = 2000 + 3000 * morning
    S.fill.data.color = tuple(np.array((0.55, 0.62, 1.0)) * (1 - morning) + np.array((1.0, 0.86, 0.74)) * morning)
    pre = seg(t, 59.0, 70.0)
    S.rim.data.energy = 2600 + 6000 * pre
    S.rim.data.color = tuple(np.array((0.6, 0.65, 1.0)) * (1 - pre) + np.array((1.0, 0.62, 0.35)) * pre)
    S.wall_glow.default_value = 0.85 + 0.25 * pre + 0.3 * morning
    tint = np.array((0.62, 0.62, 1.0)) * (1 - pre) + np.array((1.0, 1.0, 1.0)) * pre
    S.wall_tint.default_value = (*tint, 1.0)
    # ---- camera
    eye, tgt, focus, fstop = cam_state(S, t)
    S.look(eye, tgt, focus=focus, fstop=fstop)


def pose_bubble(S, t, step):
    c67 = S.cards[67]
    wink = WINK <= t < WINK + 0.45
    away = t < LAND
    c67.ob["lift"] = 1.0 if (away or wink) else 0.0
    s = S.bubble
    S.bubble_glow.default_value = 0.9 * (1 - seg(t, 76.6, LAND)) + 0.5 * bump(t, WINK, 0.1, 0.3)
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
    shots = [  # (start, end, keys, focus, fstop)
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
        (77.40, 80.01, [(77.40, np.concatenate([[14.8, -17.0, 14.2], [14.8, 2.2, 1.0]])),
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

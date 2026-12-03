"""Taki x The Kiss of Venus — sample, song time 59.00-80.00 (504 frames at 24 fps).

All sixteen polaroids lie on a knitted tablecloth.  Whatever Taki drew on a card comes off it as
yarn and does the thing it was drawn as:

  74  59.00-65.10  "湖面映着群山"  her red zigzag stands up as mountains along the top of the card; the red
                    wave under the photo starts to roll like a lake; on "take" it rocks the card.
  67  65.10-68.70  "是在做梦，还是醒着？"  her white bubbles lift off the photo one by one and float up;
                    on "awake" the big one pops, recoils and is flung off the card onto the cloth.
  80  68.70-75.85  "世界摇晃 / 碎掉吗？"  the cloth jolts on "if / world / to / shake" and each jolt
                    cracks her strokes further out across the cloth, light in the seams; then it is
                    quiet while they creep; on "break" everything holds, the cracks zip back into her
                    strokes, and the camera stays on the unbroken card for a breath.
  79  75.85-80.00  "我们依然醒着？"  the omamori bow comes alive, cinches on "awake", and lifts the card
                    off the table; it ends hanging face-on, swaying: 毎日ハッピー！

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
ONES = [(66.55, 67.30), (72.10, 72.45), (74.60, 75.45), (77.05, 77.45)]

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
# Four rows, visited as a snake from the far row to the near one (see handoff/01-direction.md):
#   far   78 <- 69 <- 81 <- 73
#         70 -> 71 -> 76 -> 72
#         82 <- 75 <- 68 <- 77
#   near  74 -> 67 -> 80 -> 79     (the sample)
CARDS = {  # number: (centre x, centre y, rotation deg) on the cloth, cm
    74: (0.0, 0.0, -3.0), 67: (10.2, 0.6, 3.0), 80: (20.4, -0.3, -2.0), 79: (30.0, 0.5, 2.5),
    82: (0.4, 10.8, -4.0), 75: (10.4, 10.2, 5.0), 68: (20.6, 10.9, -3.0), 77: (30.4, 10.4, 6.0),
    70: (0.0, 21.6, 3.0), 71: (10.4, 21.0, -5.0), 76: (20.8, 21.4, 4.0), 72: (30.6, 21.8, -2.0),
    73: (0.2, 32.2, 4.0), 81: (10.4, 31.8, -6.0), 69: (20.4, 32.4, 3.0), 78: (30.2, 32.0, -4.0),
}
HERO = (74, 67, 80, 79)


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
    bsdf.inputs["Roughness"].default_value = 0.38
    bsdf.inputs["Coat Weight"].default_value = 0.32      # instax film is glossy
    bsdf.inputs["Coat Roughness"].default_value = 0.14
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
        me.materials.append(photo_swap_material(n, n in (74, 67, 79)))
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
class Set:
    def __init__(self, preview=False):
        self.preview = preview
        sc = bpy.context.scene
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        sc.unit_settings.scale_length = 0.01
        sc.render.fps = FPS
        self.cloth_col = (0.052, 0.020, 0.030)          # plum-black knit: Taki's gothic, keeps photos bright
        self._table()
        edge = lk.plain_material("card_edge", (0.80, 0.79, 0.76), rough=0.5)
        self.cards = {n: Card(n, edge) for n in CARDS}
        self._yarn()
        self._lights()
        self._camera()
        w = sc.world or bpy.data.worlds.new("w")
        sc.world = w
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.004, 0.003, 0.004, 1)
        w.node_tree.nodes["Background"].inputs[1].default_value = 1.0

    # -- knitted cloth: real stitches along the row of cards, the knit map beyond
    def _table(self):
        W, Hh, ry = 0.42, 0.32, 0.095
        x0, x1, y0, y1 = -9.0, 39.0, -9.5, 16.0
        cols, rows = int((x1 - x0) / W), int((y1 - y0) / Hh)
        legs = yk.knit_legs(cols, rows, W, Hh, ry, seed=3, origin=(x0, y0, 0.0))
        mat = lk.yarn_material("cloth", self.cloth_col, ply_freq=22, sheen=0.85, color_var=0.16)
        self.table = yk.tube_mesh("cloth", legs, ry, sides=6, mat=mat)
        R, N = yk.fuzz_points_on_paths(legs, ry, per_cm=12 if not self.preview else 4, seed=4)
        yk.fuzz_curves("cloth_fuzz", R, N, length=0.10, radius=0.0018, seed=5,
                       mat=lk.fuzz_material("cloth_fuzzm", (0.16, 0.06, 0.08), alpha=0.5))
        H = os.path.join(HERE, "textures", "knit_height.png")
        bpy.ops.mesh.primitive_plane_add(size=1, location=(15.0, 0.0, 0.12))
        far = bpy.context.object
        far.scale = (140, 102, 1)
        far.location = (15.0, -1.0, 0.12)
        far.data.materials.append(lk.knit_mesh_material("far_cloth", self.cloth_col, H, stitch_cm=0.42, sheen=0.8))
        fv = np.empty(len(far.data.vertices) * 3, np.float32)
        far.data.vertices.foreach_get("co", fv)
        fv = fv.reshape(-1, 3) * np.array([140, 102, 1], np.float32)
        fa = far.data.attributes.new("rest", 'FLOAT_VECTOR', 'POINT')
        fa.data.foreach_set("vector", fv.ravel())

    def surface_z(self, x, y, skip=None):
        """Top of whatever lies at (x, y): a card or the cloth."""
        z = KNIT_TOP
        for n, c in self.cards.items():
            if n != skip and c.contains(x, y, 0.02):
                z = max(z, CARD_Z + CARD_TH)
        return z

    # -- every piece of yarn that comes off a card
    def _yarn(self):
        pv = self.preview
        red74 = (0.80, 0.13, 0.07)       # her coral-red marker on 74
        red79 = (0.72, 0.045, 0.035)     # the omamori red on 79
        white = (0.86, 0.85, 0.82)
        ink = (0.018, 0.016, 0.02)
        silver = (0.42, 0.44, 0.48)
        c74, c67, c80, c79 = (self.cards[n] for n in HERO)
        # 74
        d = json.load(open(os.path.join(PREP, "74.json")))
        self.m_mount = peaks(c74.localv(np.array(d["mountains"])))
        self.m_lake = c74.localv(np.array(d["lake"]))
        self.mount = Strand("mount74", 240, 0.09, red74, 6.0, parent=c74.ob, preview=pv, seed=1)
        self.lake = Strand("lake74", 320, 0.085, red74, 5.6, parent=c74.ob, preview=pv, seed=2)
        # 67
        d = json.load(open(os.path.join(PREP, "67.json")))
        self.rings = []
        for k, (cx, cy, r) in enumerate(d["rings"] + [[1335, 62, 58], [1362, 512, 88]]):
            c = c67.local(cx, cy)
            rr = r * c67.s
            s = Strand(f"bubble67_{k}", 150, 0.07 if rr < 0.4 else 0.085, white, 2 * math.pi * rr,
                       parent=c67.ob, preview=pv, seed=10 + k, twist=2.8)
            self.rings.append({"c": c, "r": rr, "s": s, "k": k + 1})
        # 80: cracks run out from the ends of her strokes, across the cloth (world space)
        d = json.load(open(os.path.join(PREP, "80.json")))
        self.cracks = []
        self.seam_mat, self.seam_strength = glow_material("seam", (1.0, 0.52, 0.20))
        M = c80.base
        for k, cr in enumerate(d["cracks"]):
            p0 = c80.local(*cr["p"])
            a = math.radians(cr["dir"])
            dirl = np.array([math.cos(a), -math.sin(a), 0.0])
            path = self._crack_path(p0, dirl, cr["len"] * c80.s, seed=40 + k)
            pw = np.array([M @ Vector(p) for p in path])
            for i, p in enumerate(pw):
                pw[i, 2] = self.surface_z(p[0], p[1], skip=None) + 0.06
            s = Strand(f"crack80_{k}", 260, 0.085, ink, yk.arclen(pw)[-1], preview=pv, seed=40 + k,
                       fuzz_col=(0.06, 0.055, 0.06), twist=1.6, sheen=0.6, sheen_tint=silver, fuzz_per_cm=160)
            g = Glow(f"seam80_{k}", 200, self.seam_mat)
            self.cracks.append({"path": pw, "L": yk.arclen(pw)[-1], "s": s, "k": k, "g": g})
        # 79: the bow — two loops and a heart knot coiled from one red yarn, outlined in white
        d = json.load(open(os.path.join(PREP, "79.json")))
        self.knot = c79.local(*d["heart"]["c"])
        self.loopL0 = c79.localv(catmull(np.array(d["loop_left"], float), 10, closed=True), 0.0)
        self.loopR0 = c79.localv(catmull(np.array(d["loop_right"], float), 10, closed=True), 0.0)
        self.loopL = Strand("bowL79", 200, 0.10, red79, 7.0, parent=c79.ob, preview=pv, seed=60)
        self.loopR = Strand("bowR79", 200, 0.10, red79, 7.0, parent=c79.ob, preview=pv, seed=61)
        hc = d["heart"]
        spiral = []
        for k, sc_ in enumerate(np.linspace(1.0, 0.22, 5)):
            hp = heart_px(hc["c"][0], hc["c"][1] + 6, hc["w"] * sc_ * 1.05, hc["h"] * sc_ * 1.05, 70)
            spiral.append(hp)
        self.heart_spiral0 = c79.localv(np.concatenate(spiral), 0.0)
        self.heart_out0 = c79.localv(heart_px(hc["c"][0], hc["c"][1] + 6, hc["w"] * 1.22, hc["h"] * 1.22, 90), 0.0)
        self.heart = Strand("heart79", 460, 0.085, red79, 13.0, parent=c79.ob, preview=pv, seed=62)
        self.heart_w = Strand("heartw79", 170, 0.065, white, 4.0, parent=c79.ob, preview=pv, seed=63)

    def _crack_path(self, p0, d, length, seed):
        rng = np.random.default_rng(seed)
        pts = [np.array(p0, float)]
        side = 1 if rng.uniform() < 0.5 else -1
        acc = 0.0
        heading = math.atan2(d[1], d[0])
        while acc < length:
            sl = rng.uniform(0.55, 1.05)
            heading += rng.normal(0, 0.10)
            ang = heading + side * math.radians(rng.uniform(34, 58))
            p = pts[-1] + sl * np.array([math.cos(ang), math.sin(ang), 0.0])
            pts.append(p)
            acc += sl
            side = -side
        return sharp(np.array(pts))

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
        sd = bpy.data.lights.new("lamp", 'SUN')         # one warm side light, from the left, for every card
        sd.energy = 1.4
        sd.angle = math.radians(5)
        sd.color = (1.0, 0.80, 0.60)
        self.sun = bpy.data.objects.new("lamp", sd)
        sc.collection.objects.link(self.sun)
        self.sun.rotation_euler = Vector((-1.0, 0.42, 0.95)).to_track_quat('Z', 'Y').to_euler()
        self.fill = area("fill", (40, -60, 40), (15, 0, 0), 40.0, 5200, (0.55, 0.62, 1.0))
        self.rim = area("rim", (15, 58, 14), (15, 0, 0), 30.0, 5600, (0.75, 0.6, 1.0))
        ld = bpy.data.lights.new("desk_lamp", 'SPOT')
        ld.energy = 52000
        ld.spot_size = math.radians(48)
        ld.spot_blend = 0.85
        ld.shadow_soft_size = 4.0
        ld.color = (1.0, 0.76, 0.52)
        self.lamp = bpy.data.objects.new("desk_lamp", ld)
        sc.collection.objects.link(self.lamp)
        # far wall of the room (Codex plate A01: a knitted gothic room, dawn through a lace-curtained window);
        # only the last set-up looks at it, always out of focus
        img = os.path.join(REPO, "handoff", "assets", "A01-knit-room-dawn.png")
        bpy.ops.mesh.primitive_plane_add(size=1, location=(30.0, 62.0, 12.0), rotation=(math.radians(90), 0, 0))
        wall = bpy.context.object
        wall.scale = (92, 51.75, 1)
        m = bpy.data.materials.new("wall")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(img)
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        self.wall_glow = em.inputs["Strength"]
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        wall.data.materials.append(m)
        wall.visible_shadow = False
        wall.visible_diffuse = False
        wall.visible_glossy = False          # the glossy film would mirror it and turn white

    def _camera(self):
        sc = bpy.context.scene
        cd = bpy.data.cameras.new("cam")
        cd.lens = 50
        cd.sensor_width = 36
        cd.dof.use_dof = True
        self.cam = bpy.data.objects.new("cam", cd)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam

    def look(self, eye, target, focus=None, fstop=8.0, lens=50.0, roll=0.0):
        self.cam.location = Vector(eye)
        d = Vector(target) - Vector(eye)
        q = d.to_track_quat('-Z', 'Y')
        if roll:
            q = q @ Matrix.Rotation(roll, 4, 'Z').to_quaternion()
        self.cam.rotation_euler = q.to_euler()
        self.cam.data.lens = lens
        f = Vector(focus) if focus is not None else Vector(target)
        self.cam.data.dof.focus_distance = float((f - Vector(eye)).length)
        self.cam.data.dof.aperture_fstop = fstop


def peaks(P):
    """Her zigzag through its turning points only, so the ridge has peaks instead of waves."""
    y = P[:, 1]
    keep = [0]
    for i in range(1, len(P) - 1):
        if (y[i] - y[i - 1]) * (y[i + 1] - y[i]) < 0 and abs(y[i] - y[keep[-1]]) > 0.08:
            keep.append(i)
    keep.append(len(P) - 1)
    return sharp(P[keep], r=0.05, per=5)


def sharp(P, r=0.06, per=6):
    """Zigzag corners rounded only as much as a bent yarn would be."""
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        u = (a - b) / (np.linalg.norm(a - b) + 1e-9)
        v = (c - b) / (np.linalg.norm(c - b) + 1e-9)
        p0, p1 = b + u * r, b + v * r
        for s_ in np.linspace(0, 1, per):
            out.append((1 - s_) ** 2 * p0 + 2 * (1 - s_) * s_ * b + s_ * s_ * p1)
    out.append(P[-1])
    return np.array(out)


def heart_px(cx, cy, w, h, n=80):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([x / 32 * w + cx, (y + 2.5) / 30 * h + cy], 1)


# ------------------------------------------------------------------ choreography (song time t)
BEATS = [59.606, 60.279, 60.929, 61.603, 62.253, 62.926, 63.599, 64.25, 64.923, 65.62, 66.27, 66.943,
         67.617, 68.29, 68.917, 69.613, 70.287, 70.96, 71.587, 72.26, 72.93, 73.6, 74.27, 74.94,
         75.61, 76.28, 76.95, 77.62, 78.29, 78.96, 79.63]


def cam_state(S, t):
    """Eye, target, lens, fstop for time t: one framing per card, moved like a motion-control rig."""
    c = {n: np.array(CARDS[n][:2] + (0.0,)) for n in HERO}

    def frame(n, dist, el, az=0.0, dy=0.0, dz=0.0):
        tgt = c[n] + np.array([0.0, dy, CARD_Z + dz])
        e, a = math.radians(el), math.radians(az)
        eye = tgt + dist * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        return np.concatenate([eye, tgt])

    keys = [
        (59.00, frame(74, 13.0, 30, -10, 3.2, 0.6)),         # close on the top edge: the range stands up
        (60.90, frame(74, 11.5, 27, -6, 3.3, 0.7)),
        (61.95, frame(74, 13.0, 44, -4, -2.4, 0.2)),          # slide down across the photo to the lake
        (63.70, frame(74, 12.0, 41, -2, -2.4, 0.25)),
        (64.35, frame(74, 21.0, 50, -2, 0.4, 0.4)),           # pull back: the wave rocks the whole card
        (65.30, frame(67, 19.0, 60, 4, 0.2, 0.8)),
        (68.40, frame(67, 18.0, 64, 6, 1.0, 2.6)),           # drift up with the bubbles
        (69.05, frame(80, 27.0, 64, 0, -0.2)),
        (72.50, frame(80, 26.0, 65, 1, -0.2)),
        (74.70, frame(80, 22.5, 67, 2, 0.1)),             # quiet push-in toward her while the cracks creep
        (75.85, frame(80, 22.2, 67, 2, 0.1)),             # hold on the whole, unbroken card
        (76.30, frame(79, 19.5, 57, -3, 2.0, 0.3)),
        (77.45, frame(79, 19.0, 50, -2, 1.8, 0.8)),
        (79.20, frame(79, 31.0, 7, 0, -4.3, 5.3)),           # down to eye level with the hanging charm
        (80.00, frame(79, 30.4, 7, 0, -4.3, 5.35)),          # (card sits high: the last lyric line goes under it)
    ]
    v = track(t, keys)
    eye, tgt = v[:3], v[3:]
    # the world shakes (80): camera shudder grows to "shake", stops dead on "break"
    sh = shake_amount(t)
    if sh > 0:
        k = int(t * FPS)
        rng = np.random.default_rng(k)
        eye = eye + rng.normal(0, 0.10 * sh, 3)
        tgt = tgt + rng.normal(0, 0.05 * sh, 3)
    return eye, tgt


JOLTS = [(68.90, 0.25), (69.94, 0.40), (70.76, 0.55), (71.64, 0.70), (72.18, 1.30)]   # And / if / world / to / shake


def shake_amount(t):
    """The world shakes in separate jolts on the words, and is still in between."""
    return sum(a * bump(t, tj, 0.04, 0.26) for tj, a in JOLTS)


def card_hop(n, t):
    """(dz, tilt_x, tilt_y) of a card: the cloth jolts on the words."""
    if n == 80 and 75.30 < t < 75.90:          # the cracks are home: the card lets out one small breath
        return 0.10 * bump(t, 75.36, 0.07, 0.30), 0.0, 0.0
    if shake_amount(t) < 1e-3:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(n * 31)
    ph = rng.uniform(0, 0.05)
    dz = sum(a * (0.10 if a < 1 else 0.30) * bump(t, tj + ph, 0.05, 0.22) for tj, a in JOLTS)
    tx = dz * rng.normal(0, 0.12)
    ty = dz * rng.normal(0, 0.12)
    return dz, tx, ty


def apply(S, t, step):
    """Pose everything for song time t.  step = pose index (for hand jitter)."""
    # ---- cards
    for n, c in S.cards.items():
        M = c.base
        if n == 79:
            M = card79_matrix(S, c, t)
        else:
            dz, tx, ty = card_hop(n, t)
            if n == 74:
                rock = 4.0 * spring(t, 64.10, 0.14, 2.6, 5.0) * (1 - seg(t, 64.25, 64.9))
                if rock:
                    ch = c.ch / 2
                    M = (c.base @ Matrix.Translation((0, ch, 0)) @ Matrix.Rotation(math.radians(-rock), 4, 'X')
                         @ Matrix.Translation((0, -ch, 0)))
            if dz:
                M = Matrix.Translation((0, 0, dz)) @ M @ Matrix.Rotation(tx, 4, 'X') @ Matrix.Rotation(ty, 4, 'Y')
        c.ob.matrix_world = M
    pose74(S, t, step)
    pose67(S, t, step)
    pose80(S, t, step)
    pose79(S, t, step)
    # ---- light: dims a touch at "break", warms for the charm
    hold = bump(t, 74.72, 0.05, 0.55)
    S.sun.data.energy = 1.4 * (1 - 0.35 * hold) * (1 + 0.25 * seg(t, 77.4, 79.4))
    S.sun.data.color = tuple(np.array((1.0, 0.80, 0.60)) * (1 - seg(t, 77.4, 79.4)) +
                             np.array((1.0, 0.70, 0.45)) * seg(t, 77.4, 79.4))
    S.fill.data.energy = 5200 * (1 - 0.3 * hold)
    dawn = seg(t, 77.6, 79.6)
    S.rim.data.energy = 4200 * (1 + 1.6 * dawn)
    S.rim.data.color = tuple(np.array((0.75, 0.6, 1.0)) * (1 - dawn) + np.array((1.0, 0.62, 0.35)) * dawn)
    S.wall_glow.default_value = 0.22 + 0.58 * seg(t, 77.6, 79.6)
    # the desk lamp is re-aimed at each card between set-ups, always from the upper left
    hero = track(t, [(59.0, (0.0, 0.0)), (64.7, (0.0, 0.0)), (65.3, (10.2, 0.6)), (68.5, (10.2, 0.6)),
                     (69.0, (20.4, -0.3)), (75.85, (20.4, -0.3)), (76.3, (30.0, 0.5))])
    tgt = Vector((hero[0], hero[1], 0.5))
    end = seg(t, 77.6, 78.9)
    off = Vector((-21.0, -5.0, 24.0)) * (1 - end) + Vector((-13.0, -24.0, 12.0)) * end
    tgt = tgt * (1 - end) + Vector((30.0, -3.8, 6.6)) * end      # the hanging charm, lit from front left
    S.lamp.location = tgt + off
    S.lamp.rotation_euler = (tgt - S.lamp.location).to_track_quat('-Z', 'Y').to_euler()
    S.lamp.data.energy = 52000 * (1 - 0.4 * hold) * (1 + 0.2 * seg(t, 77.4, 79.4))
    # ---- camera
    eye, tgt = cam_state(S, t)
    focus = np.array([hero[0], hero[1], CARD_Z + CARD_TH])
    if t < 65.0:      # 74: focus follows what the camera is looking at on the card
        focus = np.array([tgt[0], tgt[1], CARD_Z + CARD_TH + 0.3])
    if t > 77.5:
        k = seg(t, 77.5, 78.8)
        focus = focus * (1 - k) + np.array(S.cards[79].ob.matrix_world @ Vector((0, 0, CARD_TH))) * k
    fstop = 11.0 if t < 65.0 else (8.0 if t < 77.5 else 8.0 - 5.8 * seg(t, 77.5, 78.8))
    S.look(eye, tgt, focus=focus, fstop=fstop, lens=50.0)


# -- 74: mountains and a lake ---------------------------------------------------------------
def pose74(S, t, step):
    c = S.cards[74]
    on_m = t >= 59.04
    on_l = t >= 61.50
    c.ob["lift"] = 2.0 if on_l else (1.0 if on_m else 0.0)
    S.mount.show(on_m)
    S.lake.show(on_l)
    P = S.m_mount.copy()
    if on_m:
        base_y = P[:, 1].min()
        # stand up around the line through the valleys, growing taller than drawn (spring)
        th = math.radians(88) * spring(t, 59.25, 0.30, 1.6, 4.0)
        grow = 1.0 + 3.2 * seg(t, 59.25, 60.60, ease_out)
        dy = (P[:, 1] - base_y) * grow
        # each peak rises a hair after the one before it, left to right
        u = (P[:, 0] - P[:, 0].min()) / (np.ptp(P[:, 0]) + 1e-9)
        lag = np.clip((t - 59.25 - 0.45 * u) / 0.5, 0, 1)
        thv = th * (0.55 + 0.45 * lag)
        P[:, 1] = base_y + dy * np.cos(thv)
        P[:, 2] = CARD_TH + S.mount.ry + dy * np.sin(thv)
        # the card rocks on "take": the range sways after it
        P[:, 0] += wobble(t, 64.12, 0.06, 4.0, 4.0) * (P[:, 2] - CARD_TH)
        P = P + hand_jitter(step, len(P), 0.006, 1)
        S.mount.set(P)
    L = S.m_lake.copy()
    if on_l:
        x = L[:, 0]
        u = (x - x.min()) / (np.ptp(x) + 1e-9)
        amp = 0.08 + 0.16 * seg(t, 61.6, 62.6) + 0.30 * seg(t, 62.9, 64.05, ease_in) - 0.4 * seg(t, 64.15, 65.0)
        amp = max(amp, 0.04)
        lift = 0.06 * seg(t, 61.5, 61.9, ease_out)
        wave = np.sin(2 * math.pi * (u * 2.2 - (t - 61.5) * 0.75))
        L[:, 2] = CARD_TH + S.lake.ry + lift + amp * np.clip(wave, -0.2, 1.0) * seg(t, 61.55, 61.9)
        L[:, 1] += 0.05 * wave * seg(t, 61.6, 62.2)
        L = L + hand_jitter(step, len(L), 0.006, 2)
        S.lake.set(L)


# -- 67: bubbles ----------------------------------------------------------------------------
BUBBLES = {  # ring index: (lift start, drift x, drift y, rise, tilt deg)
    2: (65.28, -0.6, 1.6, 7.5, 25),     # the small one at the top goes first, on "a-"
    0: (65.55, -1.4, 1.0, 8.5, -30),
    3: (65.80, 0.9, 1.6, 7.0, 35),
    1: (65.95, 0.3, 0.6, 2.4, -12),     # the big one in front of her finger: rises a little, then pops
    4: (66.95, -0.6, 1.2, 8.0, 20),     # the two faint circles on the frame follow after the pop
    5: (67.25, -1.0, 0.8, 7.0, -25),
}
POP = 66.58


def ring_points(c, r, n=96, phase=0.0):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + phase
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, c[2])], 1)


def pose67(S, t, step):
    c = S.cards[67]
    lift = sum(1 for i in (2, 0, 3, 1) if t >= BUBBLES[i][0])     # matches prep LIFT_ORDER
    for rg in S.rings:
        i = rg["k"] - 1
        t0, dx, dy, rise, tilt = BUBBLES[i]
        on = t >= t0
        s = rg["s"]
        if i == 1 and t >= POP:
            s.show(True)
            s.set(popped(rg, t, S.rings[0]["s"].ry), closed=False)
            continue
        if not on or t > t0 + 3.6:
            s.show(False)
            continue
        s.show(True)
        k = seg(t, t0 + 0.05, t0 + 3.2, ease_out)
        up = rise * (0.25 * seg(t, t0, t0 + 0.4, ease_out) + 0.75 * k)
        if i == 1:
            up = rise * seg(t, t0, POP, ease_out)
        cen = rg["c"] + np.array([dx * k, dy * k, S.rings[0]["s"].ry + up])
        br = 1 + 0.07 * math.sin(2 * math.pi * 1.4 * (t - t0) + i)
        grow = 1 + (1.3 if i != 1 else 0.35) * seg(t, t0, t0 + 2.2, ease_out)
        P = ring_points(np.zeros(3), rg["r"] * grow, 96)
        P[:, 0] *= br
        P[:, 1] /= br
        R = Matrix.Rotation(math.radians(tilt) * seg(t, t0, t0 + 1.2), 4, 'X') @ \
            Matrix.Rotation(math.radians(tilt * 0.6) * math.sin(1.1 * (t - t0)), 4, 'Y')
        R = np.array(R)[:3, :3]
        P = P @ R.T + cen
        P = P + hand_jitter(step, len(P), 0.004, 10 + i)
        s.set(P, closed=True)
    c.ob["lift"] = float(lift)


LAND67 = (-0.9, 3.55)      # card-local: on the cloth just past 67's top edge, clear of both faces


def popped(rg, t, ry0):
    """The big bubble on "awake": the loop snaps open, recoils into a small crumpled tangle like a
    broken rubber band, and is flung off the card; it lands on the cloth past the top edge."""
    t0, dx, dy, rise, tilt = BUBBLES[1]
    k0 = seg(POP, t0 + 0.05, t0 + 3.2, ease_out)
    r = rg["r"] * (1 + 0.35 * seg(POP, t0, t0 + 2.2, ease_out))
    cen0 = rg["c"] + np.array([dx * k0, dy * k0, ry0 + rise])
    u = np.linspace(0, 1, 140)
    # snap: the gap opens and the loop recoils and crumples
    a = seg(t, POP, POP + 0.14, ease_out)
    gap = 0.06 + 0.40 * a
    ang = math.pi / 2 + (gap / 2 + (1 - gap) * u) * 2 * math.pi
    rr = r * (1 - 0.55 * a) * (1 + 0.22 * a * np.sin(u * 2 * math.pi * 7))
    tangle = np.stack([rr * np.cos(ang), rr * np.sin(ang), 0.10 * a * np.sin(u * 2 * math.pi * 5)], 1)
    # flung up and back, off the card, onto the cloth
    f = seg(t, POP + 0.10, POP + 0.62, smooth)
    land_c = np.array([LAND67[0], LAND67[1], 0.02 + 0.10])
    cen = cen0 * (1 - f) + land_c * f
    cen[2] += 1.6 * math.sin(math.pi * f)
    spin = 2.4 * f
    cs, sn = math.cos(spin), math.sin(spin)
    tangle = np.stack([tangle[:, 0] * cs - tangle[:, 1] * sn, tangle[:, 0] * sn + tangle[:, 1] * cs, tangle[:, 2]], 1)
    # it settles into a loose curl lying on the cloth
    c2 = seg(t, POP + 0.48, POP + 0.72, ease_out)
    th = u * 2 * math.pi * 1.6
    rad = 0.16 + 0.30 * u
    curl = np.stack([rad * np.cos(th), rad * np.sin(th), np.zeros_like(u)], 1)
    P = cen + tangle * (1 - c2) + curl * c2
    P[:, 2] += 0.14 * bump(t, POP + 0.62, 0.05, 0.18) * np.sin(math.pi * u)
    return P


# -- 80: cracks -----------------------------------------------------------------------------
GROW = [(69.94, 0.12), (70.76, 0.16), (71.64, 0.18), (72.18, 0.24)]   # each jolt cracks them further


def crack_len(t, k):
    """Visible fraction of crack k: a step out on each jolt, then a quiet creep toward "break";
    after the held beat they zip back into her strokes."""
    if t < 69.94:
        return 0.0
    g = sum(w * seg(t, tj + 0.02 * k, tj + 0.14 + 0.02 * k, ease_out) for tj, w in GROW)
    g += 0.30 * seg(t, 72.60, 74.62, smooth)
    back = seg(t, 74.95 + 0.02 * k, 75.28 + 0.02 * k, ease_in)
    return g * (1 - back)


def pose80(S, t, step):
    # light through the cracks: faint while they spread, strongest on "break", gone when they close
    S.seam_strength.default_value = 1.2 + 4.5 * seg(t, 72.6, 74.68, ease_in) + 5.0 * bump(t, 74.70, 0.04, 0.40)
    for cr in S.cracks:
        f = crack_len(t, cr["k"])
        s, g = cr["s"], cr["g"]
        if f <= 0.01:
            s.show(False)
            g.show(False)
            continue
        s.show(True)
        g.show(True)
        P = truncate(cr["path"], f * cr["L"])
        G = P.copy()
        G[:, 2] -= 0.045
        g.set(G, width=0.17)
        # tension before "break": the threads quiver; dead still on it
        q = seg(t, 73.9, 74.68) * (1 - seg(t, 74.70, 74.72))
        if q > 0:
            rng = np.random.default_rng(int(t * FPS) * 7 + cr["k"])
            P = P.copy()
            P[:, 2] += q * 0.05 * np.sin(np.linspace(0, 1, len(P)) * math.pi * rng.uniform(4, 9) + rng.uniform(0, 6))
        P = P + hand_jitter(step, len(P), 0.004, 40 + cr["k"]) * (1 - seg(t, 74.7, 74.75))
        s.set(P)


# -- 79: the bow and the charm ----------------------------------------------------------------
def card79_matrix(S, c, t):
    """The card tips up about its bottom edge (pulled by the bow), lifts off and hangs swaying."""
    tip = math.radians(92) * seg(t, 77.55, 78.55, smooth)
    up = 2.2 * seg(t, 78.35, 78.95, ease_out)
    sway = wobble(t, 78.75, math.radians(7), 0.55, 0.9)
    twist = wobble(t, 78.9, math.radians(5), 0.42, 0.8)
    hch = c.ch / 2
    M = (c.base @ Matrix.Translation((0, -hch, 0)) @ Matrix.Rotation(tip, 4, 'X')
         @ Matrix.Translation((0, hch, 0)))
    if up or sway:
        # hang point: top centre of the card, in world
        top = M @ Vector((0, hch, CARD_TH))
        Ms = (Matrix.Translation(top) @ Matrix.Rotation(sway, 4, 'Y') @ Matrix.Rotation(twist, 4, 'Z')
              @ Matrix.Translation(-top))
        M = Matrix.Translation((0, 0, up)) @ Ms @ M
    return M


def pose79(S, t, step):
    c = S.cards[79]
    on = t >= 75.94
    c.ob["lift"] = 1.0 if on else 0.0
    for s in (S.loopL, S.loopR, S.heart, S.heart_w):
        s.show(on)
    if not on:
        return
    k = S.knot
    perk = spring(t, 76.40, 0.30, 1.8, 4.0)                # loops stand up like ears
    cinch = spring(t, 77.14, 0.12, 2.4, 5.0)               # "awake": the knot pulls tight
    pull = seg(t, 77.50, 78.60, smooth)                    # then they are drawn straight up
    for loop0, s, sgn in ((S.loopL0, S.loopL, -1), (S.loopR0, S.loopR, 1)):
        P = loop0.copy()
        d = P - k
        # cinch: the loop stretches outward a little and slims
        d[:, 0] *= 1 + 0.10 * cinch
        d[:, 1] *= 1 - 0.18 * cinch
        a = math.radians(58) * perk
        r = np.abs(d[:, 0])
        x = np.sign(d[:, 0]) * r * math.cos(a)
        z = r * math.sin(a)
        P1 = np.stack([k[0] + x, k[1] + d[:, 1], k[2] + s.ry + z], 1)
        # drawn up: the loop becomes a tall narrow hanger above the card's top edge (card-local +y)
        ad = np.abs(d[:, 0])
        v = (ad - ad.min()) / (np.ptp(ad) + 1e-9)          # 0 at the knot, 1 at the far end of the loop
        side = (d[:, 1] - d[:, 1].mean()) / (np.ptp(d[:, 1]) + 1e-9)
        hang = np.stack([k[0] + sgn * (0.12 + 0.30 * (1 - v)) + 0.26 * side * (1 - 0.6 * v),
                         k[1] + 0.10 + 6.5 * v,
                         k[2] + s.ry + 0.12 + 0.25 * np.sin(math.pi * v)], 1)
        P = P1 * (1 - pull) + hang * pull
        P = P + hand_jitter(step, len(P), 0.005, 60 + sgn)
        s.set(P, closed=True)
    pulse = 1 - 0.12 * bump(t, 77.14, 0.06, 0.3)
    for s, P0 in ((S.heart, S.heart_spiral0), (S.heart_w, S.heart_out0)):
        P = P0.copy()
        P[:, :2] = k[:2] + (P[:, :2] - k[:2]) * pulse
        P[:, 2] = k[2] + s.ry + (0.05 if s is S.heart_w else 0.0)
        s.set(P, closed=(s is S.heart_w))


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
    sc.view_settings.exposure = 0.45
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

"""Taki x The Kiss of Venus — sample 00:00.000-00:19.667 (frames 0-471 at 24 fps).

A knitted blue hand (Oscar's shirt on 78) waits palm up in the pre-dawn dark.  A black knitted
hand with a white print (Taki's qipao on 78) lands on it at "kiss"; the palm warms.  When she
lifts away, one warm orange strand stays stuck between them, stretches, snaps free and lands in
his palm as a heart on "bullseye".  Dawn comes in "early morning" and climbs onto the real 78
polaroid standing behind them.

Every frame is a pure function of time t (seconds).  Run with Blender 4.5:
  blender -b --factory-startup -P scene.py -- --out <dir> [--frames 0-471] [--twos]
          [--preview] [--spp 64] [--only 120,240]
"""
import os
import sys
import math
import time
import argparse
import numpy as np
import bpy
from mathutils import Matrix, Vector, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import yarnkit as yk      # noqa: E402
import looks as lk        # noqa: E402
import puppet as pp       # noqa: E402

FPS = 24
N_FRAMES = 472                    # 0..471  -> 19.667 s, ends before subtitle 3 (19.68)
ONES = [(13.55, 15.70)]           # the stretch, snap and landing are animated on ones; the rest on twos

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


def spring(t, t0, dur=0.35, freq=2.2):
    """0 -> 1 with one overshoot and a settle (about 3 x dur long)."""
    if t <= t0:
        return 0.0
    x = (t - t0) / dur
    if x >= 3:
        return 1.0
    return 1 - math.exp(-4.2 * x) * math.cos(freq * math.pi * x)


def bump(t, t0, up=0.08, down=0.22):
    """A quick there-and-back pulse: rises in `up`, falls in `down` (0 elsewhere)."""
    if t < t0 or t > t0 + up + down:
        return 0.0
    if t < t0 + up:
        return ease_out((t - t0) / up)
    return 1 - smooth((t - t0 - up) / down)


def wobble(t, t0, amp, freq=7.0, decay=5.0):
    if t < t0:
        return 0.0
    x = t - t0
    return amp * math.exp(-decay * x) * math.sin(2 * math.pi * freq * x)


def lerp(a, b, x):
    return a + (b - a) * x


def vlerp(a, b, x):
    return np.asarray(a, float) * (1 - x) + np.asarray(b, float) * x


def track(t, keys, fn=smooth):
    """keys: [(t, value), ...] piecewise eased."""
    if t <= keys[0][0]:
        return np.asarray(keys[0][1], float)
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            return vlerp(v0, v1, seg(t, t0, t1, fn))
    return np.asarray(keys[-1][1], float)


def step_t(frame):
    """Stop-motion clock: on twos outside the ONES ranges."""
    t = frame / FPS
    if any(a <= t < b for a, b in ONES):
        return t
    return (frame - frame % 2) / FPS


# ------------------------------------------------------------------ the set
class Set:
    def __init__(self, preview=False):
        self.preview = preview
        sc = bpy.context.scene
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        sc.unit_settings.scale_length = 0.01
        sc.render.fps = FPS
        self.heat = bpy.data.objects.new("heat", None)
        sc.collection.objects.link(self.heat)
        self.heat.scale = (1.5, 1.5, 1.5)
        H = os.path.join(HERE, "textures", "knit_height.png")
        # hands
        mb = lk.knit_mesh_material("oscar_knit", lk.PAL["shirt_blue"], H, stitch_cm=0.19, heat=self.heat)
        fb = lk.fuzz_material("oscar_fuzz", lk.PAL["shirt_blue"], heat=self.heat)
        self.oscar = pp.Hand("oscar", mb, fb, seed=1, sleeve_len=9, fuzz_density=70 if not preview else 30)
        mk = lk.knit_mesh_material("taki_knit", lk.PAL["qipao_black"], H, stitch_cm=0.17, heat=self.heat,
                                   print_white=(lk.PAL["print_white"], 3.2),
                                   cuff=(-2.9, -2.2, (0.55, 0.05, 0.035)), heat_gain=0.28)
        fk = lk.fuzz_material("taki_fuzz", (0.06, 0.055, 0.06), heat=self.heat, heat_gain=0.6)
        self.taki = pp.Hand("taki", mk, fk, seed=2, sleeve_len=9, chunk=0.93,
                            fuzz_density=70 if not preview else 30)
        self._table()
        self._card()
        self._props()
        self._strand()
        self._backdrop()
        self._lights()
        self._camera()

    # -- dark wine knit tablecloth: real stitches near the action, a plain knit plane beyond
    def _table(self):
        W, Hh, ry = 0.27, 0.20, 0.062
        cols, rows = (78, 112) if not self.preview else (78, 112)
        legs = yk.knit_legs(cols, rows, W, Hh, ry, seed=3, origin=(-9.5, -6.5, 0.0))
        mat = lk.yarn_material("table", lk.PAL["wine"], ply_freq=30, sheen=0.8)
        self.table = yk.tube_mesh("table", legs, ry, sides=7, mat=mat)
        R, N = yk.fuzz_points_on_paths(legs, ry, per_cm=26 if not self.preview else 10, seed=4)
        yk.fuzz_curves("table_fuzz", R, N, length=0.075, radius=0.0016, seed=5,
                       mat=lk.fuzz_material("table_fuzz", lk.PAL["wine"], alpha=0.5))
        # far table (beyond the knit patch): a plane carrying the knit map, always out of focus
        bpy.ops.mesh.primitive_plane_add(size=1, location=(1.0, 40.4, 0.0))
        far = bpy.context.object
        far.scale = (90, 60, 1)  # starts at y=10.4, under the end of the knit patch
        far.data.materials.append(lk.knit_mesh_material("far_table", (0.05, 0.009, 0.013),
                                  os.path.join(HERE, "textures", "knit_height.png"), stitch_cm=0.27, sheen=0.8))
        fv = np.empty(len(far.data.vertices) * 3, np.float32)
        far.data.vertices.foreach_get("co", fv)
        fv = fv.reshape(-1, 3) * np.array([90, 60, 1], np.float32)
        fa = far.data.attributes.new("rest", 'FLOAT_VECTOR', 'POINT')
        fa.data.foreach_set("vector", fv.ravel())
        bpy.ops.mesh.primitive_plane_add(size=1, location=(1.0, 0, -0.02))
        under = bpy.context.object
        under.scale = (90, 90, 1)
        under.data.materials.append(lk.plain_material("under", (0.02, 0.004, 0.006), rough=1.0, spec=0.0))

    # -- the real polaroid 78, leaning on a knitted cushion
    def _card(self):
        img = os.path.join(REPO, "taki", "photos", "78.jpg")
        w = 5.6
        h = w * 1534 / 984
        th = 0.07
        me = bpy.data.meshes.new("card78")
        x0, x1, y0, y1 = -w / 2, w / 2, 0, h
        V = [(x0, 0, y0), (x1, 0, y0), (x1, 0, y1), (x0, 0, y1),
             (x0, th, y0), (x1, th, y0), (x1, th, y1), (x0, th, y1)]
        F = [(0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)]
        me.from_pydata(V, [], F)
        uv = me.uv_layers.new(name="UVMap")
        uvs = {0: [(0, 0), (1, 0), (1, 1), (0, 1)]}
        for p in me.polygons:
            for k, li in enumerate(p.loop_indices):
                uv.data[li].uv = uvs.get(p.index, [(0.02, 0.02)] * 4)[k]
            p.material_index = 0 if p.index == 0 else 1
        me.materials.append(lk.photo_material("photo78", img))
        me.materials.append(lk.plain_material("card_edge", (0.82, 0.80, 0.76), rough=0.5))
        self.card = bpy.data.objects.new("card78", me)
        bpy.context.scene.collection.objects.link(self.card)
        self.card_h = h
        self.card.location = (1.4, 7.6, 0.02)
        self.card.rotation_euler = (math.radians(-11), 0, math.radians(-6))
        # cushion behind the card
        mb = bpy.data.metaballs.new("cushion_mb")
        mb.resolution = 0.12
        mb.render_resolution = 0.12
        e = mb.elements.new(type='ELLIPSOID')
        e.co = Vector((0, 0, 0))
        e.size_x, e.size_y, e.size_z = 6.8 / 0.59, 1.9 / 0.59, 3.0 / 0.59
        e.radius = 1.0
        e.stiffness = 2.2
        ob = bpy.data.objects.new("cushion_mbob", mb)
        bpy.context.scene.collection.objects.link(ob)
        dg = bpy.context.evaluated_depsgraph_get()
        cme = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        bpy.data.objects.remove(ob)
        V = np.empty(len(cme.vertices) * 3, np.float32)
        cme.vertices.foreach_get("co", V)
        a = cme.attributes.new("rest", 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set("vector", V)
        cme.polygons.foreach_set("use_smooth", np.ones(len(cme.polygons), dtype=bool))
        H = os.path.join(HERE, "textures", "knit_height.png")
        cme.materials.append(lk.knit_mesh_material("cushion", (0.06, 0.012, 0.018), H, stitch_cm=0.3, sheen=0.9))
        self.cushion = bpy.data.objects.new("cushion", cme)
        bpy.context.scene.collection.objects.link(self.cushion)
        self.cushion.location = (1.6, 10.4, 2.9)
        self.cushion.rotation_euler = (math.radians(-8), 0, math.radians(-6))
        dg = bpy.context.evaluated_depsgraph_get()
        R, N = yk.fuzz_points_on_mesh(self.cushion, 18 if not self.preview else 6, seed=21)
        cf = yk.fuzz_curves("cushion_fuzz", R, N, length=0.11, radius=0.002, seed=22,
                            mat=lk.fuzz_material("cushion_fuzz", lk.PAL["wine"]))
        # v1 review: the pillow read as a round blob behind the card; the card now stands on its own
        self.cushion.hide_render = True
        cf.hide_render = True

    # -- a crocheted bone lying back left (68's bones, the bone pyjamas in the REPO)
    def _props(self):
        mb = bpy.data.metaballs.new("bone_mb")
        mb.resolution = 0.06
        mb.render_resolution = 0.06
        def cap(h, t, r):
            e = mb.elements.new(type='CAPSULE')
            h, t = np.asarray(h, float), np.asarray(t, float)
            e.co = Vector((h + t) / 2)
            e.size_x = np.linalg.norm(t - h) / 2
            e.radius = r / 0.62
            e.stiffness = 2.4
            e.rotation = Vector((1, 0, 0)).rotation_difference(Vector(t - h))
        cap((-1.4, 0, 0), (1.4, 0, 0), 0.32)
        for sx in (-1, 1):
            for sy in (-1, 1):
                e = mb.elements.new(type='BALL')
                e.co = Vector((sx * 1.65, sy * 0.36, 0))
                e.radius = 0.46 / 0.59
                e.stiffness = 2.2
        ob = bpy.data.objects.new("bone_mbob", mb)
        bpy.context.scene.collection.objects.link(ob)
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        bpy.data.objects.remove(ob)
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        a = me.attributes.new("rest", 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set("vector", V)
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
        H = os.path.join(HERE, "textures", "knit_height.png")
        me.materials.append(lk.knit_mesh_material("bone", lk.PAL["bone_white"], H, stitch_cm=0.13, sheen=0.6))
        self.bone = bpy.data.objects.new("bone", me)
        bpy.context.scene.collection.objects.link(self.bone)
        self.bone.location = (-5.2, 4.6, 0.5)
        self.bone.rotation_euler = (0, 0, math.radians(28))
        R, N = yk.fuzz_points_on_mesh(self.bone, 30 if not self.preview else 10, seed=31)
        yk.fuzz_curves("bone_fuzz", R, N, length=0.06, radius=0.0015, seed=32,
                       mat=lk.fuzz_material("bone_fuzz", lk.PAL["bone_white"]))

    # -- the warm strand (3 plies) and its fuzz; points rewritten every frame
    def _strand(self):
        self.s_len = 6.6
        self.s_n = 260
        self.s_ry = 0.085
        P0 = np.stack([np.linspace(0, self.s_len, self.s_n), np.zeros(self.s_n), np.full(self.s_n, -50.0)], 1)
        plies, self.s_pr = yk.ply_paths(P0, self.s_ry, plies=3, twist_per_cm=2.4)
        self.s_mat = lk.yarn_material("strand", lk.PAL["marker_orange"], ply_freq=55, plies=1, bump=0.3,
                                      sheen=0.9, heat=self.heat)
        self.strand = yk.tube_mesh("strand", plies, self.s_pr, sides=7, mat=self.s_mat)
        self.s_fuzz = yk.StrandFuzz("strand_fuzz", self.s_n, self.s_ry, per_cm=200, length_cm=self.s_len,
                                    length=0.10, radius=0.0014, seed=8,
                                    mat=lk.fuzz_material("strand_fuzz", lk.PAL["marker_orange"], alpha=0.6,
                                                         heat=self.heat))

    def set_strand(self, P):
        P = yk.resample(P, self.s_len / (self.s_n - 1) * 0.999)[: self.s_n]
        if len(P) < self.s_n:
            P = np.concatenate([P, np.repeat(P[-1:], self.s_n - len(P), 0)])
        plies, _ = yk.ply_paths(P, self.s_ry, plies=3, twist_per_cm=2.4)
        yk.update_tube_mesh(self.strand, plies, self.s_pr, sides=7)
        self.s_fuzz.update(P)

    # -- the Codex plate: a knitted gothic room, far behind and out of focus
    def _backdrop(self):
        img = os.path.join(REPO, "handoff", "assets", "B01-dawn-room-plate.png")
        bpy.ops.mesh.primitive_plane_add(size=1, location=(-2.0, 46.0, 14.0), rotation=(math.radians(90), 0, 0))
        pl = bpy.context.object
        pl.scale = (78, 52, 1)
        m = bpy.data.materials.new("plate")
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
        self.plate_tint = mix.inputs[7]
        nt.links.new(mix.outputs[2], em.inputs["Color"])
        self.plate_strength = em.inputs["Strength"]
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        pl.data.materials.append(m)
        pl.visible_shadow = False
        self.plate = pl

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
        self.key = area("window", (-17, 1.0, 6.5), (0.8, 0.5, 0.5), 3.5, 2600, (0.55, 0.68, 1.0))
        self.rim = area("rim", (8, 13, 4.0), (0.5, 0.3, 1.2), 5.0, 1300, (0.6, 0.7, 1.0))
        self.fill = area("fill", (10, -14, 10), (0.5, 1.0, 1.0), 14.0, 160, (0.5, 0.58, 1.0))
        # the polaroid waits in the dark until dawn: key, rim and fill skip the card and cushion
        dark = bpy.data.collections.new("waits_for_dawn")
        for ob in (self.card, self.cushion):
            dark.objects.link(ob)
        for L in (self.key, self.rim, self.fill):
            L.light_linking.receiver_collection = dark
        for item in dark.collection_objects:
            item.light_linking.link_state = 'EXCLUDE'
        self.card_fill = area("card_fill", (1.0, -6, 9), (1.4, 7.6, 4.0), 8.0, 0, (0.45, 0.55, 1.0))
        sd = bpy.data.lights.new("sun_patch", 'SPOT')
        sd.spot_size = math.radians(26)
        sd.spot_blend = 0.75
        sd.shadow_soft_size = 0.6
        sd.energy = 0
        sd.color = (1.0, 0.62, 0.30)
        self.sun = bpy.data.objects.new("sun_patch", sd)
        sc.collection.objects.link(self.sun)
        self.sun.location = (-22, 1.0, 11.0)

    def _camera(self):
        sc = bpy.context.scene
        cd = bpy.data.cameras.new("cam")
        cd.lens = 50
        cd.sensor_width = 36
        cd.dof.use_dof = True
        self.cam = bpy.data.objects.new("cam", cd)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam

    def look(self, eye, target, focus=None, fstop=11.0, lens=50.0, roll=0.0):
        self.cam.location = Vector(eye)
        d = Vector(target) - Vector(eye)
        q = d.to_track_quat('-Z', 'Y')
        if roll:
            q = q @ Euler((0, 0, roll)).to_quaternion()
        self.cam.rotation_euler = q.to_euler()
        self.cam.data.lens = lens
        self.cam.data.dof.focus_distance = float((Vector(focus) - Vector(eye)).length) if focus is not None else d.length
        self.cam.data.dof.aperture_fstop = fstop


# ------------------------------------------------------------------ choreography
OSC_POS = np.array([0.0, 0.0, 0.0])
OSC_YAW = math.radians(-6)
TOUCH = np.array([0.35, 0.15])          # where her fingertips land on his palm (his hand-local x, y)
HEART_C = np.array([0.15, 0.05])         # heart centre on his palm (hand-local)


def oscar_state(t):
    """-> (matrix, angles, dent, flatten, z_palm_top_offset)"""
    roll = math.radians(178) * (1 - seg(t, 1.53, 2.87)) + math.radians(-6) * bump(t, 2.80, 0.10, 0.45)
    z = 0.50 * abs(math.cos(roll)) + 1.30 * abs(math.sin(roll))
    z += 0.38 * bump(t, 13.14, 0.08, 0.30)                        # "go": the palm can't sit still
    z += -0.04 * bump(t, 14.76, 0.05, 0.25)                       # the heart lands
    M = (Matrix.Translation(Vector((OSC_POS[0], OSC_POS[1], z)))
         @ Matrix.Rotation(OSC_YAW, 4, 'Z') @ Matrix.Rotation(roll, 4, 'X'))
    closed = 1.05
    ang = {}
    order = [("thumb", 4.198), ("index", 4.531), ("middle", 4.865), ("ring", 5.198), ("pinky", 5.531)]
    for f, t_open in order:
        o = spring(t, t_open, dur=0.22, freq=1.6)
        c = lerp(closed, 0.10, o)
        if f == "thumb":
            c = lerp(1.25, 0.05, o)
        # breathing while waiting
        c += 0.025 * math.sin(2 * math.pi * (t - t_open) / 2.6) * seg(t, t_open + 0.4, t_open + 0.8)
        # reactions
        if f in ("index", "middle", "ring", "pinky"):
            c += 0.20 * spring(t, 8.12, dur=0.25) * (1 - seg(t, 13.6, 14.3))      # fingers lift toward her
            k = {"index": 0.0, "middle": 0.04, "ring": 0.08, "pinky": 0.12}[f]
            c += 0.50 * bump(t, 9.59 + k, 0.06, 0.18) + 0.45 * bump(t, 10.008 + k, 0.06, 0.18)
            c += 0.30 * bump(t, 12.12 + k, 0.08, 0.25)
            c += 0.32 * seg(t, 14.80, 15.05, ease_out) - 0.12 * seg(t, 15.2, 15.9)     # cup the heart
        if f == "thumb":
            c += 0.55 * bump(t, 11.564, 0.06, 0.14) + 0.55 * bump(t, 11.90, 0.06, 0.16)
            c += 0.15 * seg(t, 14.85, 15.1)
        if f == "index" and t < 4.0:
            c -= 0.18 * bump(t, 3.53, 0.07, 0.2)                                  # one small twitch
        if f in ("index", "middle") and t < 1.5:
            c -= 0.14 * bump(t, 0.50 + (0.12 if f == "middle" else 0), 0.10, 0.40)  # first stir in the dark
        if f == "thumb":
            ang["thumb1"] = (c * 0.8, 0.0, 0.0)
            ang["thumb2"] = (c * 0.7, 0.0, 0.0)
            ang["thumb0"] = (c * 0.2, 0.25 * (1 - o) * 0, 0.0)
        else:
            ang[f + "0"] = (c * 0.9, 0.0, 0.0)
            ang[f + "1"] = (c * 1.0, 0.0, 0.0)
            ang[f + "2"] = (c * 0.8, 0.0, 0.0)
    for f, sp in (("index", 0.05), ("middle", 0.0), ("ring", -0.04), ("pinky", -0.09)):
        a = ang[f + "0"]
        ang[f + "0"] = (a[0], sp * seg(t, 4.2, 5.8), 0.0)
    press = 0.15 * spring(t, 8.10, dur=0.18, freq=1.8) * (1 - seg(t, 13.62, 14.25, ease_out))
    press += 0.05 * bump(t, 10.008, 0.05, 0.2) * seg(t, 8.1, 8.3)
    press += 0.07 * bump(t, 14.76, 0.04, 0.3)
    dent = ((TOUCH[0], TOUCH[1], 0.5), 1.2, press) if press > 1e-4 else None
    flat = ((TOUCH[0], TOUCH[1], 0.5), 1.1, clamp(press / 0.12)) if press > 1e-4 else None
    return M, ang, dent, flat


def taki_angles(t):
    curl = 0.32 - 0.14 * spring(t, 8.10, dur=0.2) * (1 - seg(t, 13.6, 14.0))
    curl += 0.10 * bump(t, 10.008, 0.06, 0.25)                    # a small squeeze
    flick = 0.45 * bump(t, 14.44, 0.05, 0.40)                     # fingers spring open at the snap
    ang = {}
    for f, sp in (("index", 0.07), ("middle", 0.0), ("ring", -0.06), ("pinky", -0.12)):
        ang[f + "0"] = (curl * 0.8 - flick, sp, 0.0)
        ang[f + "1"] = (curl * 1.0 - flick * 0.5, 0.0, 0.0)
        ang[f + "2"] = (curl * 0.8, 0.0, 0.0)
    ang["thumb0"] = (0.25, -0.15, 0.0)
    ang["thumb1"] = (0.35, 0.0, 0.0)
    ang["thumb2"] = (0.3, 0.0, 0.0)
    return ang


def taki_rot(pitch, yaw):
    """Palm-down hand, fingers pointing along yaw, tipped down by pitch (rad)."""
    return (Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Rotation(pitch, 4, 'Y') @ Matrix.Rotation(math.pi, 4, 'X'))


def taki_state(S, t, oscar_M):
    yaw = math.radians(180 + 38)          # fingers point toward -x, -y: she reaches in from back right
    pitch = math.radians(16)
    ang = taki_angles(t)
    R = taki_rot(pitch, yaw)
    # middle fingertip pad (palm side = local +Z flips to world -Z), in hand-local coordinates
    tip_local = S.taki.bone_point(ang, "middle2", "tail", offset=(-0.12, 0.0, 0.30))[:3]
    tip_w_rot = np.array(R.to_3x3() @ Vector(tip_local))
    target = np.array(oscar_M @ Vector((TOUCH[0], TOUCH[1], 0.5 + 0.02)))
    rest_pos = target - tip_w_rot          # hand origin so the fingertip lands on the palm
    lift_dir = np.array([0.55, 0.62, 0.0])
    start = rest_pos + np.array([7.0, 7.5, 9.0])
    hover = rest_pos + np.array([0.6, 0.7, 1.4])
    # entrance 6.87 -> 8.08 (arc), contact 8.08 -> 8.29, lifts 13.6 -> 14.44, out 14.44 -> 15.4
    if t < 6.87:
        p = start
    elif t < 7.70:
        p = vlerp(start, hover, seg(t, 6.87, 7.70, ease_out))
    elif t < 8.10:
        p = vlerp(hover, rest_pos, seg(t, 7.70, 8.10, ease_in))
    else:
        p = rest_pos + np.array([0, 0, -0.05]) * spring(t, 8.10, dur=0.15) * (1 - seg(t, 8.4, 8.8))
        p = p + np.array([0, 0, 0.38]) * bump(t, 13.14, 0.08, 0.30)         # his palm pushes her up
        lift = seg(t, 13.6, 14.44, lambda x: smooth(x) * 0.7 + ease_in(x) * 0.3)
        p = p + (lift_dir * 3.6 + np.array([0, 0, 5.2])) * lift
        p = p + (lift_dir * 4.5 + np.array([0, 0, 3.2])) * seg(t, 14.44, 15.4, ease_out)
    # boil: tiny handling jitter per stop-motion pose
    M = Matrix.Translation(Vector(p)) @ R
    return M, ang


def heart_path(n, length):
    """Heart lying flat (hand-local XY), starting at the bottom tip, then a short tail."""
    th = np.linspace(math.pi, 3 * math.pi, 600)
    x = 16 * np.sin(th) ** 3
    y = 13 * np.cos(th) - 5 * np.cos(2 * th) - 2 * np.cos(3 * th) - np.cos(4 * th)
    P = np.stack([x, y, np.zeros_like(x)], 1)           # heart top points to hand +y (away from camera)
    L = yk.arclen(P)[-1]
    sc = (length * 0.86) / L
    P = P * sc
    # tail: continue past the tip for the rest of the length
    tail_dir = np.array([-0.75, -0.66, 0.0])
    tail_dir /= np.linalg.norm(tail_dir)
    rem = length - yk.arclen(P)[-1]
    T = P[-1] + tail_dir[None, :] * np.linspace(0, rem, 60)[1:, None]
    T[:, 1] += 0.12 * np.sin(np.linspace(0, math.pi, len(T)))
    P = np.concatenate([P, T])
    # centre it: bottom tip at origin -> shift so the heart's middle sits at HEART_C
    mid = (P[:600].max(0) + P[:600].min(0)) / 2
    P = P - mid + np.array([HEART_C[0], HEART_C[1], 0.0])
    return yk.resample(P, length / (n - 1))[:n]


def palm_height(V_world, pts):
    """Top surface z of the deformed hand under each XY point (max z of nearby vertices)."""
    from_pts = pts[:, None, :2] - V_world[None, ::3, :2]
    d2 = (from_pts ** 2).sum(-1)
    near = d2 < 0.22 ** 2
    zz = np.where(near, V_world[None, ::3, 2], -1e9).max(1)
    return zz


def strand_state(S, t, oscar_M, V_osc_local, taki_M, taki_ang):
    """-> polyline (world) or None when hidden."""
    if t < 13.58:
        return None
    n = S.s_n
    s = np.linspace(0, 1, n)[:, None]
    M = np.array(oscar_M)
    Vw = V_osc_local @ M[:3, :3].T + M[:3, 3]
    H_local = heart_path(n, S.s_len)                       # hand-local, flat
    anchor_local = H_local[0]
    Hw = np.c_[H_local, np.ones(n)] @ M.T
    Hw = Hw[:, :3]
    hz = palm_height(Vw, Hw)
    Hw[:, 2] = np.maximum(Hw[:, 2], hz + S.s_ry * 0.85)
    A = Hw[0]
    tip_local = S.taki.bone_point(taki_ang, "middle2", "tail", offset=(-0.12, 0.0, 0.30))[:3]
    F = np.array(taki_M @ Vector(tip_local))
    t_snap, t_land = 14.44, 14.76
    if t < t_snap:
        D = F - A
        dist = np.linalg.norm(D)
        slack = max(0.0, S.s_len - dist)
        sag_dir = np.array([0.0, 0.0, -1.0])
        sag = 0.42 * math.sqrt(slack * dist) if dist > 1e-3 else 0.0
        line = A + D * s
        P = line + sag_dir * sag * 4 * s * (1 - s)
        # sideways sway while hanging
        P[:, 0] += 0.15 * math.sin(t * 9.0) * (4 * s * (1 - s))[:, 0] * (slack > 0.3)
        # stretched: thin vibration along it
        if slack < 0.05:
            P += np.array([0.0, 0.0, 1.0]) * 0.03 * np.sin(np.pi * s * 3 + t * 60) * (4 * s * (1 - s))
        return _rest_on(P, Vw, S.s_ry)
    # recoil in three stages, the way an animator would lay real yarn down:
    #   14.44-14.60  the freed end whips back and the strand drops, its anchored third already in place
    #   14.58-14.70  the left lobe flops onto the palm (one bounce)
    #   14.66-14.82  the right lobe and the tail flop over and close the heart on "bullseye" (overshoot, settle)
    #   15.10        a last nudge: the notch catches on the knit and slips half a millimetre
    D = F - A
    L = A + D * s
    ctr = Hw[: int(n * 0.86)].mean(0)
    out_dir = Hw - ctr
    out_dir[:, 2] = 0
    out_dir /= np.linalg.norm(out_dir, axis=1, keepdims=True) + 1e-9
    sv = s[:, 0]
    w = np.clip((sv - 0.35) / 0.65, 0, 1)
    w = w * w * (3 - 2 * w)
    Mid = Hw + (np.array([0, 0, 1.0])[None, :] * 1.1 + out_dir * 0.55) * w[:, None]
    out = np.zeros((n, 3))
    for i in range(n):
        si = sv[i]
        q1 = ease_out(clamp((t - t_snap - 0.05 * si) / 0.12))
        if si < 0.35:
            q2 = 1.0
        elif si < 0.62:
            q2 = spring(t, 14.58 + 0.05 * (si - 0.35) / 0.27, dur=0.055, freq=1.7)
        else:
            q2 = spring(t, 14.68 + 0.07 * (si - 0.62) / 0.38, dur=0.065, freq=1.7)
        whip = math.sin(math.pi * q1) * (0.8 * si * (1 - si) + 0.2 * si)
        p = L[i] + (Mid[i] - L[i]) * q1 + (Hw[i] - Mid[i]) * q2 * (q1 > 0.999 or si < 0.35 or q2 > 0)
        p = p + np.array([-0.35, 0.45, 0.5]) * whip
        out[i] = p
    nudge = smooth(clamp((t - 15.10) / 0.08)) * np.exp(-((sv - 0.5) / 0.06) ** 2)
    out[:, 1] -= 0.05 * nudge
    tail = np.clip((sv - 0.86) / 0.14, 0, 1)
    out[:, 2] += 0.05 * tail * wobble(t, 14.82, 1.0, freq=9.0, decay=4.5)
    return _rest_on(out, Vw, S.s_ry)


def _rest_on(P, Vw, r):
    """Keep the strand on top of his hand and the table (yarn cannot pass through yarn)."""
    hz = palm_height(Vw, P)
    P = P.copy()
    P[:, 2] = np.maximum(P[:, 2], np.maximum(hz + r * 0.85, r + 0.10))
    return P


def light_state(S, t):
    dawn = seg(t, 15.98, 18.4)
    S.key.data.color = tuple(vlerp((0.50, 0.64, 1.0), (1.0, 0.66, 0.38), dawn))
    wake = 0.12 + 0.88 * seg(t, 0.0, 1.4, ease_out)       # the first window light comes up
    S.key.data.energy = lerp(2600, 5200, dawn) * (1 + 0.012 * math.sin(int(t * 12) * 2.3)) * wake
    S.rim.data.energy = lerp(1300, 900, dawn) * (0.3 + 0.7 * wake)
    S.fill.data.energy = lerp(160, 260, dawn)
    S.card_fill.data.energy = lerp(6, 140, dawn)
    # the sun patch climbs from the hands onto the card
    card_c = np.array(S.card.location) + np.array([0, -0.2, S.card_h * 0.48])
    tgt = vlerp(np.array([0.5, 0.5, 0.6]), card_c, seg(t, 16.2, 18.6))
    S.sun.rotation_euler = (Vector(tgt) - S.sun.location).to_track_quat('-Z', 'Y').to_euler()
    S.sun.data.energy = 30000 * seg(t, 15.98, 17.2)
    S.plate_tint.default_value = (*vlerp((0.75, 0.85, 1.05), (1.25, 0.95, 0.80), dawn), 1)
    S.plate_strength.default_value = lerp(0.55, 0.95, dawn)


def camera_state(S, t):
    if 13.30 <= t < 14.20:
        # crane up from the S02 framing into the S03 insert: the strand keeps its place in space
        k = seg(t, 13.30, 14.20)
        e1, t1_, f1, l1 = _cam_s02(13.60)
        e2, t2_, f2, l2 = _cam_s03(t)
        S.look(vlerp(e1, e2, k), vlerp(t1_, t2_, k), focus=vlerp(f1, f2, k), fstop=lerp(9, 16, k), lens=lerp(l1, l2, k))
        return
    if t < 13.60:
        # S01-S02: low three-quarter on the waiting palm; a slow stepped push-in
        k = seg(t, 0.0, 13.6, lambda x: x) * 0.5 + seg(t, 7.8, 8.6) * 0.5
        eye = vlerp((-2.6, -13.4, 4.9), (-1.6, -10.8, 4.8), k)
        tgt = vlerp((1.5, 0.8, 1.7), (1.3, 0.8, 2.0), k)
        S.look(eye, tgt, focus=(0.6, 0.0, 1.1), fstop=9)
    elif t < 15.98:
        # S03: high close insert on the palm; tilt down as the heart lands
        k = seg(t, 14.40, 15.2)
        eye = vlerp((4.5, -10.5, 11.5), (2.2, -7.4, 9.8), k)
        tgt = vlerp((1.6, 1.4, 3.0), (0.3, 0.2, 1.0), k)
        S.look(eye, tgt, focus=vlerp((1.0, 0.8, 2.6), (0.2, 0.0, 1.1), k), fstop=16, lens=lerp(38, 50, k))
    else:
        # S04: crane up and back from the hands to the card; focus pulls to the card
        k = seg(t, 15.98, 18.9)
        eye = vlerp((-1.2, -12.5, 5.6), (1.3, -16.6, 5.9), k)
        card_c = np.array(S.card.location) + np.array([0, -0.4, S.card_h * 0.47])
        tgt = vlerp((0.8, 1.0, 1.3), card_c, k)
        # once the move settles, keep leaning in on 78 so the last beat before S05 is not a still
        eye = vlerp(eye, card_c, 0.05 * seg(t, 18.9, 19.667, ease_in))
        fk = seg(t, 16.7, 17.9)
        foc = vlerp((0.4, 0.2, 1.1), card_c, fk)
        S.look(eye, tgt, focus=foc, fstop=lerp(14, 10, k))


def _cam_s02(t):
    k = seg(t, 0.0, 13.6, lambda x: x) * 0.5 + seg(t, 7.8, 8.6) * 0.5
    return (vlerp((-2.6, -13.4, 4.9), (-1.6, -10.8, 4.8), k), vlerp((1.5, 0.8, 1.7), (1.3, 0.8, 2.0), k),
            np.array((0.6, 0.0, 1.1)), 50.0)


def _cam_s03(t):
    k = seg(t, 14.40, 15.2)
    return (vlerp((4.5, -10.5, 11.5), (2.2, -7.4, 9.8), k), vlerp((1.6, 1.4, 3.0), (0.3, 0.2, 1.0), k),
            vlerp((1.0, 0.8, 2.6), (0.2, 0.0, 1.1), k), lerp(38, 50, k))


def apply(S, t, frame):
    rng = np.random.default_rng(1000 + frame // 2)
    oM, oang, dent, flat = oscar_state(t)
    oM = Matrix.Translation(Vector(rng.normal(0, 0.006, 3))) @ oM            # handling boil
    S.oscar.set_matrix(oM)
    Vo = S.oscar.pose(oang, dent=dent, flatten=flat)
    tM, tang = taki_state(S, t, oM)
    tM = Matrix.Translation(Vector(rng.normal(0, 0.006, 3))) @ tM
    S.taki.set_matrix(tM)
    S.taki.pose(tang)
    # warmth: her fingertips are warm before they land; the palm takes it on contact
    tip = np.array(tM @ Vector(S.taki.bone_point(tang, "middle2", "tail", offset=(-0.1, 0, 0.3))[:3]))
    palm = np.array(oM @ Vector((TOUCH[0], TOUCH[1], 0.55)))
    contact = seg(t, 8.0, 8.3)
    c = vlerp(tip, palm, contact) if t < 13.6 else vlerp(palm, np.array(oM @ Vector((HEART_C[0], HEART_C[1], 0.6))),
                                                            seg(t, 14.5, 14.9))
    S.heat.location = Vector(c)
    rad = 0.75 + 0.55 * seg(t, 8.1, 9.6)
    S.heat.scale = (rad, rad, rad)
    h = 0.06 * seg(t, 7.0, 8.0) + 0.42 * spring(t, 8.10, dur=0.5) * (1 - 0.5 * seg(t, 10.5, 13.0))
    h *= (1 - 0.6 * seg(t, 13.6, 14.4))
    h += 0.25 * bump(t, 14.76, 0.05, 0.9)              # the heart lands warm
    if t > 15.98:
        h *= lerp(1.0, 0.55, seg(t, 16.0, 18.0))
    for ob in (S.oscar.ob, S.oscar.fz, S.taki.ob, S.taki.fz, S.strand, S.s_fuzz.ob):
        ob["heat"] = h
    P = strand_state(S, t, oM, Vo, tM, tang)
    if P is None:
        S.strand.hide_render = True
        S.s_fuzz.ob.hide_render = True
    else:
        S.strand.hide_render = False
        S.s_fuzz.ob.hide_render = False
        S.set_strand(P)
    light_state(S, t)
    camera_state(S, t)


def setup_render(preview, spp, res):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == 'METAL')
    sc.cycles.device = 'GPU'
    sc.cycles.samples = spp
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 16
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '8'
    sc.render.image_settings.color_mode = 'RGB'
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = 0.0
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.003, 0.004, 0.007, 1)
    sc.world = w
    sc.render.film_transparent = False


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=f"0-{N_FRAMES - 1}")
    ap.add_argument("--only", default=None, help="comma list of frames")
    ap.add_argument("--twos", action="store_true", help="skip frames that a stop-motion hold repeats")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)
    res = (960, 540) if a.preview else (1920, 1080)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    S = Set(preview=a.preview)
    setup_render(a.preview, a.spp if not a.preview else min(a.spp, 24), res)
    print(f"[scene] built in {time.time() - t0:.1f}s", flush=True)
    if a.only:
        frames = [int(x) for x in a.only.split(",")]
    else:
        f0, f1 = (int(x) for x in a.frames.split("-"))
        frames = list(range(f0, f1 + 1))
    if a.twos:
        frames = [f for f in frames if step_t(f) == f / FPS]
    sc = bpy.context.scene
    for f in frames:
        path = os.path.join(a.out, f"f{f:04d}.png")
        if a.skip_existing and os.path.exists(path):
            continue
        t = step_t(f)
        t1 = time.time()
        apply(S, t, f)
        sc.frame_set(f)
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"[scene] frame {f} t={t:.3f} {time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()

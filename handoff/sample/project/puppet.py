"""puppet — knitted hand puppets: metaball body -> mesh, a small bone chain, numpy skinning.

Hand-local frame (cm): palm centre at the origin, fingers along +X, palm faces +Z, thumb on +Y.
Each frame the scene calls Hand.pose(...) with joint angles; the mesh and its fuzz are skinned
in numpy (linear blend skinning), so every frame is a pure function of time.
"""
import math
import numpy as np
import bpy
from mathutils import Quaternion, Vector

import yarnkit as yk

FINGERS = {            # name: (base y, length, radius)
    "index":  (1.20, 2.55, 0.34),
    "middle": (0.40, 2.85, 0.35),
    "ring":   (-0.39, 2.65, 0.33),
    "pinky":  (-1.14, 2.05, 0.29),
}
PHAL = (0.46, 0.30, 0.24)   # phalanx proportions


def _rot(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _frame(head, tail, up=(0, 0, 1)):
    x = np.asarray(tail, float) - np.asarray(head, float)
    x /= np.linalg.norm(x)
    z = np.asarray(up, float) - np.dot(up, x) * x
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)    # columns = local axes


class Hand:
    def __init__(self, name, mat, fuzz_mat, seed=0, mirror=False, fuzz_density=55.0, fuzz_len=0.075,
                 sleeve_len=7.0, sleeve_r=1.05, chunk=1.0):
        self.name = name
        self.seed = seed
        self.bones = []          # dicts: name, parent, head, tail, R (rest frame)
        self._build_bones(sleeve_len)
        mesh = self._metaball_mesh(sleeve_len, sleeve_r, chunk)
        V = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", V)
        self.rest = V.reshape(-1, 3).astype(np.float64)
        att = mesh.attributes.new("rest", 'FLOAT_VECTOR', 'POINT')
        att.data.foreach_set("vector", self.rest.astype(np.float32).ravel())
        mesh.materials.append(mat)
        self.ob = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(self.ob)
        self.W = self._weights(self.rest)
        # fuzz
        roots, nrm = yk.fuzz_points_on_mesh(self.ob, fuzz_density, seed=seed + 11)
        self.fz = yk.fuzz_curves(name + "_fuzz", roots, nrm, length=fuzz_len, radius=0.0017,
                                 seed=seed + 12, mat=fuzz_mat, lie=0.6, curl=0.5)
        n = len(self.fz.data.points)
        P = np.empty(n * 3, np.float32)
        self.fz.data.position_data.foreach_get("vector", P)
        self.fz_rest = P.reshape(-1, 3).astype(np.float64)
        segs = n // len(roots)
        self.fz_roots = np.repeat(roots, segs, axis=0)
        self.fz_W = self._weights(self.fz_roots)
        self.fz_nrm = np.repeat(nrm, segs, axis=0)
        self.angles = {}

    # ------------------------------------------------------------ skeleton
    def _add(self, name, parent, head, tail, up=(0, 0, 1)):
        self.bones.append(dict(name=name, parent=parent, head=np.asarray(head, float),
                               tail=np.asarray(tail, float), R=_frame(head, tail, up)))

    def _build_bones(self, sleeve_len):
        self._add("arm", None, (-1.6 - sleeve_len, 0, 0), (-1.6, 0, 0))
        self._add("palm", "arm", (-1.6, 0, 0), (1.75, 0, 0))
        for f, (y, L, r) in FINGERS.items():
            x0 = 1.75 if f in ("middle", "ring") else 1.62 - 0.1 * abs(y)
            p = np.array([x0, y, 0.0])
            parent = "palm"
            for k, frac in enumerate(PHAL):
                q = p + np.array([L * frac, 0.0, 0.0])
                self._add(f"{f}{k}", parent, p, q)
                parent = f"{f}{k}"
                p = q
        # thumb: metacarpal from the heel of the palm, then two phalanges angled out
        d = np.array([math.cos(math.radians(52)), math.sin(math.radians(52)), 0.18])
        d /= np.linalg.norm(d)
        a = np.array([-0.55, 0.85, -0.08])
        b = a + d * 1.15
        self._add("thumb0", "palm", a, b)
        c = b + d * 0.85
        self._add("thumb1", "thumb0", b, c)
        e = c + d * 0.7
        self._add("thumb2", "thumb1", c, e)
        self.index = {b["name"]: i for i, b in enumerate(self.bones)}

    def _metaball_mesh(self, sleeve_len, sleeve_r, chunk):
        mb = bpy.data.metaballs.new(self.name + "_mb")
        mb.resolution = 0.07
        mb.render_resolution = 0.07
        mb.threshold = 0.6
        def capsule(h, t, r, stiff=2.0):
            h, t = np.asarray(h, float), np.asarray(t, float)
            e = mb.elements.new(type='CAPSULE')
            c = (h + t) / 2
            e.co = Vector(c)
            L = np.linalg.norm(t - h)
            e.size_x = L / 2
            e.radius = r / 0.62          # capsule surface sits at ~0.62 of its radius (measured)
            e.stiffness = stiff
            q = Vector((1, 0, 0)).rotation_difference(Vector(t - h))
            e.rotation = q
            return e
        # palm: an ellipsoid, flattened
        e = mb.elements.new(type='ELLIPSOID')
        e.co = Vector((0.15, 0.05, 0.0))
        # a metaball surface sits at ~0.59 of (radius x size) for stiffness 2.2 (measured)
        e.size_x, e.size_y, e.size_z = 1.95 * chunk / 0.59, 1.62 * chunk / 0.59, 0.5 * chunk / 0.59
        e.radius = 1.0
        e.stiffness = 2.2
        # wrist + sleeve
        capsule((-1.3, 0, 0), (-1.9, 0, 0), 0.62 * chunk, 2.0)                     # wrist
        capsule((-2.3, 0, 0), (-1.6 - sleeve_len, 0, 0), sleeve_r * chunk, 2.0)    # sleeve
        for f, (y, L, r) in FINGERS.items():
            bs = [b for b in self.bones if b["name"].startswith(f)]
            for k, bn in enumerate(bs):
                rr = r * chunk * (1.0 - 0.06 * k)
                capsule(bn["head"] + np.array([0.08 if k == 0 else 0, 0, 0]), bn["tail"], rr, 2.6)
        for k, nm in enumerate(("thumb0", "thumb1", "thumb2")):
            bn = self.bones[self.index[nm]]
            capsule(bn["head"], bn["tail"], (0.42 - 0.04 * k) * chunk, 2.2)
        ob = bpy.data.objects.new(self.name + "_mbob", mb)
        bpy.context.scene.collection.objects.link(ob)
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        bpy.data.objects.remove(ob)
        bpy.data.metaballs.remove(mb)
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
        me.update()
        return me

    # ------------------------------------------------------------ weights
    def _seg_dist(self, P):
        D = np.empty((len(P), len(self.bones)))
        for i, b in enumerate(self.bones):
            a, c = b["head"], b["tail"]
            ab = c - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            D[:, i] = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        return D

    def _weights(self, P):
        D = self._seg_dist(P)
        Wt = 1.0 / (D ** 4 + 1e-4)
        # keep the 2 strongest bones
        idx = np.argsort(-Wt, axis=1)[:, :2]
        out = np.zeros_like(Wt)
        rows = np.arange(len(P))[:, None]
        out[rows, idx] = Wt[rows, idx]
        out /= out.sum(1, keepdims=True)
        return out

    # ------------------------------------------------------------ pose
    def _skin_mats(self, ang):
        """ang: bone name -> (curl, spread, twist) radians in the bone's rest frame.
        curl rotates about the local y axis toward +Z (the palm side for a palm-up hand)."""
        n = len(self.bones)
        P = [None] * n
        p = [None] * n
        mats = np.zeros((n, 3, 4))
        for i, b in enumerate(self.bones):
            c, s, t = ang.get(b["name"], (0.0, 0.0, 0.0))
            Rl = _rot((0, 1, 0), -c) @ _rot((0, 0, 1), s) @ _rot((1, 0, 0), t)
            if b["parent"] is None:
                P[i] = b["R"] @ Rl
                p[i] = b["head"]
            else:
                j = self.index[b["parent"]]
                pb = self.bones[j]
                Rrel = pb["R"].T @ b["R"]
                o = pb["R"].T @ (b["head"] - pb["head"])
                P[i] = P[j] @ Rrel @ Rl
                p[i] = p[j] + P[j] @ o
            Rinv = b["R"].T
            A = P[i] @ Rinv
            mats[i, :, :3] = A
            mats[i, :, 3] = p[i] - A @ b["head"]
        return mats

    def skin(self, X, W, mats):
        Xh = np.concatenate([X, np.ones((len(X), 1))], 1)
        out = np.zeros_like(X)
        for i in range(len(mats)):
            w = W[:, i]
            m = w > 1e-6
            if not m.any():
                continue
            out[m] += w[m, None] * (Xh[m] @ mats[i].T)
        return out

    def pose(self, ang, dent=None, flatten=None):
        """dent: (centre xyz local, radius, depth) presses the surface along -Z (palm side).
        flatten: (centre, radius, amount) lays the fuzz down around a contact."""
        mats = self._skin_mats(ang)
        V = self.skin(self.rest, self.W, mats)
        if dent is not None:
            c, r, depth = dent
            d = np.linalg.norm(V[:, :2] - np.asarray(c)[:2], axis=1)
            f = np.clip(1 - d / r, 0, 1)
            f = f * f * (3 - 2 * f)
            up = V[:, 2] > np.asarray(c)[2] - 0.9      # only the top skin of the palm
            V[:, 2] -= depth * f * up
        self.ob.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
        self.ob.data.update()
        F = self.skin(self.fz_rest, self.fz_W, mats)
        R = self.skin(self.fz_roots, self.fz_W, mats)
        if dent is not None:
            c, r, depth = dent
            d = np.linalg.norm(R[:, :2] - np.asarray(c)[:2], axis=1)
            f = np.clip(1 - d / r, 0, 1)
            f = f * f * (3 - 2 * f)
            up = R[:, 2] > np.asarray(c)[2] - 0.9
            F[:, 2] -= depth * f * up
            R[:, 2] -= depth * f * up
        if flatten is not None:
            c, r, amt = flatten
            d = np.linalg.norm(R - np.asarray(c), axis=1)
            f = np.clip(1 - d / r, 0, 1) * amt
            off = F - R
            F = R + off * (1 - 0.85 * f[:, None])
        self.fz.data.position_data.foreach_set("vector", F.astype(np.float32).ravel())
        self.fz.data.update_tag()
        return V

    def bone_point(self, ang, name, end="tail", offset=(0.0, 0.0, 0.0)):
        """Hand-local position of a bone end under a pose (offset in the bone's rest frame)."""
        mats = self._skin_mats(ang)
        b = self.bones[self.index[name]]
        p = (b[end] if end in ("head", "tail") else b["tail"]) + b["R"] @ np.asarray(offset, float)
        return mats[self.index[name]] @ np.append(p, 1.0)

    def set_matrix(self, M):
        self.ob.matrix_world = M
        self.fz.matrix_world = M

    def set_heat(self, h):
        self.ob["heat"] = h
        self.fz["heat"] = h

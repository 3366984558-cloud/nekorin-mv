"""yarnkit — knitted and plied-yarn geometry for Blender, built from numpy.

Units: 1 Blender unit = 1 cm (the scene sets unit scale 0.01 so camera depth of
field is physical).  Everything here is deterministic: every random draw takes a
seed.

Pieces
  tube_mesh(paths, radius, ...)    sweep polylines into one quad-tube mesh (UV: u along, v around)
  knit_rows(...)                   stockinette yarn centrelines (rows of interlocked loops)
  ply_paths(path, ...)             split one centreline into twisted plies
  fuzz_curves(...)                 short stray fibres around tubes -> Curves (hair) object
  knit_heightmap(...)              a tileable knit height/colour map for meshes that deform
"""
import math
import numpy as np
try:
    import bpy
except ImportError:  # the height map can be made outside Blender
    bpy = None


# ---------------------------------------------------------------- frames / sweep
def _frames(P):
    """Parallel-transport frames along a polyline. Returns T, N, B (n x 3 each)."""
    n = len(P)
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    N = np.zeros_like(P)
    B = np.zeros_like(P)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(ref, T[0])) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    N0 = np.cross(T[0], ref)
    N0 /= np.linalg.norm(N0)
    N[0] = N0
    for i in range(1, n):
        v = N[i - 1] - np.dot(N[i - 1], T[i]) * T[i]
        ln = np.linalg.norm(v)
        N[i] = v / ln if ln > 1e-9 else N[i - 1]
    B = np.cross(T, N)
    return T, N, B


def arclen(P):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def sweep(P, radius, sides=8, radius_fn=None):
    """One tube around polyline P. radius may be a scalar or per-point array.
    Returns verts (n*sides x 3), uv (n*sides x 2: u = arclength, v = 0..1 around)."""
    T, N, B = _frames(P)
    n = len(P)
    r = np.full(n, radius) if np.isscalar(radius) else np.asarray(radius)
    th = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    V = P[:, None, :] + r[:, None, None] * (c[None, :, None] * N[:, None, :] + s[None, :, None] * B[:, None, :])
    L = arclen(P)
    U = np.repeat(L[:, None], sides, axis=1)
    W = np.repeat((th / (2 * math.pi))[None, :], n, axis=0)
    return V.reshape(-1, 3), np.stack([U.ravel(), W.ravel()], axis=1), (n, sides)


def tube_mesh(name, paths, radius, sides=8, mat=None, radii=None):
    """Sweep many polylines into one mesh object (quads, smooth shaded, UV 'yarn').
    Faces wrap around (sides) and run along each path; ends are left open (hidden in knit)."""
    allV, allUV, faces_v = [], [], []
    vofs = 0
    for k, P in enumerate(paths):
        rad = radius if radii is None else radii[k]
        V, UV, (n, s) = sweep(np.asarray(P, float), rad, sides)
        i = np.arange(n - 1)[:, None]
        j = np.arange(s)[None, :]
        a = i * s + j
        b = i * s + (j + 1) % s
        c = (i + 1) * s + (j + 1) % s
        d = (i + 1) * s + j
        F = np.stack([a, b, c, d], axis=-1).reshape(-1, 4) + vofs
        allV.append(V)
        allUV.append(UV)
        faces_v.append(F)
        vofs += len(V)
    V = np.concatenate(allV)
    UV = np.concatenate(allUV)
    F = np.concatenate(faces_v)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 4).astype(np.int32))
    uvl = me.uv_layers.new(name="yarn")
    uvl.data.foreach_set("uv", UV[F.ravel()].astype(np.float32).ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(F), dtype=bool))
    me.update()
    ob = bpy.data.objects.new(name, me)
    if mat:
        me.materials.append(mat)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def update_tube_mesh(ob, paths, radius, sides=8, radii=None):
    """Rewrite vertex positions of a tube mesh made by tube_mesh (same point counts)."""
    allV = []
    for k, P in enumerate(paths):
        rad = radius if radii is None else radii[k]
        V, _, _ = sweep(np.asarray(P, float), rad, sides)
        allV.append(V)
    V = np.concatenate(allV)
    ob.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
    ob.data.update()


# ---------------------------------------------------------------- knit
def knit_rows(cols, rows, W, H, ry, seed=0, a=0.62, b=None, c=None, pts_per_stitch=20,
              jitter=0.06, origin=(0.0, 0.0, 0.0)):
    """Stockinette centrelines lying in the XY plane, +Z toward the viewer.
    W stitch width, H row pitch, ry yarn radius.  Each row is one continuous polyline.
    Shape: x = W/2pi (t + a sin 2t), y = r H + b cos t, z = c cos 2t  (loops interlock row to row)."""
    rng = np.random.default_rng(seed)
    b = 0.62 * W if b is None else b
    c = 1.05 * ry if c is None else c
    t = np.linspace(0, 2 * math.pi * cols, cols * pts_per_stitch + 1)
    out = []
    for r in range(rows):
        # per-stitch tension variation, smooth along the row
        k = np.arange(cols + 2)
        tens = rng.normal(0, jitter, size=(cols + 2, 3))
        idx = t / (2 * math.pi)
        tx = np.interp(idx, k, tens[:, 0])
        ty = np.interp(idx, k, tens[:, 1])
        tz = np.interp(idx, k, tens[:, 2])
        x = W / (2 * math.pi) * (t + a * np.sin(2 * t)) + tx * W * 0.5
        y = r * H + b * (1 + ty) * np.cos(t) + rng.normal(0, 0.02) * H
        z = c * np.cos(2 * t) * (1 + tz) + ry
        P = np.stack([x, y, z], axis=1) + np.asarray(origin)
        out.append(P)
    return out


def knit_legs(cols, rows, W, H, ry, seed=0, pts=12, jitter=0.05, origin=(0.0, 0.0, 0.0), slant=0.40,
              reach=1.30, bulge=0.9):
    """Stockinette as the eye sees it from the front: every stitch is a V of two slanted,
    slightly bowed legs (the heads and sinker loops sit behind and are left out).
    Returns a list of leg polylines (2 per stitch) lying on z=0..2ry, +Z toward the viewer."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, pts)
    out = []
    ox, oy, oz = origin
    for r in range(rows):
        row_wave = rng.normal(0, 0.03 * H)
        for i in range(cols):
            xc = ox + i * W + rng.normal(0, jitter * W)
            y0 = oy + r * H + row_wave + rng.normal(0, jitter * H)
            for side in (-1, 1):
                sl = slant * (1 + rng.normal(0, 0.08))
                rc = reach * (1 + rng.normal(0, 0.05))
                bow = 0.16 * W * np.sin(np.pi * s) * side
                x = xc + side * (0.06 * W + sl * W * s) + bow
                y = y0 + rc * H * s - 0.08 * H
                z = ry * (1.0 + bulge * np.sin(np.pi * np.clip(s * 1.05, 0, 1))) - 0.25 * ry * s
                out.append(np.stack([x, y, z], axis=1))
    return out


def ply_paths(P, ry, plies=3, twist_per_cm=6.0, ply_r=None, phase=0.0):
    """Twisted plies around centreline P. Returns list of polylines and the ply radius."""
    P = np.asarray(P, float)
    T, N, B = _frames(P)
    L = arclen(P)
    ply_r = 0.52 * ry if ply_r is None else ply_r
    off = ry - ply_r
    out = []
    for k in range(plies):
        ang = phase + 2 * math.pi * (k / plies + twist_per_cm * L)
        Q = P + off * (np.cos(ang)[:, None] * N + np.sin(ang)[:, None] * B)
        out.append(Q)
    return out, ply_r


def resample(P, step):
    """Resample a polyline at roughly constant spacing."""
    P = np.asarray(P, float)
    L = arclen(P)
    n = max(2, int(math.ceil(L[-1] / step)) + 1)
    s = np.linspace(0, L[-1], n)
    return np.stack([np.interp(s, L, P[:, i]) for i in range(3)], axis=1)


# ---------------------------------------------------------------- fuzz
def fuzz_points_on_paths(paths, ry, per_cm, seed=0):
    """Sample roots on tube surfaces: returns roots (m x 3) and outward normals (m x 3)."""
    rng = np.random.default_rng(seed)
    roots, norms = [], []
    for P in paths:
        P = np.asarray(P, float)
        T, N, B = _frames(P)
        L = arclen(P)
        m = rng.poisson(per_cm * L[-1])
        if m == 0:
            continue
        s = rng.uniform(0, L[-1], m)
        idx = np.clip(np.searchsorted(L, s) - 1, 0, len(P) - 2)
        f = ((s - L[idx]) / (L[idx + 1] - L[idx] + 1e-12))[:, None]
        p = P[idx] * (1 - f) + P[idx + 1] * f
        th = rng.uniform(0, 2 * math.pi, m)[:, None]
        nrm = np.cos(th) * N[idx] + np.sin(th) * B[idx]
        roots.append(p + nrm * ry * 0.92)
        norms.append(nrm + 0.35 * T[idx] * rng.normal(0, 1, (m, 1)))
    R = np.concatenate(roots)
    Nn = np.concatenate(norms)
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    return R, Nn


def fuzz_points_on_mesh(ob, per_cm2, seed=0, mask_fn=None):
    """Area-weighted random roots on a mesh object's surface (world space) with normals."""
    rng = np.random.default_rng(seed)
    me = ob.data
    me.calc_loop_triangles()
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world)
    co = co @ M[:3, :3].T + M[:3, 3]
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    A, Bv, C = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    cr = np.cross(Bv - A, C - A)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    m = rng.poisson(per_cm2 * area.sum())
    pick = rng.choice(nt, m, p=area / area.sum())
    u, v = rng.uniform(size=(2, m))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    p = A[pick] + u[:, None] * (Bv[pick] - A[pick]) + v[:, None] * (C[pick] - A[pick])
    n = cr[pick] / (np.linalg.norm(cr[pick], axis=1, keepdims=True) + 1e-12)
    if mask_fn is not None:
        keep = mask_fn(p)
        p, n = p[keep], n[keep]
    return p, n


def fuzz_curves(name, roots, normals, length, radius, seed=0, segs=4, curl=0.45, lie=0.55, mat=None,
                length_sigma=0.5, collection=None):
    """Stray fibres: each grows from a root along a direction between the surface normal and the
    surface plane (lie=0 stands up, 1 lies flat), bending with a little curl. -> Curves object."""
    rng = np.random.default_rng(seed)
    m = len(roots)
    nrm = np.asarray(normals, float)
    rnd = rng.normal(size=(m, 3))
    rnd -= (rnd * nrm).sum(1, keepdims=True) * nrm
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True) + 1e-12
    d0 = nrm * (1 - lie) + rnd * lie
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    lens = length * np.exp(rng.normal(0, length_sigma, m))
    bend = rng.normal(size=(m, 3)) * curl
    pts = np.zeros((m, segs + 1, 3))
    pts[:, 0] = roots
    d = d0.copy()
    for k in range(1, segs + 1):
        d = d + bend / segs + rng.normal(size=(m, 3)) * curl * 0.35 / segs
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pts[:, k] = pts[:, k - 1] + d * (lens / segs)[:, None]
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([segs + 1] * m)
    cv.position_data.foreach_set("vector", pts.astype(np.float32).ravel())
    rad = np.tile(np.linspace(radius, radius * 0.35, segs + 1), m).astype(np.float32)
    if "radius" not in cv.attributes:
        cv.attributes.new("radius", 'FLOAT', 'POINT')
    cv.attributes["radius"].data.foreach_set("value", rad)
    if mat:
        cv.materials.append(mat)
    ob = bpy.data.objects.new(name, cv)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


# ---------------------------------------------------------------- knit map for deforming meshes
def knit_heightmap(path, cells_x=8, cells_y=10, px=1024, seed=1):
    """Tileable stockinette height map (16-bit PNG): V-shaped pairs of slanted loops with ply
    striations.  Used as displacement/bump on hands and cushions (meshes that deform)."""
    rng = np.random.default_rng(seed)
    hgt = np.zeros((px, px), np.float32)
    yy, xx = np.mgrid[0:px, 0:px].astype(np.float32)
    cw, ch = px / cells_x, px / cells_y
    for r in range(cells_y + 1):
        for cidx in range(cells_x + 1):
            cx = cidx * cw
            cy = r * ch
            for side in (-1, 1):
                # leg: an ellipse tilted +-28 deg, centred half a cell sideways
                ex = cx + side * cw * 0.22 + rng.normal(0, cw * 0.02)
                ey = cy + ch * 0.5 + rng.normal(0, ch * 0.02)
                ang = math.radians(28) * side
                for ox in (-px, 0, px):
                    for oy in (-px, 0, px):
                        dx = xx - (ex + ox)
                        dy = yy - (ey + oy)
                        ux = dx * math.cos(ang) - dy * math.sin(ang)
                        uy = dx * math.sin(ang) + dy * math.cos(ang)
                        rr = (ux / (cw * 0.27)) ** 2 + (uy / (ch * 0.62)) ** 2
                        mask = rr < 1
                        if not mask.any():
                            continue
                        hh = np.sqrt(np.clip(1 - rr, 0, 1))
                        # ply striation across the leg
                        stri = 0.85 + 0.15 * np.cos((uy / (ch * 0.62)) * 9 + (ux / (cw * 0.27)) * 3)
                        hgt = np.maximum(hgt, np.where(mask, hh * stri, 0))
    hgt = (hgt / hgt.max()).clip(0, 1)
    from PIL import Image  # noqa: only when generating outside Blender
    Image.fromarray((hgt * 65535).astype(np.uint16)).save(path)
    return path


class StrandFuzz:
    """Fuzz that rides on an animated strand: each fibre keeps its arclength fraction, angle and
    shape, so the halo moves with the yarn instead of re-scattering every frame."""

    def __init__(self, name, n_pts, ry, per_cm, length_cm, length, radius, seed=0, mat=None, segs=4,
                 lie=0.55, curl=0.5):
        rng = np.random.default_rng(seed)
        m = int(per_cm * length_cm)
        self.m, self.segs, self.ry = m, segs, ry
        self.s = rng.uniform(0, 1, m)
        self.th = rng.uniform(0, 2 * math.pi, m)
        self.lens = length * np.exp(rng.normal(0, 0.5, m))
        # direction in the local (T, N, B) frame: outward + lean along T
        self.lean = rng.normal(0, 0.45, m)
        self.lie = lie
        self.bend = rng.normal(size=(m, segs, 3)) * curl / segs
        cv = bpy.data.hair_curves.new(name)
        cv.add_curves([segs + 1] * m)
        if "radius" not in cv.attributes:
            cv.attributes.new("radius", 'FLOAT', 'POINT')
        cv.attributes["radius"].data.foreach_set(
            "value", np.tile(np.linspace(radius, radius * 0.35, segs + 1), m).astype(np.float32))
        if mat:
            cv.materials.append(mat)
        self.ob = bpy.data.objects.new(name, cv)
        bpy.context.scene.collection.objects.link(self.ob)

    def update(self, P, visible_from=0.0):
        P = np.asarray(P, float)
        T, N, B = _frames(P)
        L = arclen(P)
        sL = self.s * L[-1]
        idx = np.clip(np.searchsorted(L, sL) - 1, 0, len(P) - 2)
        f = ((sL - L[idx]) / (L[idx + 1] - L[idx] + 1e-12))[:, None]
        p = P[idx] * (1 - f) + P[idx + 1] * f
        t_ = T[idx]
        nrm = np.cos(self.th)[:, None] * N[idx] + np.sin(self.th)[:, None] * B[idx]
        d = nrm * (1 - self.lie) + (t_ * self.lean[:, None] + nrm * 0.2) * self.lie
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pts = np.zeros((self.m, self.segs + 1, 3))
        pts[:, 0] = p + nrm * self.ry * 0.9
        for k in range(1, self.segs + 1):
            d = d + self.bend[:, k - 1]
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            pts[:, k] = pts[:, k - 1] + d * (self.lens / self.segs)[:, None]
        self.ob.data.position_data.foreach_set("vector", pts.astype(np.float32).ravel())
        self.ob.data.update_tag()

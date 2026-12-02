"""looks — materials for the yarn set.  Every colour is picked from the photos:
78's orange marker, 78's blue shirt, 78's black qipao with white print, 68's bone white."""
import math
import bpy

PAL = {
    "marker_orange": (0.93, 0.26, 0.07),   # Taki's pen on 78
    "shirt_blue":    (0.045, 0.09, 0.42),  # Oscar's shirt on 78
    "qipao_black":   (0.018, 0.016, 0.02),
    "print_white":   (0.80, 0.77, 0.72),
    "bone_white":    (0.86, 0.83, 0.76),   # 68's bones
    "wine":          (0.12, 0.018, 0.03),  # gothic table / cushion
    "char":          (0.03, 0.025, 0.03),
}


def _n(nt, kind, loc=(0, 0), **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def yarn_material(name, color, sheen=0.7, rough=0.82, ply_freq=24.0, plies=3, bump=0.55,
                  color_var=0.12, heat=None, heat_gain=1.0):
    """Tube-mesh yarn: helical ply grooves from the 'yarn' UV (u = arclength cm, v = around).
    heat: optional object whose proximity adds a warm glow (the warm palm)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = _n(nt, "ShaderNodeOutputMaterial", (900, 0))
    bsdf = _n(nt, "ShaderNodeBsdfPrincipled", (600, 0))
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = 0.45
    bsdf.inputs["Sheen Tint"].default_value = (*[min(1, c * 1.8 + 0.15) for c in color], 1)
    bsdf.inputs["Subsurface Weight"].default_value = 0.15
    bsdf.inputs["Subsurface Radius"].default_value = (0.08, 0.05, 0.04)
    uv = _n(nt, "ShaderNodeUVMap", (-900, 0))
    uv.uv_map = "yarn"
    sep = _n(nt, "ShaderNodeSeparateXYZ", (-700, 0))
    nt.links.new(uv.outputs["UV"], sep.inputs[0])
    # helical phase: u * freq + v * plies  -> grooves between plies
    mu = _n(nt, "ShaderNodeMath", (-500, 80), operation='MULTIPLY')
    mu.inputs[1].default_value = ply_freq
    nt.links.new(sep.outputs["X"], mu.inputs[0])
    mv = _n(nt, "ShaderNodeMath", (-500, -80), operation='MULTIPLY')
    mv.inputs[1].default_value = plies
    nt.links.new(sep.outputs["Y"], mv.inputs[0])
    add = _n(nt, "ShaderNodeMath", (-320, 0), operation='ADD')
    nt.links.new(mu.outputs[0], add.inputs[0])
    nt.links.new(mv.outputs[0], add.inputs[1])
    fr = _n(nt, "ShaderNodeMath", (-160, 0), operation='PINGPONG')
    fr.inputs[1].default_value = 0.5
    nt.links.new(add.outputs[0], fr.inputs[0])
    # fibre streaks along the ply
    noise = _n(nt, "ShaderNodeTexNoise", (-320, -260))
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 6.0
    comb = _n(nt, "ShaderNodeCombineXYZ", (-500, -260))
    m40 = _n(nt, "ShaderNodeMath", (-680, -300), operation='MULTIPLY')
    m40.inputs[1].default_value = 40.0
    nt.links.new(sep.outputs["X"], m40.inputs[0])
    nt.links.new(mv.outputs[0], comb.inputs["X"])
    nt.links.new(m40.outputs[0], comb.inputs["Y"])
    nt.links.new(comb.outputs[0], noise.inputs["Vector"])
    hsum = _n(nt, "ShaderNodeMath", (0, -100), operation='MULTIPLY_ADD')
    nt.links.new(noise.outputs["Fac"], hsum.inputs[0])
    hsum.inputs[1].default_value = 0.35
    nt.links.new(fr.outputs[0], hsum.inputs[2])
    bmp = _n(nt, "ShaderNodeBump", (300, -200))
    bmp.inputs["Strength"].default_value = bump
    bmp.inputs["Distance"].default_value = 0.01
    nt.links.new(hsum.outputs[0], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    # colour: base * (1 +- variation) darkened in the grooves
    col = _n(nt, "ShaderNodeRGB", (0, 250))
    col.outputs[0].default_value = (*color, 1)
    var = _n(nt, "ShaderNodeTexNoise", (-160, 380))
    var.inputs["Scale"].default_value = 0.8
    obj = _n(nt, "ShaderNodeTexCoord", (-360, 380))
    nt.links.new(obj.outputs["Object"], var.inputs["Vector"])
    mr = _n(nt, "ShaderNodeMapRange", (40, 420))
    mr.inputs["To Min"].default_value = 1 - color_var
    mr.inputs["To Max"].default_value = 1 + color_var
    nt.links.new(var.outputs["Fac"], mr.inputs["Value"])
    groove = _n(nt, "ShaderNodeMapRange", (160, 160))
    groove.inputs["To Min"].default_value = 0.55
    groove.inputs["To Max"].default_value = 1.0
    nt.links.new(fr.outputs[0], groove.inputs["Value"])
    groove.inputs["From Max"].default_value = 0.5
    m1 = _n(nt, "ShaderNodeMix", (300, 250), data_type='RGBA', blend_type='MULTIPLY')
    m1.inputs["Factor"].default_value = 1.0
    nt.links.new(col.outputs[0], m1.inputs[6])
    nt.links.new(mr.outputs[0], m1.inputs[7])
    m2 = _n(nt, "ShaderNodeMix", (450, 250), data_type='RGBA', blend_type='MULTIPLY')
    m2.inputs["Factor"].default_value = 1.0
    nt.links.new(m1.outputs[2], m2.inputs[6])
    nt.links.new(groove.outputs[0], m2.inputs[7])
    nt.links.new(m2.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    if heat is not None:
        add_heat(m, heat, bsdf, gain=heat_gain)
    return m


def fuzz_material(name, color, alpha=0.55, heat=None, heat_gain=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = _n(nt, "ShaderNodeOutputMaterial", (700, 0))
    hair = _n(nt, "ShaderNodeBsdfHairPrincipled", (200, 100))
    hair.parametrization = 'COLOR'
    hair.inputs["Color"].default_value = (*[min(1, c * 1.25 + 0.04) for c in color], 1)
    hair.inputs["Roughness"].default_value = 0.55
    hair.inputs["Radial Roughness"].default_value = 0.8
    tr = _n(nt, "ShaderNodeBsdfTransparent", (200, -120))
    mix = _n(nt, "ShaderNodeMixShader", (480, 0))
    mix.inputs[0].default_value = alpha
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(hair.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if heat is not None:
        add_heat(m, heat, hair, shader_out=mix, out=out, gain=heat_gain)
    return m


def add_heat(m, heat, bsdf, shader_out=None, out=None, gain=1.0):
    """Warm glow near the 'heat' empty: emission whose strength is the empty's scale.x
    (animated per frame) times a falloff over distance.  This is the warm palm on 78."""
    nt = m.node_tree
    tc = _n(nt, "ShaderNodeTexCoord", (-900, -500))
    tc.object = heat
    ln = _n(nt, "ShaderNodeVectorMath", (-700, -500), operation='LENGTH')
    nt.links.new(tc.outputs["Object"], ln.inputs[0])
    fall = _n(nt, "ShaderNodeMapRange", (-520, -500))
    fall.inputs["From Min"].default_value = 0.0
    fall.inputs["From Max"].default_value = 1.0     # object space of the empty: its scale sets the radius
    fall.inputs["To Min"].default_value = 1.0
    fall.inputs["To Max"].default_value = 0.0
    fall.interpolation_type = 'SMOOTHSTEP'
    nt.links.new(ln.outputs["Value"], fall.inputs["Value"])
    att = _n(nt, "ShaderNodeAttribute", (-520, -700))
    att.attribute_type = 'OBJECT'
    att.attribute_name = "heat"           # custom property on the empty, animated
    mul = _n(nt, "ShaderNodeMath", (-320, -560), operation='MULTIPLY')
    nt.links.new(fall.outputs[0], mul.inputs[0])
    nt.links.new(att.outputs["Fac"], mul.inputs[1])
    if gain != 1.0:
        g = _n(nt, "ShaderNodeMath", (-220, -620), operation='MULTIPLY')
        g.inputs[1].default_value = gain
        nt.links.new(mul.outputs[0], g.inputs[0])
        mul = g
    em = _n(nt, "ShaderNodeEmission", (-120, -560))
    em.inputs["Color"].default_value = (1.0, 0.46, 0.18, 1)
    nt.links.new(mul.outputs[0], em.inputs["Strength"])
    addsh = _n(nt, "ShaderNodeAddShader", (620, -300))
    src = shader_out if shader_out is not None else bsdf
    o = out if out is not None else [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"][0]
    nt.links.new(src.outputs[0], addsh.inputs[0])
    nt.links.new(em.outputs[0], addsh.inputs[1])
    nt.links.new(addsh.outputs[0], o.inputs["Surface"])


def photo_material(name, image_path):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(image_path)
    tex.image.colorspace_settings.name = 'sRGB'
    tex.interpolation = 'Cubic'
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Coat Weight"].default_value = 0.25
    bsdf.inputs["Coat Roughness"].default_value = 0.18
    return m


def plain_material(name, color, rough=0.6, spec=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    return m


def knit_mesh_material(name, color, height_img, stitch_cm=0.2, bump=0.7, heat=None, print_white=None,
                       cuff=None, sheen=0.8, heat_gain=1.0):
    """Knit for meshes that deform: the stockinette height map, box-projected on the rest-pose
    position (attribute 'rest'), so the stitches stay on the puppet when it bends.
    print_white: (colour, density) scatters small bone-white motifs (Taki's qipao print).
    cuff: (x_from, x_to, colour) a coloured band of the sleeve in hand-local x."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = _n(nt, "ShaderNodeOutputMaterial", (1100, 0))
    bsdf = _n(nt, "ShaderNodeBsdfPrincipled", (800, 0))
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = 0.4
    bsdf.inputs["Sheen Tint"].default_value = (*[min(1, c * 1.8 + 0.15) for c in color], 1)
    att = _n(nt, "ShaderNodeAttribute", (-1000, 0))
    att.attribute_name = "rest"
    mp = _n(nt, "ShaderNodeMapping", (-800, 0))
    k = 1.0 / (stitch_cm * 8)            # 8 stitches across one tile
    mp.inputs["Scale"].default_value = (k * 8 / 10 * 1.15, k, k)   # map is stored with columns along x
    nt.links.new(att.outputs["Vector"], mp.inputs["Vector"])
    img = _n(nt, "ShaderNodeTexImage", (-560, 0))
    img.image = bpy.data.images.load(height_img, check_existing=True)
    img.image.colorspace_settings.name = 'Non-Color'
    img.projection = 'BOX'
    img.projection_blend = 0.35
    nt.links.new(mp.outputs["Vector"], img.inputs["Vector"])
    bmp = _n(nt, "ShaderNodeBump", (500, -250))
    bmp.inputs["Strength"].default_value = bump
    bmp.inputs["Distance"].default_value = 0.03
    nt.links.new(img.outputs["Color"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    # base colour: per-stitch dark gaps + slow variation
    base = _n(nt, "ShaderNodeRGB", (-300, 300))
    base.outputs[0].default_value = (*color, 1)
    col_out = base.outputs[0]
    if cuff is not None:
        x0, x1, ccol = cuff
        sep = _n(nt, "ShaderNodeSeparateXYZ", (-800, 400))
        nt.links.new(att.outputs["Vector"], sep.inputs[0])
        lo = _n(nt, "ShaderNodeMath", (-600, 450), operation='GREATER_THAN')
        lo.inputs[1].default_value = x0
        hi = _n(nt, "ShaderNodeMath", (-600, 350), operation='LESS_THAN')
        hi.inputs[1].default_value = x1
        nt.links.new(sep.outputs["X"], lo.inputs[0])
        nt.links.new(sep.outputs["X"], hi.inputs[0])
        band = _n(nt, "ShaderNodeMath", (-420, 400), operation='MULTIPLY')
        nt.links.new(lo.outputs[0], band.inputs[0])
        nt.links.new(hi.outputs[0], band.inputs[1])
        mixc = _n(nt, "ShaderNodeMix", (-160, 380), data_type='RGBA')
        nt.links.new(band.outputs[0], mixc.inputs["Factor"])
        nt.links.new(col_out, mixc.inputs[6])
        mixc.inputs[7].default_value = (*ccol, 1)
        col_out = mixc.outputs[2]
    if print_white is not None:
        pcol, dens = print_white
        vor = _n(nt, "ShaderNodeTexVoronoi", (-560, 600))
        vor.inputs["Scale"].default_value = dens
        vor.inputs["Randomness"].default_value = 0.85
        nt.links.new(att.outputs["Vector"], vor.inputs["Vector"])
        thr = _n(nt, "ShaderNodeMapRange", (-360, 620))
        thr.inputs["From Min"].default_value = 0.20
        thr.inputs["From Max"].default_value = 0.13
        nt.links.new(vor.outputs["Distance"], thr.inputs["Value"])
        mixp = _n(nt, "ShaderNodeMix", (-60, 560), data_type='RGBA')
        nt.links.new(thr.outputs[0], mixp.inputs["Factor"])
        nt.links.new(col_out, mixp.inputs[6])
        mixp.inputs[7].default_value = (*pcol, 1)
        col_out = mixp.outputs[2]
    gap = _n(nt, "ShaderNodeMapRange", (200, 200))
    gap.inputs["From Min"].default_value = 0.0
    gap.inputs["From Max"].default_value = 0.7
    gap.inputs["To Min"].default_value = 0.35
    gap.inputs["To Max"].default_value = 1.0
    nt.links.new(img.outputs["Color"], gap.inputs["Value"])
    mul = _n(nt, "ShaderNodeMix", (420, 250), data_type='RGBA', blend_type='MULTIPLY')
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(col_out, mul.inputs[6])
    nt.links.new(gap.outputs[0], mul.inputs[7])
    nt.links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    if heat is not None:
        add_heat(m, heat, bsdf, gain=heat_gain)
    return m

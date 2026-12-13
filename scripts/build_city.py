#!/usr/bin/env python3
"""Turn the TerraPrinter GLB into an organised, metre-scaled Blender scene.

Runs in real Blender (the `bpy` module):
    python scripts/build_city.py --glb model/accra.glb --ortho reference/ortho.jpg --out build

What it does
  * rescales to 1 unit = 1 metre, centres on the map, puts the ground at Z=0, drops the print base
  * sorts every layer into numbered collections with ACC_ names
  * drapes the aerial ortho image on ground, roads, pitches and roofs (UVs from map position)
  * gives each building wall a placeholder colour (replace with real facades later)
  * adds sun, world and two cameras, saves accra_city.blend, a glb, and preview renders
Axes in Blender: +X east, +Y north, +Z up.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import bpy
import bmesh
import mathutils

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_meta import read_meta  # noqa: E402

# TerraPrinter node name -> (collection, how it is shaded)
LAYERS = {
    "Terrain": ("01_Terrain", "ortho"),
    "Water": ("01_Terrain", "ortho"),
    "Roads": ("02_Roads", "ortho"),
    "Trails": ("02_Roads", "ortho"),
    "Paved areas": ("02_Roads", "ortho"),
    "Buildings": ("03_Buildings", "buildings"),
    "Trees": ("04_Vegetation", "keep"),
    "Monuments": ("05_Landmarks", "keep"),
    "Old walls": ("05_Landmarks", "keep"),
    "Sports fields": ("06_Sports_Leisure", "ortho"),
    "Sports courts": ("06_Sports_Leisure", "ortho"),
    "Swimming pools": ("06_Sports_Leisure", "ortho"),
    "Substations": ("07_Utilities", "keep"),
}
# The GLB stacks these layers at different heights (so they print in relief). In a city they all lie on the
# ground, so flatten each to a tiny offset above Z=0 (metres) and drop its side/under faces.
FLATTEN = {"Water": 0.01, "Paved areas": 0.02, "Sports fields": 0.025, "Sports courts": 0.03,
           "Swimming pools": 0.035, "Trails": 0.04, "Roads": 0.05}
# Placeholder wall colours (sRGB) typical of Accra render/paint, with weights
WALL_PALETTE = [((0.93, 0.89, 0.78), 5), ((0.90, 0.90, 0.88), 5), ((0.90, 0.82, 0.58), 2),
                ((0.78, 0.50, 0.36), 2), ((0.80, 0.70, 0.55), 3), ((0.63, 0.75, 0.82), 1),
                ((0.66, 0.78, 0.66), 1), ((0.62, 0.62, 0.60), 3)]


def log(*a):
    print("[build_city]", *a, flush=True)


# ------------------------------------------------------------------ helpers
def enable_gltf_addon():
    if hasattr(bpy.ops.import_scene, "gltf"):
        return
    for fn in (lambda: bpy.ops.preferences.addon_enable(module="io_scene_gltf2"),
               lambda: __import__("addon_utils").enable("io_scene_gltf2", default_set=True)):
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass
        if hasattr(bpy.ops.import_scene, "gltf"):
            return
    raise RuntimeError("glTF importer is not available in this Blender build")


def verts_world(obj):
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    m = np.array(obj.matrix_world, dtype=np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def set_verts(me, co):
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.update()


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def make_material(name, color=None, image=None, uv_map=None, attr=None, rough=0.95):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    for k in ("Specular IOR Level", "Specular"):
        if k in bsdf.inputs:
            bsdf.inputs[k].default_value = 0.1
            break
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.extension = "EXTEND"
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_map
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    elif attr is not None:
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = attr
        nt.links.new(a.outputs["Color"], bsdf.inputs["Base Color"])
    elif color is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    return m


def clear_custom_normals(obj):
    try:
        with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
    except Exception:  # noqa: BLE001
        pass
    obj.data.polygons.foreach_set("use_smooth", np.zeros(len(obj.data.polygons), bool))
    obj.data.update()


def face_islands(me):
    """Label each triangle with the connected piece (shared corner positions) it belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    loop_vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_vi)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    q = np.round(co.reshape(-1, 3).astype(np.float64) / 1e-3).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    tri = inv[loop_vi].reshape(-1, 3)
    k = int(inv.max()) + 1
    g = coo_matrix((np.ones(len(tri) * 2), (np.r_[tri[:, 0], tri[:, 1]], np.r_[tri[:, 1], tri[:, 2]])), shape=(k, k))
    n_comp, lab = connected_components(g, directed=False)
    return lab[tri[:, 0]], n_comp, loop_vi


def link_only(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)


# ------------------------------------------------------------ real elevation
def make_elev(dem, half_x, half_y):
    """Bilinear ground height (m above sea level) at map position (x east, y north). dem row 0 = north."""
    from scipy.ndimage import map_coordinates
    h, w = dem.shape

    def elev(x, y):
        x, y = np.atleast_1d(np.asarray(x, np.float64)), np.atleast_1d(np.asarray(y, np.float64))
        c = (x + half_x) / (2 * half_x) * (w - 1)
        r = (half_y - y) / (2 * half_y) * (h - 1)
        return map_coordinates(dem, [r, c], order=1, mode="nearest")
    return elev


def rebuild_terrain_grid(me, dem, half_x, half_y):
    """Replace the flat slab by a regular grid mesh whose heights come from the elevation model."""
    h, w = dem.shape
    xs = np.linspace(-half_x, half_x, w)
    ys = np.linspace(half_y, -half_y, h)
    gx, gy = np.meshgrid(xs, ys)
    verts = np.stack([gx.ravel(), gy.ravel(), dem.ravel()], axis=1)
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])  # counter-clockwise seen from above
    me.clear_geometry()
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()


def subdivide_long(bm, max_len, passes=6):
    """Split long edges so flat layers have enough vertices to follow the terrain."""
    for _ in range(passes):
        bm.edges.ensure_lookup_table()
        long_edges = [e for e in bm.edges if e.calc_length() > max_len]
        if not long_edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])


def lift_by_elevation(me, elev, extra=0.0):
    """Drape a mesh: add the ground height under every vertex."""
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[:, 2] += elev(co[:, 0], co[:, 1]) + extra
    me.vertices.foreach_set("co", co.ravel())
    me.update()


def shift_pieces_by_elevation(me, elev):
    """Move each separate piece (a building, a tree...) rigidly to the ground height under it."""
    face_lab, n_pieces, loop_vi = face_islands(me)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vlab = np.zeros(len(me.vertices), np.int64)
    vlab[loop_vi] = np.repeat(face_lab, 3)
    e = elev(co[:, 0], co[:, 1])
    mean_e = np.bincount(vlab, weights=e, minlength=n_pieces) / np.maximum(np.bincount(vlab, minlength=n_pieces), 1)
    co[:, 2] += mean_e[vlab]
    me.vertices.foreach_set("co", co.ravel())
    me.update()


# ------------------------------------------------------------ look & shading
def make_facade_material():
    """Procedural plaster wall with a regular grid of windows, per-building colour and window spacing,
    weathering and ground-level dirt. Reads the WallColor attribute (rgb = plaster, alpha = per-building seed)
    and the WallUV map (u = metres along the wall, v = metres above ground)."""
    m = bpy.data.materials.new("MAT_Facade_Procedural")
    m.use_nodes = True
    nt = m.node_tree
    nodes, links = nt.nodes, nt.links
    for n in list(nodes):
        nodes.remove(n)

    def math(op, a, b=None):
        n = nodes.new("ShaderNodeMath")
        n.operation = op
        for i, val in enumerate((a, b)):
            if val is None:
                continue
            if isinstance(val, (int, float)):
                n.inputs[i].default_value = val
            else:
                links.new(val, n.inputs[i])
        return n.outputs[0]

    uvn = nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "WallUV"
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(uvn.outputs["UV"], sep.inputs["Vector"])
    U, V = sep.outputs["X"], sep.outputs["Y"]
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "WallColor"
    seed = attr.outputs["Alpha"]

    period_u = math("ADD", math("MULTIPLY", seed, 2.0), 2.4)      # 2.4-4.4 m between windows
    period_v = math("ADD", math("MULTIPLY", seed, 0.6), 2.9)      # 2.9-3.5 m storey height
    fu = math("FRACT", math("DIVIDE", U, period_u))
    fv = math("FRACT", math("DIVIDE", V, period_v))
    mu = math("MULTIPLY", math("GREATER_THAN", fu, 0.27), math("LESS_THAN", fu, 0.73))
    mv = math("MULTIPLY", math("GREATER_THAN", fv, 0.28), math("LESS_THAN", fv, 0.82))
    above_ground = math("GREATER_THAN", V, 0.9)
    window = math("MULTIPLY", math("MULTIPLY", mu, mv), above_ground)
    # slightly larger rectangle = paint-coloured frame / sill around every window
    fmu = math("MULTIPLY", math("GREATER_THAN", fu, 0.22), math("LESS_THAN", fu, 0.78))
    fmv = math("MULTIPLY", math("GREATER_THAN", fv, 0.23), math("LESS_THAN", fv, 0.87))
    frame = math("MULTIPLY", math("MULTIPLY", fmu, fmv), above_ground)

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.45
    noise.inputs["Detail"].default_value = 6.0
    links.new(uvn.outputs["UV"], noise.inputs["Vector"])
    patch = nodes.new("ShaderNodeMapRange")
    links.new(noise.outputs["Fac"], patch.inputs["Value"])
    patch.inputs["To Min"].default_value, patch.inputs["To Max"].default_value = 0.72, 1.05
    dirt = nodes.new("ShaderNodeMapRange")
    links.new(V, dirt.inputs["Value"])
    dirt.inputs["From Min"].default_value, dirt.inputs["From Max"].default_value = 0.0, 2.4
    dirt.inputs["To Min"].default_value, dirt.inputs["To Max"].default_value = 0.6, 1.0
    shade = math("MULTIPLY", patch.outputs["Result"], dirt.outputs["Result"])
    tint = nodes.new("ShaderNodeVectorMath")
    tint.operation = "SCALE"
    links.new(attr.outputs["Color"], tint.inputs[0])
    links.new(shade, tint.inputs["Scale"])

    # frames: pale paint over the plaster
    paint = nodes.new("ShaderNodeMix")
    paint.data_type = "RGBA"
    links.new(frame, paint.inputs[0])
    links.new(tint.outputs["Vector"], paint.inputs[6])
    paint.inputs[7].default_value = (0.62, 0.60, 0.55, 1.0)

    # glass sits back from the wall: bump it in
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.08
    links.new(math("SUBTRACT", 1.0, window), bump.inputs["Height"])

    wall = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(paint.outputs[2], wall.inputs["Base Color"])
    links.new(bump.outputs["Normal"], wall.inputs["Normal"])
    wall.inputs["Roughness"].default_value = 0.88
    glass = nodes.new("ShaderNodeBsdfPrincipled")
    glass.inputs["Base Color"].default_value = (0.02, 0.03, 0.04, 1)
    glass.inputs["Roughness"].default_value = 0.06
    for k in ("Specular IOR Level", "Specular"):
        if k in glass.inputs:
            glass.inputs[k].default_value = 0.8
            break
    mix = nodes.new("ShaderNodeMixShader")
    links.new(window, mix.inputs["Fac"])
    links.new(wall.outputs["BSDF"], mix.inputs[1])
    links.new(glass.outputs["BSDF"], mix.inputs[2])
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def make_ground_material(image, uv_map):
    """Aerial photo as base colour plus fine procedural grit (the photo is only ~30 cm/pixel, far too soft
    when the camera is at eye level). Object-space noise: no UVs needed, never repeats visibly."""
    m = bpy.data.materials.new("MAT_Ortho_Aerial")
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.93
    for k in ("Specular IOR Level", "Specular"):
        if k in bsdf.inputs:
            bsdf.inputs[k].default_value = 0.1
            break
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = uv_map
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.extension = "EXTEND"
    links.new(uv.outputs["UV"], tex.inputs["Vector"])
    coord = nodes.new("ShaderNodeTexCoord")

    def noise(scale, detail, lo, hi):
        n = nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        links.new(coord.outputs["Object"], n.inputs["Vector"])
        r = nodes.new("ShaderNodeMapRange")
        r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = lo, hi
        links.new(n.outputs["Fac"], r.inputs["Value"])
        return n, r.outputs["Result"]

    n_grit, grit = noise(34.0, 10.0, 0.80, 1.20)     # ~3 cm grain
    _, patch = noise(1.4, 4.0, 0.86, 1.14)           # ~70 cm stains and patches
    col = tex.outputs["Color"]
    for val in (grit, patch):
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        links.new(col, mix.inputs[6])
        links.new(val, mix.inputs[7])
        col = mix.outputs[2]
    links.new(col, bsdf.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.02
    links.new(n_grit.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_tree_materials():
    """(procedural leaf, procedural trunk, flat leaf, flat trunk). The flat ones are used for the glb export."""
    leaf_rgb, trunk_rgb = (0.08, 0.21, 0.045), (0.11, 0.07, 0.04)
    leaf = bpy.data.materials.new("MAT_Leaves")
    leaf.use_nodes = True
    nodes, links = leaf.node_tree.nodes, leaf.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.75
    info = nodes.new("ShaderNodeObjectInfo")
    coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.6
    noise.inputs["Detail"].default_value = 8.0
    links.new(coord.outputs["Object"], noise.inputs["Vector"])
    hue = nodes.new("ShaderNodeMix")
    hue.data_type = "RGBA"
    hue.inputs[6].default_value = (0.05, 0.20, 0.035, 1.0)
    hue.inputs[7].default_value = (0.20, 0.28, 0.05, 1.0)
    links.new(info.outputs["Random"], hue.inputs[0])
    clump = nodes.new("ShaderNodeMapRange")
    clump.inputs["To Min"].default_value, clump.inputs["To Max"].default_value = 0.55, 1.25
    links.new(noise.outputs["Fac"], clump.inputs["Value"])
    mul = nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    links.new(hue.outputs[2], mul.inputs[6])
    links.new(clump.outputs["Result"], mul.inputs[7])
    links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    leaf_bump = nodes.new("ShaderNodeBump")                       # leafy micro-relief
    leaf_bump.inputs["Strength"].default_value = 0.6
    leaf_bump.inputs["Distance"].default_value = 0.15
    fine = nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 9.0
    fine.inputs["Detail"].default_value = 6.0
    links.new(coord.outputs["Object"], fine.inputs["Vector"])
    links.new(fine.outputs["Fac"], leaf_bump.inputs["Height"])
    links.new(leaf_bump.outputs["Normal"], bsdf.inputs["Normal"])
    trunk = make_material("MAT_Trunk", color=trunk_rgb, rough=0.9)
    return leaf, trunk, make_material("MAT_Leaves_Flat", color=leaf_rgb, rough=0.8), make_material("MAT_Trunk_Flat", color=trunk_rgb, rough=0.9)


def make_tree_variants(rng, mats, n=6):
    """Low-poly broadleaf trees of height 1: a trunk and 3-5 lumpy canopy blobs. Returns meshes."""
    variants = []
    for vi in range(n):
        bm = bmesh.new()
        h_trunk = rng.uniform(0.32, 0.45)
        r_tr = rng.uniform(0.020, 0.030)
        bmesh.ops.create_cone(bm, cap_ends=True, segments=7, radius1=r_tr * 1.5, radius2=r_tr,
                              depth=h_trunk, matrix=mathutils.Matrix.Translation((0, 0, h_trunk / 2)))
        trunk_faces = set(bm.faces)
        for _ in range(int(rng.integers(3, 6))):
            r = rng.uniform(0.17, 0.27)
            ang, dist = rng.uniform(0, 6.283), rng.uniform(0.0, 0.16)
            c = (np.cos(ang) * dist, np.sin(ang) * dist, rng.uniform(0.62, 0.86))
            geo = bmesh.ops.create_icosphere(bm, subdivisions=3, radius=r, matrix=mathutils.Matrix.Translation(c))
            ph = rng.uniform(0, 6.283, 3)
            for v in geo["verts"]:
                d = (v.co - mathutils.Vector(c))
                bump = 1.0 + 0.16 * (np.sin(5.3 * d.x + ph[0]) * np.sin(4.7 * d.y + ph[1]) + np.sin(6.1 * d.z + ph[2])) \
                    + 0.07 * (np.sin(19.0 * d.x + ph[2]) * np.sin(17.0 * d.y + ph[0]) + np.sin(21.0 * d.z + ph[1]))
                v.co = (c[0] + d.x * float(bump), c[1] + d.y * float(bump), c[2] + d.z * float(bump) * 0.82)
        for f in bm.faces:
            is_trunk = f in trunk_faces
            f.material_index = 1 if is_trunk else 0
            f.smooth = not is_trunk
        me = bpy.data.meshes.new(f"TreeVariant_{vi}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mats[0])
        me.materials.append(mats[1])
        variants.append(me)
    return variants


def scatter_trees(tree_obj, elev, coll, rng, mats):
    """Replace TerraPrinter's identical print-scale tree symbols with varied, real-scale trees at the same spots."""
    me = tree_obj.data
    lab, n, loop_vi = face_islands(me)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    vlab = np.zeros(len(me.vertices), np.int64)
    vlab[loop_vi] = np.repeat(lab, 3)
    cnt = np.maximum(np.bincount(vlab, minlength=n), 1)
    cx = np.bincount(vlab, weights=co[:, 0], minlength=n) / cnt
    cy = np.bincount(vlab, weights=co[:, 1], minlength=n) / cnt
    gz = elev(cx, cy) if elev is not None else np.zeros(n)
    variants = make_tree_variants(rng, mats)
    heights = rng.uniform(7.0, 14.0, n)
    rots = rng.uniform(0, 6.283, n)
    stretch = rng.uniform(0.85, 1.25, n)
    for i in range(n):
        o = bpy.data.objects.new(f"ACC_Tree_{i:04d}", variants[i % len(variants)])
        o.location = (cx[i], cy[i], gz[i])
        o.rotation_euler = (0, 0, rots[i])
        o.scale = (heights[i] * stretch[i], heights[i] * stretch[i], heights[i])
        coll.objects.link(o)
    return n


def setup_sky(world, sun_elevation_deg=38.0, sun_rotation_deg=215.0):
    """Physically based sky with a sun disc. Returns False if this Blender build lacks the node."""
    try:
        world.use_nodes = True
        nodes, links = world.node_tree.nodes, world.node_tree.links
        sky = nodes.new("ShaderNodeTexSky")
        for kind in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "NISHITA"):
            try:
                sky.sky_type = kind
                break
            except TypeError:
                continue
        sky.sun_disc = True
        sky.sun_elevation = np.radians(sun_elevation_deg)
        sky.sun_rotation = np.radians(sun_rotation_deg)
        for attr, val in (("altitude", 10.0), ("aerosol_density", 1.6), ("dust_density", 1.6)):  # a little tropical haze
            if hasattr(sky, attr):
                setattr(sky, attr, val)
        links.new(sky.outputs["Color"], nodes["Background"].inputs["Color"])
        nodes["Background"].inputs["Strength"].default_value = 1.0
        return True
    except Exception as exc:  # noqa: BLE001
        log("sky node unavailable, using flat sky:", exc)
        for n in [n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeTexSky"]:
            world.node_tree.nodes.remove(n)
        return False


def street_candidates(road_obj, limit_m=900.0, top=12):
    """Longest road pieces near the map centre -> [(length, start xy, unit direction xy)], longest first."""
    me = road_obj.data
    lab, n, loop_vi = face_islands(me)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    xy = co.reshape(-1, 3)[:, :2].astype(np.float64)
    vlab = np.zeros(len(me.vertices), np.int64)
    vlab[loop_vi] = np.repeat(lab, 3)
    found = []
    for k in range(n):
        p = xy[vlab == k]
        if len(p) < 6:
            continue
        c = p.mean(axis=0)
        if np.hypot(*c) > limit_m:
            continue
        w, v = np.linalg.eigh(np.cov((p - c).T))
        axis = v[:, 1]
        proj = (p - c) @ axis
        lo, hi = float(proj.min()), float(proj.max())
        length = hi - lo
        for sign in (1.0, -1.0):  # drive in either direction
            ax = axis * sign
            start = c + ax * (-hi if sign < 0 else lo) + ax * 0.08 * length
            found.append((length, start, ax))
    found.sort(key=lambda t: -t[0])
    return found[:top * 2]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--ortho", default="")
    ap.add_argument("--out", default="build")
    ap.add_argument("--keep-base", action="store_true", help="keep the printable base slab")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-glb", action="store_true")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--res", type=int, default=1400)
    ap.add_argument("--cams", default="", help="only render these previews, e.g. street,oblique")
    ap.add_argument("--exposure", type=float, default=-3.5, help="render exposure in EV (the physical sky is very bright)")
    ap.add_argument("--dem", default="", help="elevation grid from fetch_dem.py (reference/dem.npy)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = read_meta(args.glb)
    hs = float(meta["groundMetresPerUnit"])
    vs = hs / float(meta.get("verticalExaggeration", 1.0))
    base_top = float(meta.get("baseThicknessMm", 5)) / 1000.0 * vs
    box = meta["mapBoxInModel"]
    half_x = 0.5 * (box["xEast"] - box["xWest"]) * hs
    half_y = 0.5 * (box["zSouth"] - box["zNorth"]) * hs
    log(f"scale: horizontal x{hs:.1f}, vertical x{vs:.1f}; map {2*half_x:.1f} x {2*half_y:.1f} m; ground offset -{base_top:.2f} m")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    enable_gltf_addon()
    bpy.ops.import_scene.gltf(filepath=args.glb)
    bpy.context.view_layer.update()

    meshes = {}
    for obj in list(bpy.data.objects):
        if obj.type == "MESH":
            base = obj.name.split(".")[0]
            if base in LAYERS:
                meshes[base] = obj
    missing = set(LAYERS) - set(meshes)
    if missing:
        log("note: layers not found in file:", ", ".join(sorted(missing)))

    # ---- bake transforms: metres, ground at Z=0
    for name, obj in meshes.items():
        co = verts_world(obj)
        co[:, 0] *= hs
        co[:, 1] *= hs
        co[:, 2] = co[:, 2] * vs - base_top
        obj.parent = None
        obj.matrix_basis = mathutils.Matrix.Identity(4)
        set_verts(obj.data, co)
        clear_custom_normals(obj)
    for obj in [o for o in bpy.data.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(obj)

    # ---- drop the printable base of the terrain (sides + underside)
    if "Terrain" in meshes and not args.keep_base:
        me = meshes["Terrain"].data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        kill = [f for f in bm.faces if f.normal.z < 0.5]
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        bm.to_mesh(me)
        bm.free()
        me.update()
        log(f"terrain: removed {len(kill)} base faces")

    # ---- flatten print-stacked surface layers onto the ground
    for name, offset in FLATTEN.items():
        if name not in meshes:
            continue
        me = meshes[name].data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        before = len(bm.faces)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.z < 0.5], context="FACES")
        for v in bm.verts:
            v.co.z = offset
        bm.to_mesh(me)
        bm.free()
        me.update()
        # Overlapping features (road ribbons crossing at junctions...) would be exactly coplanar, which makes
        # Cycles render them black. Give every separate piece its own random height of 0-2 cm instead.
        face_lab, n_pieces, loop_vi = face_islands(me)
        jit = np.random.default_rng(11).uniform(0.0, 0.02, n_pieces)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co[loop_vi, 2] = offset + np.repeat(jit[face_lab], 3)
        me.vertices.foreach_set("co", co.ravel())
        me.update()
        log(f"flattened {name}: {before} -> {len(me.polygons)} faces ({n_pieces} pieces) at z={offset:.3f}-{offset + 0.02:.3f} m")

    # ---- real terrain relief (Copernicus DEM): terrain becomes a grid, flat layers are draped onto it
    elev = None
    if args.dem and Path(args.dem).exists():
        dem = np.load(args.dem).astype(np.float64)
        elev = make_elev(dem, half_x, half_y)
        log(f"dem: {dem.shape[1]}x{dem.shape[0]} cells, ground {dem.min():.1f}..{dem.max():.1f} m above sea level")
        if "Terrain" in meshes:
            rebuild_terrain_grid(meshes["Terrain"].data, dem, half_x, half_y)
            meshes["Terrain"].data.polygons.foreach_set("use_smooth", np.ones(len(meshes["Terrain"].data.polygons), bool))
        for name in FLATTEN:
            if name not in meshes:
                continue
            me = meshes[name].data
            bm = bmesh.new()
            bm.from_mesh(me)
            subdivide_long(bm, 12.0)
            bm.to_mesh(me)
            bm.free()
            lift_by_elevation(me, elev, extra=0.08)  # a few cm above the terrain triangles so nothing z-fights
            log(f"draped {name} on terrain ({len(me.polygons)} faces)")
    else:
        log("no elevation model - ground stays flat")

    # ---- ortho image + materials
    ortho_img = None
    if args.ortho and Path(args.ortho).exists():
        ortho_img = bpy.data.images.load(str(Path(args.ortho).resolve()))
        ortho_img.colorspace_settings.name = "sRGB"
        log(f"ortho: {ortho_img.name} {ortho_img.size[0]}x{ortho_img.size[1]}")
    else:
        log("no ortho image - ground keeps flat colours")

    mat_ortho = make_ground_material(ortho_img, "OrthoUV") if ortho_img else None
    mat_ortho_flat = make_material("MAT_Ortho_Flat", image=ortho_img, uv_map="OrthoUV") if ortho_img else None  # glb export
    mat_wall_flat = make_material("MAT_Wall_Placeholder", attr="WallColor", rough=0.9)  # used for the glb export
    mat_wall = make_facade_material()
    mat_roof_flat = make_material("MAT_Roof_Grey", color=(0.30, 0.28, 0.27), rough=0.9)

    rng = np.random.default_rng(7)
    pal = np.array([c for c, _ in WALL_PALETTE])
    pw = np.array([w for _, w in WALL_PALETTE], float)
    pw /= pw.sum()

    for name, obj in meshes.items():
        me = obj.data
        kind = LAYERS[name][1]
        n_loops = len(me.loops)
        loop_vi = np.empty(n_loops, np.int32)
        me.loops.foreach_get("vertex_index", loop_vi)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)

        if kind in ("ortho", "buildings") and mat_ortho is not None:
            u = (co[loop_vi, 0] + half_x) / (2 * half_x)
            v = (co[loop_vi, 1] + half_y) / (2 * half_y)
            uvl = me.uv_layers.new(name="OrthoUV")
            uvl.data.foreach_set("uv", np.stack([u, v], 1).astype(np.float32).ravel())

        if kind != "keep":  # 'keep' layers retain the flat colour material imported from the GLB
            me.materials.clear()
        if kind == "ortho":
            if mat_ortho is not None:
                me.materials.append(mat_ortho)
        elif kind == "buildings":
            me.materials.append(mat_ortho or mat_roof_flat)  # slot 0: roofs
            me.materials.append(mat_wall)                    # slot 1: walls
            nf = len(me.polygons)
            nrm = np.empty(nf * 3, np.float32)
            me.polygons.foreach_get("normal", nrm)
            nrm = nrm.reshape(-1, 3)
            is_roof = nrm[:, 2] > 0.7
            me.polygons.foreach_set("material_index", np.where(is_roof, 0, 1).astype(np.int32))

            # building islands -> one wall colour per building
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            q = np.round(co / 1e-3).astype(np.int64)
            _, inv = np.unique(q, axis=0, return_inverse=True)
            inv = inv.ravel()
            tri = inv[loop_vi].reshape(-1, 3)
            k = int(inv.max()) + 1
            g = coo_matrix((np.ones(len(tri) * 2), (np.r_[tri[:, 0], tri[:, 1]], np.r_[tri[:, 1], tri[:, 2]])), shape=(k, k))
            n_comp, lab = connected_components(g, directed=False)
            idx = rng.choice(len(pal), size=n_comp, p=pw)
            jitter = rng.uniform(0.93, 1.07, size=(n_comp, 1))
            comp_rgb = np.clip(pal[idx] * jitter, 0, 1)
            comp_seed = rng.uniform(0.0, 1.0, size=n_comp)          # alpha channel = per-building seed (window spacing)
            face_lab = lab[tri[:, 0]]
            face_rgb = srgb_to_linear(comp_rgb[face_lab])
            corner = np.repeat(face_rgb, 3, axis=0)
            seed_corner = np.repeat(comp_seed[face_lab], 3)[:, None]
            col = me.color_attributes.new(name="WallColor", type="FLOAT_COLOR", domain="CORNER")
            rgba = np.concatenate([corner, seed_corner], axis=1).astype(np.float32)
            col.data.foreach_set("color", rgba.ravel())

            # facade coordinates: u = metres along the wall, v = metres above the building's ground
            n_xy = nrm[:, :2]
            norm = np.maximum(np.hypot(n_xy[:, 0], n_xy[:, 1]), 1e-6)
            tx, ty = -n_xy[:, 1] / norm, n_xy[:, 0] / norm
            lx, ly, lz = co[loop_vi, 0], co[loop_vi, 1], co[loop_vi, 2]
            ftx, fty = np.repeat(tx, 3), np.repeat(ty, 3)
            wall_u = np.where(np.repeat(is_roof, 3), lx, lx * ftx + ly * fty)
            wall_v = np.where(np.repeat(is_roof, 3), ly, lz)
            wuv = me.uv_layers.new(name="WallUV")
            wuv.data.foreach_set("uv", np.stack([wall_u, wall_v], 1).astype(np.float32).ravel())
            obj["building_count"] = int(n_comp)
            log(f"buildings: {n_comp} separate buildings, {int(is_roof.sum())} roof faces")
        # 'keep' layers keep their imported flat-colour material
        me.update()

    # ---- stand buildings, trees and landmarks on the real ground height
    if elev is not None:
        for name in ("Buildings", "Monuments", "Old walls", "Substations"):
            if name in meshes:
                shift_pieces_by_elevation(meshes[name].data, elev)
                log(f"stood {name} on the terrain")

    # ---- collections + names
    scene = bpy.context.scene
    colls = {}
    for _, (cname, _k) in LAYERS.items():
        if cname not in colls:
            colls[cname] = bpy.data.collections.new(cname)
            scene.collection.children.link(colls[cname])
    setup = bpy.data.collections.new("99_Setup")
    scene.collection.children.link(setup)
    for name, obj in meshes.items():
        obj.name = "ACC_" + name.replace(" ", "_")
        obj.data.name = obj.name + "_mesh"
        link_only(obj, colls[LAYERS[name][0]])
        if name in FLATTEN:  # paint-like layers lying on the ground: they must not cast shadows (black strips beside roads)
            obj.visible_shadow = False

    # ---- trees: replace the identical print symbols with varied real-scale trees on the ground
    tree_mats = make_tree_materials()
    if "Trees" in meshes:
        n_trees = scatter_trees(meshes["Trees"], elev, colls[LAYERS["Trees"][0]], np.random.default_rng(23), tree_mats[:2])
        bpy.data.objects.remove(meshes.pop("Trees"))
        log(f"trees: {n_trees} real-scale trees (7-14 m) at the OpenStreetMap tree positions")

    # ---- scene: units, sun, world, cameras
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"
    scene["accra_bounds_wsen"] = [meta["bounds"][k] for k in ("west", "south", "east", "north")]
    scene["accra_centre_latlon"] = [meta["centre"]["lat"], meta["centre"]["lon"]]
    scene["accra_note"] = "1 unit = 1 m, +X east, +Y north, ground at Z=0. Source: OpenStreetMap contributors (ODbL), Copernicus DEM, TerraPrinter."

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.70, 0.92, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world
    if not setup_sky(world):  # physically based sky + sun disc; plain sun lamp only if the sky node is missing
        sun = bpy.data.lights.new("Sun", "SUN")
        sun.energy = 3.5
        sun.angle = 0.02
        sun_o = bpy.data.objects.new("Sun", sun)
        sun_o.rotation_euler = (np.radians(48), np.radians(8), np.radians(125))
        setup.objects.link(sun_o)

    def add_cam(name, loc, target=None, ortho_scale=None, lens=30):
        cd = bpy.data.cameras.new(name)
        cd.clip_start, cd.clip_end = 0.3, 300000
        if ortho_scale:
            cd.type, cd.ortho_scale = "ORTHO", ortho_scale
        else:
            cd.lens = lens
        co = bpy.data.objects.new(name, cd)
        co.location = loc
        if target is not None:
            d = mathutils.Vector(target) - mathutils.Vector(loc)
            co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        setup.objects.link(co)
        return co

    cam_top = add_cam("CAM_TopDown", (0, 0, 4000), ortho_scale=2 * half_x)
    z0 = float(elev(0.0, 0.0)[0]) if elev is not None else 0.0
    cam_obl = add_cam("CAM_Oblique", (-1150, -1750, 1150 + z0), target=(0, 0, z0), lens=28)
    cams = [(cam_top, "preview_topdown.png", (args.res, args.res)),
            (cam_obl, "preview_oblique.png", (args.res, args.res))]

    # big dusty apron so the renders have ground out to the horizon (not part of the model)
    bpy.ops.mesh.primitive_plane_add(size=400000, location=(0, 0, -0.3))
    apron = bpy.context.active_object
    apron.name = "SETUP_Apron"
    apron.data.materials.append(make_material("MAT_Apron", color=srgb_to_linear((0.46, 0.38, 0.31)).tolist(), rough=1.0))
    link_only(apron, setup)

    # eye-level camera: of the longest streets near the centre take the one with the longest clear view
    if "Roads" in meshes:
        try:
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()

            def ground_z(x, y):
                return float(elev(x, y)[0]) if elev is not None else 0.0

            best = None
            for length, start, ax in street_candidates(meshes["Roads"]):
                if length < 120:
                    continue
                eye = mathutils.Vector((float(start[0]), float(start[1]), ground_z(*start) + 1.7))
                ahead = mathutils.Vector((float(ax[0]), float(ax[1]), 0.0))
                hit, loc, *_ = scene.ray_cast(dg, eye, ahead, distance=500.0)
                clear = (loc - eye).length if hit else 500.0
                score = min(clear, 0.9 * length)
                if best is None or score > best[0]:
                    best = (score, eye, ahead, length)
            if best is not None:
                score, eye, ahead, length = best
                tgt = eye + ahead * 80.0
                tgt.z = ground_z(tgt.x, tgt.y) + 2.2
                cam_street = add_cam("CAM_Street", tuple(eye), target=tuple(tgt), lens=24)
                cams.append((cam_street, "preview_street.png", (int(args.res * 1.4), int(args.res * 0.8))))
                log(f"street camera at ({eye.x:.0f}, {eye.y:.0f}), clear view {score:.0f} m, street {length:.0f} m long")
        except Exception as exc:  # noqa: BLE001
            log("street camera skipped:", exc)
    if args.cams:
        wanted = {c.strip() for c in args.cams.split(",")}
        cams = [c for c in cams if any(w in c[1] for w in wanted)]

    # ---- save
    blend = out / "accra_city.blend"
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1 backup files
    if ortho_img is not None:
        ortho_img.pack()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend.resolve()), compress=True)
    log("saved", blend, f"{blend.stat().st_size/1e6:.1f} MB")

    if not args.no_glb:
        # procedural shaders cannot be exported: swap in flat/plain equivalents for the glb only
        mapping = {mat_wall: mat_wall_flat, tree_mats[0]: tree_mats[2], tree_mats[1]: tree_mats[3]}
        if mat_ortho is not None:
            mapping[mat_ortho] = mat_ortho_flat
        swapped = []
        for sme in bpy.data.meshes:
            for i, m in enumerate(sme.materials):
                if m in mapping:
                    sme.materials[i] = mapping[m]
                    swapped.append((sme, i, m))
        try:
            bpy.ops.export_scene.gltf(filepath=str((out / "accra_city.glb").resolve()), export_format="GLB",
                                      export_image_format="JPEG", use_selection=False)
            log("exported glb", f"{(out / 'accra_city.glb').stat().st_size/1e6:.1f} MB")
        except Exception as exc:  # noqa: BLE001
            log("glb export failed:", exc)
        for sme, i, m in swapped:
            sme.materials[i] = m

    if not args.no_render:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = args.samples
        try:
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception as exc:  # noqa: BLE001
            scene.cycles.use_denoising = False
            log("denoiser unavailable:", exc)
        for vt in ("AgX", "Filmic", "Standard"):  # photographic tone mapping
            try:
                scene.view_settings.view_transform = vt
                break
            except TypeError:
                continue
        scene.view_settings.exposure = args.exposure
        for look in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - Punchy"):
            try:
                scene.view_settings.look = look
                break
            except TypeError:
                continue
        scene.render.image_settings.file_format = "PNG"
        for cam, fname, (rx, ry) in cams:
            scene.camera = cam
            scene.render.resolution_x, scene.render.resolution_y = rx, ry
            scene.render.filepath = str((out / fname).resolve())
            bpy.ops.render.render(write_still=True)
            log("rendered", fname)


if __name__ == "__main__":
    main()

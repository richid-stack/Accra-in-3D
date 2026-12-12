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


# --------------------------------------------------------------------- main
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

    # ---- ortho image + materials
    ortho_img = None
    if args.ortho and Path(args.ortho).exists():
        ortho_img = bpy.data.images.load(str(Path(args.ortho).resolve()))
        ortho_img.colorspace_settings.name = "sRGB"
        log(f"ortho: {ortho_img.name} {ortho_img.size[0]}x{ortho_img.size[1]}")
    else:
        log("no ortho image - ground keeps flat colours")

    mat_ortho = make_material("MAT_Ortho_Aerial", image=ortho_img, uv_map="OrthoUV") if ortho_img else None
    mat_wall = make_material("MAT_Wall_Placeholder", attr="WallColor", rough=0.9)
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
            face_lab = lab[tri[:, 0]]
            face_rgb = srgb_to_linear(comp_rgb[face_lab])
            corner = np.repeat(face_rgb, 3, axis=0)
            col = me.color_attributes.new(name="WallColor", type="FLOAT_COLOR", domain="CORNER")
            rgba = np.concatenate([corner, np.ones((len(corner), 1))], axis=1).astype(np.float32)
            col.data.foreach_set("color", rgba.ravel())
            obj["building_count"] = int(n_comp)
            log(f"buildings: {n_comp} separate buildings, {int(is_roof.sum())} roof faces")
        # 'keep' layers keep their imported flat-colour material
        me.update()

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

    # ---- scene: units, sun, world, cameras
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"
    scene["accra_bounds_wsen"] = [meta["bounds"][k] for k in ("west", "south", "east", "north")]
    scene["accra_centre_latlon"] = [meta["centre"]["lat"], meta["centre"]["lon"]]
    scene["accra_note"] = "1 unit = 1 m, +X east, +Y north, ground at Z=0. Source: OpenStreetMap contributors (ODbL), Copernicus DEM, TerraPrinter."

    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 3.5
    sun.angle = 0.02
    sun_o = bpy.data.objects.new("Sun", sun)
    sun_o.rotation_euler = (np.radians(48), np.radians(8), np.radians(125))
    setup.objects.link(sun_o)
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.70, 0.92, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world

    def add_cam(name, loc, target=None, ortho_scale=None, lens=30):
        cd = bpy.data.cameras.new(name)
        cd.clip_start, cd.clip_end = 1, 20000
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
    cam_obl = add_cam("CAM_Oblique", (-1150, -1750, 1150), target=(0, 0, 0), lens=28)

    # ---- save
    blend = out / "accra_city.blend"
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1 backup files
    if ortho_img is not None:
        ortho_img.pack()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend.resolve()), compress=True)
    log("saved", blend, f"{blend.stat().st_size/1e6:.1f} MB")

    if not args.no_glb:
        try:
            bpy.ops.export_scene.gltf(filepath=str((out / "accra_city.glb").resolve()), export_format="GLB",
                                      export_image_format="JPEG", use_selection=False)
            log("exported glb", f"{(out / 'accra_city.glb').stat().st_size/1e6:.1f} MB")
        except Exception as exc:  # noqa: BLE001
            log("glb export failed:", exc)

    if not args.no_render:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = False
        scene.view_settings.view_transform = "Standard"
        scene.render.resolution_x = scene.render.resolution_y = args.res
        scene.render.image_settings.file_format = "PNG"
        for cam, fname in ((cam_top, "preview_topdown.png"), (cam_obl, "preview_oblique.png")):
            scene.camera = cam
            scene.render.filepath = str((out / fname).resolve())
            bpy.ops.render.render(write_still=True)
            log("rendered", fname)


if __name__ == "__main__":
    main()

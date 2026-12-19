import bpy, sys
argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
asset, out_png = argv[0], argv[1]

bpy.ops.wm.read_factory_settings()
for o in list(bpy.context.scene.objects): bpy.data.objects.remove(o, do_unlink=True)
scene = bpy.context.scene
scene.render.resolution_x = 256
scene.render.resolution_y = 256
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.view_settings.view_transform = "Standard"
scene.render.engine = "CYCLES"
scene.cycles.samples = 16

prefs = bpy.context.preferences.addons["cycles"].preferences
for ct in ("OPTIX","CUDA"):
    try: prefs.compute_device_type = ct; prefs.get_devices(); break
    except: continue
for d in prefs.devices: d.use = (d.type != "CPU")
scene.cycles.device = "GPU"

bpy.ops.import_scene.gltf(filepath=asset)
meshes = [o for o in scene.objects if o.type == "MESH"]
if not meshes:
    print("NO_MESH"); sys.exit(1)

from mathutils import Vector, Matrix
big = float("inf")
bb_min, bb_max = Vector((big,)*3), Vector((-big,)*3)
for o in meshes:
    for cn in o.bound_box:
        v = o.matrix_world @ Vector(cn)
        for k in range(3):
            bb_min[k] = min(bb_min[k], v[k]); bb_max[k] = max(bb_max[k], v[k])
center = (bb_min + bb_max) / 2
extents = bb_max - bb_min
diag = max(extents.length, 1e-3)
scale = 1.0 / diag
T = Matrix.Translation((-center.x*scale, -center.y*scale, -bb_min.z*scale))
S = Matrix.Diagonal((scale, scale, scale, 1.0))
for o in [x for x in scene.objects if x.parent is None]:
    o.matrix_world = T @ S @ o.matrix_world

for obj in scene.objects:
    if obj.type != "MESH": continue
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes: continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
        if not bsdf or not out: continue
        emit = nt.nodes.new("ShaderNodeEmission")
        bc = bsdf.inputs.get("Base Color")
        if bc and bc.is_linked:
            nt.links.new(bc.links[0].from_socket, emit.inputs["Color"])
        elif bc:
            emit.inputs["Color"].default_value = bc.default_value
        for lk in list(nt.links):
            if lk.to_node == out and lk.from_node == bsdf:
                nt.links.remove(lk)
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

world = bpy.data.worlds.new("W"); scene.world = world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
for n in list(wn): wn.remove(n)
bg = wn.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (1,1,1,1); bg.inputs["Strength"].default_value = 1.0
wo = wn.new("ShaderNodeOutputWorld")
wl.new(bg.outputs["Background"], wo.inputs["Surface"])
scene.render.film_transparent = False

import math
cam_data = bpy.data.cameras.new("Cam"); cam_data.lens = 50
cam = bpy.data.objects.new("Cam", cam_data); scene.collection.objects.link(cam); scene.camera = cam
target = bpy.data.objects.new("L", None); target.location = (0,0,0.3); scene.collection.objects.link(target)
con = cam.constraints.new(type="TRACK_TO"); con.target = target
con.track_axis = "TRACK_NEGATIVE_Z"; con.up_axis = "UP_Y"
elev = math.radians(15)
d = 1.6
cam.location = (0, -d*math.cos(elev), d*math.sin(elev) + 0.3)

scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)
print("OK")

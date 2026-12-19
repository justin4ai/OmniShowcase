import bpy, sys, os, math
from mathutils import Vector, Matrix

argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
CFG = {
    "asset": None, "output_dir": None,
    "resolution_x": 832, "resolution_y": 480,
    "samples": 64, "elevation": 15.0,
    "target_diag": 1.0, "dist_factor": 2.5,
    "cam_lens": 50.0, "cam_height_factor": 0.5,
    "hdri": "assets/hdri_extra/photo_studio_01_2k.exr",
}
i = 0
while i < len(argv):
    a = argv[i]
    if   a in ("--asset", "--output_dir", "--hdri"):             CFG[a[2:]] = argv[i+1]; i += 2
    elif a in ("--resolution_x", "--resolution_y", "--samples"): CFG[a[2:]] = int(argv[i+1]); i += 2
    else:
        sys.exit(f"unknown argument: {a}")

assert CFG["asset"] and CFG["output_dir"], "ERR: --asset and --output_dir required"
print("=== render_multiview_4 CFG ===")
for k, v in CFG.items(): print(f"  {k}: {v}")
os.makedirs(CFG["output_dir"], exist_ok=True)

bpy.ops.wm.read_factory_settings()
scene = bpy.context.scene
for obj in list(scene.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
scene.render.resolution_x = CFG["resolution_x"]
scene.render.resolution_y = CFG["resolution_y"]
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.film_transparent = False
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'

scene.render.engine = 'CYCLES'
scene.cycles.samples = CFG["samples"]
prefs = bpy.context.preferences.addons['cycles'].preferences
for compute_type in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type = compute_type
        prefs.get_devices()
        break
    except Exception:
        continue
n_gpu = 0
for dev in prefs.devices:
    dev.use = (dev.type != 'CPU')
    if dev.type != 'CPU' and dev.use: n_gpu += 1
scene.cycles.device = 'GPU' if n_gpu > 0 else 'CPU'
print(f"Cycles: device={scene.cycles.device}, n_gpu={n_gpu}, samples={CFG['samples']}")

print(f"Importing: {CFG['asset']}")
bpy.ops.import_scene.gltf(filepath=CFG["asset"])
imported_meshes = [o for o in scene.objects if o.type == 'MESH']
if not imported_meshes: print("ERROR: no MESH objects after import"); sys.exit(1)

def world_bbox(objs):
    big = float('inf'); bb_min = Vector((big,)*3); bb_max = Vector((-big,)*3)
    for o in objs:
        for corner in o.bound_box:
            wv = o.matrix_world @ Vector(corner)
            for k in range(3):
                if wv[k] < bb_min[k]: bb_min[k] = wv[k]
                if wv[k] > bb_max[k]: bb_max[k] = wv[k]
    return bb_min, bb_max

bb_min, bb_max = world_bbox(imported_meshes)
center_xy = Vector(((bb_min.x + bb_max.x)/2, (bb_min.y + bb_max.y)/2, 0.0))
extents = bb_max - bb_min
diag = max(extents.length, 1e-3)
scale = CFG["target_diag"] / diag
print(f"Pre-norm bbox: diag={diag:.3f}")

T = Matrix.Translation((-center_xy.x*scale, -center_xy.y*scale, -bb_min.z*scale))
S = Matrix.Diagonal((scale, scale, scale, 1.0))
for obj in [o for o in scene.objects if o.parent is None]:
    obj.matrix_world = T @ S @ obj.matrix_world
bpy.context.view_layer.update()

bb_min2, bb_max2 = world_bbox(imported_meshes)
char_height = (bb_max2 - bb_min2).z
print(f"Post-norm: height={char_height:.3f}, diag={(bb_max2-bb_min2).length:.3f}")

world = bpy.data.worlds.new("World"); scene.world = world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
for n in list(wn): wn.remove(n)

bg_white = wn.new('ShaderNodeBackground')
bg_white.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg_white.inputs["Strength"].default_value = 1.0

env_tex = wn.new('ShaderNodeTexEnvironment')
if os.path.exists(CFG["hdri"]):
    env_tex.image = bpy.data.images.load(CFG["hdri"])
else:
    print(f"WARN: HDRI not found: {CFG['hdri']}")
bg_hdri = wn.new('ShaderNodeBackground')
bg_hdri.inputs["Strength"].default_value = 1.0
wl.new(env_tex.outputs["Color"], bg_hdri.inputs["Color"])

light_path = wn.new('ShaderNodeLightPath')
mix = wn.new('ShaderNodeMixShader')
wl.new(light_path.outputs["Is Camera Ray"], mix.inputs[0])
wl.new(bg_hdri.outputs["Background"],  mix.inputs[1])
wl.new(bg_white.outputs["Background"], mix.inputs[2])
out = wn.new('ShaderNodeOutputWorld')
wl.new(mix.outputs[0], out.inputs["Surface"])

cam_data = bpy.data.cameras.new("Cam"); cam_data.lens = CFG["cam_lens"]
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam); scene.camera = cam

look_z = char_height * CFG["cam_height_factor"]
target = bpy.data.objects.new("LookAt", None); target.location = (0, 0, look_z)
scene.collection.objects.link(target)
con = cam.constraints.new(type='TRACK_TO')
con.target = target
con.track_axis = 'TRACK_NEGATIVE_Z'
con.up_axis = 'UP_Y'

cam_dist_xy = max(CFG["target_diag"], 0.5) * CFG["dist_factor"]

elev_rad = math.radians(CFG["elevation"])
horiz = cam_dist_xy * math.cos(elev_rad)
vert  = cam_dist_xy * math.sin(elev_rad) + look_z

azimuths = [0, 90, 180, 270]
scene.frame_set(0)
for i, az in enumerate(azimuths):
    yaw = math.radians(az)
    cam.location = (horiz*math.cos(yaw), horiz*math.sin(yaw), vert)
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(CFG["output_dir"], f"view{i}.png")
    bpy.ops.render.render(write_still=True)
    print(f"  rendered: view{i}.png  az={az}  cam=({cam.location.x:.2f},{cam.location.y:.2f},{cam.location.z:.2f})")

print("=== DONE ===")

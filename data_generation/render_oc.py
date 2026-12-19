import bpy, sys, os, math, json
from mathutils import Vector, Matrix

argv = sys.argv
argv = argv[argv.index("--")+1:] if "--" in argv else []

CFG = {
    "asset": "", "output_dir": "", "hdri": "",
    "cam_mode": "orbit_360",
    "num_frames": 49, "resolution_x": 480, "resolution_y": 832, "samples": 32,
    "target_diag": 1.0,
    "norm_mode": "diag",
    "hdri_strength": 1.5,
    "cam_lens": 50, "cam_height_factor": 0.6, "cam_dist_factor": 4.0,
    "orbit_start_deg": 315,
    "front_az_deg": None,
    "bg_transparent": False,
    "bg_white": False,
    "fps": 30,
    "easing": "cosine",
    "helix_pedestal_delta": 3.5, "crane_height_delta": 1.5,
    "frame_start": "",
    "frame_end":   "",
    "cam_dir": 1,
}
i = 0
while i < len(argv):
    a = argv[i]
    if a in ("--asset", "--output_dir", "--hdri", "--cam_mode", "--norm_mode",
             "--frame_start", "--frame_end", "--easing"):
        CFG[a[2:]] = argv[i+1]; i += 2
    elif a in ("--num_frames", "--resolution_x", "--resolution_y", "--samples", "--orbit_start_deg",
               "--fps", "--front_az_deg", "--cam_dir"):
        CFG[a[2:]] = int(argv[i+1]); i += 2
    elif a in ("--target_diag", "--cam_dist_factor"):
        CFG[a[2:]] = float(argv[i+1]); i += 2
    elif a == "--bg_transparent":    CFG["bg_transparent"] = True; i += 1
    elif a == "--bg_white":          CFG["bg_white"] = True; i += 1
    else:
        sys.exit(f"unknown argument: {a}")


print("=== render_oc CFG ===")
for k,v in CFG.items(): print(f"  {k}: {v}")
os.makedirs(CFG["output_dir"], exist_ok=True)
os.makedirs(os.path.join(CFG["output_dir"], "frames"), exist_ok=True)

bpy.ops.wm.read_factory_settings()
for _o in list(bpy.context.scene.objects):
    bpy.data.objects.remove(_o, do_unlink=True)

scene = bpy.context.scene
scene.render.resolution_x = CFG["resolution_x"]
scene.render.resolution_y = CFG["resolution_y"]
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.film_transparent = CFG["bg_transparent"]
scene.render.fps = CFG["fps"]
scene.render.use_persistent_data = True
if CFG["bg_white"]:
    scene.view_settings.view_transform = "Standard"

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
    if dev.type != 'CPU' and dev.use:
        n_gpu += 1
scene.cycles.device = 'GPU' if n_gpu > 0 else 'CPU'
print(f"Cycles: device={scene.cycles.device}, compute_type={prefs.compute_device_type}, n_gpu={n_gpu}, samples={CFG['samples']}")

print(f"Importing: {CFG['asset']}")
bpy.ops.import_scene.gltf(filepath=CFG["asset"])


def _strip_helper_meshes(objs, tag="render"):
    from mathutils import Vector
    if len(objs) < 2:
        return objs
    def _wdiag(o):
        pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
        d = Vector((max(p.x for p in pts)-min(p.x for p in pts),
                    max(p.y for p in pts)-min(p.y for p in pts),
                    max(p.z for p in pts)-min(p.z for p in pts)))
        return d.length
    W = max(_wdiag(o) for o in objs) or 1.0
    main = max(objs, key=lambda o: len(o.data.vertices))
    def _is_helper(o):
        n = len(o.data.vertices)
        if n <= 8:
            return True
        return n == 42 and o.name.split(".")[0].lower().startswith(("icosphere", "sphere"))
    drop = [o for o in objs
            if o is not main and _is_helper(o) and _wdiag(o) >= 0.35 * W]
    for o in drop:
        print(f"[{tag}] strip helper mesh: {o.name} ({len(o.data.vertices)}v, "
              f"bbox {_wdiag(o)/W:.0%})")
        bpy.data.objects.remove(o, do_unlink=True)
    return [o for o in objs if o not in drop]

imported_meshes = [o for o in scene.objects if o.type == 'MESH']
if not imported_meshes:
    print("ERROR: no MESH objects after import"); sys.exit(1)
imported_meshes = _strip_helper_meshes(imported_meshes, "render_oc")

def world_bbox(objs):
    big = float('inf')
    bb_min = Vector((big, big, big))
    bb_max = Vector((-big, -big, -big))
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
if CFG.get("norm_mode", "diag") == "max_extent":
    ref = max(extents.x, extents.y, extents.z, 1e-3)
else:
    ref = max(extents.length, 1e-3)
scale = CFG["target_diag"] / ref
print(f"Pre-norm bbox: min={tuple(round(v,3) for v in bb_min)}, "
      f"max={tuple(round(v,3) for v in bb_max)}, diag={extents.length:.3f}, "
      f"ref[{CFG.get('norm_mode','diag')}]={ref:.3f}")

T = Matrix.Translation((-center_xy.x * scale, -center_xy.y * scale, -bb_min.z * scale))
S = Matrix.Diagonal((scale, scale, scale, 1.0))
roots_pre = [o for o in scene.objects if o.parent is None]
for obj in roots_pre:
    obj.matrix_world = T @ S @ obj.matrix_world
bpy.context.view_layer.update()

parent = bpy.data.objects.new("AssetRoot", None)
parent.location = (0, 0, 0)
scene.collection.objects.link(parent)
bpy.context.view_layer.update()
roots = [o for o in scene.objects if o.parent is None and o != parent]
for o in roots:
    o.parent = parent
    o.matrix_parent_inverse = parent.matrix_world.inverted()

bb_min2, bb_max2 = world_bbox(imported_meshes)
extents2 = bb_max2 - bb_min2
char_height = extents2.z
print(f"Post-norm bbox: min={tuple(round(v,3) for v in bb_min2)}, "
      f"max={tuple(round(v,3) for v in bb_max2)}, diag={extents2.length:.3f}, height={char_height:.3f}")

world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
for n in list(wn): wn.remove(n)
out = wn.new('ShaderNodeOutputWorld')

if CFG["bg_white"]:
    if CFG["hdri"] and os.path.exists(CFG["hdri"]):
        light_path = wn.new('ShaderNodeLightPath')
        env_tex = wn.new('ShaderNodeTexEnvironment')
        env_tex.image = bpy.data.images.load(CFG["hdri"])
        bg_hdri = wn.new('ShaderNodeBackground')
        bg_hdri.inputs["Strength"].default_value = CFG["hdri_strength"]
        bg_white = wn.new('ShaderNodeBackground')
        bg_white.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg_white.inputs["Strength"].default_value = 1.0
        mix = wn.new('ShaderNodeMixShader')
        wl.new(env_tex.outputs["Color"], bg_hdri.inputs["Color"])
        wl.new(bg_hdri.outputs["Background"], mix.inputs[1])
        wl.new(bg_white.outputs["Background"], mix.inputs[2])
        wl.new(light_path.outputs["Is Camera Ray"], mix.inputs[0])
        wl.new(mix.outputs["Shader"], out.inputs["Surface"])
        print(f"World: HDRI-lit ({os.path.basename(CFG['hdri'])}) + white camera BG (Light Path mix)")
    else:
        bg = wn.new('ShaderNodeBackground')
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 1.0
        wl.new(bg.outputs["Background"], out.inputs["Surface"])
        print("World: pure white emission (bg_white, no HDRI)")
else:
    env_tex = wn.new('ShaderNodeTexEnvironment')
    if CFG["hdri"] and os.path.exists(CFG["hdri"]):
        env_tex.image = bpy.data.images.load(CFG["hdri"])
        print(f"HDRI loaded: {CFG['hdri']}")
    else:
        print(f"WARN: HDRI not found: {CFG['hdri']}")
    mapping = wn.new('ShaderNodeMapping')
    tex_coord = wn.new('ShaderNodeTexCoord')
    bg = wn.new('ShaderNodeBackground'); bg.inputs["Strength"].default_value = CFG["hdri_strength"]
    wl.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
    wl.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
    wl.new(env_tex.outputs["Color"], bg.inputs["Color"])
    wl.new(bg.outputs["Background"], out.inputs["Surface"])

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = CFG["cam_lens"]
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

look_z = char_height * 0.5
target = bpy.data.objects.new("LookAt", None)
target.location = (0, 0, look_z)
scene.collection.objects.link(target)

con = cam.constraints.new(type='TRACK_TO')
con.target = target
con.track_axis = 'TRACK_NEGATIVE_Z'
con.up_axis = 'UP_Y'

cam_dist = max(CFG["target_diag"], 0.5) * CFG["cam_dist_factor"]
cam_height = char_height * CFG["cam_height_factor"]


def set_object_yaw(yaw_deg):
    parent.rotation_euler = (0, 0, math.radians(yaw_deg))

def ease(t, mode="cosine"):
    if mode == "cosine":  return 0.5 * (1.0 - math.cos(math.pi * t))
    return t


def traj_orbit_360(t, g):
    y = math.radians(g["orbit_start"] + 360.0 * t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), g["height"])}

def traj_orbit_180(t, g):
    y = math.radians(g["orbit_start"] + 180.0 * t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), g["height"])}

def traj_orbit_90(t, g):
    y = math.radians(g["orbit_start"] + 90.0 * t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), g["height"])}

def traj_orbit_270(t, g):
    y = math.radians(g["orbit_start"] + 270.0 * t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), g["height"])}


def traj_helix_up_360(t, g):
    y = math.radians(g["orbit_start"] + 360.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * t
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}

def traj_helix_up_90(t, g):
    y = math.radians(g["orbit_start"] + 90.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * t
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}

def traj_helix_up_180(t, g):
    y = math.radians(g["orbit_start"] + 180.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * t
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}

def traj_helix_up_270(t, g):
    y = math.radians(g["orbit_start"] + 270.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * t
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}


def traj_helix_in_360(t, g):
    end = 0.5
    y = math.radians(g["orbit_start"] + 360.0 * t)
    d = g["dist"] * (1.0 - (1.0 - end) * t)
    z = g["height"] + 0.6 * (1.0 - t)
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), z)}

def traj_helix_in_90(t, g):
    end = 0.5
    y = math.radians(g["orbit_start"] + 90.0 * t)
    d = g["dist"] * (1.0 - (1.0 - end) * t)
    z = g["height"] + 0.6 * (1.0 - t)
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), z)}

def traj_helix_in_180(t, g):
    end = 0.5
    y = math.radians(g["orbit_start"] + 180.0 * t)
    d = g["dist"] * (1.0 - (1.0 - end) * t)
    z = g["height"] + 0.6 * (1.0 - t)
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), z)}

def traj_helix_in_270(t, g):
    end = 0.5
    y = math.radians(g["orbit_start"] + 270.0 * t)
    d = g["dist"] * (1.0 - (1.0 - end) * t)
    z = g["height"] + 0.6 * (1.0 - t)
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), z)}


def traj_helix_down_360(t, g):
    y = math.radians(g["orbit_start"] + 360.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * (1.0 - t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}

def traj_helix_down_90(t, g):
    y = math.radians(g["orbit_start"] + 90.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * (1.0 - t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}

def traj_helix_down_180(t, g):
    y = math.radians(g["orbit_start"] + 180.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * (1.0 - t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}

def traj_helix_down_270(t, g):
    y = math.radians(g["orbit_start"] + 270.0 * t)
    z = g["height"] + CFG["helix_pedestal_delta"] * (1.0 - t)
    return {"cam_loc": (g["dist"]*math.cos(y), g["dist"]*math.sin(y), z)}

def traj_dolly_in(t, g):
    end = 0.40
    y = math.radians(_end_front(g))
    d = g["dist"] * 1.95 * (1.0 - (1.0 - end) * t)
    z = g["height"] + CFG["crane_height_delta"] * (1.0 - t)
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), z), "lookat_xyz": _lookat(g, y)}

def traj_dolly_out(t, g):
    start_d = g["dist"] * 0.70
    end_d   = g["dist"] * 1.8
    y = math.radians(g["orbit_start"])
    d = start_d + (end_d - start_d) * t
    z = g["height"] + CFG["crane_height_delta"] * t
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), z), "lookat_xyz": _lookat(g, y)}


def _lerp(a, b, t):  return a + (b - a) * t
EASE_HOLD = 0.12
def _ease(t):
    u = min(t / max(1.0 - EASE_HOLD, 1e-6), 1.0)
    return 0.5 * (1.0 - math.cos(math.pi * u))

FRAME_POS     = {"L": +0.18, "C": 0.0, "R": -0.18}
FRAME_POS_END = {"L": +0.12, "C": 0.0, "R": -0.12}
_CUR_T = 0.0

def _framing(default_side):
    fs, fe = CFG.get("frame_start", ""), CFG.get("frame_end", "")
    if fs in FRAME_POS and fe in FRAME_POS_END:
        return _lerp(FRAME_POS[fs], FRAME_POS_END[fe], _ease(_CUR_T))
    return default_side

def _dir():
    return 1 if int(CFG.get("cam_dir", 1)) >= 0 else -1


def _arc(g, span, e):
    return _end_front(g) - _dir()*span + _dir()*span*e


def _perp(yaw_rad):
    return (-math.sin(yaw_rad), math.cos(yaw_rad))

def _lookat(g, yaw_rad, side=0.0, up=0.0):
    side = _framing(side)
    px, py = _perp(yaw_rad)
    d = g["dist"]
    return (px * side * d, py * side * d, g["look_z"] + up * d)


FRONT_AZ = 270.0

def _end_front(g, spread=15.0):
    base = CFG.get("front_az_deg")
    base = FRONT_AZ if base is None else float(base)
    return base + ((g["orbit_start"] % 360.0) / 360.0 * 2.0 - 1.0) * spread

def _shot(g, yaw_deg, dist_f, z, side, up):
    y = math.radians(yaw_deg)
    return {"cam_loc": (g["dist"]*dist_f*math.cos(y), g["dist"]*dist_f*math.sin(y), z),
            "lookat_xyz": _lookat(g, y, side=side, up=up)}


def _sphere(g, yaw_deg, elev_deg, dist_f, side=0.0, up=0.0):
    y = math.radians(yaw_deg); th = math.radians(elev_deg)
    d = g["dist"] * dist_f
    horiz = d * math.cos(th)
    return {"cam_loc": (horiz*math.cos(y), horiz*math.sin(y), g["look_z"] + d*math.sin(th)),
            "lookat_xyz": _lookat(g, y, side=side*dist_f, up=up*dist_f)}


def _rk(g, k):
    return max(k * g["td"] / max(g["dist"], 1e-6), 0.05)


def traj_zoom_in(t, g):
    y = math.radians(g["orbit_start"]); d = g["dist"] * _rk(g, 5.1)
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), g["height"]),
            "lookat_xyz": _lookat(g, y), "cam_lens": _lerp(35.0, 73.0, t)}


def traj_zoom_out(t, g):
    y = math.radians(g["orbit_start"]); d = g["dist"] * _rk(g, 5.1)
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), g["height"]),
            "lookat_xyz": _lookat(g, y), "cam_lens": _lerp(73.0, 35.0, t)}


def traj_arc_up_1(t, g):
    e = _ease(t)
    return _sphere(g, _arc(g, 70.0, e), _lerp(0.0, 34.0, e), _lerp(1.25, 0.74, e),
                   side=_lerp(0.13, -0.11, e), up=_lerp(0.08, -0.07, e))


def traj_arc_up_2(t, g):
    e = _ease(t)
    return _sphere(g, _arc(g, 70.0, e), _lerp(-12.0, 32.0, e), _lerp(1.20, 0.72, e),
                   side=_lerp(0.11, -0.09, e), up=_lerp(0.070, -0.090, e))

def traj_arc_down_1(t, g):
    e = _ease(t)
    return _sphere(g, _arc(g, 65.0, e), _lerp(60.0, 8.0, e), _lerp(1.15, 0.72, e),
                   side=_lerp(-0.13, 0.10, e), up=_lerp(0.12, -0.05, e))

def traj_arc_down_2(t, g):
    e = _ease(t)
    return _sphere(g, _arc(g, 65.0, e), _lerp(55.0, 10.0, e), _lerp(1.20, 0.68, e),
                   side=_lerp(-0.15, 0.06, e), up=_lerp(0.10, -0.06, e))

def traj_arc_down_3(t, g):
    e = _ease(t)
    return _sphere(g, _arc(g, 65.0, e), _lerp(70.0, 5.0, e), _lerp(1.10, 0.85, e),
                   side=_lerp(-0.10, 0.08, e), up=_lerp(0.14, -0.02, e))

def traj_arc_in_1(t, g):
    e = _ease(t)
    y = math.radians(_arc(g, 70.0, e))
    d = g["dist"] * _lerp(1.15, 0.66, e)
    s = _lerp(0.10, -0.04, e) * (d / g["dist"])
    return {"cam_loc": (d*math.cos(y), d*math.sin(y), _lerp(g["height"]*1.10, g["height"]*0.92, e)),
            "lookat_xyz": _lookat(g, y, side=s)}

def traj_arc_in_2(t, g):
    e = _ease(t)
    return _shot(g, _arc(g, 70.0, e), _lerp(1.00, 0.72, e),
                 _lerp(g["height"]*0.45, g["height"]*1.45, e),
                 _lerp(0.05, -0.11, e), _lerp(0.10, -0.02, e))

def traj_arc_in_3(t, g):
    e = _ease(t)
    return _shot(g, _arc(g, 70.0, e), _lerp(1.10, 0.69, e),
                 g["height"]*0.95, _lerp(0.16, 0.10, e), 0.0)

def traj_arc_in_4(t, g):
    e = _ease(t)
    return _shot(g, _arc(g, 65.0, e), _lerp(1.20, 0.82, e),
                 _lerp(g["height"]*1.20, g["height"]*0.90, e),
                 _lerp(-0.26, -0.04, e), _lerp(-0.06, 0.04, e))


def traj_truck_1(t, g):
    y0 = math.radians(_end_front(g))
    fx, fy = math.cos(y0), math.sin(y0)
    px, py = _perp(y0)
    s = _dir() * (2.0 * t - 1.0) * g["dist"] * 0.506
    lead = _dir() * (2.0 * t - 1.0) * 0.20
    return {"cam_loc": (g["dist"]*0.75*fx + s*px, g["dist"]*0.75*fy + s*py, g["height"]),
            "lookat_xyz": _lookat(g, y0, side=lead)}

def traj_truck_2(t, g):
    y0 = math.radians(_end_front(g)); px, py = _perp(y0)
    d = g["dist"] * 0.72
    s = _dir() * (1.0 - 2.0*t) * g["dist"] * 0.486
    return {"cam_loc": (d*math.cos(y0) + s*px, d*math.sin(y0) + s*py, g["height"]*0.90),
            "lookat_xyz": _lookat(g, y0, side=_dir()*_lerp(0.15, -0.15, t))}


def traj_arc_in_6(t, g):
    e = _ease(t)
    return _shot(g, _arc(g, 65.0, e), _lerp(1.15, 0.90, e),
                 _lerp(g["height"]*0.55, g["height"]*1.15, e),
                 _lerp(0.28, 0.12, e), 0.0)


def traj_arc_in_5(t, g):
    y0 = math.radians(_end_front(g))
    fx, fy = math.cos(y0), math.sin(y0)
    px, py = _perp(y0)
    d = g["dist"] * (1.0 - 0.30 * t)
    s = (2.0 * t - 1.0) * g["dist"] * 0.561
    return {"cam_loc": (d*fx + s*px, d*fy + s*py, g["height"] * 0.9),
            "lookat_xyz": _lookat(g, y0, side=_lerp(-0.22, -0.02, t))}


def traj_truck_3(t, g):
    y0 = math.radians(_end_front(g)); px, py = _perp(y0)
    d = g["dist"] * 0.68
    s = _dir() * (2.0*t - 1.0) * g["dist"] * 0.459
    return {"cam_loc": (d*math.cos(y0) + s*px, d*math.sin(y0) + s*py, g["height"]*0.85),
            "lookat_xyz": _lookat(g, y0, side=_dir()*_lerp(-0.14, 0.14, t))}


TRAJECTORIES = {
    "orbit_90": traj_orbit_90,
    "orbit_180": traj_orbit_180,
    "orbit_270": traj_orbit_270,
    "orbit_360": traj_orbit_360,
    "helix_up_90": traj_helix_up_90,
    "helix_up_180": traj_helix_up_180,
    "helix_up_270": traj_helix_up_270,
    "helix_up_360": traj_helix_up_360,
    "helix_down_90": traj_helix_down_90,
    "helix_down_180": traj_helix_down_180,
    "helix_down_270": traj_helix_down_270,
    "helix_down_360": traj_helix_down_360,
    "helix_in_90": traj_helix_in_90,
    "helix_in_180": traj_helix_in_180,
    "helix_in_270": traj_helix_in_270,
    "helix_in_360": traj_helix_in_360,
    "arc_up_1": traj_arc_up_1,
    "arc_up_2": traj_arc_up_2,
    "arc_down_1": traj_arc_down_1,
    "arc_down_2": traj_arc_down_2,
    "arc_down_3": traj_arc_down_3,
    "arc_in_1": traj_arc_in_1,
    "arc_in_2": traj_arc_in_2,
    "arc_in_3": traj_arc_in_3,
    "arc_in_4": traj_arc_in_4,
    "arc_in_5": traj_arc_in_5,
    "arc_in_6": traj_arc_in_6,
    "truck_1": traj_truck_1,
    "truck_2": traj_truck_2,
    "truck_3": traj_truck_3,
    "dolly_in": traj_dolly_in,
    "dolly_out": traj_dolly_out,
    "zoom_in": traj_zoom_in,
    "zoom_out": traj_zoom_out,
}

geom = {
    "dist": cam_dist, "height": cam_height, "look_z": look_z,
    "base_lens": CFG["cam_lens"], "orbit_start": CFG["orbit_start_deg"],
    "td": CFG["target_diag"],
}

N, fps = CFG["num_frames"], CFG["fps"]

target.location = (0, 0, look_z)

camera_K = []
camera_RT = []

for f in range(N):
    t_raw = f / max(N - 1, 1)
    t = ease(t_raw, CFG["easing"])

    if CFG["cam_mode"] in TRAJECTORIES:
        globals()["_CUR_T"] = t_raw
        state = TRAJECTORIES[CFG["cam_mode"]](t, geom)
        loc = state["cam_loc"]
        cam.location = (loc[0], loc[1], loc[2])
        cam.data.lens = state.get("cam_lens", CFG["cam_lens"])
        if state.get("lookat_xyz") is not None:
            target.location = state["lookat_xyz"]
        set_object_yaw(state.get("object_yaw", 0.0))
        _roll = state.get("roll_deg")
        con.mute = bool(_roll)
        if _roll:
            from mathutils import Vector, Matrix
            _d = Vector(target.location) - Vector(cam.location)
            _q = _d.to_track_quat('-Z', 'Y')
            cam.rotation_euler = (_q.to_matrix()
                                  @ Matrix.Rotation(math.radians(_roll), 3, 'Z')).to_euler()
    else:
        print(f"WARN unknown cam_mode {CFG['cam_mode']}"); break

    bpy.context.view_layer.update()
    scene.frame_set(f)

    rgb_path = os.path.join(CFG["output_dir"], "frames", f"frame_{f:04d}.png")
    scene.render.filepath = rgb_path
    bpy.ops.render.render(write_still=True)

    sensor_w = cam.data.sensor_width
    f_mm = cam.data.lens
    Wpx, Hpx = scene.render.resolution_x, scene.render.resolution_y
    fx = f_mm / sensor_w * Wpx
    fy = fx
    cx, cy = Wpx/2.0, Hpx/2.0
    camera_K.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    import numpy as _np
    cam_w2c = _np.linalg.inv(_np.array([list(r) for r in cam.matrix_world]))
    camera_RT.append(cam_w2c.tolist())

    print(f"  frame {f:04d}: t={t:.3f} loc=({cam.location.x:.2f},{cam.location.y:.2f},{cam.location.z:.2f}) lens={cam.data.lens:.2f}")

import numpy as np
np.savez(os.path.join(CFG["output_dir"], "cameras.npz"),
    K=np.array(camera_K, dtype=np.float32),
    RT=np.array(camera_RT, dtype=np.float32),
    cam_mode=str(CFG["cam_mode"]),
    n_frames=int(N),
    fps=int(fps),
    image_size=np.array([scene.render.resolution_x, scene.render.resolution_y], dtype=np.int32),
    target_diag=np.float32(CFG["target_diag"]),
    cam_dist_factor=np.float32(CFG["cam_dist_factor"]),
)
print(f"  saved cameras.npz  ({len(camera_K)} frames)")

with open(os.path.join(CFG["output_dir"], "config.json"), "w") as f:
    json.dump(CFG, f, indent=2)

print("=== render_oc DONE ===")

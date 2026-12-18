"""
markings_kit_blend - runs INSIDE Blender (background): builds 'Lekku Markings Kit.blend' from the data written by make_markings_kit.py.

  blender --background --factory-startup --python markings_kit_blend.py -- <kit_data.npz> <out folder>

Every style is one object with two UV maps: 'Markings' (the markings layout, the one painted on: active) and 'Skin' (the lekku colour texture underneath).
All objects share ONE image, 'Lekku Marking.png' (1024 x 4096, black, saved next to the .blend): paint white where the marking goes, on any style, and every
style shows it. The material shows the lekku skin with the marking in a preview colour over it (change the colour in the 'Marking colour' node).
"""
import os, sys
import numpy as np
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
DATA, OUT = argv[0], argv[1]
d = np.load(DATA, allow_pickle=True)
names = list(d["names"]); W, H = 1024, 4096

# a clean scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
for m in list(bpy.data.materials): bpy.data.materials.remove(m)
scene = bpy.context.scene; scene.name = "Lekku Markings"

# the marking picture (a file beside the .blend: Image > Save writes it, the Studio imports it)
os.makedirs(OUT, exist_ok=True)
png = os.path.join(OUT, "Lekku Marking.png")
img = bpy.data.images.new("Lekku Marking", W, H, alpha=False); img.generated_color = (0, 0, 0, 1)
img.filepath_raw = png; img.file_format = "PNG"; img.save(); bpy.data.images.remove(img)
img = bpy.data.images.load(png, check_existing=False); img.name = "Lekku Marking"; img.filepath = "//Lekku Marking.png"
img.colorspace_settings.name = "Non-Color"

skins = {}
for sex in ("female", "male"):
    p = str(d[sex + "_skin"])
    if p and os.path.exists(p):
        im = bpy.data.images.load(p); im.name = sex.capitalize() + " lekku skin"; im.pack(); skins[sex] = im
        for path in ("//" + "_" * 1000, "//%s lekku skin.png" % sex):              # not the path on the computer that made the kit (the filler first: Blender
            im.filepath_raw = path                                                 # keeps the end of a longer old path in the file)
            for pf in im.packed_files: pf.filepath = path


def material(sex):
    m = bpy.data.materials.new("Lekku (%s)" % sex); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = N.new("ShaderNodeBsdfPrincipled"); bsdf.location = (600, 0); bsdf.inputs["Roughness"].default_value = 0.55
    L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    uv_s = N.new("ShaderNodeUVMap"); uv_s.uv_map = "Skin"; uv_s.location = (-700, 200)
    sk = N.new("ShaderNodeTexImage"); sk.location = (-450, 250); sk.label = "Lekku skin (preview only)"
    if sex in skins: sk.image = skins[sex]
    L.new(uv_s.outputs["UV"], sk.inputs["Vector"])
    uv_m = N.new("ShaderNodeUVMap"); uv_m.uv_map = "Markings"; uv_m.location = (-700, -150)
    mk = N.new("ShaderNodeTexImage"); mk.image = img; mk.location = (-450, -100); mk.label = "Lekku Marking (paint on this)"; mk.name = "Lekku Marking"
    L.new(uv_m.outputs["UV"], mk.inputs["Vector"])
    col = N.new("ShaderNodeRGB"); col.location = (-200, -350); col.label = "Marking colour (preview)"; col.name = "Marking colour"; col.outputs[0].default_value = (0.08, 0.03, 0.25, 1)
    bw = N.new("ShaderNodeRGBToBW"); bw.location = (-150, -100); L.new(mk.outputs["Color"], bw.inputs[0])
    mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MIX"; mix.location = (200, 50)
    ins = [i for i in mix.inputs if i.type == "RGBA"]; outs = [o for o in mix.outputs if o.type == "RGBA"]
    L.new(bw.outputs[0], mix.inputs[0]); L.new(sk.outputs["Color"], ins[0]); L.new(col.outputs[0], ins[1]); L.new(outs[0], bsdf.inputs["Base Color"])
    nt.nodes.active = mk; mk.select = True                                # the paint slot: Texture Paint paints the active image node
    return m


mats = {s: material(s) for s in ("female", "male")}
x = 0.0; first = None
for i, name in enumerate(names):
    V = d["V_%d" % i]; T = d["T_%d" % i]; MUV = d["M_%d" % i]; SUV = d["S_%d" % i]; sex = str(d["sex_%d" % i])
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], [tuple(int(k) for k in t) for t in T]); me.update()
    for poly in me.polygons: poly.use_smooth = True
    uvm = me.uv_layers.new(name="Markings"); uvs = me.uv_layers.new(name="Skin")
    corner_m = MUV.reshape(-1, 2); corner_s = SUV.reshape(-1, 2)
    loops_m = np.empty(len(me.loops) * 2, np.float32); loops_s = np.empty(len(me.loops) * 2, np.float32)
    # from_pydata keeps the triangle order and corner order: loop k = corner k
    loops_m[0::2], loops_m[1::2] = corner_m[:, 0], 1.0 - corner_m[:, 1]       # picture rows from the top -> Blender v from the bottom
    loops_s[0::2], loops_s[1::2] = corner_s[:, 0], 1.0 - corner_s[:, 1]
    uvm.data.foreach_set("uv", loops_m); uvs.data.foreach_set("uv", loops_s)
    me.uv_layers.active = uvm; uvm.active_render = True
    try: me.use_mirror_x = True                                             # X symmetry for painting (both lekku at once; untick in the tool settings for one)
    except AttributeError: pass
    me.materials.append(mats[sex])
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob)
    w = float(V[:, 0].max() - V[:, 0].min()); ob.location = (x + w / 2 - float(V[:, 0].max()), 0, 0); x += w + 12.0
    if first is None: first = ob

# README text inside the file
txt = bpy.data.texts.new("READ ME")
txt.write(str(d["readme"]))

# view: material preview, framed; the first style active in texture paint
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type == "VIEW_3D":
            for sp in area.spaces:
                if sp.type == "VIEW_3D": sp.shading.type = "MATERIAL"; sp.clip_end = 5000
ts = scene.tool_settings
try:
    ts.image_paint.mode = "IMAGE"; ts.image_paint.canvas = img                # paint on 'Lekku Marking' through each object's active UV map (Markings)
except Exception: pass
try:
    ts.unified_paint_settings.color = (1, 1, 1); ts.unified_paint_settings.use_unified_color = True
except Exception: pass
for o in bpy.data.objects: o.select_set(False)
bpy.context.view_layer.objects.active = first; first.select_set(True)
for sc in bpy.data.screens:                                                      # file browsers keep the user's Documents folder
    for ar in sc.areas:
        for sp in ar.spaces:
            if sp.type == "FILE_BROWSER" and sp.params is not None: sp.params.directory = b"_" * 1000; sp.params.directory = b"//"
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "Lekku Markings Kit.blend"), compress=True)
print("KIT OK", os.path.join(OUT, "Lekku Markings Kit.blend"), len(names), "styles")

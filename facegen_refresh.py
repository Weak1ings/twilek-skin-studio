#!/usr/bin/env python3
"""
facegen_refresh - give FaceGen heads the CURRENT lekku mesh of the head part their NPC uses (2026-10-16).

A FaceGen head (Creation Kit Ctrl+F4, or a RaceMenu export) holds each hair head part as a copy of its mesh as it was at that time. The lekku meshes are rebuilt
by the tools (texture layout, fixes), and an NPC's lekku may have been switched in the plugin (e.g. Lyn Me / Aayla: original hairline -> BackRegular) without a new
FaceGen. This rebuilds the NIF with the lekku shape (the one using the LynMeLekku textures) replaced by the 'Lekku' shape of the head part's mesh, named after the
head part's EditorID (that is how the engine and HDT-SMP find it). All other shapes are copied unchanged. Refuses NIFs with shader-less shapes (physics colliders:
pynifly would give them a shader - they would show).

  python tools/facegen_refresh.py <plugin.esp> <files root> <FaceGeom folder of that plugin>      (the release build calls refresh_tree())
"""
import ctypes, os, struct, sys, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "twilek_face_tool"))
import esp_patch as E
import numpy as np

NUL = bytes([0])


def _nif():
    import twilek_face_tool as F
    return F.load_pynifly()[0]


def npc_lekku_parts(plugin):
    """{NPC FormID (low 24 bits, own records): (head part EditorID, MODL)} for NPCs whose head parts include a lekku hair part (MODL under Twilek\\)"""
    d = open(plugin, "rb").read(); items = E.parse(d, 0, len(d)); own = len([1 for k, v in E.subs(items[0][2]) if k == b"MAST"])
    def subs(it):
        fl = struct.unpack_from("<I", it[1], 8)[0]; raw = bytes(it[2]); return E.subs(zlib.decompress(raw[4:]) if fl & 0x40000 else raw)
    recs = {E.fid(it[1]): it for it in E.walk_records(items)}
    hdpt = {}
    for f, it in recs.items():
        if bytes(it[1][:4]) != b"HDPT": continue
        S = subs(it); m = next((v.split(NUL)[0].decode("cp1252") for k, v in S if k == b"MODL"), ""); e = next((v.split(NUL)[0].decode("cp1252") for k, v in S if k == b"EDID"), "")
        ml = m.lower(); b = os.path.basename(ml)
        if ml.startswith("twilek\\") and ("\\styles\\" in ml or "\\male\\" in ml or "\\physics\\" in ml or b == "lynmelekku.nif") and "head" not in b and not b.startswith("twivirtual"): hdpt[f] = (e, m)
    out = {}
    for f, it in recs.items():
        if bytes(it[1][:4]) != b"NPC_" or (f >> 24) != own: continue
        parts = [hdpt[struct.unpack("<I", v)[0]] for k, v in subs(it) if k == b"PNAM" and struct.unpack("<I", v)[0] in hdpt]
        if parts: out[f & 0xFFFFFF] = parts[0]
    return out


LEKKU_DIFFUSE = ("lynmelekku.dds", "lynmelekkumale.dds", "lynmelekkuclassic.dds", "lynmelekkumaleclassic.dds", "femalelekku.dds", "malelekku.dds")


def is_lekku(shape):
    """a lekku hair shape (by its diffuse: the build's names, the original-layout ones, the shipped ones - texture_names)"""
    if not shape.shader: return False
    return os.path.basename(str(shape.textures.get("Diffuse", "")).replace("\\", "/")).lower() in LEKKU_DIFFUSE


def hdpt_models(plugin):
    """{head part EditorID: MODL} of the plugin's own head parts"""
    d = open(plugin, "rb").read(); items = E.parse(d, 0, len(d)); out = {}
    for it in E.walk_records(items):
        if bytes(it[1][:4]) != b"HDPT": continue
        fl = struct.unpack_from("<I", it[1], 8)[0]; raw = bytes(it[2]); S = E.subs(zlib.decompress(raw[4:]) if fl & 0x40000 else raw)
        e = next((v.split(NUL)[0].decode("cp1252") for k, v in S if k == b"EDID"), ""); m = next((v.split(NUL)[0].decode("cp1252") for k, v in S if k == b"MODL"), "")
        if e and m: out[e] = m
    return out


def refresh_by_shape(nif, plugins, find_mesh_fn, log=print):
    """a FaceGen head of ANOTHER plugin (a follower package, a RaceMenu export): its lekku shape is named after the head part (EditorID); replace it by that head
    part's current mesh (MODL in one of `plugins`: the main plugin, the physics plugin; find_mesh_fn(MODL) -> path). -> True if changed"""
    shapes = [s for s in _nif()(nif).shapes if is_lekku(s)]
    if not shapes: return False
    if len(shapes) != 1: raise SystemExit("%s: expected one lekku shape, found %s" % (nif, [s.name for s in shapes]))
    models = {}
    for pl in plugins: models.update(hdpt_models(pl))
    edid = shapes[0].name; m = models.get(edid)
    if not m: raise SystemExit("%s: lekku shape %s is not a head part of %s" % (nif, edid, [os.path.basename(p) for p in plugins]))
    mesh = find_mesh_fn(m)
    if not mesh: raise SystemExit("%s: mesh %s of %s not found" % (nif, m, edid))
    return refresh(nif, edid, mesh, log)


def find_mesh(files_root, rel):
    rel = rel.replace("/", "\\").lower()
    for opt in sorted(os.listdir(files_root)):
        for m in ("Meshes", "meshes"):
            p = os.path.join(files_root, opt, m, rel)
            if os.path.exists(p): return p
    return None


def refresh(nif, edid, mesh, log=print):
    """replace the lekku shape of FaceGen `nif` by the 'Lekku' shape of `mesh`, named `edid`. -> True if changed"""
    import twilek_face_tool as F
    NifFile = _nif()
    from pyn.nifconstants import NODEID_NONE
    src = NifFile(nif); types = F.block_types(nif); h = NifFile(mesh); lk = [s for s in h.shapes if s.name == "Lekku"]
    if not lk: raise SystemExit("%s has no 'Lekku' shape" % mesh)
    lk = lk[0]
    old = [s for s in src.shapes if is_lekku(s)]
    if len(old) != 1: raise SystemExit("%s: expected one lekku shape, found %s" % (nif, [s.name for s in old]))
    old = old[0]
    if old.name == edid and len(old.verts) == len(lk.verts) and np.allclose(np.array(old.verts), np.array(lk.verts), atol=1e-4) and np.allclose(np.array(old.uvs), np.array(lk.uvs), atol=1e-6): return False
    bare = {s.name for s in src.shapes if s.properties.shaderPropertyID == NODEID_NONE}          # colliders: pyNifly gives every new shape a shader; stripped again after saving (nif_strip)
    tmp = nif + ".refresh.nif"; dst = NifFile(); dst.initialize("SKYRIMSE", tmp, root_type=src.root.blockname, root_name=src.rootName); dst.root.flags = src.root.flags
    for sh in src.shapes:
        rep = sh is old or sh.name == old.name; gs, gn = (lk, h) if rep else (sh, src)
        verts = [tuple(map(float, v)) for v in gs.verts]; tris = [tuple(int(i) for i in t) for t in gs.tris]; uvs = [tuple(map(float, u)) for u in gs.uvs]
        nrm = [tuple(map(float, n)) for n in (gs.normals or [])] or None
        pr = type(sh.properties).from_buffer_copy(sh.properties); pr.shaderPropertyID = pr.alphaPropertyID = pr.skinInstanceID = pr.collisionID = NODEID_NONE; pr.controllerID = NODEID_NONE; pr.extraDataCount = 0
        new = dst.createShapeFromData(edid if rep else sh.name, verts, tris, uvs, nrm, props=pr, parent=dst.root); new.flags = sh.flags; new.properties.vertexDesc = sh.properties.vertexDesc
        if gs.colors: new.set_colors(gs.colors)
        tex = {} if sh.name in bare else dict(sh.shader.textures)
        if rep:                                                                               # the head part mesh's own textures (the FaceGen copy may carry Classic ones)
            tex = {k: v for k, v in dict(gs.shader.textures).items() if v}
        for slot, path in tex.items():
            if slot in F.RAW_SLOT and path: new.set_texture(slot, path)
        if rep or sh.name not in bare:
            shp = (gs if rep else sh).shader.properties
            newp = new.shader.properties; keep = {k: getattr(newp, k) for k in ('nameID', 'controllerID', 'textureSetID', 'extraDataCount', 'bufSize', 'bufType')}
            ctypes.memmove(ctypes.addressof(newp), ctypes.addressof(shp), ctypes.sizeof(shp))
            for k, v in keep.items(): setattr(newp, k, v)
            newp.rootMaterialNameID = NODEID_NONE; new.shader.name = (gs if rep else sh).shader.name or ''; new.save_shader_attributes()
        if sh.has_alpha_property and not rep:
            new.has_alpha_property = True; a = new.alpha_property; a.properties.flags = sh.alpha_property.properties.flags; a.properties.threshold = sh.alpha_property.properties.threshold; new.save_alpha_property()
        new.skin(); new.transform = gs.transform; new.set_global_to_skin(gs.global_to_skin)
        bones = [b for b, vw in gs.bone_weights.items() if vw]
        for b in bones: new.add_bone(b, gn.nodes[b].transform if b in gn.nodes else None)
        for b in bones: new.set_skin_to_bone_xform(b, gs.get_shape_skin_to_bone(b))
        for b in bones: new.setShapeWeights(b, gs.bone_weights[b])
        if gs.partitions: new.set_partitions(gs.partitions, gs.partition_tris)
        st = F.block_types(mesh) if rep else types
        if st[(gs.properties.skinInstanceID)] == "NiSkinInstance": new.demote_skin_instance()
    dst.save()
    if bare: from nif_strip import strip_shaders; strip_shaders(tmp, names=bare)
    chk = {s.name: (len(s.verts), len(s.tris), s.properties.shaderPropertyID != NODEID_NONE) for s in NifFile(tmp).shapes}
    for sh in src.shapes:
        nm = edid if sh.name == old.name else sh.name; g = lk if sh.name == old.name else sh
        if chk.get(nm) != (len(g.verts), len(g.tris), nm not in bare): os.remove(tmp); raise SystemExit("facegen_refresh: %s came out %s" % (nm, chk.get(nm)))
    os.replace(tmp, nif); log("  %s: %s (%d verts) -> %s (%d verts, current mesh)" % (os.path.basename(nif), old.name, len(old.verts), edid, len(lk.verts)))
    return True


def replace_geometry(nif, shape_name, geo, log=print):
    """rebuild `nif` with shape `shape_name` given new geometry (vertex count may change): geo = dict(verts, tris, uvs, normals, colors (or None),
    weights {bone: [(vertex, weight)]}, partition_tris (or None), textures {slot: path} (optional overrides)). Its skin bones / transforms, shader and the other shapes
    are kept. Shader-less shapes (colliders) stay shader-less."""
    import twilek_face_tool as F
    NifFile = _nif()
    from pyn.nifconstants import NODEID_NONE
    src = NifFile(nif); types = F.block_types(nif)
    bare = {s.name for s in src.shapes if s.properties.shaderPropertyID == NODEID_NONE}          # colliders: pyNifly gives every new shape a shader; stripped again after saving (nif_strip)
    tmp = nif + ".rebuild.nif"; dst = NifFile(); dst.initialize("SKYRIMSE", tmp, root_type=src.root.blockname, root_name=src.rootName); dst.root.flags = src.root.flags
    for sh in src.shapes:
        rep = sh.name == shape_name
        verts = geo["verts"] if rep else sh.verts; tris = geo["tris"] if rep else sh.tris; uvs = geo["uvs"] if rep else sh.uvs; nrm = geo["normals"] if rep else sh.normals; nrm = [] if nrm is None else list(nrm)
        pr = type(sh.properties).from_buffer_copy(sh.properties); pr.shaderPropertyID = pr.alphaPropertyID = pr.skinInstanceID = pr.collisionID = NODEID_NONE; pr.controllerID = NODEID_NONE; pr.extraDataCount = 0
        new = dst.createShapeFromData(sh.name, [tuple(map(float, v)) for v in verts], [tuple(int(i) for i in t) for t in tris], [tuple(map(float, u)) for u in uvs],
                                      [tuple(map(float, n)) for n in nrm] or None, props=pr, parent=dst.root); new.flags = sh.flags; new.properties.vertexDesc = sh.properties.vertexDesc
        col = geo.get("colors") if rep else sh.colors
        if col is not None and len(col): new.set_colors([tuple(map(float, c)) for c in col])
        if sh.name not in bare:
            tex = dict(sh.shader.textures)
            if rep and geo.get("textures"): tex.update(geo["textures"])
            for slot, path in tex.items():
                if slot in F.RAW_SLOT and path: new.set_texture(slot, path)
            newp = new.shader.properties; keep = {k: getattr(newp, k) for k in ('nameID', 'controllerID', 'textureSetID', 'extraDataCount', 'bufSize', 'bufType')}
            ctypes.memmove(ctypes.addressof(newp), ctypes.addressof(sh.shader.properties), ctypes.sizeof(sh.shader.properties))
            for k, v in keep.items(): setattr(newp, k, v)
            newp.rootMaterialNameID = NODEID_NONE; new.shader.name = sh.shader.name or ''; new.save_shader_attributes()
        if sh.has_alpha_property:
            new.has_alpha_property = True; a = new.alpha_property; a.properties.flags = sh.alpha_property.properties.flags; a.properties.threshold = sh.alpha_property.properties.threshold; new.save_alpha_property()
        new.skin(); new.transform = sh.transform; new.set_global_to_skin(sh.global_to_skin)
        W = geo["weights"] if rep else sh.bone_weights; bones = [b for b, vw in W.items() if vw]
        for b in bones: new.add_bone(b, src.nodes[b].transform if b in src.nodes else None)
        for b in bones: new.set_skin_to_bone_xform(b, sh.get_shape_skin_to_bone(b))
        for b in bones: new.setShapeWeights(b, W[b])
        if sh.partitions: new.set_partitions(sh.partitions, (geo.get("partition_tris") if rep else sh.partition_tris))
        if types[sh.properties.skinInstanceID] == "NiSkinInstance": new.demote_skin_instance()
    dst.save()
    if bare: from nif_strip import strip_shaders; strip_shaders(tmp, names=bare)
    chk = {s.name: (len(s.verts), len(s.tris)) for s in NifFile(tmp).shapes}
    for sh in src.shapes:
        want = (len(geo["verts"]), len(geo["tris"])) if sh.name == shape_name else (len(sh.verts), len(sh.tris))
        if chk.get(sh.name) != want: os.remove(tmp); raise SystemExit("replace_geometry: %s came out %s, expected %s" % (sh.name, chk.get(sh.name), want))
    os.replace(tmp, nif); return True


def refresh_tree(plugin, files_root, facegeom_dirs, log=print):
    parts = npc_lekku_parts(plugin); n = 0
    for d in facegeom_dirs:
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if not f.lower().endswith(".nif"): continue
            try: lo = int(os.path.splitext(f)[0], 16) & 0xFFFFFF
            except ValueError: continue
            if lo not in parts: continue
            e, m = parts[lo]; mesh = find_mesh(files_root, m)
            if not mesh: log("  %s: mesh of %s not found (%s)" % (f, e, m)); continue
            n += refresh(os.path.join(d, f), e, mesh, log)
    return n


if __name__ == "__main__":
    print(refresh_tree(sys.argv[1], sys.argv[2], sys.argv[3:]))

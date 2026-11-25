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


NODE_TYPES = ('NiNode', 'BSFaceGenNiNode', 'BSFadeNode', 'BSOrderedNode', 'BSValueNode', 'NiBillboardNode', 'BSLeafAnimNode', 'BSMultiBoundNode')


def _copy_nodes(src, dst, drop=()):
    """every NiNode of `src` rebuilt in `dst` under its own parent (name, transform, flags), before any shape: a FaceGen head keeps its shapes under the NiNode
    'BSFaceGenNiNodeSkinned' and its physics bones chained under their parent bones. Rebuilt flat under the root, the engine crashed loading the head
    (QueuedHead, 2026-10-18). drop: names of nodes not to copy (the bones only the replaced shape used; still made if a kept node hangs under one). -> {name: dst node}"""
    made = {}
    def make(nd):
        if nd is None or nd.id == src.root.id: return dst.root
        if nd.name not in made:
            up = make(nd.parent); new = dst.add_node(nd.name, nd.transform, parent=up); new.flags = nd.flags; made[nd.name] = new
        return made[nd.name]
    for nd in list(src.nodes.values()):
        if nd.blockname in NODE_TYPES and nd.name not in drop: make(nd)                    # src.nodes also lists the shapes: those are rebuilt as shapes
    from pyn.pynifly import NiStringExtraData
    for nd in [src.rootNode] + [nd for nd in src.nodes.values() if nd.blockname in NODE_TYPES and nd.id != src.root.id and nd.name in made]:   # string extra data (the CK's SMP link on the root; a named root is also in src.nodes: once)
        to = dst.rootNode if nd.id == src.root.id else made[nd.name]
        for e in nd.extra_data():
            if type(e).__name__ == "NiStringExtraData": NiStringExtraData.New(dst, name=e.name, string_value=e.string_data, parent=to)
    return made


def _bone_xf(name, mesh):
    """the transform for a bone node the FaceGen head does not have yet: a skeleton bone (NPC ...) like the Creation Kit writes them - the position only, identity
    rotation (a bind rotation there gave Oola the brown face, 2026-10-21); other bones (physics) as in the mesh"""
    nd = mesh.nodes.get(name)
    if nd is None: return None
    if not name.startswith("NPC "): return nd.transform
    from pyn.structs import TransformBuf
    t = TransformBuf(); t.set_identity(); t.translation = nd.transform.translation; return t


def _parent_in(src, made, dst, sh):
    nd = sh.parent
    return dst.root if nd is None or nd.id == src.root.id else made[nd.name]


def _same_parents(src, tmp, renamed={}, made=None, new_bones=()):
    """the rebuilt `tmp` has the node tree of `src` (parents, transforms, flags, string extra data) and every shape under the same parent. made: the copied nodes
    (_copy_nodes; default all); the only other nodes allowed are `new_bones` (bones of the new shape), and no node name twice"""
    import numpy as np, collections
    out = _nif()(tmp)
    def tree(n): return {nm: ((nd.parent.name if nd.parent else None), nd.blockname, nd.flags, np.round(np.asarray(nd.transform.translation[:], float), 4).tolist(),
                              round(nd.transform.scale, 4), np.round(np.array([list(r) for r in nd.transform.rotation], float), 4).tolist()) for nm, nd in n.nodes.items() if nd.blockname in NODE_TYPES}
    kept = lambda nm: made is None or nm in made
    def sd(n, all_): return sorted((nd.name, e.name, e.string_data) for nd in [n.rootNode] + list(n.nodes.values()) if nd.id == n.root.id or all_ or kept(nd.name) for e in nd.extra_data() if type(e).__name__ == "NiStringExtraData")
    a, b = tree(src), tree(out); bad = sorted(k for k in a if kept(k) and a[k] != b.get(k)) + (["string extra data"] if sd(src, False) != sd(out, True) else [])
    shp = {s.name: (s.parent.name if s.parent else None) for s in out.shapes}
    bad += ["shape " + renamed.get(sh.name, sh.name) for sh in src.shapes if shp.get(renamed.get(sh.name, sh.name)) != (sh.parent.name if sh.parent else None)]
    cnt = lambda p: collections.Counter(nm for t, nm in block_names(p) if t in NODE_TYPES)
    cs, co = cnt(src.filepath), cnt(tmp)
    want = collections.Counter({nm: c for nm, c in cs.items() if nm == src.rootName or kept(nm)}); want.update({nm: 1 for nm in new_bones if nm not in want})
    if co != want: bad.append("node blocks: missing %s, extra %s" % (sorted((want - co).elements())[:6], sorted((co - want).elements())[:6]))
    if bad: os.remove(tmp); raise SystemExit("facegen_refresh: %s came out with a different node tree: %s" % (os.path.basename(tmp), bad[:8]))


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
    drop = {b for b in set(old.bone_names) - {b for s in src.shapes if s is not old for b in s.bone_names}   # bones only the old lekku used (a RaceMenu export: FSMP's renamed physics bones); the new lekku brings its own
            if not b.startswith("NPC ")}                         # skeleton bones stay as the head has them (identity rotation): recreated from the lekku mesh they got its bind rotation -> Oola's brown face, 2026-10-21
    new_b = {b for b, vw in lk.bone_weights.items() if vw}; drop -= new_b                        # bones the NEW lekku uses too (its physics chain, same names) stay as the head has them: dropped and
    made = _copy_nodes(src, dst, drop)                                                           # recreated they came out flat under the root -> Vayne's brown face, 2026-10-26
    def chain(b):                                                                               # a bone the head does not have yet: under its parent as in the mesh (parents first)
        if b in made or b not in h.nodes: return made.get(b, dst.root)
        par = h.nodes[b].parent; up = dst.root if par is None or par.id == h.root.id else chain(par.name)
        made[b] = dst.add_node(b, _bone_xf(b, h), parent=up); return made[b]
    for b in sorted(new_b): chain(b)
    for sh in src.shapes:
        rep = sh is old or sh.name == old.name; gs, gn = (lk, h) if rep else (sh, src)
        verts = [tuple(map(float, v)) for v in gs.verts]; tris = [tuple(int(i) for i in t) for t in gs.tris]; uvs = [tuple(map(float, u)) for u in gs.uvs]
        nrm = [tuple(map(float, n)) for n in (gs.normals or [])] or None
        if not int(gs.properties.vertexDesc) & 0x8: nrm = None                                   # no normals in the source (colliders): none added
        pr = type(sh.properties).from_buffer_copy(sh.properties); pr.shaderPropertyID = pr.alphaPropertyID = pr.skinInstanceID = pr.collisionID = NODEID_NONE; pr.controllerID = NODEID_NONE; pr.extraDataCount = 0
        new = dst.createShapeFromData(edid if rep else sh.name, verts, tris, uvs, nrm, props=pr, parent=_parent_in(src, made, dst, sh)); new.flags = sh.flags; new.properties.vertexDesc = sh.properties.vertexDesc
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
            if rep and sh.shader.properties.Shader_Type == 5:                                  # the FaceGen's skin-tint part carries the NPC's skin tone (written by the CK / RaceMenu); the mesh has white
                newp.Shader_Type = 5; newp.skinTintColor[:] = list(sh.shader.properties.skinTintColor)     # (2026-10-19: lost -> untinted tan lekku on Sofia)
            newp.rootMaterialNameID = NODEID_NONE; new.shader.name = (gs if rep else sh).shader.name or ''; new.save_shader_attributes()
        if sh.has_alpha_property and not rep:
            new.has_alpha_property = True; a = new.alpha_property; a.properties.flags = sh.alpha_property.properties.flags; a.properties.threshold = sh.alpha_property.properties.threshold; new.save_alpha_property()
        new.skin(); new.transform = gs.transform; new.set_global_to_skin(gs.global_to_skin)
        bones = [b for b, vw in gs.bone_weights.items() if vw]
        for b in bones: new.add_bone(b, made[b].transform if b in made else (_bone_xf(b, gn) if rep else (gn.nodes[b].transform if b in gn.nodes else None)))
        for b in bones: new.set_skin_to_bone_xform(b, gs.get_shape_skin_to_bone(b))
        for b in bones: new.setShapeWeights(b, gs.bone_weights[b])
        if gs.partitions: new.set_partitions(gs.partitions, gs.partition_tris)
        st = F.block_types(mesh) if rep else types
        if st[(gs.properties.skinInstanceID)] == "NiSkinInstance": new.demote_skin_instance()
        if not rep:
            from pyn.pynifly import NiStringExtraData
            for e in sh.extra_data():                                                        # the shape's own string extra data (a collider's BODYTRI link)
                if type(e).__name__ == "NiStringExtraData": NiStringExtraData.New(dst, name=e.name, string_value=e.string_data, parent=new)
    dst.save()
    if bare: from nif_strip import strip_shaders; strip_shaders(tmp, names=bare); NifFile(tmp).save()      # re-saved: nifly deletes the unhooked shader blocks
    _same_parents(src, tmp, {old.name: edid}, made, [b for b, vw in lk.bone_weights.items() if vw])
    outn = NifFile(tmp).nodes; pn = lambda nd, f: None if nd.parent is None or nd.parent.id == f.root.id else nd.parent.name
    flat = [b for b in new_b if b in h.nodes and b in outn and pn(outn[b], NifFile(tmp)) != pn(h.nodes[b], h) and pn(h.nodes[b], h) in outn]
    if flat: os.remove(tmp); raise SystemExit("facegen_refresh: %s: bones not under their parent as in the mesh: %s" % (os.path.basename(nif), sorted(flat)[:6]))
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
    made = _copy_nodes(src, dst)
    for sh in src.shapes:
        rep = sh.name == shape_name
        verts = geo["verts"] if rep else sh.verts; tris = geo["tris"] if rep else sh.tris; uvs = geo["uvs"] if rep else sh.uvs; nrm = geo["normals"] if rep else sh.normals; nrm = [] if nrm is None else list(nrm)
        if not rep and not int(sh.properties.vertexDesc) & 0x8: nrm = []                       # no normals in the source (colliders): none added
        pr = type(sh.properties).from_buffer_copy(sh.properties); pr.shaderPropertyID = pr.alphaPropertyID = pr.skinInstanceID = pr.collisionID = NODEID_NONE; pr.controllerID = NODEID_NONE; pr.extraDataCount = 0
        new = dst.createShapeFromData(sh.name, [tuple(map(float, v)) for v in verts], [tuple(int(i) for i in t) for t in tris], [tuple(map(float, u)) for u in uvs],
                                      [tuple(map(float, n)) for n in nrm] or None, props=pr, parent=_parent_in(src, made, dst, sh)); new.flags = sh.flags; new.properties.vertexDesc = sh.properties.vertexDesc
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
        from pyn.pynifly import NiStringExtraData
        for e in sh.extra_data():                                                            # the shape's own string extra data (a collider's BODYTRI link)
            if type(e).__name__ == "NiStringExtraData": NiStringExtraData.New(dst, name=e.name, string_value=e.string_data, parent=new)
    dst.save()
    if bare: from nif_strip import strip_shaders; strip_shaders(tmp, names=bare); NifFile(tmp).save()      # re-saved: nifly deletes the unhooked shader blocks
    _same_parents(src, tmp)
    chk = {s.name: (len(s.verts), len(s.tris)) for s in NifFile(tmp).shapes}
    for sh in src.shapes:
        want = (len(geo["verts"]), len(geo["tris"])) if sh.name == shape_name else (len(sh.verts), len(sh.tris))
        if chk.get(sh.name) != want: os.remove(tmp); raise SystemExit("replace_geometry: %s came out %s, expected %s" % (sh.name, chk.get(sh.name), want))
    os.replace(tmp, nif); return True


def block_names(path):
    """[(block type, name)] of every node and shape block, read from the file itself (pyNifly finds nodes by name, so it cannot show two blocks of one name)"""
    d = open(path, "rb").read(); p = d.index(b"\n") + 1 + 5                                    # header line, version, endian
    uver, nblocks, uver2 = struct.unpack_from("<III", d, p); p += 12
    for _ in range(3): p += 1 + d[p]
    ntypes, = struct.unpack_from("<H", d, p); p += 2; types = []
    for _ in range(ntypes): n, = struct.unpack_from("<I", d, p); p += 4; types.append(d[p:p + n].decode()); p += n
    tidx = struct.unpack_from("<%dH" % nblocks, d, p); p += 2 * nblocks
    sizes = struct.unpack_from("<%dI" % nblocks, d, p); p += 4 * nblocks
    nstr, _ = struct.unpack_from("<II", d, p); p += 8; strings = []
    for _ in range(nstr): n, = struct.unpack_from("<I", d, p); p += 4; strings.append(d[p:p + n].decode("latin1")); p += n
    ngroups, = struct.unpack_from("<I", d, p); p += 4 + 4 * ngroups; out = []
    for i in range(nblocks):
        t = types[tidx[i]]
        if t in NODE_TYPES or t in ("BSTriShape", "BSDynamicTriShape", "BSSubIndexTriShape"):
            ni, = struct.unpack_from("<i", d, p); out.append((t, strings[ni] if 0 <= ni < len(strings) else ""))
        p += sizes[i]
    return out


def facegen_problems(root):
    """FaceGen heads under `root` (any FaceGeom folder) that would not load: the shapes must hang under the NiNode 'BSFaceGenNiNodeSkinned' (as the Creation Kit
    and RaceMenu write them). Without it the engine crashed loading the head (2026-10-18). No NiNode may carry a shape's name. -> list of problems"""
    bad = []
    for dp, dn, fs in os.walk(root):
        if os.path.basename(os.path.dirname(dp)).lower() != "facegeom": continue
        for f in fs:
            if not f.lower().endswith(".nif"): continue
            p = os.path.join(dp, f); n = _nif()(p)
            wrong = [s.name for s in n.shapes if not s.parent or s.parent.name != "BSFaceGenNiNodeSkinned"]
            if wrong: bad.append("%s: %s not under BSFaceGenNiNodeSkinned" % (os.path.relpath(p, root), wrong))
            for sh in [s for s in n.shapes if is_lekku(s)]:                                    # the lekku: skin tint with the NPC's tone (white = lost, 2026-10-19)
                pr = sh.shader.properties
                if pr.Shader_Type != 5 or all(abs(x - 1.0) < 1e-4 for x in pr.skinTintColor): bad.append("%s: lekku %s untinted (shader type %d, tint %s)" % (os.path.relpath(p, root), sh.name, pr.Shader_Type, [round(x, 3) for x in pr.skinTintColor]))
            shapes = {sh.name for sh in n.shapes}; twins = [nm for t, nm in block_names(p) if t in NODE_TYPES and nm in shapes]
            if twins: bad.append("%s: NiNode(s) named like a shape: %s" % (os.path.relpath(p, root), twins))
    return bad


def lekku_vs_release(root, main_zip):
    """FaceGen heads under `root` whose lekku shape is not the mesh of its head part in the main release zip `main_zip` (same vertices and UVs): a head made from
    an older build carries the old lekku layout, which shows as black stripes with the new textures (2026-10-19). -> list of problems"""
    import tempfile, zipfile
    z = zipfile.ZipFile(main_zip); names = {n.lower(): n for n in z.namelist()}; tmp = tempfile.mkdtemp(); models = {}
    for n in z.namelist():
        if n.lower().endswith(("/weak1ing's twi'lek race.esp", "/weak1ing's twi'lek lekku physics.esp")): models.update(hdpt_models(z.extract(n, tmp)))
    meshes = {}; bad = []
    def mesh(rel):
        if rel not in meshes:
            hit = [n for low, n in names.items() if low.endswith("/meshes/" + rel.lower().replace("\\", "/"))]
            meshes[rel] = [s for s in _nif()(z.extract(hit[0], tmp)).shapes if s.name == "Lekku"][0] if hit else None
        return meshes[rel]
    for dp, dn, fs in os.walk(root):
        if os.path.basename(os.path.dirname(dp)).lower() != "facegeom": continue
        for f in fs:
            if not f.lower().endswith(".nif"): continue
            p = os.path.join(dp, f)
            for sh in [s for s in _nif()(p).shapes if is_lekku(s)]:
                m = models.get(sh.name); lk = mesh(m) if m else None
                if lk is None: bad.append("%s: %s has no mesh in %s" % (os.path.relpath(p, root), sh.name, os.path.basename(main_zip))); continue
                if len(sh.verts) != len(lk.verts) or not np.allclose(np.array(sh.uvs), np.array(lk.uvs), atol=1e-5):
                    bad.append("%s: %s (%d verts) is not the release's %s (%d verts)" % (os.path.relpath(p, root), sh.name, len(sh.verts), m, len(lk.verts)))
    return bad


MARK_LAYERS = 3                                                               # the Lekku Markings component's layers per hair part (<hair>_Mk1..3)


def add_marking_layers(nif, models, find_mesh_fn, log=print):
    """the Lekku Markings component adds extra head parts <hair>_Mk1..3 (the layer NIF Twilek\\Markings\\<style>, shape 'LekkuMarking') to every lekku hair part.
    A FaceGen head must hold a shape for every head part the NPC has, or the engine drops it and builds the head at runtime: the brown face every follower
    showed once the component was installed (11-13). A RaceMenu export made with the component has them (the Splotchy test). This adds the three layer
    shapes to `nif` (its lekku shape is named after the hair part), each a copy of the layer NIF's shape with its default texture (transparent), skinned like
    it; everything else is copied unchanged. models: {head part EditorID: MODL} of the markings plugins; find_mesh_fn(MODL) -> path.
    -> True if changed (False: no lekku, the hair part has no layers, or the layers are there already and match)"""
    import twilek_face_tool as F
    NifFile = _nif()
    from pyn.nifconstants import NODEID_NONE
    src = NifFile(nif); lk_old = [s for s in src.shapes if is_lekku(s)]
    if not lk_old: return False
    if len(lk_old) != 1: raise SystemExit("%s: expected one lekku shape, found %s" % (nif, [s.name for s in lk_old]))
    edid = lk_old[0].name; names = ["%s_Mk%d" % (edid, i) for i in range(1, MARK_LAYERS + 1)]
    if names[0] not in models: return False
    mesh = find_mesh_fn(models[names[0]])
    if not mesh: raise SystemExit("%s: layer mesh %s of %s not found" % (nif, models[names[0]], names[0]))
    h = NifFile(mesh); ly = [s for s in h.shapes if s.name == "LekkuMarking"]
    if not ly: raise SystemExit("%s has no 'LekkuMarking' shape" % mesh)
    ly = ly[0]; have = {s.name: s for s in src.shapes}
    if all(n in have and len(have[n].verts) == len(ly.verts) and np.allclose(np.array(have[n].uvs), np.array(ly.uvs), atol=1e-6)
           and np.allclose(np.array(have[n].verts), np.array(ly.verts), atol=1e-4) and have[n].shader.properties.Shader_Flags_1 == ly.shader.properties.Shader_Flags_1
           for n in names): return False          # (positions: the layer lift went to 0, 11-23; flags: decal flags dropped, 11-24)
    types = F.block_types(nif); keep = [sh for sh in src.shapes if sh.name not in names]          # earlier layer shapes are replaced
    bare = {s.name for s in keep if s.properties.shaderPropertyID == NODEID_NONE}
    tmp = nif + ".marks.nif"; dst = NifFile(); dst.initialize("SKYRIMSE", tmp, root_type=src.root.blockname, root_name=src.rootName); dst.root.flags = src.root.flags
    made = _copy_nodes(src, dst)
    new_b = {b for b, vw in ly.bone_weights.items() if vw}
    def chain(b):                                                                               # a bone the head does not have: under its parent as in the layer mesh
        if b in made or b not in h.nodes: return made.get(b, dst.root)
        par = h.nodes[b].parent; up = dst.root if par is None or par.id == h.root.id else chain(par.name)
        made[b] = dst.add_node(b, _bone_xf(b, h), parent=up); return made[b]
    for b in sorted(new_b): chain(b)
    parent_of = {}
    def copy(gs, gn, name, parent, fresh):
        verts = [tuple(map(float, v)) for v in gs.verts]; tris = [tuple(int(i) for i in t) for t in gs.tris]; uvs = [tuple(map(float, u)) for u in gs.uvs]
        nrm = [tuple(map(float, n)) for n in (gs.normals or [])] or None
        if not int(gs.properties.vertexDesc) & 0x8: nrm = None
        pr = type(gs.properties).from_buffer_copy(gs.properties); pr.shaderPropertyID = pr.alphaPropertyID = pr.skinInstanceID = pr.collisionID = NODEID_NONE; pr.controllerID = NODEID_NONE; pr.extraDataCount = 0
        new = dst.createShapeFromData(name, verts, tris, uvs, nrm, props=pr, parent=parent); new.flags = gs.flags; new.properties.vertexDesc = gs.properties.vertexDesc
        if gs.colors: new.set_colors(gs.colors)
        if fresh or gs.name not in bare:
            for slot, path in dict(gs.shader.textures).items():
                if slot in F.RAW_SLOT and path: new.set_texture(slot, path)
            shp = gs.shader.properties; newp = new.shader.properties; kp = {k: getattr(newp, k) for k in ('nameID', 'controllerID', 'textureSetID', 'extraDataCount', 'bufSize', 'bufType')}
            ctypes.memmove(ctypes.addressof(newp), ctypes.addressof(shp), ctypes.sizeof(shp))
            for k, v in kp.items(): setattr(newp, k, v)
            newp.rootMaterialNameID = NODEID_NONE; new.shader.name = gs.shader.name or ''; new.save_shader_attributes()
        if gs.has_alpha_property:
            new.has_alpha_property = True; a = new.alpha_property; a.properties.flags = gs.alpha_property.properties.flags; a.properties.threshold = gs.alpha_property.properties.threshold; new.save_alpha_property()
        new.skin(); new.transform = gs.transform; new.set_global_to_skin(gs.global_to_skin)
        bones = [b for b, vw in gs.bone_weights.items() if vw]
        for b in bones: new.add_bone(b, made[b].transform if b in made else (_bone_xf(b, gn) if fresh else (gn.nodes[b].transform if b in gn.nodes else None)))
        for b in bones: new.set_skin_to_bone_xform(b, gs.get_shape_skin_to_bone(b))
        for b in bones: new.setShapeWeights(b, gs.bone_weights[b])
        if gs.partitions: new.set_partitions(gs.partitions, gs.partition_tris)
        st = F.block_types(mesh) if fresh else types
        if st[gs.properties.skinInstanceID] == "NiSkinInstance": new.demote_skin_instance()
        if not fresh:
            from pyn.pynifly import NiStringExtraData
            for e in gs.extra_data():
                if type(e).__name__ == "NiStringExtraData": NiStringExtraData.New(dst, name=e.name, string_value=e.string_data, parent=new)
    for sh in keep:
        copy(sh, src, sh.name, _parent_in(src, made, dst, sh), False)
        if sh.name == edid:                                                                     # the layers right after their lekku, in the lekku's node (BSFaceGenNiNodeSkinned)
            for n in names: copy(ly, h, n, _parent_in(src, made, dst, sh), True)
    dst.save()
    if bare: from nif_strip import strip_shaders; strip_shaders(tmp, names=bare); NifFile(tmp).save()
    out = NifFile(tmp); chk = {s.name: (len(s.verts), len(s.tris), s.properties.shaderPropertyID != NODEID_NONE, s.parent.name if s.parent else None) for s in out.shapes}
    want = {sh.name: (len(sh.verts), len(sh.tris), sh.name not in bare, sh.parent.name if sh.parent else None) for sh in keep}
    want.update({n: (len(ly.verts), len(ly.tris), True, lk_old[0].parent.name if lk_old[0].parent else None) for n in names})
    if chk != want: os.remove(tmp); raise SystemExit("add_marking_layers: %s came out wrong: %s" % (os.path.basename(nif), sorted(set(chk.items()) ^ set(want.items()))[:6]))
    pn = lambda nd, f: None if nd.parent is None or nd.parent.id == f.root.id else nd.parent.name
    flat = [b for b in new_b if b in h.nodes and b in out.nodes and pn(out.nodes[b], out) != pn(h.nodes[b], h) and pn(h.nodes[b], h) in out.nodes and b not in src.nodes]
    if flat: os.remove(tmp); raise SystemExit("add_marking_layers: %s: bones not under their parent as in the layer mesh: %s" % (os.path.basename(nif), sorted(flat)[:6]))
    if any(b not in src.nodes for b in new_b): log("  %s: new bones from the layer mesh: %s" % (os.path.basename(nif), sorted(b for b in new_b if b not in src.nodes)[:8]))
    os.replace(tmp, nif); log("  %s: + %s (%d verts each, %s)" % (os.path.basename(nif), ", ".join(names), len(ly.verts), os.path.basename(mesh)))
    return True


def marking_layers_tree(root, markings_plugins, find_mesh_fn, log=print):
    """add_marking_layers on every FaceGen head under `root` (any FaceGeom folder). -> number changed"""
    models = {}
    for pl in markings_plugins: models.update(hdpt_models(pl))
    n = 0
    for dp, dn, fs in os.walk(root):
        if os.path.basename(os.path.dirname(dp)).lower() != "facegeom": continue
        for f in sorted(fs):
            if f.lower().endswith(".nif"): n += add_marking_layers(os.path.join(dp, f), models, find_mesh_fn, log)
    return n


def marking_problems(root, markings_plugins):
    """FaceGen heads under `root` whose lekku hair part has layer head parts in `markings_plugins` but the head lacks the layer shapes (brown face) -> list"""
    models = {}
    for pl in markings_plugins: models.update(hdpt_models(pl))
    bad = []
    for dp, dn, fs in os.walk(root):
        if os.path.basename(os.path.dirname(dp)).lower() != "facegeom": continue
        for f in fs:
            if not f.lower().endswith(".nif"): continue
            n = _nif()(os.path.join(dp, f)); names = {s.name for s in n.shapes}
            for sh in [s for s in n.shapes if is_lekku(s)]:
                want = ["%s_Mk%d" % (sh.name, i) for i in range(1, MARK_LAYERS + 1)]
                if want[0] in models and not all(w in names for w in want): bad.append("%s: no marking layers for %s" % (os.path.relpath(os.path.join(dp, f), root), sh.name))
    return bad


def marking_layers_from_zip(root, main_zip, log=print):
    """marking_layers_tree for a follower package: the race / physics plugins and the layer meshes from the main release zip it ships with. -> (changed, problems)"""
    import tempfile, zipfile
    z = zipfile.ZipFile(main_zip); tmp = tempfile.mkdtemp(); names = {n.lower(): n for n in z.namelist()}
    pls = [z.extract(n, tmp) for n in z.namelist() if n.lower().endswith(("/weak1ing's twi'lek race.esp", "/weak1ing's twi'lek lekku physics.esp"))]
    def find(rel):
        hit = [n for low, n in names.items() if low.endswith("/meshes/" + rel.lower().replace("\\", "/"))]
        return z.extract(hit[0], tmp) if hit else None
    n = marking_layers_tree(root, pls, find, log)
    return n, marking_problems(root, pls)


def lekku_from_zip(root, main_zip, log=print):
    """refresh_by_shape for every FaceGen head under `root` (a follower package): the lekku shape becomes the mesh its head part has in the main release zip
    (1.2.0: the static styles took their physics versions' meshes; heads made before carry the old ones). -> number of heads changed"""
    import tempfile, zipfile
    z = zipfile.ZipFile(main_zip); tmp = tempfile.mkdtemp(); names = {n.lower(): n for n in z.namelist()}
    pls = [z.extract(n, tmp) for n in z.namelist() if n.lower().endswith(("/weak1ing's twi'lek race.esp", "/weak1ing's twi'lek lekku physics.esp"))]
    def find(rel):
        hit = [n for low, n in names.items() if low.endswith("/meshes/" + rel.lower().replace("\\", "/"))]
        return z.extract(hit[0], tmp) if hit else None
    n = 0
    for dp, dn, fs in os.walk(root):
        if os.path.basename(os.path.dirname(dp)).lower() != "facegeom": continue
        for f in fs:
            if f.lower().endswith(".nif"): n += bool(refresh_by_shape(os.path.join(dp, f), pls, find, log))
    return n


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
    if len(sys.argv) > 1 and sys.argv[1] == "--marks":                                         # facegen_refresh.py --marks <markings mod folder> <root with FaceGeom folders>...
        mk = sys.argv[2]; pls = [os.path.join(mk, f) for f in os.listdir(mk) if f.lower().endswith(".esp")]
        fm = lambda rel: next((p for p in [os.path.join(mk, "meshes", rel.replace("/", "\\"))] if os.path.exists(p)), None)
        print(sum(marking_layers_tree(r, pls, fm) for r in sys.argv[3:]))
    else: print(refresh_tree(sys.argv[1], sys.argv[2], sys.argv[3:]))

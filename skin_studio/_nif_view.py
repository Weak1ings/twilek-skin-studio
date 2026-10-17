import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_gl as G, lekku_snap as LS
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
cfg = C.load_cfg(); cfg["female"]["head_dir"] = os.path.join(ROOT, "skin_sets", "bijin"); cfg["male"]["enabled"] = False
app = QApplication([]); v = G.SkinView(); v.resize(900, 700); v.show(); app.processEvents()
S = C.Session(cfg, log=lambda s: None)
head = dict(P=None)
# the shipped standard head
h = S.NifFile(os.path.join(ROOT, "Twilek Race Mod 2.0 (FOMOD)", "files", "10 Head Standard", "Meshes", "Twilek", "Twi'lekFHead.nif")).shapes[0]
V = np.array(h.verts); Tt = np.array(h.tris)
import twilek_face_tool as F
g = F.weld_groups(V); Nh = F.welded_normals(V, Tt, g, smooth_iters=2, nbr=F.group_adjacency(g, Tt))
head = dict(P=V.astype(np.float32), N=Nh.astype(np.float32), UV=np.array(h.uvs, np.float32), T=Tt.astype(np.uint32))
grey = np.full((64, 64, 3), (150, 150, 150), np.uint8); skin = np.full((64, 64, 3), (190, 150, 130), np.uint8)
def mesh(path, name):
    sh = [s for s in S.NifFile(path).shapes if s.name == name][0]; X = LS.to_head(sh.verts); N = np.array(sh.normals) @ LS.SKIN_R.T
    return dict(P=np.asarray(X, np.float32), N=np.asarray(N, np.float32), UV=np.asarray(sh.uvs, np.float32), T=np.asarray(sh.tris, np.uint32))
specs = [a.split("::") for a in sys.argv[2:]]
for i, (label, path, name) in enumerate(specs):
    m = mesh(path, name); v.set_meshes(head, m); v.set_texture("head.diffuse", skin); v.set_texture("shell.diffuse", grey)
    for k, (yaw, pitch) in enumerate(((200, 18), (90, 10))):
        v.view(yaw, pitch, 0.8, (0, -2, -6)); app.processEvents(); v.render_image(700, 700).save("%s_%s_%d.png" % (sys.argv[1], label, k))
print("ok")

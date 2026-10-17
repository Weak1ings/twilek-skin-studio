import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "twilek_face_tool"))
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from scipy.spatial import cKDTree
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_gl as G
import male_lekku as ML
cfg = C.load_cfg(); cfg["male"]["head_dir"] = r"E:/Modlists/SME/mods/Tempered Skins for Males - SOS Full Version/textures/actors/character/male"; cfg["male"]["hd"] = True; cfg["female"]["enabled"] = False
cfg["texconv"] = r"E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"
app = QApplication([]); v = G.SkinView(); v.resize(900, 700); v.show(); app.processEvents()
S = C.Session(cfg, log=lambda s: None); S.prepare("male"); msn, _ = S.blend("male", size=1024); lk, _, _ = S.colour("male", size=1024); head = S.head_mesh("male")
m = ML.load_male_inputs(); X, T = m["X"], m["T"]
h = S.NifFile(ML.MALE_HEAD).shapes[0]; Q = np.array(h.verts, float); UV = np.array(h.uvs, float)
ear = ((UV[:, 0] < 0.15) | (UV[:, 0] > 0.85)) & (UV[:, 1] > 0.26) & (UV[:, 1] < 0.60) & (np.abs(Q[:, 0]) > 4.0)
print("ear vertices:", int(ear.sum()), "x range", np.round(np.abs(Q[ear, 0]).min(), 1), np.round(np.abs(Q[ear, 0]).max(), 1))
tree = cKDTree(Q[ear]); d, _ = tree.query(X)
def shell(Xs, Ts, uv):
    from studio_core import F
    n = np.zeros_like(Xs)
    for a, b, c in Ts:
        fn = np.cross(Xs[b] - Xs[a], Xs[c] - Xs[a])
        n[a] += fn; n[b] += fn; n[c] += fn
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return dict(P=Xs.astype(np.float32), N=n.astype(np.float32), UV=uv, T=np.asarray(Ts, np.uint32))
uv = np.array(m["shell"].uvs, np.float32)
for R in (0.0, 1.5, 2.5, 3.5):
    keep = ~(d[T] < R).any(1) if R > 0 else np.ones(len(T), bool)
    print("R %.1f: removes %d of %d triangles" % (R, (~keep).sum(), len(T)))
    v.set_meshes(head, shell(X, T[keep], uv)); v.set_texture("head.diffuse", C.down(S.state["male"]["dif"], 1024)); v.set_texture("head.msn", msn); v.set_texture("shell.diffuse", lk)
    v.view(75, 10, 0.32, (4, 0, 5)); app.processEvents(); v.render_image(1000, 750).save("%s_R%s.png" % (sys.argv[1], str(R).replace(".", "_")))

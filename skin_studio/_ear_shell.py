import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_gl as G, lekku_snap as LS
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
cfg = C.load_cfg(); cfg["male"]["head_dir"] = r"E:/Modlists/SME/mods/Tempered Skins for Males - SOS Full Version/textures/actors/character/male"; cfg["male"]["hd"] = True; cfg["female"]["enabled"] = False
cfg["texconv"] = r"E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"
app = QApplication([]); v = G.SkinView(); v.resize(900, 700); v.show(); app.processEvents()
S = C.Session(cfg); S.prepare("male"); msn, _ = S.blend("male", size=1024); lk, _, _ = S.colour("male", size=1024); head = S.head_mesh("male")
def shell(path):
    sh = [s for s in S.NifFile(path).shapes if s.name == "Lekku"][0]; X = LS.to_head(sh.verts); N = np.array(sh.normals) @ LS.SKIN_R.T
    return dict(P=np.asarray(X, np.float32), N=np.asarray(N, np.float32), UV=np.asarray(sh.uvs, np.float32), T=np.asarray(sh.tris, np.uint32))
rel = os.path.join("Meshes", "Twilek", "Male", "MaleBackRegular.nif")
paths = [("orig", os.path.join(ROOT, "Twilek Race Mod 2.0 (FOMOD)", "files", "00 Core", rel))] + [(n, os.path.join(ROOT, "Weak1ing's Twilek Seam Test (TEST)", n, rel)) for n in ("1 Soft", "2 Normal", "3 Strong")]
for name, path in paths:
    v.set_meshes(head, shell(path)); v.set_texture("head.diffuse", C.down(S.state["male"]["dif"], 1024)); v.set_texture("head.msn", msn); v.set_texture("shell.diffuse", lk)
    v.view(75, 10, 0.32, (4, 0, 5)); app.processEvents(); v.render_image(1100, 800).save("%s_%s.png" % (sys.argv[1], name.split()[-1]))
print("ok")

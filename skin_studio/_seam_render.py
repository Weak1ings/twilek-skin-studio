import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_gl as G
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
TEST = os.path.join(ROOT, "Weak1ing's Twilek Seam Test (TEST)", sys.argv[2], "Meshes", "Twilek")
cfg = C.load_cfg(); cfg["male"]["head_dir"] = r"E:/Modlists/SME/mods/Tempered Skins for Males - SOS Full Version/textures/actors/character/male"; cfg["female"]["enabled"] = False
cfg["texconv"] = r"E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"
app = QApplication([]); v = G.SkinView(); v.resize(900, 700); v.show(); app.processEvents()
S = C.Session(cfg); S.prepare("male"); msn, _ = S.blend("male", size=1024); lk, _, _ = S.colour("male", size=1024)
head = S.head_mesh("male")
def shell(path):
    sh = [s for s in S.NifFile(path).shapes if s.name == "Lekku"][0]
    import lekku_snap as LS
    X = LS.to_head(sh.verts); N = np.array(sh.normals) @ LS.SKIN_R.T
    return dict(P=np.asarray(X, np.float32), N=np.asarray(N, np.float32), UV=np.asarray(sh.uvs, np.float32), T=np.asarray(sh.tris, np.uint32))
orig = os.path.join(cfg["assets"]["male_shell_dir"], "MaleBackRegular.nif"); test = os.path.join(TEST, "Male", "MaleBackRegular.nif")
for name, path in (("before", orig), ("after", test)):
    v.set_meshes(head, shell(path)); v.set_texture("head.diffuse", C.down(S.state["male"]["dif"], 1024)); v.set_texture("head.msn", msn); v.set_texture("shell.diffuse", lk)
    for k, (yaw, pitch, zoom, off) in enumerate(((145, 24, 0.55, (0, -2, 5)), (60, 14, 0.5, (0, -3, 4)))):
        v.view(yaw, pitch, zoom, off); app.processEvents(); v.render_image(1100, 800).save("%s_%s_%d.png" % (sys.argv[1], name, k))
print("ok")

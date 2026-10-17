import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_gl as G
cfg = C.load_cfg(); cfg["male"]["head_dir"] = r"E:/Modlists/SME/mods/Tempered Skins for Males - SOS Full Version/textures/actors/character/male"; cfg["male"]["hd"] = True
cfg["texconv"] = r"E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"
S = C.Session(cfg); S.prepare("male")
t = time.time(); tr = S.transition("male", 1024); print("transition build", round(time.time() - t, 1), "s; near verts", len(tr.near), "texels", len(tr.flat))
lk0, g, auto = S.colour("male", size=1024, transition=0.0)
t = time.time(); m = tr.multiplier(lk0, 10.0, 1.0); print("multiplier", round(time.time() - t, 2), "s; min", m.min((0, 1)).round(3), "max", m.max((0, 1)).round(3), "covered", int((np.abs(m - 1).max(-1) > 0.01).sum()))
app = QApplication([]); v = G.SkinView(); v.resize(900, 700); v.show(); app.processEvents()
v.set_meshes(S.head_mesh("male"), S.shell_mesh("male")); msn, _ = S.blend("male", size=1024)
v.set_texture("head.diffuse", C.down(S.state["male"]["dif"], 1024)); v.set_texture("head.msn", msn)
for name, s_ in (("off", 0.0), ("on", 1.0)):
    lk, _, _ = S.colour("male", size=1024, transition=s_); v.set_texture("shell.diffuse", lk); v.view(145, 24, 0.7, (0, -2, 5)); app.processEvents()
    v.render_image(1400, 900).save("%s_%s.png" % (sys.argv[1], name))
print("saved")

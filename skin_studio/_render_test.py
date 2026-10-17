import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt(), "no PySide6"
import numpy as np
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_gl as G
sex = sys.argv[1]; folder = sys.argv[2]; out = sys.argv[3]
cfg = C.load_cfg(); cfg[sex]["head_dir"] = folder; cfg["female"]["enabled"] = False
S = C.Session(cfg); S.prepare(sex)
t = time.time(); msn, n = S.blend(sex, size=1024); print("blend", round(time.time() - t, 2), "s", n)
lk, g, auto = S.colour(sex, size=1024)
app = QApplication([]); v = G.SkinView(); v.show(); app.processEvents()
v.set_meshes(S.head_mesh(sex), S.shell_mesh(sex))
v.set_texture("head.diffuse", C.down(S.state[sex]["dif"], 1024)); v.set_texture("head.msn", msn); v.set_texture("shell.diffuse", lk)
for i, (name, yaw, pitch) in enumerate((("front", 0, 8), ("back", 180, 15), ("side", 90, 8), ("hair", 140, 28))):
    v.view(yaw, pitch); app.processEvents(); img = v.snapshot(700, 700); img.save(out + "_%s.png" % name); print(name, img.width(), img.height(), v._failed)

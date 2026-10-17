import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_gl as G
cfg = C.load_cfg(); cfg["male"]["head_dir"] = r"E:/Modlists/SME/mods/Tempered Skins for Males - SOS Full Version/textures/actors/character/male"; cfg["male"]["hd"] = True; cfg["female"]["enabled"] = False
cfg["texconv"] = r"E:/Modlists/JOJ/mods/VRAMr/VRAMr/tools/texconv.exe"
S = C.Session(cfg, log=print); S.prepare("male")
t = time.time(); tr = S.transition("male", 1024); print("build %.1f s; texels %d" % (time.time() - t, len(tr.flat)))
lk0, _, _ = S.colour("male", size=1024, transition=0.0, detail=0.0)
t = time.time(); o = tr.apply(lk0, 10.0, 1.0, 1.0); print("apply %.2f s" % (time.time() - t))
app = QApplication([]); v = G.SkinView(); v.resize(900, 700); v.show(); app.processEvents()
v.set_meshes(S.head_mesh("male"), S.shell_mesh("male")); msn, _ = S.blend("male", size=1024)
v.set_texture("head.diffuse", C.down(S.state["male"]["dif"], 1024)); v.set_texture("head.msn", msn)
for name, (st, dt) in (("off", (0.0, 0.0)), ("colour", (1.0, 0.0)), ("both", (1.0, 1.0))):
    lk, _, _ = S.colour("male", size=1024, transition=st, detail=dt); v.set_texture("shell.diffuse", lk)
    v.view(145, 24, 0.6, (0, -2, 5)); app.processEvents(); v.render_image(1100, 800).save("%s_%s.png" % (sys.argv[1], name))

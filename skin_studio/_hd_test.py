import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
from PySide6.QtWidgets import QApplication
import numpy as np
import studio_core as C, studio_app as A, studio_match as MT
A.CFG_DIR = sys.argv[1] + "_cfg"; A.CFG_PATH = os.path.join(A.CFG_DIR, "c.json")
app = QApplication([]); A.dark(app); w = A.Main(); w.resize(1500, 900); w.show()
def wait(cond, timeout=300):
    t = time.time()
    while not cond() and time.time() - t < timeout: app.processEvents(); time.sleep(0.05)
w.cfg["male"]["head_dir"] = r"E:/Modlists/SME/mods/Tempered Skins for Males - SOS Full Version/textures/actors/character/male"; w.panels["male"].folder.set(w.cfg["male"]["head_dir"])
w.panels["male"].hd.blockSignals(True); w.panels["male"].hd.setChecked(True); w.panels["male"].hd.blockSignals(False)
w.tabs.setCurrentIndex(1); w.load("male"); wait(lambda: w.prepared["male"]); wait(lambda: not w.busy["male"])
for _ in range(30): app.processEvents(); time.sleep(0.05)
print(w.logw.toPlainText()[-400:])
w.view.view(145, 24, 0.65, (0, -2, 5))
for _ in range(10): app.processEvents(); time.sleep(0.05)
img = w.view.render_image(1800, 1000); img.save(sys.argv[1] + "_offscreen.png"); print("offscreen", img.width(), img.height(), "failed:", repr(w.view._failed))
w.view.grabFramebuffer().save(sys.argv[1] + "_onscreen.png")
w.open_match("male"); d = w.match_dlg; d.use_view(); print("dialog image", d.view.img.shape)
d.view.wheelEvent.__self__  # exists

import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QPointF
import studio_core as C, studio_app as A
C.HERE = r"E:\Modlists\SME\mods\Twilek Skin Kit\tools\skin_studio"
A.CFG_DIR = sys.argv[1] + "_cfg"; A.CFG_PATH = os.path.join(A.CFG_DIR, "c.json")
app = QApplication([]); A.dark(app); w = A.Main(); w.resize(1500, 900); w.show()
def wait(cond, timeout=300):
    t = time.time()
    while not cond() and time.time() - t < timeout: app.processEvents(); time.sleep(0.05)
w.cfg["male"]["enabled"] = False
w.btn_auto.click(); wait(lambda: w.prepared["female"]); wait(lambda: not any(w.busy.values()))
for _ in range(20): app.processEvents(); time.sleep(0.05)
w.panels["female"].ear_paint.setChecked(True); app.processEvents()
print("paint mode", w.view.paint_mode, "ear obj", w.ear is not None, "cover texels", int(w.ear.cov.sum()))
# find head hit points on the screen: sample a grid of pixels
hits = []
for yy in range(40, w.view.height(), 40):
    for xx in range(40, w.view.width(), 40):
        h = w.view.pick_head(QPointF(xx, yy))
        if h is not None: hits.append((xx, yy, h))
print("grid hits", len(hits))
side = [h for h in hits if abs(h[2][0]) > 5.5 and 0 < h[2][2] < 4]
print("side candidates", len(side))
if side:
    x, y, p = side[len(side) // 2]; print("painting at", np.round(p, 2))
    for _ in range(3): w.ear_stroke(*p)
    w.ear_stroke_end(); app.processEvents()
print("ear texels painted", w.ear.coverage(), "mask file", os.path.exists(w.cfg["female"]["ear_mask_path"]))
w.view.repaint(); w.view.render_image(1200, 800).save(sys.argv[1] + "_paint.png")
w.panels["female"].ear_paint.setChecked(False); app.processEvents()
w.load("female"); wait(lambda: not w.busy["female"], 400)
log = w.logw.toPlainText(); print([l for l in log.splitlines() if "hand" in l or "ear found" in l or "ear texels" in l])

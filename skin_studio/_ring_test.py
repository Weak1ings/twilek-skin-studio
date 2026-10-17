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
V = w.view
for yy in range(60, V.height(), 25):
    for xx in range(60, V.width(), 25):
        h = V.pick_head(QPointF(xx, yy))
        if h is not None and abs(h[0]) > 5.2 and 0 < h[2] < 4: break
    else: continue
    break
V._update_ring(QPointF(xx, yy)); app.processEvents()
print("ring visible", V._ring.isVisible(), "centre", V._ring.c, "radius px %.1f" % V._ring.r, "brush", V.brush_units)
w.panels["female"].ear_brush.s.setValue(60); app.processEvents(); V._update_ring(QPointF(xx, yy)); print("after brush change radius px %.1f brush %.1f" % (V._ring.r, V.brush_units))
w.grab().save(sys.argv[1] + "_ring.png")

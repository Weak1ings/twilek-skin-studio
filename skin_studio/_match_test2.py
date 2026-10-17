import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
from PySide6.QtWidgets import QApplication
import numpy as np
import studio_core as C, studio_app as A, studio_match as MT
C.HERE = r"E:\Modlists\SME\mods\Twilek Skin Kit\tools\skin_studio"
A.CFG_DIR = sys.argv[1] + "_cfg"; A.CFG_PATH = os.path.join(A.CFG_DIR, "c.json")
app = QApplication([]); A.dark(app); w = A.Main(); w.resize(1500, 900); w.show()
def wait(cond, timeout=300):
    t = time.time()
    while not cond() and time.time() - t < timeout: app.processEvents(); time.sleep(0.05)
w.cfg["female"]["enabled"] = False
w.btn_auto.click(); wait(lambda: w.prepared["male"]); wait(lambda: not any(w.busy.values()))
for _ in range(30): app.processEvents(); time.sleep(0.05)
w.tabs.setCurrentIndex(1); w.view.view(145, 24, 0.65, (0, -2, 5))
p = w.panels["male"]
for s_ in p.gain: s_.set(0.85)                      # make the lekku too dark on purpose
p.pull(); w.refresh_colour("male")
for _ in range(20): app.processEvents(); time.sleep(0.05)
img = w.view.grabFramebuffer(); img.save(sys.argv[1] + "_before.png"); print("view image", img.width(), img.height())
# --- drive the dialog in 3D-view mode
main = w
class Host:
    def __init__(h): h.sex = "male"; h.history = main.cfg["male"].setdefault("measure_history", [])
    def gain_mult(h): p.pull(); return list(main.cfg["male"]["gain_mult"])
    def built_gain_mult(h): return main.cfg["male"].get("built_gain_mult")
    def apply_gain(h, g):
        for s_, v in zip(p.gain, g): s_.set(min(max(v, s_.s.minimum() * s_.step), s_.s.maximum() * s_.step))
        p.pull(); main.refresh_colour("male"); main.view.repaint()
    def render(h, lit=False):
        im = main.view.render_image(1800, 1000, flat=not lit, normals=False).convertToFormat(MT.QImage.Format.Format_RGB888); w_, hh = im.width(), im.height()
        return np.frombuffer(im.constBits(), np.uint8).reshape(hh, im.bytesPerLine())[:, :w_ * 3].reshape(hh, w_, 3).copy()
w.view.set_show_normals(True); w.view.set_flat(False); app.processEvents()
d = MT.MatchDialog(Host()); d.show(); app.processEvents()
d.use_view()
for pt in ((680, 330), (790, 330), (640, 550), (760, 550)): d.click(*pt)
print(d.out.text())
d.apply(); app.processEvents()
print("AFTER:", d.out.text()); print(d.note.text()); print("gains", [round(s_.value(), 3) for s_ in p.gain])
w.view.repaint(); w.view.grabFramebuffer().save(sys.argv[1] + "_after.png")
# --- screenshot mode: use the 'before' image as a fake in-game screenshot, built with gain 0.85
main.cfg["male"]["built_gain_mult"] = [0.85, 0.85, 0.85]
for s_ in p.gain: s_.set(0.85)
from PySide6.QtGui import QImage
d2 = MT.MatchDialog(Host()); d2.set_qimage(QImage(sys.argv[1] + "_before.png").convertToFormat(QImage.Format.Format_RGB888), "screenshot")
for pt in ((680, 330), (790, 330), (640, 550), (760, 550)): d2.click(*pt)
d2.apply(); print("SCREENSHOT MODE:", d2.note.text())

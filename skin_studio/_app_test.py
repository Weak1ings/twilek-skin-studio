import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop, QTimer
import studio_app as A
app = QApplication([]); A.dark(app)
w = A.Main(); w.show()
sex = sys.argv[1]; folder = sys.argv[2]; out = sys.argv[3]
w.tabs.setCurrentIndex(0 if sex == "female" else 1)
w.panels[sex].folder.set(folder); w.panels[sex].refresh_status()
def wait(cond, timeout=240):
    t = time.time()
    while not cond() and time.time() - t < timeout: app.processEvents(); time.sleep(0.05)
w.load(sex); wait(lambda: w.prepared[sex]); wait(lambda: not w.busy[sex]); 
for _ in range(40): app.processEvents(); time.sleep(0.05)
print("prepared", w.prepared, "busy", w.busy)
w.view.view(145, 24, 0.65, (0, -2, 5))
for _ in range(10): app.processEvents(); time.sleep(0.05)
w.grab().save(out + "_win.png"); print("saved")
print(w.logw.toPlainText()[-600:])
# interactions
p = w.panels[sex]
p.gain[0].s.setValue(p.gain[0].s.value() + 10); p.radius.s.setValue(p.radius.s.value() - 8); p.gall.s.setValue(p.gall.s.value() - 6)
for _ in range(60): app.processEvents(); time.sleep(0.05)
print("busy", w.busy, "cfg gain", w.cfg[sex]["gain_mult"], "radius", w.cfg[sex]["blend_radius"])
w.out.set(out + "_built"); w.build(); wait(lambda: w.btn_build.isEnabled(), 400)
print(w.logw.toPlainText()[-500:]); print(sorted(os.listdir(out + "_built/textures/Twilek")))

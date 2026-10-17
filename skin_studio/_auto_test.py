import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qt_boot; assert qt_boot.ensure_qt()
from PySide6.QtWidgets import QApplication
import studio_core as C, studio_app as A
C.HERE = r"E:\Modlists\SME\mods\Twilek Skin Kit\tools\skin_studio"       # pretend the program is installed as a mod of SME
A.CFG_DIR = sys.argv[1] + "_cfg"; A.CFG_PATH = os.path.join(A.CFG_DIR, "c.json")
app = QApplication([]); A.dark(app); w = A.Main(); w.show()
def wait(cond, timeout=300):
    t = time.time()
    while not cond() and time.time() - t < timeout: app.processEvents(); time.sleep(0.05)
w.btn_auto.click(); wait(lambda: w.prepared["female"] and w.prepared["male"]); wait(lambda: not any(w.busy.values()))
for _ in range(40): app.processEvents(); time.sleep(0.05)
print(w.logw.toPlainText()[-1800:])
# tab switch regression: switch back and forth after changes, then reload mesh
w.panels["male"].gain[0].s.setValue(w.panels["male"].gain[0].s.value() + 8)
for t in (1, 0, 1, 0):
    w.tabs.setCurrentIndex(t)
    for _ in range(15): app.processEvents(); time.sleep(0.05)
w.view.view(145, 24, 0.65, (0, -2, 5))
for _ in range(10): app.processEvents(); time.sleep(0.05)
w.grab().save(sys.argv[1] + "_win.png"); print("failed flag:", repr(w.view._failed))
w.out.set(sys.argv[1] + "_built"); w.build(); wait(lambda: w.btn_build.isEnabled(), 600)
print(w.logw.toPlainText()[-700:]); print(sorted(os.listdir(sys.argv[1] + "_built/textures/Twilek")))

"""
studio_match - "Match by points": click a SKIN point and a LEKKU point right next to it (across the hairline) on a picture of the result; the Studio averages a small patch around each (trimmed, so a pore, a hair
or a bit of shadow does not count), compares them and corrects the lekku gain so the two look the same.

The picture can be
  * an in-game screenshot (the real thing: lit by the game, with your tint and ENB) - the correction is  gain_mult x (lekku / skin)^(-1/k)  where k is how strongly the screen responds to the gain
    (about 2.4 in game; the Studio learns it from earlier measurements when the same set is measured twice with different gains), or
  * the Studio's own 3D view - then it iterates by itself (render, measure, correct) until the two points agree.
Several pairs can be given (use 3 or more along the hairline); the median is used.
"""
from __future__ import annotations
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget, QScrollArea)

DEFAULT_K = 2.4                     # screen response exponent of the game (measured); the preview renderer is ~2.2


def sample(img: np.ndarray, x: int, y: int, r: int) -> np.ndarray:
    """trimmed mean color of the (2r+1)^2 patch around (x, y): per channel the middle 80% of the values (drops pores, hairs, specks of shadow and highlight)"""
    h, w = img.shape[:2]; p = img[max(0, y - r): min(h, y + r + 1), max(0, x - r): min(w, x + r + 1), :3].reshape(-1, 3).astype(np.float64)
    if len(p) < 5: return p.mean(0)
    lum = p @ np.array([0.299, 0.587, 0.114]); lo, hi = np.percentile(lum, [10, 90]); keep = (lum >= lo) & (lum <= hi)
    return p[keep].mean(0) if keep.any() else p.mean(0)


def learn_k(history, default=DEFAULT_K):
    """response exponent per channel from the last two measurements taken with different gains: ratio ~ gain^k"""
    k = np.full(3, default)
    if len(history) >= 2:
        g1, g2 = np.array(history[-2]["gain"], float), np.array(history[-1]["gain"], float); r1, r2 = np.array(history[-2]["ratio"], float), np.array(history[-1]["ratio"], float)
        ok = np.abs(np.log(g2 / g1)) > 0.02
        if ok.any():
            est = np.log(r2 / r1) / np.where(ok, np.log(g2 / g1), 1); k = np.where(ok & (est > 1.0) & (est < 4.0), est, k)
    return k


class ImageView(QWidget):
    """picture with wheel zoom (around the cursor), drag to pan, click to pick; the picked patch size is drawn at the cursor"""
    clicked = Signal(int, int)                                      # in image pixels
    zoomed = Signal(float)

    def __init__(self):
        super().__init__(); self.setMinimumSize(640, 440); self.setMouseTracking(True); self.setCursor(Qt.CrossCursor)
        self.img = None; self.qimg = None; self.zoom = 1.0; self.center = QPointF(0, 0); self.marks = []; self.patch = 8; self._drag = None; self._hover = None

    def set_image(self, rgb: np.ndarray, keep_view=False):
        self.img = np.ascontiguousarray(rgb[..., :3]); h, w = self.img.shape[:2]
        self.qimg = QImage(self.img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy(); self.marks = []
        if not keep_view: self.zoom = 1.0; self.center = QPointF(w / 2, h / 2)
        self.update()

    def fit(self): self.zoom = 1.0; self.center = QPointF(self.img.shape[1] / 2, self.img.shape[0] / 2) if self.img is not None else QPointF(0, 0); self.zoomed.emit(self.zoom); self.update()
    def scale(self):
        if self.img is None: return 1.0
        h, w = self.img.shape[:2]; return min(self.width() / w, self.height() / h) * self.zoom
    def to_image(self, pos): s = self.scale(); return QPointF((pos.x() - self.width() / 2) / s + self.center.x(), (pos.y() - self.height() / 2) / s + self.center.y())
    def redraw(self): self.update()

    def paintEvent(self, e):
        p = QPainter(self); p.fillRect(self.rect(), QColor("#16181c"))
        if self.qimg is None: p.setPen(QColor("#9aa1ad")); p.drawText(self.rect(), Qt.AlignCenter, "Open or paste a screenshot, or use the 3D view"); return
        s = self.scale(); p.setRenderHint(QPainter.SmoothPixmapTransform, s < 2.0)
        p.translate(self.width() / 2, self.height() / 2); p.scale(s, s); p.translate(-self.center.x(), -self.center.y()); p.drawImage(0, 0, self.qimg)
        for i, (x, y, kind, r) in enumerate(self.marks):
            col = QColor("#ffd34d") if kind == "skin" else QColor("#4dd2ff"); pen = QPen(col, 2.0 / s); p.setPen(pen); p.drawEllipse(QPointF(x + 0.5, y + 0.5), r, r)
            p.drawLine(QPointF(x - 3 / s, y + 0.5), QPointF(x + 4 / s, y + 0.5)); p.drawLine(QPointF(x + 0.5, y - 3 / s), QPointF(x + 0.5, y + 4 / s))
            f = p.font(); f.setPixelSize(max(1, int(13 / s))); p.setFont(f); p.drawText(QPointF(x + r + 4 / s, y), "%s %d" % ("skin" if kind == "skin" else "lekku", i // 2 + 1))
        if self._hover is not None:
            q = self.to_image(self._hover); p.setPen(QPen(QColor(255, 255, 255, 190), 1.0 / s)); p.drawEllipse(QPointF(q.x(), q.y()), self.patch, self.patch)
        p.end()

    def wheelEvent(self, e):
        if self.img is None: return
        before = self.to_image(e.position()); self.zoom = float(np.clip(self.zoom * (1.25 ** (e.angleDelta().y() / 120.0)), 1.0, 60.0)); s = self.scale()
        self.center = QPointF(before.x() - (e.position().x() - self.width() / 2) / s, before.y() - (e.position().y() - self.height() / 2) / s)
        self.zoomed.emit(self.zoom); self.update()

    def mousePressEvent(self, e): self._drag = (e.position(), QPointF(self.center), False)
    def mouseMoveEvent(self, e):
        self._hover = e.position()
        if self._drag is not None and self.img is not None:
            start, c0, moved = self._drag; d = e.position() - start
            if moved or abs(d.x()) + abs(d.y()) > 4:
                s = self.scale(); self.center = QPointF(c0.x() - d.x() / s, c0.y() - d.y() / s); self._drag = (start, c0, True)
        self.update()
    def mouseReleaseEvent(self, e):
        if self._drag is not None and not self._drag[2] and self.img is not None and e.button() == Qt.LeftButton:
            q = self.to_image(e.position()); h, w = self.img.shape[:2]; x, y = int(q.x()), int(q.y())
            if 0 <= x < w and 0 <= y < h: self.clicked.emit(x, y)
        self._drag = None
    def leaveEvent(self, e): self._hover = None; self.update()
    def mouseDoubleClickEvent(self, e): self.fit()


class MatchDialog(QDialog):
    """host: object with  sex, gain_mult() -> list, built_gain_mult() -> list|None, apply_gain(list), render() -> rgb array (the 3D view), history (list, persisted by the host)"""

    def __init__(self, host, parent=None):
        super().__init__(parent); self.host = host; self.setWindowTitle("Match the lekku color to the skin by points (%s)" % host.sex); self.resize(1100, 820)
        self.pairs = []; self.pending = None; self.source = None; v = QVBoxLayout(self)
        self.help = QLabel("1. Grab the 3D view (recommended) or load / paste an in-game screenshot.  2. Click a SKIN point, then the LEKKU point right next to it - across the hairline, same light. Repeat for more pairs.  3. Apply. "
                        "Careful with screenshots: the game changes what you see (time of day, weather, ENB, eye adaptation, light sources), so a screenshot match is only right when both points sit in the same light - the 3D view has none of that. "
                        "Use the 3D view for the match and a screenshot only for a final check.")
        self.help.setWordWrap(True); v.addWidget(self.help)
        row = QHBoxLayout(); v.addLayout(row)
        for text, fn in (("Open screenshot…", self.open_file), ("Paste screenshot", self.paste), ("Grab the 3D view", self.use_view), ("Grab the 3D view with lighting", self.use_view_lit), ("Clear points", self.clear)):
            b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        row.addWidget(QLabel("Patch radius (px):")); self.rad = QSpinBox(); self.rad.setRange(1, 60); self.rad.setValue(8); self.rad.valueChanged.connect(self.recompute); row.addWidget(self.rad)
        row.addWidget(QLabel("Response k:")); self.k = QDoubleSpinBox(); self.k.setRange(1.0, 4.0); self.k.setSingleStep(0.1); self.k.setValue(DEFAULT_K); self.k.valueChanged.connect(self.recompute); row.addWidget(self.k)
        self.lit = QCheckBox("3D view: compare lit colors"); self.lit.setToolTip("Off (default): the two points are compared as pure texture color (with the skin tint), independent of the light and of what the view shows (normals, unlit...). On: with the shading."); row.addWidget(self.lit)
        self.k.setToolTip("How strongly the screen brightness follows the gain (about 2.4 in game). Learned automatically from two measurements with different gains.")
        row.addStretch(1)
        self.view = ImageView(); self.view.clicked.connect(self.click); v.addWidget(self.view, 1)
        zr = QHBoxLayout(); v.addLayout(zr); fb = QPushButton("Fit"); fb.clicked.connect(self.view.fit); zr.addWidget(fb); self.zl = QLabel("zoom 100%"); zr.addWidget(self.zl)
        zr.addWidget(QLabel("  wheel = zoom at the cursor, drag = move, click = pick a point, double-click = fit.  The white circle is the patch that gets averaged."), 1)
        self.view.zoomed.connect(lambda z: self.zl.setText("zoom %d%%" % round(z * 100)))
        self.out = QLabel(); self.out.setWordWrap(True); self.out.setStyleSheet("font-family: Consolas, monospace"); v.addWidget(self.out)
        row = QHBoxLayout(); v.addLayout(row); self.apply_b = QPushButton("Apply correction to the gain sliders"); self.apply_b.clicked.connect(self.apply); self.apply_b.setEnabled(False); row.addWidget(self.apply_b)
        self.note = QLabel(""); self.note.setWordWrap(True); row.addWidget(self.note, 1); b = QPushButton("Close"); b.clicked.connect(self.accept); row.addWidget(b)
        self.k.setValue(float(np.mean(learn_k(host.history))))

    # ---------------------------------------------------------------- sources
    def open_file(self):
        p = QFileDialog.getOpenFileName(self, "In-game screenshot", "", "Images (*.png *.jpg *.jpeg *.bmp *.tga *.webp)")[0]
        if p: im = QImage(p).convertToFormat(QImage.Format.Format_RGB888); self.set_qimage(im, "screenshot")

    def paste(self):
        im = QApplication.clipboard().image()
        if im.isNull(): self.note.setText("The clipboard has no image."); return
        self.set_qimage(im.convertToFormat(QImage.Format.Format_RGB888), "screenshot")

    def set_qimage(self, im: QImage, source):
        w, h = im.width(), im.height(); ptr = im.constBits(); arr = np.frombuffer(ptr, np.uint8).reshape(h, im.bytesPerLine())[:, :w * 3].reshape(h, w, 3).copy()
        self.source = source; self.clear(); self.view.set_image(arr); self.note.setText("Click the SKIN point first." if source == "screenshot" else "Click the SKIN point first (3D view: the correction iterates until the two agree).")

    def use_view_lit(self):
        self.lit.setChecked(True); self.use_view()                                  # the lit view: compared (and corrected) with the shading, closer to the game

    def use_view(self):
        rgb = self.host.render(self.lit.isChecked()); self.source = "view"; self.clear(); self.view.set_image(rgb); self.note.setText("Click the SKIN point first (3D view: the correction iterates until the two agree).")

    def clear(self):
        self.pairs = []; self.pending = None
        if self.view.img is not None: self.view.marks = []; self.view.update()
        self.out.setText(""); self.apply_b.setEnabled(False)

    # ---------------------------------------------------------------- points
    def click(self, x, y):
        r = self.rad.value()
        if self.pending is None: self.pending = (x, y); self.set_marks(); self.note.setText("Now the LEKKU point next to it.")
        else:
            self.pairs.append((self.pending, (x, y))); self.pending = None; self.set_marks(); self.note.setText("Add more pairs, or Apply.")
        self.recompute()

    def measure(self, img):
        r = self.rad.value(); rows = []
        for (sx, sy), (lx, ly) in self.pairs:
            s, l = sample(img, sx, sy, r), sample(img, lx, ly, r); rows.append((s, l, l / np.maximum(s, 1.0)))
        return rows

    def set_marks(self):
        r = self.rad.value(); self.view.patch = r; self.view.marks = []
        for (sx, sy), (lx, ly) in self.pairs: self.view.marks += [(sx, sy, "skin", r), (lx, ly, "lekku", r)]
        if self.pending is not None: self.view.marks.append((self.pending[0], self.pending[1], "skin", r))
        self.view.update()

    def recompute(self):
        self.set_marks()
        if not self.pairs or self.view.img is None: self.apply_b.setEnabled(False); return
        rows = self.measure(self.view.img); ratio = np.median(np.array([r[2] for r in rows]), 0); self.ratio = ratio
        lines = ["pair %d: skin %s  lekku %s  lekku/skin %s" % (i + 1, np.round(s).astype(int).tolist(), np.round(l).astype(int).tolist(), np.round(q, 3).tolist()) for i, (s, l, q) in enumerate(rows)]
        lines.append("median lekku/skin: %s   (1.000 = identical; > 1 = lekku too bright)" % np.round(ratio, 3).tolist())
        self.out.setText("\n".join(lines)); self.apply_b.setEnabled(True)

    # ---------------------------------------------------------------- apply
    def apply(self):
        if not self.pairs: return
        host = self.host; k = float(self.k.value())
        if self.source == "screenshot":
            base = host.built_gain_mult() or host.gain_mult()
            used = np.array(base, float); corr = self.ratio ** (-1.0 / k)
            host.history.append({"gain": used.tolist(), "ratio": self.ratio.tolist()}); host.history[:] = host.history[-6:]
            new = used * corr; host.apply_gain([float(v) for v in new])
            self.note.setText("gain x %s -> %s. Build, take a new screenshot and measure again to refine (two measurements teach the response k)." % (np.round(corr, 3).tolist(), np.round(new, 3).tolist()))
            self.k.setValue(float(np.mean(learn_k(host.history))))
        else:                                                                       # the 3D view: iterate render -> measure -> correct
            cur = np.array(host.gain_mult(), float); kk = 2.2 if self.lit.isChecked() else 1.0           # unlit colour follows the gain 1:1, lit light follows it about ^2.2
            for it in range(6):
                img = host.render(self.lit.isChecked()); self.view.set_image(img, keep_view=True); self.set_marks()
                ratio = np.median(np.array([r[2] for r in self.measure(img)]), 0)
                if np.max(np.abs(ratio - 1)) < 0.01: break
                cur = cur * ratio ** (-1.0 / kk); host.apply_gain([float(v) for v in cur])
            img = host.render(self.lit.isChecked()); self.view.set_image(img, keep_view=True); self.set_marks()
            self.recompute(); self.note.setText("gain multipliers -> %s (matched in the preview; check in game, then use a screenshot for the final correction)" % np.round(cur, 3).tolist())
